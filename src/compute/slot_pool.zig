//! Which request slot has memory for how much of its conversation, and where.
//! @section Inference Runtime
//! Each of Qwen4's request slots has addresses for a whole context and memory
//! for some of its positions (paged_rows.PagedRows). The slots share `budget`
//! bytes of the device. A conversation that outgrows its part takes rows that
//! no conversation uses. Then K/V rows go to system memory: those of
//! conversations that wait for their next turn, the longest unused first, then
//! a longer conversation's, then the ones it grows by itself. Kernels read them
//! over the bus, a few blocks a token: the shorter a conversation, the more of
//! its blocks a step of device memory serves. Index keys, which every token
//! reads whole, stay on the device.
//!
//! This only decides, one step at a time; ForwardCuda.holdSlot carries the
//! steps out. Where all of that is not enough for a prompt beside those that
//! run, the server lets it wait for them (`hostNeed`).
const std = @import("std");
const paged_rows = @import("paged_rows.zig");
const PagedRows = paged_rows.PagedRows;

/// What a request does in a slot.
pub const Use = enum {
    /// There is none. The slot may keep a conversation for its next turn.
    idle,
    /// One has taken it, and its prompt has not begun. It may go on from that
    /// conversation.
    waits,
    /// Its prompt or its reply has begun, and keeps the memory it has.
    runs,
};

/// Some K/V rows of a slot: positions [from, to).
pub const Span = struct { slot: u32, from: u32, to: u32 };

/// One thing to do before a slot has the memory it asked for.
pub const Action = union(enum) {
    /// Give the slot memory for its first `rows` positions.
    grow: u32,
    /// Free a slot's memory from position `rows` on. No conversation uses it.
    trim: struct { slot: u32, rows: u32 },
    /// Move rows to system memory.
    spill: Span,
    /// Move rows back to the device.
    fetch: Span,
    /// Forget the conversation that this slot keeps for its next turn.
    drop: u32,
};

pub const SlotPool = struct {
    /// Every slot's rows. `PagedRows.device` is its context while all rows it
    /// has are on the device, else where those in system memory start.
    slots: []PagedRows,
    /// What the slots' rows and index keys may take of the device.
    budget: u64,
    /// The positions of each slot's conversation, 0 without one. A slot can
    /// have memory for more.
    used: []u32,
    use: []Use,
    /// When its last one ended, counted in `clock`.
    left: []u64,
    clock: u64 = 0,

    /// `n` slots of `context` positions without memory. `bufs` holds as many
    /// buffers for each, slot after slot, and outlives the pool. A slot's first
    /// whole step comes in pieces of `piece` positions, if that is not 0.
    pub fn init(allocator: std.mem.Allocator, bufs: []paged_rows.Buf, n: u32, context: u32, piece: u32) !SlotPool {
        const each = @divExact(bufs.len, n);
        const slots = try allocator.alloc(PagedRows, n);
        errdefer allocator.free(slots);
        for (slots, 0..) |*p, i| p.* = .{ .bufs = bufs[i * each ..][0..each], .max = context, .device = context, .least = 0, .piece = piece };
        const used = try allocator.alloc(u32, n);
        errdefer allocator.free(used);
        @memset(used, 0);
        const use = try allocator.alloc(Use, n);
        errdefer allocator.free(use);
        @memset(use, .idle);
        const left = try allocator.alloc(u64, n);
        @memset(left, 0);
        return .{ .slots = slots, .budget = 0, .used = used, .use = use, .left = left };
    }

    pub fn deinit(self: *SlotPool, allocator: std.mem.Allocator) void {
        allocator.free(self.slots);
        allocator.free(self.used);
        allocator.free(self.use);
        allocator.free(self.left);
        self.* = undefined;
    }

    /// The positions slot `slot` starts with when all slots together have
    /// memory for `positions` of them: whole steps, as equal as they come.
    pub fn share(self: *const SlotPool, slot: u32, positions: u32) u32 {
        const n: u32 = @intCast(self.slots.len);
        const steps = positions / paged_rows.step;
        return @min(self.slots[slot].max, (steps / n + @intFromBool(slot < steps % n)) * paged_rows.step);
    }

    /// A request takes `slot`.
    pub fn take(self: *SlotPool, slot: u32) void {
        self.use[slot] = .waits;
    }

    /// The request in `slot` begins, or goes on.
    pub fn enter(self: *SlotPool, slot: u32) void {
        self.use[slot] = .runs;
    }

    /// The request in `slot` ended and leaves the first `keep` positions to the
    /// conversation's next turn.
    pub fn leave(self: *SlotPool, slot: u32, keep: u32) void {
        self.use[slot] = .idle;
        self.used[slot] = keep;
        self.clock += 1;
        self.left[slot] = self.clock;
    }

    /// Device memory that the slots have.
    pub fn deviceBytes(self: *const SlotPool) u64 {
        var sum: u64 = 0;
        for (self.slots) |*p| sum += p.bytes(p.rows);
        return sum;
    }

    /// System memory that the slots have.
    pub fn hostBytes(self: *const SlotPool) u64 {
        var sum: u64 = 0;
        for (self.slots) |*p| sum += p.hostBytes(p.rows);
        return sum;
    }

    /// Whether `slot` still has something to do for `rows` positions.
    pub fn short(self: *const SlotPool, slot: u32, rows: u32) bool {
        const p = &self.slots[slot];
        return p.rows < p.atLeast(rows);
    }

    /// The next thing to do so that `slot` has memory for its first `rows`
    /// positions, with `host_free` bytes of system memory to spare, or null once
    /// it has. The caller carries it out and asks again.
    /// @returns `error.KvCacheDoesNotFit` when neither memory has room.
    pub fn next(self: *SlotPool, slot: u32, rows: u32, host_free: u64) error{KvCacheDoesNotFit}!?Action {
        const p = &self.slots[slot];
        while (self.short(slot, rows)) {
            const more = p.atLeast(p.rows + 1);
            if (self.deviceBytes() + p.bytes(more) - p.bytes(p.rows) <= self.budget) {
                if (p.hostBytes(more) - p.hostBytes(p.rows) <= host_free) return .{ .grow = more };
                self.moved(slot, p.device); // the other may leave room on the device
                return try self.freeOther(slot);
            }
            if (self.unused(slot, self.deviceBytes() + p.bytes(p.atLeast(rows)) - p.bytes(p.rows) - self.budget)) |act| return act;
            const giver = self.longestIdle(slot, .on_device) orelse self.longest(more) orelse giver: {
                if (p.device > p.rows) {
                    p.device = p.rows; // its later K/V rows go to system memory
                    continue;
                }
                // They do already, and its index keys have no room.
                break :giver self.longest(0) orelse return try self.freeOther(slot);
            };
            const span = self.lastStep(giver);
            return if (self.moveBytes(span) <= host_free) .{ .spill = span } else try self.freeOther(slot);
        }
        return null;
    }

    /// The system memory it takes for `slot` to have memory for `rows` positions
    /// while the conversations in the slots `beside` keep theirs and grow by a
    /// step each, or null where the device has no room for the index keys. None
    /// beyond what `slot` has where its request runs already, or nobody is
    /// beside it: then it has its memory, or is too long.
    pub fn hostNeed(self: *const SlotPool, slot: u32, rows: u32, beside: []const u32) ?u64 {
        if (self.use[slot] == .runs) return 0;
        var need = Need{};
        need.add(&self.slots[slot], rows);
        var alone = true;
        for (beside) |other| if (other != slot) {
            // Only slots whose request runs are here. A prompt among them has
            // had memory for its whole text since it began (`rows`, not `used`
            // or what is read), so all that can still grow is its reply.
            need.add(&self.slots[other], self.slots[other].rows + 1);
            alone = false;
        };
        if (alone or need.keys + need.kv <= self.budget) return 0;
        if (need.keys > self.budget) return null;
        // K/V moves in whole steps, so nearly one of them may stay empty.
        var step = Need{};
        step.add(&self.slots[slot], paged_rows.step);
        return need.kv - ((self.budget - need.keys) -| step.kv);
    }

    /// Bytes that conversations take in all.
    const Need = struct {
        /// Of index keys, on the device.
        keys: u64 = 0,
        /// Of K/V rows, there or in system memory.
        kv: u64 = 0,

        fn add(self: *Need, p: *const PagedRows, rows: u32) void {
            for (p.bufs) |b| (if (b.spills) &self.kv else &self.keys).* += b.bytes(p.atLeast(rows));
        }
    };

    /// Whether it is index keys that leave `slot` no room for its next rows.
    /// They stay on the device: more system memory would not help.
    pub fn keysFill(self: *const SlotPool, slot: u32) bool {
        const p = &self.slots[slot];
        var now = Need{};
        now.add(p, p.rows);
        var then = Need{};
        then.add(p, p.rows + 1);
        return self.longest(0) == null and self.deviceBytes() + then.keys - now.keys > self.budget;
    }

    /// The next thing to do to bring the K/V rows of `slot` back to the
    /// device, in the place of rows that nobody uses or whose conversation
    /// waits; null when they are all there, or can't be.
    pub fn back(self: *const SlotPool, slot: u32, host_free: u64) ?Action {
        const p = &self.slots[slot];
        if (p.device >= p.rows) return null;
        const span: Span = .{ .slot = slot, .from = p.device, .to = p.atLeast(p.device + 1) };
        const need = self.deviceBytes() + self.moveBytes(span);
        if (need <= self.budget) return .{ .fetch = span };
        if (self.unused(slot, need - self.budget)) |act| return act;
        const other = self.lastStep(self.longestIdle(slot, .on_device) orelse return null);
        return if (self.moveBytes(other) <= host_free) .{ .spill = other } else null;
    }

    /// Note that the K/V rows of `slot` from `device` on are in system memory:
    /// with none there, its later ones may have device memory again.
    pub fn moved(self: *SlotPool, slot: u32, device: u32) void {
        const p = &self.slots[slot];
        p.device = if (device >= p.rows) p.max else device;
    }

    /// The bytes of K/V rows that change places with `span`.
    pub fn moveBytes(self: *const SlotPool, span: Span) u64 {
        var sum: u64 = 0;
        for (self.slots[span.slot].bufs) |b| if (b.spills) {
            sum += b.bytes(span.to) - b.bytes(span.from);
        };
        return sum;
    }

    /// The last step of K/V rows that `slot` has on the device.
    fn lastStep(self: *const SlotPool, slot: u32) Span {
        const p = &self.slots[slot];
        const end = @min(p.rows, p.device);
        return .{ .slot = slot, .from = p.before(end), .to = end };
    }

    /// Take rows that no conversation uses, for `lack` bytes, from the slot
    /// other than `but` with the most of them.
    fn unused(self: *const SlotPool, but: u32, lack: u64) ?Action {
        var most: u32 = 0;
        var best: u32 = 0;
        for (self.slots, self.used, 0..) |*p, used, i| {
            const spare = p.rows -| p.atLeast(used);
            if (i == but or spare <= most) continue;
            most = spare;
            best = @intCast(i);
        }
        if (most == 0) return null;
        const p = &self.slots[best];
        const least = p.atLeast(self.used[best]);
        var rows = p.rows;
        while (rows > least and p.bytes(p.rows) - p.bytes(rows) < lack) rows = @max(least, p.before(rows));
        return .{ .trim = .{ .slot = best, .rows = rows } };
    }

    /// The slot, other than `but`, whose conversation has waited longest: of
    /// those without a request and with K/V `on_device`, or of all that may be
    /// forgotten. Those that a request is about to go on from come last there.
    fn longestIdle(self: *const SlotPool, but: u32, of: enum { on_device, all }) ?u32 {
        var best: ?u32 = null;
        for (self.slots, self.use, self.left, 0..) |*p, use, left, i| {
            if (use == .runs or i == but or p.rows == 0) continue;
            if (of == .on_device and (use == .waits or p.device == 0)) continue;
            if (best) |b| {
                if (use != self.use[b]) {
                    if (use == .waits) continue;
                } else if (left >= self.left[b]) continue;
            }
            best = @intCast(i);
        }
        return best;
    }

    /// The slot with the longest conversation, of more than `rows` rows, among
    /// those with K/V on the device.
    fn longest(self: *const SlotPool, rows: u32) ?u32 {
        var most = rows;
        var best: ?u32 = null;
        for (self.slots, 0..) |*p, i| {
            if (p.rows <= most or p.device == 0) continue;
            most = p.rows;
            best = @intCast(i);
        }
        return best;
    }

    /// Without memory for another step, the conversation that has waited longest
    /// is forgotten: `next` finds none in the system, or none on the device for
    /// index keys (keysFill).
    fn freeOther(self: *const SlotPool, slot: u32) error{KvCacheDoesNotFit}!Action {
        return .{ .drop = self.longestIdle(slot, .all) orelse return error.KvCacheDoesNotFit };
    }
};

/// Carries out actions as ForwardCuda does, without a device.
const Trial = struct {
    pool: SlotPool,
    host_free: u64 = std.math.maxInt(u64),
    grown: u32 = 0,
    trimmed: u32 = 0,
    spilled: u32 = 0,
    fetched: u32 = 0,
    dropped: u32 = 0,

    fn act(self: *Trial, slot: u32, action: Action) void {
        const pool = &self.pool;
        const host = pool.hostBytes();
        switch (action) {
            .grow => |rows| {
                self.grown += 1;
                pool.slots[slot].rows = rows;
            },
            .trim => |t| {
                self.trimmed += 1;
                pool.slots[t.slot].rows = t.rows;
                pool.moved(t.slot, pool.slots[t.slot].device);
            },
            .spill => |s| {
                self.spilled += 1;
                pool.moved(s.slot, s.from);
            },
            .fetch => |s| {
                self.fetched += 1;
                pool.moved(s.slot, s.to);
            },
            .drop => |other| {
                self.dropped += 1;
                std.debug.assert(pool.use[other] != .runs);
                pool.used[other] = 0;
                pool.slots[other].rows = 0;
                pool.moved(other, 0);
            },
        }
        self.host_free = self.host_free + host - pool.hostBytes();
        std.debug.assert(pool.deviceBytes() <= pool.budget);
    }

    fn hold(self: *Trial, slot: u32, rows: u32) !void {
        self.pool.enter(slot);
        while (try self.pool.next(slot, rows, self.host_free)) |action| self.act(slot, action);
        self.pool.used[slot] = @max(self.pool.used[slot], rows);
        try std.testing.expect(self.pool.slots[slot].rows >= rows);
    }
};

/// Qwen4's buffers of one slot: K and V of eleven layers, their pooled keys and
/// their raw keys' ring.
fn testBufs(comptime slots: usize, comptime context: u32) [slots][44]paged_rows.Buf {
    var bufs: [slots][44]paged_rows.Buf = undefined;
    for (&bufs) |*of| for (of, 0..) |*b, i| {
        b.* = if (i < 22)
            .{ .buf = undefined, .row = 576, .most = context, .spills = true }
        else if (i < 33)
            .{ .buf = undefined, .row = 256, .per = 4, .most = context }
        else
            .{ .buf = undefined, .row = 256, .most = 65536 };
    };
    return bufs;
}

fn testPool(slots: []PagedRows, bufs: anytype, context: u32, share: u32, used: []u32, use: []Use, left: []u64) SlotPool {
    for (slots, bufs) |*p, *b| p.* = .{ .bufs = b, .max = context, .device = context, .least = 0, .rows = share };
    @memset(used, 0);
    @memset(use, .idle);
    @memset(left, 0);
    var pool = SlotPool{ .slots = slots, .budget = 0, .used = used, .use = use, .left = left };
    pool.budget = pool.deviceBytes();
    return pool;
}

test "a long conversation takes memory that no other uses, then that of waiting ones" {
    const context = 262144;
    var bufs = testBufs(4, context);
    var slots: [4]PagedRows = undefined;
    var used: [4]u32 = undefined;
    var use: [4]Use = undefined;
    var left: [4]u64 = undefined;
    var t = Trial{ .pool = testPool(&slots, &bufs, context, 65536, &used, &use, &left) };

    // Within its share nothing happens.
    try t.hold(0, 60000);
    try std.testing.expectEqual(@as(u32, 0), t.grown + t.trimmed + t.spilled);
    // Past it, the other slots' unused memory goes to it.
    try t.hold(0, 200000);
    try std.testing.expect(t.trimmed > 0 and t.spilled == 0);
    try std.testing.expectEqual(@as(u64, 0), t.pool.hostBytes());
    t.pool.leave(0, 198656);

    // A second conversation of that length: the first, which waits, moves out.
    try t.hold(1, 200000);
    try std.testing.expect(t.spilled > 0 and t.dropped == 0);
    try std.testing.expect(slots[0].device < slots[0].rows and slots[1].device == context);
    try std.testing.expect(t.pool.hostBytes() > 0);

    // With both running, a shorter one still has all of its rows on the
    // device: they serve more of its tokens' reads than of theirs.
    t.pool.enter(0);
    try t.hold(2, 60000);
    try std.testing.expectEqual(@as(u32, context), slots[2].device);
    // One as long as they are keeps its later rows in system memory.
    const second = slots[1].device;
    try t.hold(3, 200000);
    try std.testing.expect(slots[3].device < slots[3].rows and slots[3].device > 0);
    try std.testing.expect(slots[1].device < second);

    // Once the others wait, the first comes back to their place.
    for (1..4) |slot| t.pool.leave(@intCast(slot), if (slot == 2) 0 else 198656);
    while (t.pool.back(0, t.host_free)) |action| t.act(0, action);
    try std.testing.expectEqual(@as(u32, context), slots[0].device);
    try std.testing.expect(slots[1].device == 0 and t.fetched > 0 and t.dropped == 0);
    // The short one's memory went first.
    try std.testing.expectEqual(@as(u32, 0), slots[2].rows);
}

test "without system memory the longest unused conversation is forgotten" {
    const context = 262144;
    var bufs = testBufs(3, context);
    var slots: [3]PagedRows = undefined;
    var used: [3]u32 = undefined;
    var use: [3]Use = undefined;
    var left: [3]u64 = undefined;
    var t = Trial{ .pool = testPool(&slots, &bufs, context, 81920, &used, &use, &left), .host_free = 1 << 30 };
    try t.hold(0, 120000);
    t.pool.leave(0, 118784);
    try t.hold(1, 120000);
    t.pool.leave(1, 118784);
    // The third needs what the first two have on the device, and system memory
    // holds a fifth of that.
    try t.hold(2, 250000);
    try std.testing.expect(t.dropped >= 1 and used[0] == 0);
    try std.testing.expect(t.host_free <= 1 << 30);
    // Alone and running, a conversation past both memories cannot go on.
    t.pool.enter(1);
    t.pool.enter(0);
    t.host_free = 0;
    try std.testing.expectError(error.KvCacheDoesNotFit, t.hold(0, 200000));
    try std.testing.expect(!t.pool.keysFill(0));
}

test "a prompt that does not fit beside those that run can tell how much it lacks" {
    const context = 1048576;
    var bufs = testBufs(4, context);
    var slots: [4]PagedRows = undefined;
    var used: [4]u32 = undefined;
    var use: [4]Use = undefined;
    var left: [4]u64 = undefined;
    // K/V of 262,144 tokens on the device, and system memory for 262,144 more.
    const kv = 22 * 576;
    var t = Trial{ .pool = testPool(&slots, &bufs, context, 65536, &used, &use, &left), .host_free = kv * 262144 };
    const pool = &t.pool;
    // Alone it has what it gets, however long it is. So has one that began.
    pool.take(0);
    try std.testing.expectEqual(@as(?u64, 0), pool.hostNeed(0, context, &.{}));
    try std.testing.expectEqual(@as(?u64, 0), pool.hostNeed(0, context, &.{0}));
    try t.hold(0, 300000);
    try std.testing.expectEqual(@as(?u64, 0), pool.hostNeed(0, context, &.{ 0, 1 }));
    // Beside it, all of its text counts from the start, before any is read.
    try std.testing.expect(pool.hostNeed(1, 20000, &.{0}).? >= kv * (300000 + 20000 - 262144));

    // A short one fits beside it, and one as long does with system memory.
    pool.take(1);
    const room = t.host_free + pool.hostBytes();
    try std.testing.expect(pool.hostNeed(1, 20000, &.{0}).? <= room);
    const need = pool.hostNeed(1, 180000, &.{0}).?;
    try std.testing.expect(need > pool.hostBytes() and need <= room);
    try t.hold(1, 180000);
    try std.testing.expect(pool.hostBytes() <= need and t.dropped == 0);
    // Another finds too little until one of them has ended.
    pool.take(2);
    try std.testing.expect(pool.hostNeed(2, 180000, &.{ 0, 1 }).? > room);
    pool.leave(0, 299008);
    try std.testing.expect(pool.hostNeed(2, 180000, &.{1}).? <= room);
    try t.hold(2, 180000);
    try std.testing.expect(t.dropped == 1 and used[0] == 0);
}

test "a conversation that a request has not gone on from yet is the last to be forgotten" {
    const context = 262144;
    var bufs = testBufs(4, context);
    var slots: [4]PagedRows = undefined;
    var used: [4]u32 = undefined;
    var use: [4]Use = undefined;
    var left: [4]u64 = undefined;
    var t = Trial{ .pool = testPool(&slots, &bufs, context, 32768, &used, &use, &left), .host_free = 0 };
    for (0..3) |slot| {
        try t.hold(@intCast(slot), 32768);
        t.pool.leave(@intCast(slot), 32768);
    }
    // The oldest has its next turn waiting. The others go first.
    t.pool.take(0);
    try t.hold(3, 60000);
    try std.testing.expect(t.dropped == 1 and used[0] > 0 and used[1] == 0 and used[2] > 0);
    try t.hold(3, 90000);
    try std.testing.expect(used[0] > 0 and used[2] == 0);
    // Without them it goes too, rather than the reply that runs.
    try t.hold(3, 131072);
    try std.testing.expect(t.dropped == 3 and used[0] == 0);
}

test "a conversation whose index keys find no room is told from one without system memory" {
    const context = 262144;
    var bufs = testBufs(8, context);
    var slots: [8]PagedRows = undefined;
    var used: [8]u32 = undefined;
    var use: [8]Use = undefined;
    var left: [8]u64 = undefined;
    // Room for the keys of six whole contexts, and system memory for all.
    var t = Trial{ .pool = testPool(&slots, &bufs, context, 16384, &used, &use, &left) };
    for (0..6) |slot| {
        try t.hold(@intCast(slot), context);
        t.pool.leave(@intCast(slot), context);
    }
    try std.testing.expectEqual(@as(u32, 0), t.dropped);
    t.pool.enter(6);
    used[6] = context;
    while (try t.pool.next(6, context, t.host_free)) |action| {
        if (action == .drop) try std.testing.expect(t.pool.keysFill(6));
        t.act(6, action);
    }
    try std.testing.expect(t.dropped == 1 and used[0] == 0);
    // With all of them running, none gives way.
    for (1..6) |slot| t.pool.enter(@intCast(slot));
    try std.testing.expectError(error.KvCacheDoesNotFit, t.hold(7, context));
    try std.testing.expect(t.pool.keysFill(7));
    // It waits for one of them instead, whatever the system has.
    t.pool.take(7);
    try std.testing.expectEqual(@as(?u64, null), t.pool.hostNeed(7, context, &.{ 1, 2, 3, 4, 5, 6 }));
    try std.testing.expect(t.pool.hostNeed(7, context, &.{ 1, 2, 3 }) != null);
}

test "eight conversations of a whole context have their index keys on the device" {
    const context = 262144;
    var bufs = testBufs(8, context);
    var slots: [8]PagedRows = undefined;
    var used: [8]u32 = undefined;
    var use: [8]Use = undefined;
    var left: [8]u64 = undefined;
    var t = Trial{ .pool = testPool(&slots, &bufs, context, 32768, &used, &use, &left) };
    for (0..8) |slot| try t.hold(@intCast(slot), context);
    for (&slots) |*p| try std.testing.expectEqual(@as(u32, context), p.rows);
    // Their keys: 11 layers of 16 MiB pooled and 16 MiB raw each, 2.75 GiB.
    try std.testing.expect(t.pool.deviceBytes() >= 8 * 11 * (32 << 20));
    try std.testing.expect(t.pool.hostBytes() > 0 and t.dropped == 0);
}
