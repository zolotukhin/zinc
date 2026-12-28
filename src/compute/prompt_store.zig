//! Prompts a server keeps when another request takes their cache.
//! @section Inference Runtime
//! A hybrid model resumes a prompt from a checkpoint: the cache rows of the
//! tokens before it, which stay where they are, and a copy of the recurrent
//! state at that point. A cache holds one sequence, so any request that does
//! not continue the last prompt, a chat title or a subagent's first turn, used
//! to cost that prompt its rows, and its next turn read everything again.
//!
//! The store sets such a prompt aside. Its rows stay in the device cache until
//! the current sequence is about to write over them, and only those are copied
//! to system memory (`protect`). Bringing it back copies them the other way.
//!
//! Several request slots, each with a cache of its own, share one store: a
//! prompt set aside in one comes back into any.
const std = @import("std");

/// Cache rows per piece of system memory.
pub const segment_rows: u32 = 4096;

/// How much system memory to give the prompts of an engine with `context`
/// tokens, whose pieces take `piece` bytes: 8 GiB, or room for two whole
/// contexts if they take more, but no more than a quarter of what is
/// `available`. In whole MiB.
pub fn defaultBudget(piece: usize, context: u32, available: u64) usize {
    const contexts = 2 * piece * (std.math.divCeil(usize, context, segment_rows) catch unreachable);
    return @as(usize, @intCast(@min(@max(8 << 30, contexts), available / 4))) >> 20 << 20;
}

test "prompts set aside get room for two contexts, but a quarter of the memory at most" {
    const mib = 1 << 20;
    // 64 pieces hold a context of 262,144 tokens.
    try std.testing.expectEqual(@as(usize, 2 * 64 * 144 * mib), defaultBudget(144 * mib, 262144, 128 << 30));
    try std.testing.expectEqual(@as(usize, 8192 * mib), defaultBudget(144 * mib, 4096, 128 << 30));
    try std.testing.expectEqual(@as(usize, 4096 * mib), defaultBudget(144 * mib, 262144, (16 << 30) + 5));
    try std.testing.expectEqual(@as(usize, 0), defaultBudget(144 * mib, 262144, 0));
}

/// `Device` moves rows and holds what a checkpoint keeps besides them:
/// - `State`: that part, with `bytes() usize`, `deinit(Device) void`, and
///   `covers(*const State) bool`: whether the rows of a prompt with this state
///   also serve a prompt of the same tokens with the other one.
/// - `Memory`: a piece of system memory, with `alloc(Device, usize) ?Memory` and
///   `free(Device, *Memory) void`.
/// - `saveRows(Device, *const Memory, first, count) !void`: copy rows [first,
///   first + count) of the device cache, all of one piece, to their place in it.
/// - `loadRows(Device, *const Memory, first, count) !void`: the reverse.
/// - `caches`, if there is more than one: how many. Its field `slot: u32` then
///   says which one a device means, and with it a call of the store.
pub fn PromptStore(comptime Device: type) type {
    return struct {
        const Self = @This();
        const caches = if (@hasDecl(Device, "caches")) Device.caches else 1;

        /// A piece of system memory. Prompts that begin alike share it.
        const Segment = struct { memory: Device.Memory, refs: u32 };

        /// The first `count` rows of a sequence, in system memory.
        const Rows = struct {
            segments: std.ArrayList(*Segment) = .empty,
            count: u32 = 0,
        };

        pub const Prompt = struct {
            tokens: []const u32,
            state: Device.State,
            /// Copies of its first rows. The device cache `cache` holds the
            /// others: nothing has written rows [rows.count, tokens.len) since.
            rows: Rows = .{},
            cache: u32 = 0,
            /// A beginning that several prompts had in common: it stays when
            /// one of them is resumed from it.
            shared: bool,
            used: u64,
        };

        allocator: std.mem.Allocator,
        /// Most bytes of system memory to hold.
        budget: usize,
        /// What a piece takes of them.
        segment_bytes: usize,
        held: usize = 0,
        prompts: std.ArrayList(*Prompt) = .empty,
        /// Copies of the first rows of each cache's current sequence, from an
        /// earlier time it was set aside. They stay true while the sequence
        /// only appends (else `cutCurrent`).
        current: [caches]Rows = @splat(.{}),
        /// Rows copied to system memory so far.
        copied: u64 = 0,
        clock: u64 = 0,

        pub fn deinit(self: *Self, device: Device) void {
            while (self.prompts.items.len > 0) self.drop(device, self.prompts.items[0]);
            self.prompts.deinit(self.allocator);
            for (&self.current) |*rows| self.freeRows(device, rows);
        }

        fn cacheOf(device: Device) u32 {
            return if (caches > 1) device.slot else 0;
        }

        /// The longest prompt that leads `tokens`, leaves at least one of them
        /// to prefill, and whose state `usable` accepts.
        pub fn find(self: *const Self, tokens: []const u32, usable: anytype) ?*Prompt {
            var best: ?*Prompt = null;
            for (self.prompts.items) |p| {
                const n = p.tokens.len;
                if (n >= tokens.len or (best != null and n <= best.?.tokens.len) or !usable.accepts(&p.state)) continue;
                if (std.mem.eql(u32, p.tokens, tokens[0..n])) best = p;
            }
            return best;
        }

        /// How many tokens `tokens` shares with the prompt set aside that
        /// shares the most.
        pub fn commonPrefix(self: *const Self, tokens: []const u32) u32 {
            var most: usize = 0;
            for (self.prompts.items) |p| most = @max(most, std.mem.findDiff(u32, p.tokens, tokens) orelse p.tokens.len);
            return @intCast(most);
        }

        /// The current sequence ends without a checkpoint worth keeping.
        pub fn forgetCurrent(self: *Self, device: Device) void {
            self.freeRows(device, &self.current[cacheOf(device)]);
        }

        /// The current sequence goes on after its first `n` tokens with others
        /// than before. Of its copies the whole pieces up to there stay.
        pub fn cutCurrent(self: *Self, device: Device, n: u32) void {
            const rows = &self.current[cacheOf(device)];
            const keep = @min(n, rows.count) / segment_rows;
            for (rows.segments.items[keep..]) |segment| self.unref(device, segment);
            rows.segments.shrinkRetainingCapacity(keep);
            rows.count = keep * segment_rows;
        }

        /// Set the current sequence aside: `tokens`, whose rows the device
        /// cache holds, and the state after them. Takes both, also on failure.
        pub fn setAside(self: *Self, device: Device, tokens: []const u32, state: Device.State) !void {
            const cache = cacheOf(device);
            var rows = self.current[cache];
            self.current[cache] = .{};
            if (rows.count > tokens.len) self.freeRows(device, &rows);
            errdefer self.freeRows(device, &rows);
            try self.insert(device, .{ .tokens = tokens, .state = state, .rows = rows, .cache = cache, .shared = false, .used = 0 });
        }

        /// Keep the first `tokens` of the current sequence, a beginning other
        /// prompts have too, with the state after them. Takes `state`, also on
        /// failure, and copies `tokens`.
        pub fn addShared(self: *Self, device: Device, tokens: []const u32, state: Device.State) !void {
            var kept = state;
            const cache = cacheOf(device);
            var rows = self.wholeSegments(&self.current[cache], @intCast(tokens.len)) catch |err| {
                kept.deinit(device);
                return err;
            };
            errdefer self.freeRows(device, &rows);
            const own = self.allocator.dupe(u32, tokens) catch |err| {
                kept.deinit(device);
                return err;
            };
            try self.insert(device, .{ .tokens = own, .state = kept, .rows = rows, .cache = cache, .shared = true, .used = 0 });
        }

        /// Whether the budget can hold copies of all rows of a prompt of `n`
        /// tokens and `state` beside them, with no other prompt.
        pub fn fits(self: *const Self, n: usize, state: *const Device.State) bool {
            const pieces = std.math.divCeil(usize, n, segment_rows) catch unreachable;
            return pieces * self.segment_bytes + state.bytes() <= self.budget;
        }

        /// Nothing that needs memory can cost `prompt` its place from now on. Its
        /// rows in the device cache are the caller's to keep. `bringBack` or only
        /// `release` come next.
        pub fn hold(self: *Self, prompt: *Prompt) void {
            if (std.mem.findScalar(*Prompt, self.prompts.items, prompt)) |i| _ = self.prompts.orderedRemove(i);
        }

        /// Make `prompt` the current sequence again: its rows are back in the
        /// device cache when this returns. The caller installs its state, then
        /// calls `release`, also when this fails.
        pub fn bringBack(self: *Self, device: Device, prompt: *Prompt) !void {
            try self.bringFirst(device, prompt, @intCast(prompt.tokens.len));
        }

        /// The same for its first `n` rows alone. The caller cuts the current
        /// sequence there (`cutCurrent`).
        pub fn bringFirst(self: *Self, device: Device, prompt: *Prompt, n: u32) !void {
            self.hold(prompt);
            const cache = cacheOf(device);
            try self.leaveHome(device, prompt, n);
            const reach = @min(prompt.rows.count, n);
            self.protect(device, 0, reach);
            var first: u32 = 0;
            while (first < reach) : (first += segment_rows)
                try device.loadRows(&prompt.rows.segments.items[first / segment_rows].memory, first, @min(segment_rows, reach - first));
            const current = &self.current[cache];
            std.debug.assert(current.count == 0);
            if (prompt.shared) {
                current.* = try self.wholeSegments(&prompt.rows, reach);
            } else {
                current.* = prompt.rows;
                prompt.rows = .{};
            }
        }

        /// Into another cache, those of its first `n` rows that are still in its
        /// own go by system memory.
        pub fn leaveHome(self: *Self, device: Device, prompt: *Prompt, n: u32) !void {
            if (caches == 1 or prompt.cache == cacheOf(device)) return;
            var home = device;
            home.slot = prompt.cache;
            if (!self.save(home, prompt, n)) return error.OutOfMemory;
        }

        /// Done with a prompt `bringBack` returned: a shared beginning goes
        /// back into the store, another is freed.
        pub fn release(self: *Self, device: Device, prompt: *Prompt, ok: bool) void {
            if (ok and prompt.shared) {
                if (self.prompts.append(self.allocator, prompt)) |_| {
                    self.touch(prompt);
                    return;
                } else |_| {}
            }
            self.destroy(device, prompt);
        }

        /// The current sequence is about to write rows [from, reach). Copy to
        /// system memory what only the device holds of the prompts that reach
        /// past `from`, up to `reach`. One that finds no memory is dropped.
        pub fn protect(self: *Self, device: Device, from: u32, reach: u32) void {
            next: while (true) {
                for (self.prompts.items) |p| {
                    const need: u32 = @min(reach, @as(u32, @intCast(p.tokens.len)));
                    if (p.cache != cacheOf(device) or p.tokens.len <= from or p.rows.count >= need) continue;
                    if (!self.save(device, p, need)) self.drop(device, p);
                    // Saving may have dropped others: look again.
                    continue :next;
                }
                return;
            }
        }

        /// Every row that is the only copy of a prompt's lies below this one.
        pub fn deviceRows(self: *const Self) u32 {
            var most: u32 = 0;
            for (0..caches) |cache| most = @max(most, self.deviceRowsOf(@intCast(cache)));
            return most;
        }

        /// The same for the rows of one cache.
        pub fn deviceRowsOf(self: *const Self, cache: u32) u32 {
            var most: usize = 0;
            for (self.prompts.items) |p| if (p.cache == cache and p.rows.count < p.tokens.len) {
                most = @max(most, p.tokens.len);
            };
            return @intCast(most);
        }

        /// Give some system memory back: a current sequence's copies, else the
        /// prompt used longest ago. False when the store holds nothing.
        pub fn shrink(self: *Self, device: Device) bool {
            return self.freeSome(device, null);
        }

        /// Copy `prompt`'s rows below `need`, and the rest of the last piece
        /// they reach. False when there is no memory for them.
        fn save(self: *Self, device: Device, prompt: *Prompt, need: u32) bool {
            const until: u32 = @min(std.mem.alignForward(u32, need, segment_rows), @as(u32, @intCast(prompt.tokens.len)));
            while (prompt.rows.count < until) {
                const first = prompt.rows.count;
                const index = first / segment_rows;
                if (index == prompt.rows.segments.items.len) {
                    if (self.sameSegment(prompt, index)) |segment| {
                        prompt.rows.segments.append(self.allocator, segment) catch return false;
                        segment.refs += 1;
                        prompt.rows.count = first + segment_rows;
                        continue;
                    }
                    const segment = self.newSegment(device, prompt) orelse return false;
                    prompt.rows.segments.append(self.allocator, segment) catch {
                        self.unref(device, segment);
                        return false;
                    };
                }
                const count = @min(until, (index + 1) * segment_rows) - first;
                device.saveRows(&prompt.rows.segments.items[index].memory, first, count) catch return false;
                prompt.rows.count = first + count;
                self.copied += count;
            }
            return true;
        }

        /// Piece `index` of another prompt whose rows are the same up to the
        /// piece's end, when all of it is saved.
        fn sameSegment(self: *const Self, prompt: *const Prompt, index: u32) ?*Segment {
            const end = (index + 1) * segment_rows;
            if (end > prompt.tokens.len) return null;
            for (self.prompts.items) |p| {
                if (p == prompt or p.rows.count < end or !p.state.covers(&prompt.state)) continue;
                if (std.mem.eql(u32, p.tokens[0..end], prompt.tokens[0..end])) return p.rows.segments.items[index];
            }
            return null;
        }

        fn insert(self: *Self, device: Device, value: Prompt) !void {
            var kept = value;
            // On failure the rows stay the caller's to free.
            errdefer {
                kept.state.deinit(device);
                self.allocator.free(kept.tokens);
            }
            for (self.prompts.items) |p| if (p.state.covers(&kept.state) and std.mem.eql(u32, p.tokens, kept.tokens)) {
                // Kept already: a beginning resumed, and then not gone past.
                p.shared = p.shared or kept.shared;
                self.touch(p);
                self.free(device, &kept.rows, &kept.state, kept.tokens);
                return;
            };
            if (!self.makeRoom(device, kept.state.bytes(), null)) return error.OutOfMemory;
            const prompt = try self.allocator.create(Prompt);
            errdefer self.allocator.destroy(prompt);
            prompt.* = kept;
            try self.prompts.append(self.allocator, prompt);
            self.held += prompt.state.bytes();
            self.touch(prompt);
        }

        /// Free memory until `bytes` more fit the budget: first the current
        /// sequences' copies, which only save time later, then whole prompts,
        /// least recently used first, but not `keep`.
        fn makeRoom(self: *Self, device: Device, bytes: usize, keep: ?*Prompt) bool {
            while (self.held + bytes > self.budget) if (!self.freeSome(device, keep)) return false;
            return true;
        }

        fn freeSome(self: *Self, device: Device, keep: ?*Prompt) bool {
            for (&self.current) |*rows| if (rows.segments.items.len > 0) {
                self.freeRows(device, rows);
                return true;
            };
            var oldest: ?*Prompt = null;
            for (self.prompts.items) |p| {
                if (p != keep and (oldest == null or p.used < oldest.?.used)) oldest = p;
            }
            self.drop(device, oldest orelse return false);
            return true;
        }

        fn newSegment(self: *Self, device: Device, keep: *Prompt) ?*Segment {
            if (!self.makeRoom(device, self.segment_bytes, keep)) return null;
            var memory = while (true) {
                if (device.alloc(self.segment_bytes)) |m| break m;
                if (!self.freeSome(device, keep)) return null;
            };
            const segment = self.allocator.create(Segment) catch {
                device.free(&memory);
                return null;
            };
            segment.* = .{ .memory = memory, .refs = 1 };
            self.held += self.segment_bytes;
            return segment;
        }

        /// The pieces of `rows` that lie whole below `limit`, shared.
        fn wholeSegments(self: *Self, rows: *const Rows, limit: u32) !Rows {
            const n = @min(rows.count, limit) / segment_rows;
            var out: Rows = .{ .count = n * segment_rows };
            try out.segments.appendSlice(self.allocator, rows.segments.items[0..n]);
            for (out.segments.items) |segment| segment.refs += 1;
            return out;
        }

        fn unref(self: *Self, device: Device, segment: *Segment) void {
            segment.refs -= 1;
            if (segment.refs > 0) return;
            self.held -= self.segment_bytes;
            device.free(&segment.memory);
            self.allocator.destroy(segment);
        }

        fn freeRows(self: *Self, device: Device, rows: *Rows) void {
            for (rows.segments.items) |segment| self.unref(device, segment);
            rows.segments.deinit(self.allocator);
            rows.* = .{};
        }

        /// Make `prompt` the last one to lose its place.
        pub fn touch(self: *Self, prompt: *Prompt) void {
            self.clock += 1;
            prompt.used = self.clock;
        }

        fn drop(self: *Self, device: Device, prompt: *Prompt) void {
            self.hold(prompt);
            self.destroy(device, prompt);
        }

        fn destroy(self: *Self, device: Device, prompt: *Prompt) void {
            self.held -= prompt.state.bytes();
            self.free(device, &prompt.rows, &prompt.state, prompt.tokens);
            self.allocator.destroy(prompt);
        }

        fn free(self: *Self, device: Device, rows: *Rows, state: *Device.State, tokens: []const u32) void {
            self.freeRows(device, rows);
            state.deinit(device);
            self.allocator.free(tokens);
        }
    };
}

/// A device cache whose rows hold a hash of the tokens up to them, so that
/// prompts beginning alike have the same rows, and a second word that only
/// requests that draft write, like the MTP head's keys.
const TestDevice = struct {
    cache: []Row,
    /// System memory it may still give, in bytes.
    left: *usize,

    const Row = struct { main: u64 = 0, draft: u64 = 0 };
    const Memory = []Row;
    const piece = segment_rows * @sizeOf(Row);

    const State = struct {
        hash: u64,
        primed: bool,
        fn bytes(_: *const State) usize {
            return 5000;
        }
        fn deinit(_: *State, _: TestDevice) void {}
        fn covers(self: *const State, other: *const State) bool {
            return self.primed or !other.primed;
        }
    };

    fn alloc(self: TestDevice, bytes: usize) ?Memory {
        if (self.left.* < bytes) return null;
        self.left.* -= bytes;
        return std.testing.allocator.alloc(Row, bytes / @sizeOf(Row)) catch null;
    }
    fn free(self: TestDevice, memory: *Memory) void {
        self.left.* += memory.len * @sizeOf(Row);
        std.testing.allocator.free(memory.*);
    }
    fn saveRows(self: TestDevice, to: *const Memory, first: u32, count: u32) !void {
        @memcpy(to.*[first % segment_rows ..][0..count], self.cache[first..][0..count]);
    }
    fn loadRows(self: TestDevice, from: *const Memory, first: u32, count: u32) !void {
        @memcpy(self.cache[first..][0..count], from.*[first % segment_rows ..][0..count]);
    }
};

const TestNeed = struct {
    primed: bool,
    fn accepts(self: TestNeed, state: *const TestDevice.State) bool {
        return state.primed or !self.primed;
    }
};

/// A one-slot server over a TestDevice: what ForwardCuda.prefillBatched does
/// with its checkpoint and the store.
const TestServer = struct {
    const Store = PromptStore(TestDevice);
    const chunk = 2048;

    store: Store,
    device: TestDevice,
    checkpoint: ?[]const u32 = null,
    state: TestDevice.State = undefined,
    reused: usize = 0,
    /// Rows of the cache that have memory. A request with fewer gives the rest
    /// back: except what prompts set aside need, or once those have copies.
    mapped: u32 = 0,
    copies_first: bool = false,

    fn step(h: u64, token: u32) u64 {
        return (h ^ token) *% 0x9E3779B97F4A7C15 +% (h >> 29);
    }

    fn whole(rows: usize) u32 {
        return @intCast(std.mem.alignForward(usize, rows, 8192));
    }

    /// Rows that lose their memory, or get some, hold nothing.
    fn map(self: *TestServer, rows: u32) void {
        @memset(self.device.cache[@min(rows, self.mapped)..@max(rows, self.mapped)], .{ .main = 0xdead, .draft = 0xdead });
        self.mapped = rows;
    }

    /// Serve `tokens` and a reply of `reply` rows, checking every row a real
    /// prefill would have read.
    fn serve(self: *TestServer, tokens: []const u32, reply: u32, drafts: bool) !void {
        const a = std.testing.allocator;
        const need = TestNeed{ .primed = drafts };
        const here = if (self.checkpoint) |c| need.accepts(&self.state) and c.len < tokens.len and std.mem.eql(u32, c, tokens[0..c.len]) else false;
        if (!here) {
            if (self.store.find(tokens, need)) |found| self.store.touch(found);
            if (self.checkpoint) |c| {
                self.checkpoint = null;
                self.store.setAside(self.device, c, self.state) catch {};
            } else self.store.forgetCurrent(self.device);
            if (self.store.find(tokens, need)) |found| {
                self.map(@max(self.mapped, whole(found.tokens.len)));
                try self.store.bringBack(self.device, found);
                self.checkpoint = try a.dupe(u32, found.tokens);
                self.state = found.state;
                self.store.release(self.device, found, true);
            }
        }
        self.reused = if (self.checkpoint) |c| c.len else 0;
        const branch = self.store.commonPrefix(tokens) / chunk * chunk;
        const checkpoint = (tokens.len -| 64) / chunk * chunk;
        var rows = whole(tokens.len + reply);
        if (rows < self.mapped) if (self.copies_first) self.store.protect(self.device, rows, self.mapped) else {
            rows = @max(rows, whole(self.store.deviceRows()));
        };
        self.map(rows);
        self.store.protect(self.device, @intCast(self.reused), @intCast(tokens.len + reply));
        var h: u64 = 0;
        for (tokens, 0..) |token, i| {
            if (i == self.reused and i > 0) try std.testing.expectEqual(self.state.hash, h);
            h = step(h, token);
            const row = &self.device.cache[i];
            if (i < self.reused) {
                try std.testing.expectEqual(h, row.main);
                if (drafts) try std.testing.expectEqual(~h, row.draft);
            } else {
                row.main = h;
                if (drafts) row.draft = ~h;
            }
            const state = TestDevice.State{ .hash = h, .primed = drafts };
            if (i + 1 == branch and branch > self.reused and branch < checkpoint) self.store.addShared(self.device, tokens[0..branch], state) catch {};
            if (i + 1 == checkpoint and checkpoint > self.reused) {
                if (self.checkpoint) |c| a.free(c);
                self.checkpoint = try a.dupe(u32, tokens[0..checkpoint]);
                self.state = state;
            }
        }
        for (self.device.cache[tokens.len..][0..reply], 0..) |*row, i| {
            row.main = ~i;
            if (drafts) row.draft = i;
        }
    }

    fn deinit(self: *TestServer) void {
        if (self.checkpoint) |c| std.testing.allocator.free(c);
        self.store.deinit(self.device);
    }
};

test "a side request costs a long prompt only the rows it overwrites" {
    const a = std.testing.allocator;
    const cache = try a.alloc(TestDevice.Row, 1 << 17);
    defer a.free(cache);
    @memset(cache, .{});
    var left: usize = 1 << 30;
    var server = TestServer{ .store = .{ .allocator = a, .budget = 1 << 30, .segment_bytes = TestDevice.piece }, .device = .{ .cache = cache, .left = &left } };
    defer server.deinit();
    const long = try a.alloc(u32, 100_000);
    defer a.free(long);
    for (long, 0..) |*t, i| t.* = @intCast(i * 7 % 50_000);
    try server.serve(long[0..90_000], 300, true);
    try std.testing.expectEqual(@as(usize, 0), server.reused);
    // Too short for a checkpoint of its own.
    var title: [2000]u32 = @splat(5);
    try server.serve(&title, 40, true);
    // One piece of 4,096 rows, and the state.
    const piece = TestDevice.piece;
    try std.testing.expectEqual(piece + 5000, server.store.held);
    try server.serve(long, 300, true);
    try std.testing.expectEqual(@as(usize, (90_000 - 64) / 2048 * 2048), server.reused);
    // The copies serve the prompt's next time aside too.
    try std.testing.expectEqual(piece, server.store.held);
    try server.serve(&title, 40, true);
    try std.testing.expectEqual(piece + 5000, server.store.held);
    try std.testing.expectEqual(@as(u64, segment_rows), server.store.copied);
}

test "a beginning resumed copies nothing until something else overwrites it" {
    const a = std.testing.allocator;
    const cache = try a.alloc(TestDevice.Row, 1 << 16);
    defer a.free(cache);
    @memset(cache, .{});
    var left: usize = 1 << 30;
    var server = TestServer{ .store = .{ .allocator = a, .budget = 1 << 30, .segment_bytes = TestDevice.piece }, .device = .{ .cache = cache, .left = &left } };
    defer server.deinit();
    const prompt = try a.alloc(u32, 30_000);
    defer a.free(prompt);
    for (prompt, 0..) |*t, i| t.* = @intCast(i);
    // Three tasks under the same 20,480 tokens: the second finds what they
    // share, the third starts from there.
    for ([_]usize{ 0, 0, 20_480 }, 0..) |expected, task| {
        for (prompt[20_480..], 0..) |*t, i| t.* = @intCast(100_000 * (task + 1) + i);
        const copied = server.store.copied;
        try server.serve(prompt, 100, true);
        try std.testing.expectEqual(expected, server.reused);
        // The third task writes only past what it shares with the second,
        // whose rows up to there it leaves on the device.
        if (expected > 0) try std.testing.expect(server.store.copied - copied <= 30_720);
    }
    const shared = for (server.store.prompts.items) |p| {
        if (p.shared) break p;
    } else return error.NothingShared;
    try std.testing.expectEqual(@as(usize, 20_480), shared.tokens.len);
}

test "a prompt that the budget cannot hold is known before it costs others their place" {
    const piece = TestDevice.piece;
    const state = TestDevice.State{ .hash = 0, .primed = true };
    const store = PromptStore(TestDevice){ .allocator = std.testing.allocator, .budget = 3 * piece + state.bytes(), .segment_bytes = piece };
    try std.testing.expect(store.fits(1, &state));
    try std.testing.expect(store.fits(3 * segment_rows, &state));
    try std.testing.expect(!store.fits(3 * segment_rows + 1, &state));
}

test "prompts set aside come back row for row, whatever the order and the memory" {
    const a = std.testing.allocator;
    const cache = try a.alloc(TestDevice.Row, 1 << 16);
    defer a.free(cache);
    const piece = TestDevice.piece;
    // Plenty of memory, a budget of a few pieces, and a system that has less than the budget.
    for ([_][2]usize{ .{ 1 << 30, 1 << 30 }, .{ 12 * piece, 1 << 30 }, .{ 1 << 30, 9 * piece } }) |limits| for ([_]bool{ false, true }) |copies_first| {
        @memset(cache, .{});
        var left = limits[1];
        var server = TestServer{ .store = .{ .allocator = a, .budget = limits[0], .segment_bytes = TestDevice.piece }, .device = .{ .cache = cache, .left = &left }, .copies_first = copies_first };
        defer server.deinit();
        var talks: [6]std.ArrayList(u32) = @splat(.empty);
        defer for (&talks) |*t| t.deinit(a);
        var prng = std.Random.DefaultPrng.init(0x5eed);
        const random = prng.random();
        var reused: usize = 0;
        for (0..400) |_| {
            const talk = &talks[random.uintLessThan(usize, talks.len)];
            // A new conversation, often beginning like another one, or a longer turn of this one.
            if (talk.items.len == 0 or talk.items.len > 40_000 or random.uintLessThan(u32, 6) == 0) {
                const other = &talks[random.uintLessThan(usize, talks.len)];
                const keep = if (random.boolean()) random.uintAtMost(usize, other.items.len) else 0;
                const begin = try a.dupe(u32, other.items[0..keep]);
                defer a.free(begin);
                talk.clearRetainingCapacity();
                try talk.appendSlice(a, begin);
            }
            for (0..1 + random.uintLessThan(usize, if (random.boolean()) 200 else 12_000)) |_| try talk.append(a, random.uintLessThan(u32, 1000));
            try server.serve(talk.items, random.uintLessThan(u32, 3000), random.uintLessThan(u32, 5) > 0);
            reused += server.reused;
            try std.testing.expect(server.store.held <= server.store.budget);
        }
        try std.testing.expect(reused > 100_000);
        while (server.store.shrink(server.device)) {}
        try std.testing.expectEqual(@as(usize, 0), server.store.held);
        try std.testing.expectEqual(@as(u32, 0), server.store.deviceRows());
        try std.testing.expectEqual(limits[1], left);
    };
}
