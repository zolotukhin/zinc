//! The texts in the request slots of the packed Muse Glimmer engine, and those
//! that take turns in them.
//! @section Inference Runtime
//!
//! A slot's caches hold one text, and held_text.zig tells from where a next
//! prompt can go on in it. A server has more conversations than slots: a prompt
//! that begins another text sets the one in its slot aside (prompt_store.zig).
//! That text's rows stay in the global layers' cache until something is about
//! to overwrite them. The part of the rings that its next turn needs goes to
//! system memory at once. Where a prompt parts from another text after a long
//! beginning that both have, the beginning is kept for a third.
//!
//! Everything comes back bit for bit, and a row's result depends on nothing but
//! the rows it reads. So a reply is the same whatever ran in between.
const std = @import("std");
const host_io = @import("host_io");
const held_text = @import("held_text.zig");
const plan = @import("glimmer_rows.zig");
const prompt_store = @import("prompt_store.zig");

const log = std.log.scoped(.forward_glimmer);
const HeldText = held_text.HeldText;
const max_slots = plan.max_tree;

/// Tokens that are worth some system memory rather than reading them again, and
/// how many it takes to move caches for them.
const worth_keeping = 1024;
const worth_moving = 256;

/// To system memory, or back from there.
pub const Direction = enum { save, restore };

/// `Device` has the caches, in blocks of 16 positions:
/// - `Memory`: a piece of system memory, with `alloc(Device, bytes) ?Memory` and
///   `free(Device, *Memory) void`.
/// - `moveRows(Device, slot, *const Memory, first, count, Direction) !void`:
///   blocks `first` up to `first` + `count` of the global layers. A piece has
///   the place of `prompt_store.segment_rows` rows.
/// - `moveRings(Device, slot, *const Memory, first, count, Direction) !void`: the
///   same of the rings, which are all that the piece holds.
/// - `ringBlockBytes(Device) usize`: what a block takes in all rings of a slot.
/// - `makeRoom(Device, slot, rows) !void`: the slot's next text has so many rows.
pub fn Texts(comptime Device: type) type {
    return struct {
        const Self = @This();
        const Store = prompt_store.PromptStore(Slot);

        /// One slot's caches, as the store sees them.
        const Slot = struct {
            device: Device,
            slot: u32,

            pub const caches = max_slots;
            pub const State = Part;
            pub const Memory = Device.Memory;

            pub fn alloc(self: Slot, bytes: usize) ?Memory {
                return self.device.alloc(bytes);
            }
            pub fn free(self: Slot, memory: *Memory) void {
                self.device.free(memory);
            }
            pub fn saveRows(self: Slot, to: *const Memory, first: u32, count: u32) !void {
                try self.move(to, first, count, .save);
            }
            pub fn loadRows(self: Slot, from: *const Memory, first: u32, count: u32) !void {
                try self.move(from, first, count, .restore);
            }
            fn move(self: Slot, memory: *const Memory, first: u32, count: u32, direction: Direction) !void {
                // A text that goes on keeps whole pieces only (cutCurrent).
                std.debug.assert(first % plan.block == 0);
                try self.device.moveRows(self.slot, memory, first / plan.block, blocksOf(count), direction);
            }
        };

        /// `count` blocks of a slot's rings from block `first` on, in system
        /// memory, and what they have of its text.
        const Part = struct {
            memory: Device.Memory,
            size: usize,
            first: u32,
            count: u32,
            rings: held_text.Rings,

            pub fn bytes(self: *const Part) usize {
                return self.size;
            }
            pub fn deinit(self: *Part, slot: Slot) void {
                slot.device.free(&self.memory);
            }
            /// The global layers' rows depend on nothing but the tokens.
            pub fn covers(_: *const Part, _: *const Part) bool {
                return true;
            }
        };

        const Entry = struct {
            held: HeldText = .{},
            /// Where `held.copy` is.
            copy: ?Part = null,
            /// Nobody else needs the rows below this one that the slot's text writes.
            own: u32 = 0,
            /// Where the prompt being read parts from another text, if what they
            /// have in common is worth keeping.
            parting: u32 = 0,
        };

        allocator: std.mem.Allocator,
        slots: [max_slots]Entry = @splat(.{}),
        /// Without it every prompt starts at 0 (ZINC_PROMPT_CACHE=0).
        reuse: bool = true,
        /// The texts set aside, where a server asked for that (keepTexts).
        store: ?Store = null,

        pub fn deinit(self: *Self, device: Device) void {
            if (self.store) |*store| store.deinit(.{ .device = device, .slot = 0 });
            for (&self.slots) |*entry| {
                if (entry.copy) |*copy| copy.deinit(.{ .device = device, .slot = 0 });
                entry.held.deinit(self.allocator);
            }
        }

        /// Set texts aside from now on, in up to `budget` bytes of system memory
        /// and pieces of `piece`.
        pub fn keepTexts(self: *Self, budget: usize, piece: usize) void {
            self.store = .{ .allocator = self.allocator, .budget = budget, .segment_bytes = piece };
        }

        pub fn held(self: *Self, slot: u32) *HeldText {
            return &self.slots[slot].held;
        }

        /// How many of `prompt`'s tokens need not run again in `slot`.
        pub fn reusable(self: *const Self, slot: u32, prompt: []const u32) u32 {
            if (!self.reuse) return 0;
            const here = self.slots[slot].held.startOf(prompt).at;
            const aside = self.findStored(prompt).at;
            return if (aside > here + worth_moving) aside else here;
        }

        /// How many tokens the slot's own text would have to read again after `prompt` ran here.
        pub fn lossTo(self: *const Self, slot: u32, prompt: []const u32) u32 {
            return if (self.reuse) self.slots[slot].held.lossTo(prompt) else 0;
        }

        /// The slot's next text is `prompt`: have its caches hold what they, or
        /// a text set aside, already have of it.
        /// @returns How many of its tokens need not run again.
        pub fn begin(self: *Self, device: Device, slot: u32, prompt: []const u32) !u32 {
            const here = Slot{ .device = device, .slot = slot };
            const entry = &self.slots[slot];
            var start: held_text.Start = if (self.reuse) entry.held.startOf(prompt) else .{};
            if (self.reuse) if (self.store) |*store| {
                const found = self.findStored(prompt);
                const text = if (found.at > start.at + worth_moving) found.text else null;
                // Room for the slot's own text must not cost this one its place.
                if (text) |t| store.hold(t);
                if (entry.held.lossTo(prompt) >= worth_keeping) {
                    // It may take along the copy that this prompt goes on from.
                    if (text == null and start.restore and entry.held.prompt_end == null) try self.restoreCopy(here);
                    self.setAside(here);
                } else if (text != null) store.forgetCurrent(here);
                // Of a text that is this conversation's alone, the rest is of no more use.
                if (text) |t| self.bringBack(here, t, if (t.shared) @intCast(t.tokens.len) else found.at, prompt.len);
                start = entry.held.startOf(prompt);
            };
            if (start.restore) try self.restoreCopy(here);
            entry.held.begin(start);
            entry.own = start.at;
            entry.parting = 0;
            if (self.store) |*store| {
                store.cutCurrent(here, start.at);
                if (self.reuse) entry.parting = self.partingOf(slot, prompt, start.at);
            }
            return start.at;
        }

        /// The prompt has been read up to `at`: keep what it begins with if
        /// another text has that too.
        pub fn read(self: *Self, device: Device, slot: u32, prompt: []const u32, at: u32) void {
            const entry = &self.slots[slot];
            const end = entry.parting;
            if (end == 0 or at < end) return;
            entry.parting = 0;
            const here = Slot{ .device = device, .slot = slot };
            const part = self.copyRings(here, held_text.before(end), end) catch return;
            self.store.?.addShared(here, prompt[0..end], part) catch return;
            log.info("Prompt cache: kept the {d} tokens this prompt begins with, as another did", .{end});
        }

        /// The prompt has run, or its first `len` tokens have.
        pub fn prompted(self: *Self, slot: u32, len: u32) void {
            if (self.reuse) self.slots[slot].held.prompted(len);
        }

        /// The next pass writes position `pos` of the slot's caches: copy what is
        /// still needed of what is there. No command may be under way.
        pub fn beforeWrite(self: *Self, device: Device, slot: u32, pos: u32) void {
            const here = Slot{ .device = device, .slot = slot };
            const entry = &self.slots[slot];
            // Another text without `begin`, as when a prompt is read again token by token.
            if (pos < entry.held.tokens.items.len) {
                entry.held.cut(pos);
                entry.own = @min(entry.own, pos);
                if (self.store) |*store| store.cutCurrent(here, pos);
            }
            if (pos >= entry.own) {
                const reach = std.mem.alignForward(u32, pos + 1, prompt_store.segment_rows);
                self.saveRows(device, slot, entry.own, reach);
                entry.own = reach;
            }
            if (!entry.held.mustCopy(pos)) return;
            const end = entry.held.prompt_end.?;
            if (self.copyRings(here, held_text.before(end), end)) |part| {
                if (entry.copy) |*last| last.deinit(here);
                entry.copy = part;
                entry.held.copied(part.rings);
            } else |err| {
                log.warn("No host memory to keep the end of a prompt, so the next one runs in full ({s})", .{@errorName(err)});
                entry.held.prompt_end = null;
            }
        }

        /// Rows `from` up to `reach` of a slot's cache are about to change or to
        /// lose their memory: copy those that a text set aside needs.
        pub fn saveRows(self: *Self, device: Device, slot: u32, from: u32, reach: u32) void {
            const store = if (self.store) |*store| store else return;
            const before = store.copied;
            var timer: ?host_io.Timer = host_io.Timer.start() catch null;
            store.protect(.{ .device = device, .slot = slot }, from, reach);
            if (store.copied > before) log.info("Prompt cache: copied the rows of {d} tokens to system memory in {d:.1} ms; it holds {d} MiB", .{ store.copied - before, milliseconds(&timer), store.held >> 20 });
        }

        /// Rows of texts set aside that have no copy yet lie below this one of
        /// the slot's cache.
        pub fn rowsAside(self: *const Self, slot: u32) u32 {
            return if (self.store) |*store| store.deviceRowsOf(slot) else 0;
        }

        /// The slot's caches are about to lose their memory: its text is set aside
        /// with every row, and so are those whose rows are still there.
        pub fn leave(self: *Self, device: Device, slot: u32) void {
            const entry = &self.slots[slot];
            if (self.store) |*store| {
                const here = Slot{ .device = device, .slot = slot };
                if (self.reuse and entry.held.asked >= worth_keeping) self.setAside(here) else store.forgetCurrent(here);
                self.saveRows(device, slot, 0, std.math.maxInt(u32));
            }
            if (entry.copy) |*copy| copy.deinit(.{ .device = device, .slot = slot });
            entry.copy = null;
            entry.held.forget();
            entry.own = 0;
            entry.parting = 0;
        }

        /// The reply in the slot goes on later, from a prompt with all there is of
        /// it. Its conversation's next turn will go on from the end of the prompt
        /// it had, so that is kept as well.
        pub fn putOff(self: *Self, device: Device, slot: u32) void {
            if (!self.reuse) return;
            const text = &self.slots[slot].held;
            if (self.store) |*store| if (text.asked >= worth_keeping) {
                const here = Slot{ .device = device, .slot = slot };
                if (self.endOfPrompt(here)) |part|
                    store.addShared(here, text.tokens.items[0..part.rings.good], part) catch {}
                else |_| {}
            };
            text.prompted(@intCast(text.tokens.items.len));
        }

        /// After a pass that failed, nobody knows what the slots' caches hold.
        pub fn forget(self: *Self, device: Device) void {
            for (&self.slots, 0..) |*entry, slot| {
                entry.held.forget();
                entry.own = 0;
                if (self.store) |*store| store.forgetCurrent(.{ .device = device, .slot = @intCast(slot) });
            }
        }

        const Found = struct { text: ?*Store.Prompt = null, at: u32 = 0 };

        /// The text set aside from which `prompt` can go on the furthest.
        fn findStored(self: *const Self, prompt: []const u32) Found {
            var best: Found = .{};
            const store = if (self.store) |*store| store else return best;
            for (store.prompts.items) |text| {
                const at = text.state.rings.resumeAt(held_text.common(text.tokens, prompt[0..prompt.len -| 1]));
                if (at > best.at) best = .{ .text = text, .at = at };
            }
            return best;
        }

        /// Where `prompt` parts from the text that shares the most with it, set
        /// aside or in another slot, or 0 if that is not far after `start`.
        fn partingOf(self: *const Self, slot: u32, prompt: []const u32, start: u32) u32 {
            var most = self.store.?.commonPrefix(prompt);
            for (&self.slots, 0..) |*other, i| {
                if (i != slot) most = @max(most, held_text.common(other.held.tokens.items, prompt));
            }
            most = @min(most, @as(u32, @intCast(prompt.len)) - 1);
            return if (most >= start + worth_keeping) most else 0;
        }

        /// Keep the slot's text, or forget it if that fails: another is about to
        /// take its caches.
        fn setAside(self: *Self, here: Slot) void {
            const store = &self.store.?;
            var part = self.endOfPrompt(here) catch |err| {
                log.debug("Prompt cache: no copy of the end of a prompt ({s})", .{@errorName(err)});
                return store.forgetCurrent(here);
            };
            const tokens = self.allocator.dupe(u32, self.slots[here.slot].held.tokens.items[0..part.rings.good]) catch {
                part.deinit(here);
                return store.forgetCurrent(here);
            };
            store.setAside(here, tokens, part) catch |err| log.debug("Prompt cache: a text was not kept ({s})", .{@errorName(err)});
        }

        /// The part of the slot's rings at the end of its last prompt, and what
        /// they have of the reply. After a long reply only the copy has it.
        fn endOfPrompt(self: *Self, here: Slot) !Part {
            const entry = &self.slots[here.slot];
            const text = &entry.held;
            if (text.prompt_end) |end| return self.copyRings(here, held_text.before(end), text.rings.good);
            const rings = text.copy orelse return error.NotCopied;
            if (rings.resumeAt(text.asked) != text.asked) return error.NotCopied;
            var part = entry.copy.?;
            part.rings = rings;
            entry.copy = null;
            text.copy = null;
            return part;
        }

        /// The slot's rings have what its copy has of them.
        fn restoreCopy(self: *Self, here: Slot) !void {
            const entry = &self.slots[here.slot];
            const copy = &entry.copy.?;
            try here.device.moveRings(here.slot, &copy.memory, copy.first, copy.count, .restore);
            entry.held.rings = entry.held.copy.?;
        }

        /// Positions `from` up to `end` of the slot's rings, in whole blocks, or
        /// all there are.
        fn copyRings(self: *Self, here: Slot, from: u32, end: u32) !Part {
            const first = from / plan.block;
            const count = @min(held_text.ring / plan.block, blocksOf(end) - first);
            const size = count * here.device.ringBlockBytes();
            var copy = while (true) {
                if (here.device.alloc(size)) |memory| break memory;
                // The texts in the slots come before those set aside long ago.
                if (self.store == null or !self.store.?.shrink(here)) return error.OutOfMemory;
            };
            errdefer here.device.free(&copy);
            try here.device.moveRings(here.slot, &copy, first, count, .save);
            return .{ .memory = copy, .size = size, .first = first, .count = count, .rings = self.slots[here.slot].held.rings.part(first * plan.block, end) };
        }

        /// Make the first `n` tokens of a text set aside the slot's own, for a
        /// prompt of `rows` tokens. If that fails, the slot has none.
        fn bringBack(self: *Self, here: Slot, text: *Store.Prompt, n: u32, rows: usize) void {
            const store = &self.store.?;
            var timer: ?host_io.Timer = host_io.Timer.start() catch null;
            const from_host = if (text.cache == here.slot) @min(text.rows.count, n) else n;
            self.slots[here.slot].held.forget();
            const ok = if (self.load(here, text, n, @intCast(@max(n, rows)))) true else |err| failed: {
                log.warn("A text set aside did not come back ({s}); reading it again", .{@errorName(err)});
                break :failed false;
            };
            store.release(here, text, ok);
            if (!ok) return store.forgetCurrent(here);
            log.info("Prompt cache: {d} tokens are back, {d} of them from system memory, in {d:.1} ms", .{ n, from_host, milliseconds(&timer) });
        }

        fn load(self: *Self, here: Slot, text: *Store.Prompt, n: u32, rows: u32) !void {
            const own = &self.slots[here.slot].held;
            try own.tokens.ensureTotalCapacity(self.allocator, rows);
            // The slot whose cache has rows of `text` may be the one that makes room.
            try self.store.?.leaveHome(here, text, n);
            // It leaves the rows of `text` that only this cache holds.
            try here.device.makeRoom(here.slot, rows);
            try self.store.?.bringFirst(here, text, n);
            const part = &text.state;
            try here.device.moveRings(here.slot, &part.memory, part.first, part.count, .restore);
            own.tokens.appendSliceAssumeCapacity(text.tokens[0..n]);
            own.rings = part.rings;
            own.cut(n);
        }
    };
}

fn blocksOf(positions: u32) u32 {
    return std.math.divCeil(u32, positions, plan.block) catch unreachable;
}

fn milliseconds(timer: *?host_io.Timer) f64 {
    return if (timer.*) |*t| @as(f64, @floatFromInt(t.read())) / std.time.ns_per_ms else 0;
}

/// Caches whose rows hold their position and a hash of the text up to it, so
/// that only rows of the same text fit together.
const TestCaches = struct {
    const n_slots = 3;
    const n_rows = 1 << 15;
    const Row = struct { pos: u32 = 0, hash: u64 = 0 };

    global: [n_slots][n_rows]Row = @splat(@splat(.{})),
    rings: [n_slots][held_text.ring]Row = @splat(@splat(.{})),
    /// Rows that have memory. Others lose what they hold.
    mapped: [n_slots]u32 = @splat(0),
    /// How many a text that came back needed memory for.
    asked: u32 = 0,
    /// Whether rows that texts set aside need keep theirs.
    spares: bool = false,
    /// System memory there is, in bytes.
    left: usize = plenty,
    texts: Texts(TestDevice),

    const plenty: usize = 1 << 40;

    fn map(self: *TestCaches, slot: u32, rows: u32) void {
        const had = self.mapped[slot];
        var now = std.mem.alignForward(u32, rows, prompt_store.segment_rows);
        if (now < had) {
            if (self.spares) now = @max(now, std.mem.alignForward(u32, self.texts.rowsAside(slot), prompt_store.segment_rows)) else self.texts.saveRows(.{ .caches = self }, slot, now, had);
        }
        self.mapped[slot] = now;
        @memset(self.global[slot][@min(had, now)..@max(had, now)], .{ .pos = 9, .hash = 9 });
    }
};

const TestDevice = struct {
    caches: *TestCaches,

    pub const Memory = []TestCaches.Row;
    const row_bytes = @sizeOf(TestCaches.Row);

    pub fn alloc(self: TestDevice, bytes: usize) ?Memory {
        if (self.caches.left < bytes) return null;
        const memory = std.testing.allocator.alloc(TestCaches.Row, bytes / row_bytes) catch return null;
        self.caches.left -= bytes;
        return memory;
    }
    pub fn free(self: TestDevice, memory: *Memory) void {
        self.caches.left += memory.len * row_bytes;
        std.testing.allocator.free(memory.*);
    }
    pub fn ringBlockBytes(_: TestDevice) usize {
        return plan.block * row_bytes;
    }
    pub fn makeRoom(self: TestDevice, slot: u32, rows: u32) !void {
        self.caches.asked = rows;
        self.caches.map(slot, rows);
    }
    pub fn moveRows(self: TestDevice, slot: u32, memory: *const Memory, first: u32, count: u32, direction: Direction) !void {
        const from = first * plan.block;
        const n = count * plan.block;
        copy(memory.*[from % prompt_store.segment_rows ..][0..n], self.caches.global[slot][from..][0..n], direction);
    }
    pub fn moveRings(self: TestDevice, slot: u32, memory: *const Memory, first: u32, count: u32, direction: Direction) !void {
        try std.testing.expectEqual(count * plan.block, memory.len);
        for (0..count) |i| {
            const at = (first + i) * plan.block % held_text.ring;
            copy(memory.*[i * plan.block ..][0..plan.block], self.caches.rings[slot][at..][0..plan.block], direction);
        }
    }
    fn copy(far: []TestCaches.Row, near: []TestCaches.Row, direction: Direction) void {
        if (direction == .save) @memcpy(far, near) else @memcpy(near, far);
    }
};

/// What ForwardGlimmer does with prompts and replies, on such caches.
const TestServer = struct {
    caches: *TestCaches,
    /// The tokens in each slot and their hashes.
    chain: [TestCaches.n_slots]std.ArrayList(u64) = @splat(.empty),
    prng: std.Random.DefaultPrng = .init(5),

    fn init(budget: usize) !TestServer {
        const a = std.testing.allocator;
        const caches = try a.create(TestCaches);
        caches.* = .{ .texts = .{ .allocator = a } };
        caches.texts.keepTexts(budget, prompt_store.segment_rows * TestDevice.row_bytes);
        return .{ .caches = caches };
    }

    fn deinit(self: *TestServer) !void {
        self.caches.texts.deinit(.{ .caches = self.caches });
        try std.testing.expectEqual(TestCaches.plenty, self.caches.left);
        for (&self.chain) |*chain| chain.deinit(std.testing.allocator);
        std.testing.allocator.destroy(self.caches);
    }

    fn hashAfter(before: u64, token: u32) u64 {
        return (before ^ token) *% 0x9E3779B97F4A7C15 +% (before >> 29);
    }

    /// A pass over `tokens` at the end of the slot's text. Its first row must
    /// find the right ones before it.
    fn pass(self: *TestServer, slot: u32, tokens: []const u32) !void {
        const caches = self.caches;
        const chain = &self.chain[slot];
        const at: u32 = @intCast(chain.items.len);
        if (at + tokens.len > caches.mapped[slot]) caches.map(slot, @intCast(at + tokens.len));
        for (0..tokens.len) |i| caches.texts.beforeWrite(.{ .caches = caches }, slot, at + @as(u32, @intCast(i)));
        for (at -| held_text.window..at) |pos| try std.testing.expectEqual(TestCaches.Row{ .pos = @intCast(pos), .hash = chain.items[pos] }, caches.rings[slot][pos % held_text.ring]);
        for (tokens, at..) |token, pos| {
            const row = TestCaches.Row{ .pos = @intCast(pos), .hash = hashAfter(if (pos == 0) 0 else chain.items[pos - 1], token) };
            try chain.append(std.testing.allocator, row.hash);
            caches.global[slot][pos] = row;
            caches.rings[slot][pos % held_text.ring] = row;
            caches.texts.held(slot).add(std.testing.allocator, @intCast(pos), token, true);
        }
    }

    /// Read a prompt from its start without `begin`.
    fn startOver(self: *TestServer, slot: u32, prompt: []const u32) !void {
        self.chain[slot].clearRetainingCapacity();
        var at: usize = 0;
        while (at < prompt.len) : (at += 100) try self.pass(slot, prompt[at..][0..100]);
        try self.checkRows(slot);
        self.caches.texts.prompted(slot, @intCast(prompt.len));
    }

    fn checkRows(self: *TestServer, slot: u32) !void {
        for (self.chain[slot].items, self.caches.global[slot][0..self.chain[slot].items.len], 0..) |hash, row, pos|
            try std.testing.expectEqual(TestCaches.Row{ .pos = @intCast(pos), .hash = hash }, row);
    }

    /// Read a prompt, or only `most` tokens of it. How many need not run again?
    fn read(self: *TestServer, slot: u32, prompt: []const u32, most: usize) !u32 {
        const caches = self.caches;
        const device = TestDevice{ .caches = caches };
        const promised = caches.texts.reusable(slot, prompt);
        const start = try caches.texts.begin(device, slot, prompt);
        // Another text may lose its place for want of memory, not this one.
        if (caches.left > 1 << 30) try std.testing.expectEqual(promised, start);
        caches.map(slot, @intCast(prompt.len));
        const chain = &self.chain[slot];
        chain.clearRetainingCapacity();
        for (prompt[0..start]) |token| try chain.append(std.testing.allocator, hashAfter(if (chain.items.len == 0) 0 else chain.items[chain.items.len - 1], token));
        try self.checkRows(slot);
        var at: usize = start;
        const end = @max(start + 1, @min(most, prompt.len));
        while (at < end) {
            const n = @min(end - at, 1 + self.prng.random().uintLessThan(usize, plan.max_rows));
            try self.pass(slot, prompt[at..][0..n]);
            at += n;
            caches.texts.read(device, slot, prompt, @intCast(at));
        }
        caches.texts.prompted(slot, @intCast(at));
        return start;
    }

    /// The reply in a slot makes way for others and goes on later, when it has
    /// lost its memory or not. How many of its tokens run again?
    fn putOff(self: *TestServer, slot: u32, leaves: bool) !usize {
        const caches = self.caches;
        const device = TestDevice{ .caches = caches };
        const held = caches.texts.held(slot).tokens.items;
        const text = try std.testing.allocator.alloc(u32, held.len + 1);
        defer std.testing.allocator.free(text);
        @memcpy(text[0..held.len], held);
        // The last token has come out of a pass, but not gone into one.
        text[held.len] = 7;
        caches.texts.putOff(device, slot);
        if (leaves) {
            caches.texts.leave(device, slot);
            try std.testing.expectEqual(@as(u32, 0), caches.texts.rowsAside(slot));
            caches.map(slot, 0);
            @memset(&caches.rings[slot], .{ .pos = 9, .hash = 9 });
        }
        return text.len - 1 - try self.read(slot, text, text.len);
    }

    /// A reply of `n` tokens, with drafts among them that turn out wrong.
    fn reply(self: *TestServer, slot: u32, n: usize) !void {
        const random = self.prng.random();
        const chain = &self.chain[slot];
        const end = chain.items.len + n;
        while (chain.items.len < end) {
            var tokens: [16]u32 = undefined;
            for (&tokens) |*token| token.* = random.uintLessThan(u32, 50);
            const count = 1 + random.uintLessThan(usize, tokens.len);
            try self.pass(slot, tokens[0..count]);
            const wrong = random.uintLessThan(usize, count);
            chain.shrinkRetainingCapacity(chain.items.len - wrong);
            self.caches.texts.held(slot).cut(@intCast(chain.items.len));
        }
    }
};

fn testText(allocator: std.mem.Allocator, len: usize, seed: u64) ![]u32 {
    var prng = std.Random.DefaultPrng.init(seed);
    const text = try allocator.alloc(u32, len);
    for (text) |*token| token.* = prng.random().uintLessThan(u32, 1000);
    return text;
}

test "a conversation goes on where it was after another request, however long its reply" {
    const a = std.testing.allocator;
    const long = try testText(a, 20_000, 1);
    defer a.free(long);
    const title = try testText(a, 1500, 2);
    defer a.free(title);
    for ([_]usize{ 300, 6000 }) |reply| {
        var server = try TestServer.init(1 << 30);
        defer server.deinit() catch unreachable;
        try std.testing.expectEqual(@as(u32, 0), try server.read(0, long[0..15_000], long.len));
        try server.reply(0, reply);
        try std.testing.expectEqual(@as(u32, 0), try server.read(0, title, long.len));
        try server.reply(0, 20);
        // Its next turn has the prompt, not the reply. And so has the one after another title.
        try std.testing.expectEqual(@as(u32, 15_000), try server.read(0, long[0..18_000], long.len));
        try server.reply(0, 40);
        try std.testing.expectEqual(@as(u32, 1499), try server.read(0, title, long.len));
        try std.testing.expectEqual(@as(u32, 18_000), try server.read(0, long, long.len));
    }
}

test "a reply that makes way goes on where it was, and so does its conversation" {
    const a = std.testing.allocator;
    const long = try testText(a, 20_000, 3);
    defer a.free(long);
    for ([_]bool{ false, true }) |leaves| for ([_]usize{ 300, 6000 }) |reply| {
        var server = try TestServer.init(1 << 30);
        defer server.deinit() catch unreachable;
        _ = try server.read(0, long[0..15_000], long.len);
        for (0..2) |_| {
            try server.reply(0, reply);
            try std.testing.expectEqual(@as(usize, 0), try server.putOff(0, leaves));
        }
        try server.reply(0, 3000);
        try std.testing.expectEqual(@as(u32, 15_000), try server.read(1, long, long.len));
    };
}

test "a text comes back only as far as the next prompt has it" {
    const a = std.testing.allocator;
    const long = try testText(a, 5000, 3);
    defer a.free(long);
    const other = try testText(a, 3000, 4);
    defer a.free(other);
    for (0..2) |i| {
        const slot: u32 = @intCast(i);
        var server = try TestServer.init(1 << 30);
        defer server.deinit() catch unreachable;
        _ = try server.read(0, long[0..4000], long.len);
        try server.reply(0, 6000);
        _ = try server.read(0, other, other.len);
        // The reply of 6,000 tokens is not in it, and needs no memory.
        try std.testing.expectEqual(@as(u32, 4000), try server.read(slot, long[0..4050], long.len));
        try std.testing.expectEqual(@as(u32, 4050), server.caches.asked);
    }
}

test "a text set aside comes back in any slot, and a common beginning serves the third" {
    const a = std.testing.allocator;
    var server = try TestServer.init(1 << 30);
    defer server.deinit() catch unreachable;
    const tasks = [3][]u32{ try testText(a, 9000, 3), try testText(a, 9500, 4), try testText(a, 8800, 5) };
    defer for (tasks) |task| a.free(task);
    // All begin with the same 7,003 tokens, the first two with 7,010.
    @memcpy(tasks[1][0..7010], tasks[0][0..7010]);
    @memcpy(tasks[2][0..7003], tasks[0][0..7003]);
    try std.testing.expectEqual(@as(u32, 0), try server.read(0, tasks[0], 1 << 20));
    try std.testing.expectEqual(@as(u32, 0), try server.read(1, tasks[1], 1 << 20));
    const shared = held_text.common(tasks[0], tasks[2]);
    try std.testing.expect(shared >= 7003 and shared < 7010);
    try std.testing.expectEqual(shared, try server.read(2, tasks[2], 1 << 20));
    // The first two make room, and come back in each other's slot.
    const other = try testText(a, 5000, 6);
    defer a.free(other);
    for (0..2) |slot| {
        other[0] += 1;
        try std.testing.expectEqual(@as(u32, 0), try server.read(@intCast(slot), other, 1 << 20));
    }
    try std.testing.expectEqual(@as(u32, 8999), try server.read(1, tasks[0], 1 << 20));
    try std.testing.expectEqual(@as(u32, 9499), try server.read(0, tasks[1], 1 << 20));
}

test "a prompt goes on from the copy of a text that it sets aside, and one that is hardly different gives way" {
    const a = std.testing.allocator;
    var server = try TestServer.init(1 << 30);
    defer server.deinit() catch unreachable;
    const text = try testText(a, 12_000, 7);
    defer a.free(text);
    const other = try testText(a, 12_000, 8);
    defer a.free(other);
    const texts = &server.caches.texts;
    _ = try server.read(0, text[0..2000], 1 << 20);
    try server.reply(0, 3000);
    // 500 tokens in common, which only the copy has.
    @memcpy(other[0..500], text[0..500]);
    try std.testing.expectEqual(@as(u32, 500), try server.read(0, other[0..3000], 1 << 20));
    try std.testing.expectEqual(@as(u32, 2000), try server.read(0, text[0..9000], 1 << 20));
    // One with 300 tokens of its own after 6,000 of these, set aside and brought back.
    const near = try testText(a, 6300, 9);
    defer a.free(near);
    @memcpy(near[0..6000], text[0..6000]);
    _ = try server.read(0, near, 1 << 20);
    _ = try server.read(0, other, 1 << 20);
    try std.testing.expectEqual(@as(u32, 6299), try server.read(0, near, 1 << 20));
    try std.testing.expect(texts.store.?.current[0].count > 0);
    // It is not worth keeping beside the first, whose next turn takes its place.
    try std.testing.expectEqual(@as(u32, 9000), try server.read(0, text, 1 << 20));
}

test "a text that starts in a slot without `begin` spares those set aside" {
    const a = std.testing.allocator;
    var texts: [5][]u32 = undefined;
    for (&texts, 10..) |*text, seed| text.* = try testText(a, 9700, seed);
    defer for (texts) |text| a.free(text);
    const first, const second, const third, const fourth, const fifth = texts;
    for ([_][]u32{ second, third }, 1001..) |text, next| {
        @memcpy(text[0..8200], first[0..8200]);
        text[8200] = @intCast(next);
    }
    for ([_]bool{ false, true }) |failed| {
        var server = try TestServer.init(1 << 30);
        defer server.deinit() catch unreachable;
        const held = &server.caches.texts;
        // What the first two have in common is nowhere but in the second's slot.
        _ = try server.read(0, first, 1 << 20);
        try std.testing.expectEqual(@as(u32, 0), try server.read(1, second, 1 << 20));
        try std.testing.expectEqual(@as(u32, 8200), held.store.?.deviceRowsOf(1));
        if (failed) held.forget(.{ .caches = server.caches });
        try server.startOver(1, fourth);
        try std.testing.expectEqual(@as(u32, 8200), try server.read(2, third, 1 << 20));
        // Now a slot's text has a copy, which the next one there must not take for its own.
        try std.testing.expect(held.store.?.current[2].count > 0);
        fifth[0] = 1001;
        try server.startOver(2, fifth);
        _ = try server.read(2, second[8200..], 1 << 20);
        _ = try server.read(2, first[4000..], 1 << 20);
        try std.testing.expectEqual(@as(u32, 9699), try server.read(2, fifth, 1 << 20));
    }
}

test "whatever takes turns, however little memory there is, no row of another text is read" {
    const a = std.testing.allocator;
    const piece = prompt_store.segment_rows * TestDevice.row_bytes;
    const Case = struct { budget: usize = 1 << 30, less: usize = 0, spares: bool = false };
    for ([_]Case{ .{}, .{ .spares = true }, .{ .budget = 10 * piece }, .{ .less = TestCaches.plenty - 6 * piece } }) |case| {
        var server = try TestServer.init(case.budget);
        defer server.deinit() catch unreachable;
        server.caches.left -= case.less;
        defer server.caches.left += case.less;
        server.caches.spares = case.spares;
        const random = server.prng.random();
        var talks: [7]std.ArrayList(u32) = @splat(.empty);
        defer for (&talks) |*talk| talk.deinit(a);
        var reused: usize = 0;
        var total: usize = 0;
        for (0..120) |_| {
            const talk = &talks[random.uintLessThan(usize, talks.len)];
            // Another conversation, that often begins like one there is, or the next turn of this one.
            if (talk.items.len == 0 or talk.items.len > 22_000 or random.uintLessThan(u32, 8) == 0) {
                const other = &talks[random.uintLessThan(usize, talks.len)];
                const begin = try a.dupe(u32, other.items[0..if (random.boolean()) random.uintAtMost(usize, other.items.len) else 0]);
                defer a.free(begin);
                talk.clearRetainingCapacity();
                try talk.appendSlice(a, begin);
            } else if (random.uintLessThan(u32, 4) == 0) {
                // A little of its end was different.
                talk.shrinkRetainingCapacity(talk.items.len -| random.uintLessThan(usize, 300));
            }
            for (0..1 + random.uintLessThan(usize, if (random.boolean()) 200 else 7000)) |_| try talk.append(a, random.uintLessThan(u32, 1000));
            const slot = random.uintLessThan(u32, TestCaches.n_slots);
            // Some clients leave before their prompt is read.
            const most = if (random.uintLessThan(u32, 8) == 0) random.uintLessThan(usize, talk.items.len) else talk.items.len;
            reused += try server.read(slot, talk.items, most);
            total += talk.items.len;
            try server.reply(slot, random.uintLessThan(usize, if (random.uintLessThan(u32, 3) == 0) 4000 else 200));
            if (random.uintLessThan(u32, 4) == 0) {
                _ = try server.putOff(slot, random.boolean());
                try server.reply(slot, random.uintLessThan(usize, 200));
            }
            // Its next turn may have the reply.
            if (random.boolean()) {
                const tokens = server.caches.texts.held(slot).tokens.items;
                if (tokens.len > talk.items.len) try talk.appendSlice(a, tokens[talk.items.len..]);
            }
            const store = &server.caches.texts.store.?;
            try std.testing.expect(store.held <= store.budget);
        }
        const scarce = case.budget < 1 << 30 or case.less > 0;
        try std.testing.expect(reused * 100 / total > if (scarce) @as(usize, 10) else 55);
        while (server.caches.texts.store.?.shrink(.{ .device = .{ .caches = server.caches }, .slot = 0 })) {}
        try std.testing.expectEqual(@as(usize, 0), server.caches.texts.store.?.held);
    }
}
