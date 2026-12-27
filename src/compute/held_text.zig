//! What a request slot's caches hold, and from where a next prompt goes on.
//! @section Inference Runtime
//!
//! The global layers of Muse Glimmer keep every position of a slot's text. The
//! sliding ones keep the last `ring` positions written, of which a row reads
//! `window`. A prompt that begins like the text can go on from any position
//! whose window is still in the ring. A long reply would overwrite the window
//! at the end of its prompt, which is where a next prompt mostly parts from
//! the text (it drops the reasoning), so that is copied before.
const std = @import("std");

/// Positions of a ring, and how many of them before its own a row reads.
pub const ring = 4096;
pub const window = 2047;
/// How far before the end of the last prompt a next one can still go on.
const slack = 256;

/// The first position that a prompt needs which goes on from `end`, or a little before it.
pub fn before(end: u32) u32 {
    return end -| (window + slack);
}

/// The rings of a slot as they are, or a copy of a part of them: they have
/// positions `reach` - `ring` up to `reach`, those below `good` as the slot's
/// text wrote them. The drafter has seen `drafted[0]` up to `drafted[1]`.
pub const Rings = struct {
    reach: u32 = 0,
    good: u32 = 0,
    drafted: [2]u32 = .{ 0, 0 },

    /// The last position up to `shared` where a row finds its window, or 0.
    pub fn resumeAt(self: Rings, shared: u32) u32 {
        const at = @min(shared, self.good);
        return if ((at -| window) + ring >= self.reach) at else 0;
    }

    /// The same for a copy of positions `from` up to `end` alone.
    pub fn part(self: Rings, from: u32, end: u32) Rings {
        var copy = self;
        copy.reach = @max(self.reach, from + ring);
        copy.cut(end);
        copy.drafted[0] = @min(@max(copy.drafted[0], from), copy.drafted[1]);
        return copy;
    }

    fn cut(self: *Rings, at: u32) void {
        self.good = @min(self.good, at);
        self.drafted[1] = @min(self.drafted[1], at);
        if (self.drafted[0] >= self.drafted[1]) self.drafted = @splat(at);
    }
};

/// How many tokens two texts begin with alike.
pub fn common(a: []const u32, b: []const u32) u32 {
    const most = @min(a.len, b.len);
    return @intCast(std.mem.findDiff(u32, a[0..most], b[0..most]) orelse most);
}

pub const Start = struct {
    /// Tokens that need not run again.
    at: u32 = 0,
    /// Whether the copied part of the rings must come back first.
    restore: bool = false,
};

pub const HeldText = struct {
    /// The text whose keys and values the global layers hold.
    tokens: std.ArrayList(u32) = .empty,
    rings: Rings = .{},
    /// What a copy at the end of a prompt has of them.
    copy: ?Rings = null,
    /// The length of the last prompt, which the text begins with.
    asked: u32 = 0,
    /// The same, until the window at its end has been copied.
    prompt_end: ?u32 = null,

    pub fn deinit(self: *HeldText, allocator: std.mem.Allocator) void {
        self.tokens.deinit(allocator);
    }

    /// Where `prompt` can go on. At least its last token runs, for the token after it.
    pub fn startOf(self: *const HeldText, prompt: []const u32) Start {
        const shared = common(self.tokens.items, prompt[0..prompt.len -| 1]);
        const live = self.rings.resumeAt(shared);
        const older = if (self.copy) |copy| copy.resumeAt(shared) else 0;
        return if (older > live) .{ .at = older, .restore = true } else .{ .at = live, .restore = false };
    }

    /// How many tokens of the last prompt the next one of that conversation
    /// has to read again if `prompt` runs here: those the two do not share.
    pub fn lossTo(self: *const HeldText, prompt: []const u32) u32 {
        const asked = self.tokens.items[0..@min(self.asked, self.tokens.items.len)];
        return @intCast(asked.len - common(asked, prompt));
    }

    /// The slot goes on from `start` with another text.
    pub fn begin(self: *HeldText, start: Start) void {
        if (start.restore) self.rings = self.copy.?;
        // Nothing before position 0 is read, so what the ring holds is no limit.
        if (start.at == 0) self.rings = .{};
        self.cut(start.at);
        self.asked = 0;
        self.prompt_end = null;
    }

    /// The text ends at `at`. What the caches hold beyond is of no text.
    pub fn cut(self: *HeldText, at: u32) void {
        self.tokens.shrinkRetainingCapacity(@min(self.tokens.items.len, at));
        self.rings.cut(at);
        if (self.copy) |*copy| copy.cut(at);
    }

    /// The prompt has run: the text is its `len` tokens.
    pub fn prompted(self: *HeldText, len: u32) void {
        self.asked = len;
        self.prompt_end = len;
    }

    /// The caches hold nothing that can be told.
    pub fn forget(self: *HeldText) void {
        self.tokens.clearRetainingCapacity();
        self.rings = .{};
        self.copy = null;
        self.asked = 0;
        self.prompt_end = null;
    }

    /// Whether the rings from `before(prompt_end)` up to `prompt_end` must be
    /// copied before positions up to `last` are written.
    pub fn mustCopy(self: *const HeldText, last: u32) bool {
        const end = self.prompt_end orelse return false;
        return last >= before(end) + ring;
    }

    /// There is a copy at the end of the prompt now, which has `copy` of the rings.
    pub fn copied(self: *HeldText, copy: Rings) void {
        self.copy = copy;
        self.prompt_end = null;
    }

    /// The caches have `token` at `pos`, and so has the drafter if it saw it.
    pub fn add(self: *HeldText, allocator: std.mem.Allocator, pos: u32, token: u32, seen: bool) void {
        if (pos != self.tokens.items.len) {
            // Not the next position: what comes after `pos` is of another text.
            self.cut(if (pos > self.tokens.items.len) 0 else pos);
        }
        self.rings.reach = @max(self.rings.reach, pos + 1);
        if (seen) {
            if (self.rings.drafted[1] != pos) self.rings.drafted[0] = pos;
            self.rings.drafted[1] = pos + 1;
        }
        // A text that does not begin at 0, or one there is no memory for, is not kept.
        if (pos != self.tokens.items.len) return;
        self.tokens.append(allocator, token) catch return;
        self.rings.good = pos + 1;
    }
};

/// A slot's caches as they would be: which token each position of the global
/// layers and of the rings was written for.
const Model = struct {
    held: HeldText = .{},
    global: [32768]u32 = @splat(0),
    rings: [ring][2]u32 = @splat(.{ 0, 0 }),
    copy: [ring][2]u32 = undefined,

    fn write(self: *Model, pos: u32, token: u32) !void {
        if (self.held.mustCopy(pos)) {
            const end = self.held.prompt_end.?;
            self.copy = @splat(.{ 0, 99 });
            for (before(end)..end) |key| self.copy[key % ring] = self.rings[key % ring];
            self.held.copied(self.held.rings.part(before(end), end));
        }
        self.global[pos] = token;
        self.rings[pos % ring] = .{ pos, token };
        self.held.add(std.testing.allocator, pos, token, true);
    }

    /// Runs `prompt` from where it can go on, and checks each row's window.
    /// Only the copied part of the rings comes back.
    fn run(self: *Model, prompt: []const u32) !u32 {
        const start = self.held.startOf(prompt);
        if (start.restore) self.rings = self.copy;
        self.held.begin(start);
        for (prompt[start.at..], start.at..) |token, i| {
            const pos: u32 = @intCast(i);
            try self.write(pos, token);
            for (pos -| window..pos) |key| try std.testing.expectEqual([2]u32{ @intCast(key), prompt[key] }, self.rings[key % ring]);
        }
        for (prompt, self.global[0..prompt.len]) |token, have| try std.testing.expectEqual(token, have);
        self.held.prompted(@intCast(prompt.len));
        return start.at;
    }
};

test "a next prompt goes on where the last one ended, however long the reply was" {
    const allocator = std.testing.allocator;
    const model = try allocator.create(Model);
    defer allocator.destroy(model);
    model.* = .{};
    defer model.held.deinit(allocator);
    var random = std.Random.DefaultPrng.init(3);
    var text: std.ArrayList(u32) = .empty;
    defer text.deinit(allocator);
    try text.appendNTimes(allocator, 7, 300);
    try std.testing.expectEqual(@as(u32, 0), try model.run(text.items));
    for ([_]u32{ 100, 1500, 1800, 2500, 9000, 40, 4100 }) |reply| {
        const end: u32 = @intCast(text.items.len);
        for (0..reply) |i| try model.write(end + @as(u32, @intCast(i)), 1000 + random.random().uintLessThan(u32, 50));
        // The next prompt has the last one, not the reply.
        for (0..200 + reply / 8) |_| try text.append(allocator, random.random().uintLessThan(u32, 50));
        try std.testing.expectEqual(end, try model.run(text.items));
    }
    // Another conversation would cost this one its last prompt, but not the reply.
    const asked: u32 = @intCast(text.items.len);
    try model.write(asked, 77);
    try std.testing.expectEqual(asked, model.held.lossTo(&.{ 1, 2, 3 }));
    try std.testing.expectEqual(asked - 200, model.held.lossTo(text.items[0..200]));
    try std.testing.expectEqual(@as(u32, 0), model.held.lossTo(text.items));
    // The same prompt again, then one that parts from it a little earlier.
    try std.testing.expectEqual(@as(u32, @intCast(text.items.len - 1)), try model.run(text.items));
    text.items[text.items.len - 200] = 5000;
    try std.testing.expectEqual(@as(u32, @intCast(text.items.len - 200)), try model.run(text.items));
}

test "random prompts and replies never read a row of another text" {
    const allocator = std.testing.allocator;
    const model = try allocator.create(Model);
    defer allocator.destroy(model);
    model.* = .{};
    defer model.held.deinit(allocator);
    var random = std.Random.DefaultPrng.init(11);
    const r = random.random();
    var text: std.ArrayList(u32) = .empty;
    defer text.deinit(allocator);
    var reused: usize = 0;
    for (0..60) |_| {
        const keep = if (text.items.len == 0) 0 else r.uintLessThan(usize, text.items.len);
        if (r.boolean()) text.shrinkRetainingCapacity(@max(keep, text.items.len -| 3000));
        for (0..1 + r.uintLessThan(usize, 1200)) |_| try text.append(allocator, r.uintLessThan(u32, 9));
        if (text.items.len > 16000) text.shrinkRetainingCapacity(500);
        reused += try model.run(text.items);
        const end: u32 = @intCast(text.items.len);
        for (0..r.uintLessThan(usize, 7000)) |i| {
            const token = r.uintLessThan(u32, 9);
            try model.write(end + @as(u32, @intCast(i)), token);
            // Some replies come back with the next prompt.
            if (text.items.len == end + i and r.uintLessThan(u32, 40) > 0) try text.append(allocator, token);
        }
    }
    try std.testing.expect(reused > 20000);
}

test "the drafter's stretch ends where the text is cut and starts again after a gap" {
    const allocator = std.testing.allocator;
    var held: HeldText = .{};
    defer held.deinit(allocator);
    for (0..100) |i| held.add(allocator, @intCast(i), 1, i >= 40);
    try std.testing.expectEqual([2]u32{ 40, 100 }, held.rings.drafted);
    held.begin(.{ .at = 70, .restore = false });
    try std.testing.expectEqual([2]u32{ 40, 70 }, held.rings.drafted);
    for (70..80) |i| held.add(allocator, @intCast(i), 2, false);
    for (80..90) |i| held.add(allocator, @intCast(i), 2, true);
    try std.testing.expectEqual([2]u32{ 80, 90 }, held.rings.drafted);
    held.begin(.{ .at = 30, .restore = false });
    try std.testing.expectEqual([2]u32{ 30, 30 }, held.rings.drafted);
    // A pass that does not continue the text leaves nothing to go on from.
    held.add(allocator, 500, 3, true);
    try std.testing.expectEqual(@as(u32, 0), held.startOf(&.{ 1, 1, 1, 1 }).at);
}
