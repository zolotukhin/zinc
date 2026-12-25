//! Which free request slot a prompt goes to.
//! @section API Server
//!
//! A slot keeps what its last prompt left in the caches, so that the
//! conversation's next prompt only reads what is new. A prompt goes where that
//! spares it the most tokens, less the tokens it makes the slot's own
//! conversation read again. The second count shrinks as other texts are given
//! up while the slot lies unused (the GreedyDual rule of web caches): a long
//! conversation is kept through many short ones, but not for good when nobody
//! comes back to it. Only the worker thread touches this.

const std = @import("std");

/// What a prompt finds in a slot, in tokens.
pub const Fit = struct {
    /// Tokens of the prompt that need not run again.
    saved: usize = 0,
    /// Tokens the slot's own conversation would have to read again.
    lost: usize = 0,
};

/// The choice among up to `max_slots` slots.
pub fn SlotChoice(comptime max_slots: usize) type {
    return struct {
        const Self = @This();
        const tie = 1 << 24;

        /// The tokens given up so far, each text at what it still counted for.
        level: u64 = 0,
        /// `level` when each slot was last used.
        used_at: [max_slots]u64 = @splat(0),

        fn worth(self: *const Self, slot: u32, lost: usize) u64 {
            return lost -| (self.level - self.used_at[slot]);
        }

        /// The rank of `slot` for a prompt (`Scheduler.admitNextRanked`). Of
        /// slots that come to the same, the one with less to lose ranks higher.
        pub fn rank(self: *const Self, slot: u32, fit: Fit) i64 {
            const gain = @as(i64, @intCast(fit.saved)) - @as(i64, @intCast(self.worth(slot, fit.lost)));
            return gain * tie - @as(i64, @intCast(@min(fit.lost, tie - 1)));
        }

        /// The prompt goes to `slot`.
        pub fn take(self: *Self, slot: u32, fit: Fit) void {
            self.level += self.worth(slot, fit.lost);
            self.used_at[slot] = self.level;
        }

        /// The request in `slot` is over: its text was in use until now.
        pub fn leave(self: *Self, slot: u32) void {
            self.used_at[slot] = self.level;
        }
    };
}

/// Four slots and the conversation each holds: its number, its length and how
/// much of it every conversation begins with.
const Model = struct {
    const shared = 150;
    choice: SlotChoice(4) = .{},
    held: [4]?struct { id: u32, len: usize } = @splat(null),

    /// Runs conversation `id`'s prompt of `len` tokens; the tokens it read.
    fn run(self: *Model, id: u32, len: usize) usize {
        var best: u32 = 0;
        var fits: [4]Fit = undefined;
        for (&fits, self.held, 0..) |*fit, held, slot| {
            fit.* = if (held) |text| (if (text.id == id) .{ .saved = @min(text.len, len) } else .{ .saved = shared, .lost = text.len - shared }) else .{};
            if (self.choice.rank(@intCast(slot), fit.*) > self.choice.rank(best, fits[best])) best = @intCast(slot);
        }
        self.choice.take(best, fits[best]);
        self.held[best] = .{ .id = id, .len = len };
        self.choice.leave(best);
        return len - fits[best].saved;
    }
};

test "a conversation returns to its slot and a new one takes an empty slot" {
    var model: Model = .{};
    for (0..4) |id| try std.testing.expectEqual(@as(usize, 2000 + id), model.run(@intCast(id), 2000 + id));
    // Every conversation has a slot of its own though all begin alike.
    for (0..4) |id| try std.testing.expectEqual(@as(usize, 500 - id), model.run(@intCast(id), 2500));
    // The next one costs the shortest text.
    _ = model.run(2, 900);
    _ = model.run(9, 700);
    try std.testing.expectEqual(@as(u32, 9), model.held[2].?.id);
}

test "a slot worth its loss is taken before an empty one" {
    var choice: SlotChoice(2) = .{};
    // 8,000 tokens in common, and 300 the other conversation has besides.
    try std.testing.expect(choice.rank(0, .{ .saved = 8000, .lost = 300 }) > choice.rank(1, .{}));
    try std.testing.expect(choice.rank(0, .{ .saved = 150, .lost = 300 }) < choice.rank(1, .{}));
    // Slots alike in worth: the empty one, then the lower.
    choice.level = 5000;
    try std.testing.expect(choice.rank(0, .{ .lost = 300 }) < choice.rank(1, .{}));
    try std.testing.expectEqual(choice.rank(0, .{}), choice.rank(1, .{}));
}

test "a long text nobody returns to gives way, one in use does not" {
    var model: Model = .{};
    _ = model.run(100, 50_000);
    // Four conversations in turn on the three slots beside it: each finds its
    // text gone, until each of those slots has cost as much as the long text.
    var read: usize = 0;
    var turns: u32 = 0;
    while (turns < 200) : (turns += 1) read += model.run(turns % 4, 5000);
    try std.testing.expect(read < 3 * 50_000 + 4 * 5000);
    for (0..4) |id| try std.testing.expectEqual(@as(usize, 0), model.run(@intCast(id), 5000));

    model = .{};
    _ = model.run(100, 50_000);
    turns = 0;
    while (turns < 200) : (turns += 1) {
        _ = model.run(turns % 4, 5000);
        if (turns % 6 == 0) try std.testing.expectEqual(@as(usize, 0), model.run(100, 50_000));
    }
}
