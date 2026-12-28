//! When the serving worker reads prompts, and when it writes replies.
//! @section API Server
//!
//! One device does both, and a prompt of a few hundred thousand tokens keeps it
//! busy for half a minute. Read to its end, it would stop every other request
//! for that long. Instead prompts and replies take turns: a prompt pauses at a
//! chunk border once its turn is over, the replies decode for a while, and the
//! prompt goes on from the checkpoint it left. Chunks stay the same, so its
//! reply does too.
//!
//! Of several prompts, the one with the least left to read goes first: a short
//! question does not wait for a long document. The document is not put off for
//! good either: it goes before the others once it has taken twice the time that
//! it takes alone. Where replies hold the memory that a prompt needs, others go
//! before it, but not for good (`Room`). Only the worker thread touches this.

const std = @import("std");

/// How the time is divided while prompts and replies both want the device.
pub const Turns = struct {
    /// Time to read before replies get their turn; 0 reads every prompt to its
    /// end first.
    read_ns: u64 = default_read_ns,
    /// Reading since the replies' last turn.
    read: u64 = 0,
    /// When a prompt was last read.
    read_at: u64 = 0,
    /// The time that a token of a prompt took the last time: until then, about
    /// that of Qwen4 on an R9700.
    token_ns: u64 = 100 * std.time.ns_per_us,

    /// Two chunks of Qwen4 on an R9700 take a little longer, and one does past
    /// some 500,000 tokens. The replies get a third of it, so a prompt read
    /// among them takes a quarter longer than alone.
    pub const default_read_ns: u64 = 300 * std.time.ns_per_ms;

    fn replyNs(self: *const Turns) u64 {
        return self.read_ns / 3;
    }

    /// Whether a prompt may be read at `now` while replies wait.
    pub fn mayRead(self: *Turns, now: u64) bool {
        if (self.read_ns == 0) return true;
        if (now -| self.read_at >= self.replyNs()) self.read = 0;
        return self.read < self.read_ns;
    }

    /// Whether a prompt whose turn began at `since` has used it up at `now`.
    pub fn over(self: *const Turns, since: u64, now: u64) bool {
        return self.read_ns != 0 and self.read + (now -| since) >= self.read_ns;
    }

    /// A prompt was read from `since` to `now`.
    pub fn readFor(self: *Turns, since: u64, now: u64) void {
        self.read += now -| since;
        self.read_at = now;
    }

    /// Reading `tokens` of a prompt took `ns`. A few of them say little about the speed.
    pub fn learn(self: *Turns, tokens: usize, ns: u64) void {
        if (tokens >= 1000) self.token_ns = ns / tokens;
    }

    /// The prompt to read next at `now`.
    pub fn first(self: *const Turns, waiting: []const Waiting, now: u64) ?Waiting {
        var best: ?Waiting = null;
        for (waiting) |w| {
            if (w.room == .later or (w.room == .soon and self.due(w) > now)) continue;
            if (best == null or self.before(w, best.?, now)) best = w;
        }
        const next = best orelse return null;
        if (next.room == .now) return next;
        // No other begins before it. Those that have go on, as it may wait for
        // the memory of one of them. They have theirs, so there is always room.
        best = null;
        for (waiting) |w| {
            if (w.begun and w.room == .now and (best == null or self.before(w, best.?, now))) best = w;
        }
        return best;
    }

    fn before(self: *const Turns, a: Waiting, b: Waiting, now: u64) bool {
        const late = [2]bool{ self.due(a) <= now, self.due(b) <= now };
        if (late[0] != late[1]) return late[0];
        return if (late[0]) self.due(a) < self.due(b) else a.left < b.left;
    }

    /// When a prompt has taken twice the time that it takes alone: it is late
    /// from then on, and goes before the others.
    fn due(self: *const Turns, w: Waiting) u64 {
        return w.since + 2 * self.token_ns * w.tokens;
    }
};

/// A prompt that waits to be read.
pub const Waiting = struct {
    slot: u32,
    /// When its request got the slot, and the tokens there were to read then.
    since: u64,
    tokens: usize,
    /// How many are left.
    left: usize,
    /// It was read in part and has the memory for the rest.
    begun: bool = false,
    room: Room = .now,
};

/// Whether there is memory for a prompt beside the replies that run.
pub const Room = enum {
    now,
    /// Not yet, but beside those that began before it there is: once it is late,
    /// no other begins, so it comes next.
    soon,
    /// Not before one of those has ended.
    later,
};

const ms = std.time.ns_per_ms;

test "replies get their turn after a prompt's, and prompts go on after it" {
    var t = Turns{ .read_ns = 300 * ms };
    var now: u64 = 1000 * ms;
    // Eight short prompts at once are read before any reply is written.
    for (0..7) |_| {
        try std.testing.expect(t.mayRead(now));
        t.readFor(now, now + 25 * ms);
        now += 25 * ms;
    }
    try std.testing.expect(t.mayRead(now));
    // A long one has the rest of the turn.
    try std.testing.expect(!t.over(now, now + 124 * ms));
    try std.testing.expect(t.over(now, now + 125 * ms));
    t.readFor(now, now + 200 * ms);
    now += 200 * ms;
    // Then replies are written for a third as long.
    try std.testing.expect(!t.mayRead(now));
    try std.testing.expect(!t.mayRead(now + 99 * ms));
    try std.testing.expect(t.mayRead(now + 100 * ms));
    now += 100 * ms;
    try std.testing.expect(!t.over(now, now + 299 * ms));
}

test "prompts are read to their end without turns" {
    var t = Turns{ .read_ns = 0 };
    t.readFor(0, 100_000 * ms);
    try std.testing.expect(t.mayRead(100_000 * ms));
    try std.testing.expect(!t.over(0, 1_000_000 * ms));
}

test "a short prompt overtakes a long one, which is not put off for good" {
    var t = Turns{};
    // It takes 30 seconds alone.
    var document: Waiting = .{ .slot = 3, .since = 0, .tokens = 300_000, .left = 300_000 };
    try std.testing.expectEqual(@as(?Waiting, null), t.first(&.{}, 0));
    try std.testing.expectEqual(@as(u32, 3), t.first(&.{document}, 0).?.slot);
    // Whenever a question comes meanwhile, it goes first, also if it had to wait.
    for ([_]u64{ 5, 25, 55 }) |s| {
        document.left = 300_000 - s * 5000;
        const question: Waiting = .{ .slot = 1, .since = s * 1000 * ms, .tokens = 200, .left = 200 };
        try std.testing.expectEqual(@as(u32, 1), t.first(&.{ document, question }, s * 1000 * ms).?.slot);
        try std.testing.expectEqual(@as(u32, 1), t.first(&.{ question, document }, (s + 4) * 1000 * ms).?.slot);
    }
    // A minute after the document came, the next one waits for the rest of it.
    const late: Waiting = .{ .slot = 2, .since = 60_100 * ms, .tokens = 200, .left = 200 };
    try std.testing.expectEqual(@as(u32, 3), t.first(&.{ late, document }, 60_100 * ms).?.slot);
    try std.testing.expectEqual(@as(u32, 3), t.first(&.{ late, document }, 61_000 * ms).?.slot);
    // On a slower device it is not late yet. A short prompt says nothing about that.
    t.learn(20, 90 * ms);
    try std.testing.expectEqual(@as(u32, 3), t.first(&.{ late, document }, 60_100 * ms).?.slot);
    t.learn(1024, 300 * ms);
    try std.testing.expectEqual(@as(u32, 2), t.first(&.{ late, document }, 60_100 * ms).?.slot);
    // Without memory for it the others go first. Once it is late nobody does, unless older replies have the memory.
    const next: Waiting = .{ .slot = 4, .since = 200_000 * ms, .tokens = 200, .left = 200 };
    for ([_]Room{ .now, .soon, .later }, [_]?u32{ 3, null, 4 }) |room, goes| {
        document.room = room;
        try std.testing.expectEqual(@as(u32, 2), t.first(&.{ late, document }, 60_100 * ms).?.slot);
        try std.testing.expectEqual(goes, if (t.first(&.{ next, document }, 200_000 * ms)) |w| w.slot else null);
        try std.testing.expectEqual(room == .now, t.first(&.{document}, 200_000 * ms) != null);
    }
    // One that others have begun before goes on all the same.
    document.room = .soon;
    const half: Waiting = .{ .slot = 6, .since = 199_000 * ms, .tokens = 100_000, .left = 50_000, .begun = true };
    try std.testing.expectEqual(@as(u32, 6), t.first(&.{ next, half, document }, 200_000 * ms).?.slot);
    document.room = .now;
    // Of two long ones, the one that is nearly done goes on.
    document.left = 20_000;
    const other: Waiting = .{ .slot = 5, .since = 60_000 * ms, .tokens = 100_000, .left = 100_000 };
    try std.testing.expectEqual(@as(u32, 3), t.first(&.{ other, document }, 60_100 * ms).?.slot);
}
