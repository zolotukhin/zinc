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
//! Of several prompts, the one goes first that would have been read first if
//! each had the device to itself: a short question does not wait for a long
//! document, and the document is not put off for good by short questions.
//! Only the worker thread touches this.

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
};

/// A prompt that waits to be read.
pub const Waiting = struct {
    slot: u32,
    /// When its request got the slot.
    since: u64,
    /// Tokens still to read.
    tokens: usize,

    /// When it would be read if the device read nothing else, at about the
    /// 10,000 tokens a second of Qwen4 on an R9700.
    fn due(self: Waiting) u64 {
        return self.since + @as(u64, self.tokens) * (100 * std.time.ns_per_us);
    }
};

/// The prompt to read next.
pub fn first(waiting: []const Waiting) ?Waiting {
    if (waiting.len == 0) return null;
    var best = waiting[0];
    for (waiting[1..]) |w| if (w.due() < best.due()) {
        best = w;
    };
    return best;
}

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
    const document: Waiting = .{ .slot = 3, .since = 0, .tokens = 300_000 };
    try std.testing.expectEqual(@as(?Waiting, null), first(&.{}));
    try std.testing.expectEqual(@as(u32, 3), first(&.{document}).?.slot);
    // Five seconds later a question comes, then others.
    const question: Waiting = .{ .slot = 1, .since = 5000 * ms, .tokens = 200 };
    try std.testing.expectEqual(@as(u32, 1), first(&.{ document, question }).?.slot);
    // Questions that come 30 seconds after the document wait for it.
    const late: Waiting = .{ .slot = 2, .since = 30_000 * ms, .tokens = 200 };
    try std.testing.expectEqual(@as(u32, 3), first(&.{ late, document }).?.slot);
    // Of two alike, the one that was begun goes on.
    const begun: Waiting = .{ .slot = 5, .since = 100 * ms, .tokens = 280_000 };
    try std.testing.expectEqual(@as(u32, 5), first(&.{ document, begun }).?.slot);
}
