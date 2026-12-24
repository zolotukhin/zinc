//! Per-request draft-depth adjustment for Inkling 2 Mini DSpark.
//! @section Inference Runtime
//!
//! Adjusts the proposal window using recent target acceptance and resets it at each request,
//! cuts a proposal at the draft's own cumulative probability, and pauses proposing after
//! proposals the cut emptied.
const std = @import("std");

pub const Depth = struct {
    depth: u32,
    ceiling: u32,
    rounds: u32 = 0,
    accepted: u32 = 0,

    pub fn init(limit: u32) Depth {
        return .{ .depth = @min(limit, 2), .ceiling = limit };
    }

    pub fn observe(self: *Depth, proposed: u32, accepted: u32) void {
        if (proposed != self.depth) return; // The request is near its output/context limit.
        self.rounds += 1;
        self.accepted += accepted;
        if (self.rounds < 6) return;
        const ratio = self.accepted * 100;
        const offered = self.rounds * proposed;
        if (self.depth == 2 and ratio >= offered * 85) {
            self.depth = @min(self.ceiling, 3);
        } else if (self.depth == 3) {
            if (ratio >= offered * 85) {
                self.depth = self.ceiling;
            } else if (ratio <= offered * 56) {
                self.depth = 2;
            }
        } else if (self.depth > 3 and ratio <= offered * 55) {
            self.ceiling = 3;
            self.depth = 2;
        }
        self.rounds = 0;
        self.accepted = 0;
    }
};

test "expands on high acceptance and backs off after a low-yield wide block" {
    var d = Depth.init(7);
    for (0..6) |_| d.observe(2, 2);
    try std.testing.expectEqual(@as(u32, 3), d.depth);
    for (0..6) |_| d.observe(3, 3);
    try std.testing.expectEqual(@as(u32, 7), d.depth);
    for (0..6) |_| d.observe(7, 3);
    try std.testing.expectEqual(@as(u32, 2), d.depth);
    for (0..6) |_| d.observe(2, 2);
    try std.testing.expectEqual(@as(u32, 3), d.depth);
    for (0..6) |_| d.observe(3, 3);
    try std.testing.expectEqual(@as(u32, 3), d.depth);
}

test "a request with little room does not update the active draft window" {
    var d = Depth.init(3);
    for (0..12) |_| d.observe(1, 1);
    try std.testing.expectEqual(@as(u32, 2), d.depth);
    try std.testing.expectEqual(@as(u32, 0), d.rounds);
}

/// The number of leading drafts whose cumulative draft probability stays at
/// or above `threshold`; 0 when the first draft is already below it.
pub fn confidentPrefix(confidence: []const f32, threshold: f32) u32 {
    var kept: u32 = 0;
    var cumulative: f32 = 1;
    while (kept < confidence.len) : (kept += 1) {
        cumulative = if (kept == 0) confidence[0] else cumulative * confidence[kept];
        if (!(cumulative >= threshold)) break;
    }
    return kept;
}

test "the confident prefix keeps the drafts whose cumulative probability passes the threshold" {
    try std.testing.expectEqual(@as(u32, 0), confidentPrefix(&.{ 0.1, 0.9, 0.9 }, 0.3));
    try std.testing.expectEqual(@as(u32, 1), confidentPrefix(&.{ 0.4, 0.9, 0.9 }, 0.38));
    try std.testing.expectEqual(@as(u32, 2), confidentPrefix(&.{ 0.9, 0.5, 0.9, 0.9 }, 0.42));
    try std.testing.expectEqual(@as(u32, 4), confidentPrefix(&.{ 0.99, 0.99, 0.99, 0.99 }, 0.3));
    try std.testing.expectEqual(@as(u32, 0), confidentPrefix(&.{ std.math.nan(f32), 0.9 }, 0.3));
}

/// Ordinary decoding steps to take after a proposal in which not even the
/// first draft passed the confidence cut: 1, then 2, 4, ... up to `cap` while
/// such proposals repeat. A proposal that verifies a draft starts over at 1.
/// A cap of 0 never pauses.
pub const Pause = struct {
    cap: u32,
    next: u32 = 1,
    left: u32 = 0,

    /// Whether this step is an ordinary step of a pause; consumes it.
    pub fn take(self: *Pause) bool {
        if (self.left == 0) return false;
        self.left -= 1;
        return true;
    }

    /// Record a proposal by how many of its drafts were verified.
    pub fn observe(self: *Pause, verified: u32) void {
        if (self.cap == 0) return;
        if (verified != 0) {
            self.next = 1;
            return;
        }
        self.left = @min(self.next, self.cap);
        self.next = @min(self.cap, self.next *| 2);
    }

    pub fn reset(self: *Pause) void {
        self.next = 1;
        self.left = 0;
    }
};

test "the pause doubles while the cut empties proposals and starts over after a verified draft" {
    var p = Pause{ .cap = 4 };
    try std.testing.expect(!p.take());
    p.observe(0);
    try std.testing.expect(p.take());
    try std.testing.expect(!p.take());
    p.observe(0);
    try std.testing.expect(p.take() and p.take());
    try std.testing.expect(!p.take());
    p.observe(0);
    p.observe(0);
    try std.testing.expectEqual(@as(u32, 4), p.left);
    p.left = 0;
    p.observe(2);
    p.observe(0);
    try std.testing.expectEqual(@as(u32, 1), p.left);
    var off = Pause{ .cap = 0 };
    off.observe(0);
    try std.testing.expect(!off.take());
}
