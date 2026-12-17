//! Each request slot's sampler for the ROCm serving worker.
//! @section API Server
//!
//! A request that asks for a temperature samples with its own seeded
//! generator and its own record of the tokens it generated (for a
//! repetition penalty), so what one request draws never depends on which
//! others share its decode passes. The worker makes the sampler when it
//! admits the request into a slot and frees it when the request leaves the
//! slot: it finishes, fails or is cancelled, also between the passes of an
//! overlapped run (slot_pipeline.zig). Only the worker thread touches it.

const std = @import("std");
const candidate_sampler = @import("../compute/candidate_sampler.zig");
const mtp_policy = @import("mtp_policy.zig");

const Sampler = candidate_sampler.Sampler;

/// The sampler parameters a request's settings ask for.
pub fn params(settings: mtp_policy.Sampling) candidate_sampler.Params {
    return .{
        .temperature = settings.temperature,
        .top_p = settings.top_p,
        .top_k = settings.top_k,
        .repetition_penalty = settings.repetition_penalty,
    };
}

/// Samplers by slot, for up to `max_slots` slots.
pub fn SlotSamplers(comptime max_slots: usize) type {
    return struct {
        const Self = @This();

        items: [max_slots]?Sampler = @splat(null),
        /// Slots holding a sampler.
        live: usize = 0,

        /// Make `slot`'s sampler for a request with `settings` over a
        /// vocabulary of `vocab` rows, replacing any left there. The
        /// pointer stays valid until `end` for this slot or `deinit`.
        pub fn begin(self: *Self, allocator: std.mem.Allocator, slot: u32, vocab: u32, settings: mtp_policy.Sampling) !*Sampler {
            if (slot >= max_slots) return error.SlotStateNotAllocated;
            const fresh = try Sampler.init(allocator, vocab, params(settings), settings.seed);
            self.end(allocator, slot);
            self.items[slot] = fresh;
            self.live += 1;
            return &self.items[slot].?;
        }

        /// The sampler of the request in `slot`, if it samples at all.
        pub fn get(self: *Self, slot: u32) ?*Sampler {
            if (slot >= max_slots) return null;
            return if (self.items[slot]) |*s| s else null;
        }

        /// Whether the request in `slot` draws its tokens (rather than
        /// taking each argmax).
        pub fn samples(self: *Self, slot: u32) bool {
            const s = self.get(slot) orelse return false;
            return s.samples();
        }

        /// Free `slot`'s sampler, if it has one.
        pub fn end(self: *Self, allocator: std.mem.Allocator, slot: u32) void {
            if (slot >= max_slots) return;
            if (self.items[slot]) |*s| {
                s.deinit(allocator);
                self.items[slot] = null;
                self.live -= 1;
            }
        }

        pub fn deinit(self: *Self, allocator: std.mem.Allocator) void {
            for (0..max_slots) |slot| self.end(allocator, @intCast(slot));
        }
    };
}

// ── tests ───────────────────────────────────────────────────────────────────

const test_settings: mtp_policy.Sampling = .{ .temperature = 0.7, .top_p = 0.95, .top_k = 20, .seed = 42 };

test "a slot's sampler lives from admission until the request leaves" {
    const a = std.testing.allocator;
    var ss: SlotSamplers(8) = .{};
    defer ss.deinit(a);
    // A repetition penalty allocates the seen-token set: the testing
    // allocator fails the test if any is leaked.
    var penalized = test_settings;
    penalized.repetition_penalty = 1.2;
    const s3 = try ss.begin(a, 3, 1000, penalized);
    const s5 = try ss.begin(a, 5, 1000, test_settings);
    try std.testing.expectEqual(@as(usize, 2), ss.live);
    try std.testing.expect(ss.samples(3) and ss.samples(5) and !ss.samples(0));
    try std.testing.expectEqual(s3, ss.get(3).?);
    try std.testing.expectEqual(@as(?*Sampler, null), ss.get(4));
    // Finish, fail and cancel all end the slot's sampler; ending twice is harmless.
    ss.end(a, 3);
    ss.end(a, 3);
    try std.testing.expectEqual(@as(?*Sampler, null), ss.get(3));
    try std.testing.expectEqual(@as(usize, 1), ss.live);
    try std.testing.expectEqual(s5, ss.get(5).?);
    // Out-of-range slots are refused, not written.
    try std.testing.expectError(error.SlotStateNotAllocated, ss.begin(a, 8, 1000, test_settings));
    ss.end(a, 9);
    try std.testing.expectEqual(@as(?*Sampler, null), ss.get(9));
}

test "a new request in a slot replaces what an earlier one left there" {
    const a = std.testing.allocator;
    var ss: SlotSamplers(4) = .{};
    defer ss.deinit(a);
    var penalized = test_settings;
    penalized.repetition_penalty = 1.5;
    _ = try ss.begin(a, 1, 64, penalized);
    const again = try ss.begin(a, 1, 64, test_settings);
    try std.testing.expectEqual(@as(usize, 1), ss.live);
    try std.testing.expect(!again.params.usesPenalty());
    // deinit frees every slot's sampler, including the penalty's set.
    _ = try ss.begin(a, 2, 64, penalized);
}

test "a temperature at the greedy floor does not count as sampling" {
    const a = std.testing.allocator;
    var ss: SlotSamplers(2) = .{};
    defer ss.deinit(a);
    var cold = test_settings;
    cold.temperature = candidate_sampler.min_temperature;
    _ = try ss.begin(a, 0, 64, cold);
    try std.testing.expect(!ss.samples(0));
}

test "each slot's draws follow its own seed, whatever the other slots draw" {
    // The same request in slot 0 alone, and in slot 2 beside other sampled
    // requests whose draws interleave with it, draws the same tokens.
    const a = std.testing.allocator;
    var buf: [6]candidate_sampler.Candidate = undefined;
    for (&buf, 0..) |*c, i| c.* = .{ .value = 0.1 * @as(f32, @floatFromInt(i)), .row = @intCast(i) };
    var alone: SlotSamplers(4) = .{};
    defer alone.deinit(a);
    const solo = try alone.begin(a, 0, 6, test_settings);
    var solo_tokens: [40]u32 = undefined;
    for (&solo_tokens) |*t| t.* = solo.draw(&buf);

    var shared: SlotSamplers(4) = .{};
    defer shared.deinit(a);
    var other = test_settings;
    other.seed = 7;
    _ = try shared.begin(a, 0, 6, other);
    const mine = try shared.begin(a, 2, 6, test_settings);
    other.seed = 8;
    _ = try shared.begin(a, 3, 6, other);
    for (solo_tokens, 0..) |want, i| {
        _ = shared.get(0).?.draw(&buf);
        if (i % 3 == 0) _ = shared.get(3).?.draw(&buf);
        try std.testing.expectEqual(want, mine.draw(&buf));
    }
}
