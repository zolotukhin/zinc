//! Where a request slot's recurrent state stands while Qwen4's slots decode in
//! shared passes. A layer's state is 2 MB a slot, but a token changes it by
//! one vector pair a head, 25 KB in all. So a pass leaves the state alone and
//! writes the token's vectors into a ring by position, its convolution input
//! into another (ssm_decode_slot_rows in kernels.cu). The next pass replays
//! the vectors since the state's position in registers, which costs it next to
//! nothing. Every few tokens the replayed state is stored, so that the ring
//! never runs over. And because rows are found by position, tokens that a
//! verify rejects need no undoing: the next pass replays up to the last
//! accepted one and overwrites the rest.
//!
//! This file is the positions' arithmetic; ForwardCuda owns the buffers.
const std = @import("std");

/// Most consecutive rows of one slot in a pass: its token and its drafts.
pub const slot_tokens_max: u32 = 8;
/// Rows of a slot's convolution ring: the inputs a pass reads (the last three)
/// and those it writes.
pub const conv_rows: u32 = 3 + slot_tokens_max;
/// Rows of a slot's vector ring.
pub const vec_rows: u32 = 16;
/// Most rows a step can replay (ZINC_SSM_REPLAY_MAX in kernels.cu).
pub const replay_max: u32 = 8;
/// Rows that may be pending after a pass, so that the next one can replay them
/// all and still has room for its own.
const pending_max: u32 = @min(replay_max, vec_rows - slot_tokens_max);
comptime {
    // A pass that stores the state leaves all its own rows pending.
    std.debug.assert(pending_max >= slot_tokens_max);
}

/// One slot's place in the rings. Not `on`: its state is the ordinary one.
pub const Ring = struct {
    on: bool = false,
    /// The position it entered at. The ordinary convolution ring still holds
    /// the inputs before it.
    enter: u32 = 0,
    /// The position after its last accepted token.
    next: u32 = 0,

    pub fn begin(pos: u32) Ring {
        return .{ .on = true, .enter = pos, .next = pos };
    }

    /// What one layer's step over `tokens` tokens from `pos` on does. `base` is
    /// the position that layer's state stands at, moved here when the step
    /// stores it. `phase` spreads the stores of a pass over layers and slots;
    /// `conv_off` is the ordinary convolution ring's offset at `enter`.
    pub fn step(self: *const Ring, base: *u32, pos: u32, tokens: u32, phase: u32, conv_off: u32) Step {
        std.debug.assert(self.on and pos >= base.* and tokens >= 1 and tokens <= slot_tokens_max);
        const replay = pos - base.*;
        std.debug.assert(replay <= pending_max);
        const since = pos - self.enter;
        // The first store comes early by the phase; later ones when the ring
        // is full, which keeps them apart.
        const early = base.* == self.enter and since > phase % pending_max;
        const store = replay > 0 and (early or replay + tokens > pending_max);
        if (store) base.* = pos;
        return .{ .pos = pos, .tokens = tokens, .replay = replay, .store = store, .home = self.home(pos, conv_off) };
    }

    /// The last `drafts` tokens were wrong. The next step replays the ones
    /// before them, and writes over their rows.
    pub fn reject(self: *Ring, drafts: u32) void {
        std.debug.assert(self.on and self.next >= self.enter + drafts);
        self.next -= drafts;
    }

    /// Where the convolution finds the three inputs before `pos`.
    pub fn home(self: *const Ring, pos: u32, conv_off: u32) HomeTaps {
        const since = pos - self.enter;
        return .{ .taps = 3 -| since, .first = (conv_off + since) % 3 };
    }
};

/// Of the three convolution inputs before a position, the oldest `taps` are
/// still in the ordinary ring, from its row `first` on.
pub const HomeTaps = struct { taps: u32, first: u32 };

/// One entry of ssm_decode_slot_rows.
pub const Step = struct {
    pos: u32,
    tokens: u32,
    replay: u32,
    store: bool,
    home: HomeTaps,

    /// SsmSlotRowsPush.flags.
    pub fn flags(self: Step) u32 {
        return self.tokens | self.replay << 8 | @as(u32, @intFromBool(self.store)) << 16 | self.home.taps << 20 | self.home.first << 24;
    }
};

test "a step replays exactly the accepted tokens since the stored state, whatever was rejected" {
    var prng = std.Random.DefaultPrng.init(0x51a7);
    const random = prng.random();
    for (0..200) |round| {
        const enter = random.uintLessThan(u32, 1000);
        const conv_off = random.uintLessThan(u32, 3);
        const phase: u32 = @intCast(round % 13);
        const most = 1 + random.uintLessThan(u32, slot_tokens_max);
        var ring = Ring.begin(enter);
        var base = enter;
        // Every token has an id. The state is the ids it holds since `enter`;
        // the rings hold the ids written last at their rows.
        var state: std.ArrayListUnmanaged(u32) = .empty;
        defer state.deinit(std.testing.allocator);
        var accepted: std.ArrayListUnmanaged(u32) = .empty;
        defer accepted.deinit(std.testing.allocator);
        var vec: [vec_rows]u32 = @splat(0);
        var conv: [conv_rows]u32 = @splat(0);
        // The ordinary ring holds the inputs before `enter`, oldest first
        // from its offset: ids 1, 2 and 3.
        var home: [3]u32 = undefined;
        for (0..3) |k| home[(conv_off + k) % 3] = @intCast(k + 1);
        var id: u32 = 100;
        var pos = enter;
        var since_store: u32 = 0;
        for (0..60) |_| {
            const tokens = 1 + random.uintLessThan(u32, most);
            const s = ring.step(&base, pos, tokens, phase, conv_off);
            // The replayed rows are the accepted tokens after the state.
            var replayed = try state.clone(std.testing.allocator);
            defer replayed.deinit(std.testing.allocator);
            for (0..s.replay) |k| try replayed.append(std.testing.allocator, vec[(pos - s.replay + k) % vec_rows]);
            try std.testing.expectEqualSlices(u32, accepted.items, replayed.items);
            if (s.store) {
                state.clearRetainingCapacity();
                try state.appendSlice(std.testing.allocator, replayed.items);
                since_store = 0;
            } else since_store += 1;
            try std.testing.expect(since_store <= pending_max);
            // So are the convolution's three inputs before `pos`.
            for (0..3) |k| {
                const got = if (k < s.home.taps) home[(s.home.first + k) % 3] else conv[(pos + conv_rows - 3 + k) % conv_rows];
                const back = 3 - k;
                const want = if (accepted.items.len >= back) accepted.items[accepted.items.len - back] else @as(u32, @intCast(3 + accepted.items.len - back + 1));
                try std.testing.expectEqual(want, got);
            }
            // The step's rows, of which the verify keeps some.
            const keep = 1 + random.uintLessThan(u32, tokens);
            for (0..tokens) |t| {
                id += 1;
                vec[(pos + t) % vec_rows] = id;
                conv[(pos + t) % conv_rows] = id;
                if (t < keep) try accepted.append(std.testing.allocator, id);
            }
            pos += keep;
            ring.next = pos;
        }
    }
}

test "one-token passes store every eighth, spread over the layers" {
    var ring = Ring.begin(40);
    var bases: [30]u32 = @splat(40);
    for (0..60) |p| {
        const pos: u32 = 40 + @as(u32, @intCast(p));
        var stores: u32 = 0;
        for (&bases, 0..) |*base, layer| stores += @intFromBool(ring.step(base, pos, 1, @intCast(layer), 0).store);
        if (p >= pending_max) try std.testing.expect(stores == 30 / pending_max or stores == 30 / pending_max + 1);
        ring.next = pos + 1;
    }
}

test "step flags match SsmSlotRowsPush" {
    const s: Step = .{ .pos = 9, .tokens = 2, .replay = 5, .store = true, .home = .{ .taps = 1, .first = 2 } };
    try std.testing.expectEqual(@as(u32, 2 | 5 << 8 | 1 << 16 | 1 << 20 | 2 << 24), s.flags());
}
