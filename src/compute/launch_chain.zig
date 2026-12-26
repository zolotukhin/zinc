//! A pass of small dependent launches as a chain. In a queue that runs them in
//! order, each launch begins some 3 us after the end of the one before it. Here
//! they start as soon as there is room, and their blocks wait for their turn in
//! the kernels: every block counts itself done, and a launch's blocks begin
//! when all blocks of the launches before it have (take_turn in glimmer.cu).
//!
//! Between the launches that stream a weight matrix come some that read little,
//! and the memory falls idle. The blocks that wait meanwhile ask for the first
//! pages of the matrix that comes next.
//!
//! This file is the arithmetic; the engine owns the counter and the launches.
const std = @import("std");

pub const page_bytes = 4096;

/// Work-group processors of the RDNA4 cards that the numbers here were found
/// on, and the shared memory of one. A smaller card only loses some speed.
pub const processors = 32;
const processor_shared = 128 << 10;
const block_shared = 64 << 10;

/// Shared memory for each of a product's `blocks` to take, so that every
/// processor gets the same number of them. Blocks that start early would
/// otherwise crowd into the processors that fall idle first.
/// @returns 0 for so many blocks that they fill every processor, or so few that
/// none needs to take two.
pub fn share(blocks: u32) u32 {
    const each = std.math.divCeil(u32, blocks, processors) catch unreachable;
    return if (each < 2 or each > 4) 0 else @min(processor_shared / each & ~@as(u32, 1023), block_shared);
}

/// What a block with `own` shared memory takes beyond it to have `room`.
pub fn padding(room: u32, own: u32) u32 {
    return room -| std.mem.alignForward(u32, own, 16);
}

/// What a launch's blocks need to know of the chain (glimmer.cu has the same).
pub const Turn = extern struct {
    /// Blocks done when it is this launch's turn.
    after: u32,
    /// Blocks done when the memory is idle and `askers` blocks of this launch
    /// each ask for `pieces` pages, a page every `pace` clocks, from `page` on.
    from: u32,
    page: u32 = 0,
    pieces: u32 = 0,
    askers: u32 = 0,
    pace: u32 = 0,
};

pub const Chain = struct {
    /// Blocks of all launches so far. It wraps, as the counter does.
    total: u32 = 0,
    /// Blocks done when the memory falls idle, or when it is the next launch's
    /// part to keep it busy.
    idle: u32 = 0,
    /// The next page to ask for of the matrix that comes next, and the last.
    page: u32 = 0,
    end: u32 = 0,

    /// Pages that one launch asks for at most. More would push out of the cache
    /// what the products still need.
    const most = 768;
    /// A launch with fewer blocks leaves asking to the next one, since a
    /// processor takes only so many requests at a time.
    const least_askers = 16;
    const most_askers = 64;
    /// Blocks of a product that still run when the memory falls idle.
    const tail = 32;
    /// Bytes to ask for in a clock.
    const rate = 220;

    /// The next product reads `bytes` bytes from byte `first` of a matrix on.
    pub fn expect(self: *Chain, first: usize, bytes: usize) void {
        self.page = @intCast(std.math.divCeil(usize, first, page_bytes) catch unreachable);
        self.end = @max(self.page, @as(u32, @intCast((first + bytes) / page_bytes)));
    }

    /// Nothing runs: whatever comes next has the memory for itself.
    pub fn begin(self: *Chain) void {
        self.idle = self.total;
        self.expect(0, 0);
    }

    /// The turn of the next launch, which has `blocks` blocks. `product` is
    /// whether it is the one that reads the expected matrix.
    pub fn next(self: *Chain, blocks: u32, product: bool) Turn {
        var turn = Turn{ .after = self.total, .from = self.total };
        self.total +%= blocks;
        const askers: u32 = @min(blocks, most_askers);
        if (askers >= least_askers) {
            const pieces: u32 = @min(most, self.end - self.page) / askers;
            if (pieces > 0) {
                turn.from = self.idle;
                turn.page = self.page;
                turn.pieces = pieces;
                turn.askers = askers;
                turn.pace = askers * page_bytes / rate;
                self.page += pieces * askers;
            }
            self.idle = turn.after;
        }
        if (product) {
            self.expect(0, 0);
            self.idle = self.total -% @min(tail, blocks);
        }
        return turn;
    }
};

test "launches of a chain take turns and split the pages of a matrix" {
    var chain = Chain{ .total = 0xffff_fff0 };
    chain.begin();
    // Nobody asks for pages before a matrix is expected, and the count wraps.
    try std.testing.expectEqual(Turn{ .after = 0xffff_fff0, .from = 0xffff_fff0 }, chain.next(20, false));
    try std.testing.expectEqual(@as(u32, 4), chain.total);

    // Page 2 is the first that is all behind byte 5,000.
    chain.expect(5000, 1000 * page_bytes);
    // Too few blocks to ask: the next launch takes that time over.
    try std.testing.expectEqual(Turn{ .after = 4, .from = 4 }, chain.next(8, false));
    const first = chain.next(48, false);
    try std.testing.expectEqual(Turn{ .after = 12, .from = 0xffff_fff0, .page = 2, .pieces = 16, .askers = 48, .pace = 893 }, first);
    // The product goes on from there when the memory is its own.
    const second = chain.next(400, true);
    try std.testing.expectEqual(Turn{ .after = 60, .from = 12, .page = 770, .pieces = 3, .askers = 64, .pace = 1191 }, second);

    // Its last blocks still run when the memory falls idle again.
    chain.expect(0, 40 * page_bytes);
    try std.testing.expectEqual(Turn{ .after = 460, .from = 460 - Chain.tail, .page = 0, .pieces = 2, .askers = 16, .pace = 297 }, chain.next(16, false));
}

test "no launch asks for a page outside the matrix or for one twice" {
    var chain = Chain{};
    var seed = std.Random.DefaultPrng.init(5);
    const random = seed.random();
    for (0..200) |_| {
        const first = random.uintLessThan(u32, 1 << 24);
        const bytes = random.uintLessThan(u32, 1 << 24);
        chain.expect(first, bytes);
        var at: usize = first;
        for (0..5) |i| {
            const before = chain.total;
            const blocks = 1 + random.uintLessThan(u32, 400);
            const turn = chain.next(blocks, i == 4);
            try std.testing.expectEqual(before, turn.after);
            try std.testing.expect(turn.after -% turn.from < 1 << 31);
            if (turn.pieces == 0) continue;
            try std.testing.expect(turn.askers <= blocks and turn.pieces * turn.askers <= Chain.most);
            try std.testing.expect(at <= @as(usize, turn.page) * page_bytes);
            at = (turn.page + @as(usize, turn.pieces * turn.askers)) * page_bytes;
            try std.testing.expect(at <= @as(usize, first) + bytes);
        }
    }
}

test "padding gives every processor the same number of blocks" {
    // One block, or none, to a processor: nothing to even out.
    try std.testing.expectEqual(@as(u32, 0), share(32));
    // Two take all of a processor's shared memory, three and four a part of it each.
    try std.testing.expectEqual(@as(u32, 32 << 10), padding(share(52), 32 << 10));
    try std.testing.expectEqual(@as(u32, (42 << 10) - (32 << 10)), padding(share(80), 32 << 10));
    try std.testing.expectEqual(@as(u32, 24 << 10), padding(share(128), 8 << 10));
    // No room beside what they use, or more than fit at once anyway.
    try std.testing.expectEqual(@as(u32, 0), padding(share(128), (32 << 10) - 8));
    try std.testing.expectEqual(@as(u32, 0), padding(share(312), 8 << 10));
}
