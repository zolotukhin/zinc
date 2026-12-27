//! Pictures in the prompts that Qwen4 reads: the rows that stand for them among
//! the prompt's embeddings, and the rotary positions of a text that has some.
//! @section Inference Runtime
//!
//! The encoder (qwen4_vision.zig) makes a picture's rows when the prompt gets
//! to it, unless they are still there from a prompt before. The rows wait in
//! host memory, and each chunk of the prompt copies its own to the device.
//! Behind a picture a token's rotary position is not its place in the caches
//! (picture_positions.zig). The kernels for text take the difference as a
//! number. A chunk with a picture's tokens has their positions in a table,
//! which only the kernels named *_pictures read.
const std = @import("std");
const host_io = @import("host_io");
const buffer = @import("../cuda/buffer.zig");
const shim = @import("../cuda/c.zig").shim;
const pictures = @import("prompt_pictures.zig");
const picture_positions = @import("picture_positions.zig");
const vision = @import("qwen4_vision.zig");
const kv_storage = @import("kv_storage.zig");
const CudaBuffer = buffer.CudaBuffer;
const Entry = picture_positions.Entry;
pub const Picture = pictures.Picture;
const log = std.log.scoped(.cuda_fwd);

/// Values of a row of the text's embeddings.
pub const width = vision.out_width;

/// How the tokens of a launch are turned. A token's place in the caches plus
/// `shift`, modulo 2^32, is its rotary position or, with a table, the entry
/// there that has its three.
pub const Turn = struct {
    shift: u32 = 0,
    table: ?*const CudaBuffer = null,
};

pub const Pictures = struct {
    allocator: std.mem.Allocator,
    ctx: ?*shim.CudaCtx,
    /// The file with the encoder, which the model outlives this for; null
    /// where it is not installed.
    path: ?[]const u8,
    /// Tokens of an indexer block, which turns as its first one does.
    block: u32,
    /// The model's own token for a picture, since a prompt had one.
    token: u32 = 0,
    encoder: ?vision.Encoder = null,
    seen: pictures.Seen = .{ .width = width },
    slots: [kv_storage.qwen4_max_slots]Slot = @splat(.{}),
    /// Positions of the places from `from` up to `end` in the prompt of
    /// request slot `of`: on the host, in pinned memory, and on the device.
    staged: []Entry = &.{},
    table: CudaBuffer = .{ .handle = null, .size = 0 },
    of: u32 = 0,
    from: u32 = 0,
    end: u32 = 0,

    const Slot = struct {
        /// While its prompt is read; they belong to the request.
        reading: []const Picture = &.{},
        /// As long as the slot goes on with the text.
        positions: picture_positions.Positions = .{},
    };

    pub fn deinit(self: *Pictures) void {
        if (self.encoder) |*encoder| encoder.deinit();
        self.seen.deinit(self.allocator);
        for (&self.slots) |*slot| slot.positions.deinit(self.allocator);
        if (self.staged.len > 0) buffer.freeHost(self.staged);
        buffer.freeBuffer(&self.table);
        self.* = undefined;
    }

    // ---- a slot's text --------------------------------------------------------

    /// `slot` reads another prompt next, with these pictures in their places.
    pub fn open(self: *Pictures, slot: u32, of_prompt: []const Picture) !void {
        if (self.of == slot) self.end = 0;
        self.slots[slot].reading = of_prompt;
        errdefer self.slots[slot].reading = &.{};
        if (of_prompt.len > 0) self.token = of_prompt[0].token;
        try self.slots[slot].positions.set(self.allocator, of_prompt);
    }

    /// The prompt is read, and its pictures leave with the request.
    pub fn close(self: *Pictures, slot: u32) void {
        self.slots[slot].reading = &.{};
    }

    /// Whether the text that follows a prompt of `len` tokens can be turned
    /// without a table: the block that its first token joins must be text.
    pub fn endsInText(self: *const Pictures, slot: u32, len: u32) bool {
        return !self.slots[slot].positions.touch(len -| (self.block - 1), len);
    }

    // ---- positions ------------------------------------------------------------

    /// What the rotary position of the text's token at `place` is ahead of it.
    pub fn shiftAt(self: *const Pictures, slot: u32, place: u32) u32 {
        return self.slots[slot].positions.shiftAt(place);
    }

    /// How the tokens at the places from `base` up to `end` are turned.
    /// @returns error.PicturesNotStaged for a range with pictures that `stage` did not get.
    pub fn turn(self: *const Pictures, slot: u32, base: u32, end: u32) !Turn {
        const from = base - base % self.block;
        const positions = &self.slots[slot].positions;
        if (!positions.touch(from, end)) return .{ .shift = positions.shiftAt(from) };
        if (!self.holds(slot, from, end)) return error.PicturesNotStaged;
        return .{ .shift = 0 -% self.from, .table = &self.table };
    }

    fn holds(self: *const Pictures, slot: u32, from: u32, end: u32) bool {
        return self.of == slot and self.from <= from and end <= self.end;
    }

    /// Whether launches over the places from `base` up to `end` need `stage`.
    pub fn needsStage(self: *const Pictures, slot: u32, base: u32, end: u32) bool {
        const from = base - base % self.block;
        return self.slots[slot].positions.touch(from, end) and !self.holds(slot, from, end);
    }

    /// Bring the positions of the places from `base` up to `end` to the
    /// device. No launch or copy may still read those there before.
    pub fn stage(self: *Pictures, slot: u32, base: u32, end: u32) !void {
        const from = base - base % self.block;
        const n: usize = end - from;
        self.end = 0;
        try self.makeTable(n);
        self.slots[slot].positions.write(from, self.staged[0..n]);
        buffer.uploadAsync(self.ctx, &self.table, std.mem.sliceAsBytes(self.staged[0..n]));
        self.of = slot;
        self.from = from;
        self.end = end;
    }

    /// Have room for the positions of `n` places, and for a chunk's at least.
    fn makeTable(self: *Pictures, n: usize) !void {
        if (self.staged.len >= n) return;
        const room = std.mem.alignForward(usize, n, 4096);
        if (self.staged.len > 0) buffer.freeHost(self.staged);
        self.staged = &.{};
        buffer.freeBuffer(&self.table);
        self.table = .{ .handle = null, .size = 0 };
        self.table = try buffer.createCacheBuffer(self.ctx, room * @sizeOf(Entry));
        self.staged = try buffer.allocHost(Entry, room);
    }

    // ---- rows -----------------------------------------------------------------

    /// Whether a picture with one of the places from `from` up to `end` has
    /// no rows yet.
    pub fn missing(self: *Pictures, slot: u32, from: u32, end: u32) bool {
        for (self.slots[slot].reading) |*p| {
            if (p.end() > from and p.first < end and self.seen.get(p.key) == null) return true;
        }
        return false;
    }

    /// Make the rows of all pictures with a place from `from` up to `end`, and
    /// a table for `stage`. With error.CudaBufferAllocFailed the caller may
    /// make room on the device and call again.
    /// No copy may still read rows that others may take the memory of.
    pub fn encode(self: *Pictures, slot: u32, from: u32, end: u32) !void {
        try self.makeTable(1);
        const since = self.seen.clock;
        for (self.slots[slot].reading) |*p| {
            if (p.end() <= from or p.first >= end or self.seen.get(p.key) != null) continue;
            var timer = try host_io.Timer.start();
            if (self.encoder == null) {
                self.encoder = try vision.Encoder.init(self.allocator, self.ctx, self.path orelse return error.PicturesUnavailable);
                log.info("Picture encoder ready in {d:.0} ms; its weights stay in host memory", .{@as(f64, @floatFromInt(timer.lap())) / std.time.ns_per_ms});
            }
            const pixels = try p.open(self.allocator);
            defer p.close(self.allocator, pixels);
            const rows = try self.seen.add(self.allocator, p.key, p.tokens(), since);
            errdefer self.seen.drop();
            try self.encoder.?.encode(p.columns, p.rows, pixels, rows);
            log.info("Picture of {d} x {d} tokens read in {d:.0} ms", .{ p.columns, p.rows, @as(f64, @floatFromInt(timer.lap())) / std.time.ns_per_ms });
        }
    }

    /// Copy the pictures' rows over those of `tokens`, which stand from
    /// `place` on in the prompt and from the start in `dst`.
    pub fn upload(self: *Pictures, slot: u32, tokens: []const u32, place: u32, dst: *const CudaBuffer) !void {
        var pictured: usize = 0;
        for (tokens) |id| pictured += @intFromBool(pictures.isPicture(id));
        if (pictured == 0) return;
        var copied: usize = 0;
        const row = width * @sizeOf(f32);
        const end = place + @as(u32, @intCast(tokens.len));
        for (self.slots[slot].reading) |*p| {
            const from = @max(p.first, place);
            const to = @min(p.end(), end);
            if (from >= to) continue;
            const rows = self.seen.get(p.key) orelse return error.PicturesUnavailable;
            var at = try buffer.aliasBuffer(dst, @as(usize, from - place) * row, @as(usize, to - from) * row);
            defer buffer.freeBuffer(&at);
            buffer.uploadAsync(self.ctx, &at, std.mem.sliceAsBytes(rows[@as(usize, from - p.first) * width ..][0 .. @as(usize, to - from) * width]));
            copied += to - from;
        }
        // Ids of pictures that the request did not bring.
        if (copied != pictured) return error.PicturesUnavailable;
    }
};

test "a text goes on without a table, and a chunk with pictures needs one" {
    const testing = std.testing;
    var p = Pictures{ .allocator = testing.allocator, .ctx = null, .path = null, .block = 4 };
    defer for (&p.slots) |*slot| slot.positions.deinit(testing.allocator);
    const list = [_]Picture{.{ .key = 1, .token = 9, .first = 10, .columns = 8, .rows = 4, .pixels = "" }};
    try p.open(1, &list);
    try testing.expectEqual(9, p.token);
    // Slot 0 has no pictures.
    try testing.expectEqual(Turn{}, try p.turn(0, 0, 100));
    // Before it, across it, right behind it and past its last block.
    try testing.expectEqual(Turn{}, try p.turn(1, 0, 10));
    try testing.expect(p.needsStage(1, 0, 11));
    try testing.expectError(error.PicturesNotStaged, p.turn(1, 0, 11));
    try testing.expectError(error.PicturesNotStaged, p.turn(1, 43, 44));
    const behind = try p.turn(1, 44, 100);
    try testing.expectEqual(null, behind.table);
    try testing.expectEqual(10 + 8, 42 +% behind.shift);
    try testing.expectEqual(behind.shift, p.shiftAt(1, 99));
    try testing.expect(!p.endsInText(1, 42));
    try testing.expect(!p.endsInText(1, 44));
    try testing.expect(p.endsInText(1, 45));
    // A table serves the ranges in it, until the slot reads another prompt.
    p.of = 1;
    p.from = 8;
    p.end = 50;
    try testing.expect(!p.needsStage(1, 11, 50));
    try testing.expectEqual(0 -% @as(u32, 8), (try p.turn(1, 11, 50)).shift);
    try testing.expect(p.needsStage(1, 11, 51));
    try testing.expect(p.needsStage(1, 7, 50));
    p.close(1);
    try testing.expect(!p.missing(1, 0, 100));
    try testing.expect(!p.needsStage(1, 11, 50));
    try p.open(1, &.{});
    try testing.expectEqual(Turn{}, try p.turn(1, 11, 50));
    try p.open(1, &list);
    try testing.expect(p.needsStage(1, 11, 50));
}
