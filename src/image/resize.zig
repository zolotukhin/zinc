//! Bring a picture to the size a vision model wants.
//! @section API Server
//!
//! `gridSize` chooses the size: whole patches in both directions, close to the
//! picture's shape and within the token budget. `resample` then makes the
//! pixels. Both give exactly the results of the Python code the models were
//! trained with (Transformers for the size, Pillow for the pixels), so a
//! picture looks to the model here as it did in training.
const std = @import("std");
const Picture = @import("picture.zig").Picture;

pub const Size = struct { width: u32, height: u32 };

/// The size at which a picture is shown to a model that cuts it into square
/// patches of one token each.
///
/// The picture keeps its shape as well as whole patches allow. One with more
/// patches than `max_tokens` is made smaller, a smaller one is hardly changed.
/// @param width Pixels per row of the picture.
/// @param height Rows of the picture.
/// @param patch Side of a patch in pixels.
/// @param max_tokens The most patches wanted.
/// @returns A size in pixels, at least one patch in each direction.
/// @note A picture that is less than a patch wide or high can get more patches
/// than `max_tokens` if its long side alone has more. The reference does so.
pub fn gridSize(width: u32, height: u32, patch: u32, max_tokens: u32) Size {
    const side: f64 = @floatFromInt(@max(patch, 1));
    const most: f64 = @floatFromInt(max_tokens);
    const w: f64 = @floatFromInt(width);
    const h: f64 = @floatFromInt(height);
    var rows = h / side;
    var columns = w / side;
    const ratio = if (rows > 0) columns / rows else 1;
    if (rows * columns > most) {
        rows = @sqrt(most / ratio);
        columns = rows * ratio;
    }

    // Of the whole numbers around the exact ones, the pair whose shape comes
    // closest. Between equals, the one with more patches.
    const Pair = struct { rows: f64, columns: f64, off: f64 };
    var best: ?Pair = null;
    for ([_]f64{ @floor(rows), @ceil(rows) }) |r| for ([_]f64{ @floor(columns), @ceil(columns) }) |c| {
        if (r < 1 or c < 1 or r * c > most) continue;
        const off = @abs(r / c - h / w);
        if (best) |b| if (off > b.off or (off == b.off and r * c <= b.rows * b.columns)) continue;
        best = .{ .rows = r, .columns = c, .off = off };
    };
    const chosen: Pair = best orelse .{ .rows = @max(1, @round(rows)), .columns = @max(1, @round(columns)), .off = 0 };
    return .{
        .width = std.math.lossyCast(u32, chosen.columns * side),
        .height = std.math.lossyCast(u32, chosen.rows * side),
    };
}

/// Why a picture could not be resized.
pub const ResizeError = error{
    /// A side of 0, or a source without the bytes that its size needs.
    InvalidPictureSize,
    OutOfMemory,
};

/// How much a sample counts, by its distance from the wanted one.
pub const Filter = enum {
    /// Lanczos with three lobes.
    lanczos,
    bicubic,

    /// Beyond this it is 0.
    fn reach(self: Filter) f64 {
        return switch (self) {
            .lanczos => 3,
            .bicubic => 2,
        };
    }

    fn at(self: Filter, x: f64) f64 {
        switch (self) {
            .lanczos => return if (x < -3 or x >= 3) 0 else sinc(x) * sinc(x / 3),
            .bicubic => {
                const a = -0.5;
                const d = @abs(x);
                if (d < 1) return ((a + 2.0) * d - (a + 3.0)) * d * d + 1;
                return if (d < 2) (((d - 5) * d + 8) * d - 4) * a else 0;
            },
        }
    }
};

/// Resample a picture, exactly as Pillow does.
/// @param gpa Allocator for the result and for the memory used meanwhile.
/// @param src The picture; it stays as it is.
/// @param width Pixels per row of the result, at least 1.
/// @param height Rows of the result, at least 1.
/// @returns A new picture the caller owns, also if the size does not change.
pub fn resample(gpa: std.mem.Allocator, src: Picture, width: u32, height: u32, filter: Filter) ResizeError!Picture {
    if (width == 0 or height == 0 or src.width == 0 or src.height == 0) return error.InvalidPictureSize;
    const len = std.math.mul(usize, @as(usize, src.width) * src.height, 3) catch return error.InvalidPictureSize;
    if (src.rgb.len != len) return error.InvalidPictureSize;

    if (width == src.width and height == src.height) return .{ .width = width, .height = height, .rgb = try gpa.dupe(u8, src.rgb) };
    if (width == src.width) return resizeColumns(gpa, src, height, filter);
    if (height == src.height) return resizeRows(gpa, src, width, filter);
    // Both steps round to 8 bits, so their order decides about the last bit.
    // Pillow starts with the rows, except where a picture over 100 times as
    // high as wide gets lower.
    const narrow = src.height > @as(u64, src.width) * 100 and height < src.height;
    var between = try if (narrow) resizeColumns(gpa, src, height, filter) else resizeRows(gpa, src, width, filter);
    defer between.deinit(gpa);
    return if (narrow) resizeRows(gpa, between, width, filter) else resizeColumns(gpa, between, height, filter);
}

/// Bits behind the point in the weights: what 32 bits have left beside the 8
/// bits of a sample and 2 bits for sums beyond its range.
const weight_bits = 32 - 8 - 2;
const half: i32 = 1 << (weight_bits - 1);

/// For each output sample along one side, the input samples it is made of.
const Weights = struct {
    spans: []Span,
    /// `taps` weights for every output sample, of which its span uses the first.
    values: []i32,
    taps: usize,

    const Span = struct { first: u32, count: u32 };

    fn init(gpa: std.mem.Allocator, in_len: u32, out_len: u32, filter: Filter) error{OutOfMemory}!Weights {
        // To make a picture smaller, the filter grows until it covers all
        // input samples; to enlarge it, it reaches over two or three on each side.
        const scale = @as(f64, @floatFromInt(in_len)) / @as(f64, @floatFromInt(out_len));
        const spread = @max(scale, 1);
        const reach = filter.reach() * spread;
        const taps = std.math.lossyCast(usize, @ceil(reach)) * 2 + 1;

        const spans = try gpa.alloc(Span, out_len);
        errdefer gpa.free(spans);
        const values = try gpa.alloc(i32, taps * out_len);
        errdefer gpa.free(values);
        const exact = try gpa.alloc(f64, taps);
        defer gpa.free(exact);
        for (spans, 0..) |*span, i| {
            const centre = (@as(f64, @floatFromInt(i)) + 0.5) * scale;
            const first = std.math.lossyCast(u32, centre - reach + 0.5);
            const end = @min(std.math.lossyCast(u32, centre + reach + 0.5), in_len);
            span.* = .{ .first = first, .count = @intCast(@min(end -| first, taps)) };
            var sum: f64 = 0;
            for (exact[0..span.count], first..) |*weight, position| {
                weight.* = filter.at((@as(f64, @floatFromInt(position)) - centre + 0.5) * (1 / spread));
                sum += weight.*;
            }
            for (values[i * taps ..][0..span.count], exact[0..span.count]) |*value, weight| {
                const share = (if (sum == 0) weight else weight / sum) * (1 << weight_bits);
                value.* = std.math.lossyCast(i32, if (share < 0) share - 0.5 else share + 0.5);
            }
        }
        return .{ .spans = spans, .values = values, .taps = taps };
    }

    fn deinit(self: Weights, gpa: std.mem.Allocator) void {
        gpa.free(self.spans);
        gpa.free(self.values);
    }

    /// The weights of output sample `i`, one for each sample of its span.
    fn of(self: Weights, i: usize) []const i32 {
        return self.values[i * self.taps ..][0..self.spans[i].count];
    }
};

fn sinc(x: f64) f64 {
    if (x == 0) return 1;
    const angle = x * std.math.pi;
    return @sin(angle) / angle;
}

/// Take the bits behind the point off a sum and clamp it to a sample.
fn toSample(sum: i32) u8 {
    return @intCast(@min(@max(sum >> weight_bits, 0), 255));
}

fn resizeRows(gpa: std.mem.Allocator, src: Picture, width: u32, filter: Filter) error{OutOfMemory}!Picture {
    const weights: Weights = try .init(gpa, src.width, width, filter);
    defer weights.deinit(gpa);
    // Four bytes per pixel, so that one load gets all colours of a pixel.
    const padded = try gpa.alloc([4]u8, src.width);
    defer gpa.free(padded);
    const wide = @as(usize, width) * 3;
    const rgb = try gpa.alloc(u8, std.math.mul(usize, wide, src.height) catch return error.OutOfMemory);
    errdefer gpa.free(rgb);

    for (0..src.height) |y| {
        const row = src.rgb[y * padded.len * 3 ..][0 .. padded.len * 3];
        for (padded, 0..) |*pixel, x| pixel.* = row[x * 3 ..][0..3].* ++ .{0};
        for (0..width) |x| {
            const values = weights.of(x);
            var sums: @Vector(4, i32) = @splat(half);
            for (padded[weights.spans[x].first..][0..values.len], values) |pixel, weight| {
                const samples: @Vector(4, i32) = @as(@Vector(4, u8), pixel);
                sums +%= samples *% @as(@Vector(4, i32), @splat(weight));
            }
            for (rgb[y * wide + x * 3 ..][0..3], @as([4]i32, sums)[0..3]) |*out, sum| out.* = toSample(sum);
        }
    }
    return .{ .width = width, .height = src.height, .rgb = rgb };
}

fn resizeColumns(gpa: std.mem.Allocator, src: Picture, height: u32, filter: Filter) error{OutOfMemory}!Picture {
    const weights: Weights = try .init(gpa, src.height, height, filter);
    defer weights.deinit(gpa);
    const wide = @as(usize, src.width) * 3;
    const sums = try gpa.alloc(i32, wide);
    defer gpa.free(sums);
    const rgb = try gpa.alloc(u8, std.math.mul(usize, wide, height) catch return error.OutOfMemory);
    errdefer gpa.free(rgb);

    // Whole rows at a time, in the order in which they are in memory.
    for (0..height) |y| {
        @memset(sums, half);
        for (weights.of(y), weights.spans[y].first..) |weight, line| {
            for (sums, src.rgb[line * wide ..][0..wide]) |*sum, sample| sum.* +%= @as(i32, sample) *% weight;
        }
        for (rgb[y * wide ..][0..wide], sums) |*out, sum| out.* = toSample(sum);
    }
    return .{ .width = src.width, .height = height, .rgb = rgb };
}

const testing = std.testing;

/// A picture that has a different value nearly everywhere.
fn testPicture(width: u32, height: u32) !Picture {
    const rgb = try testing.allocator.alloc(u8, width * height * 3);
    for (rgb, 0..) |*sample, i| {
        const x = i / 3 % width;
        const y = i / 3 / width;
        sample.* = @truncate(x * 7 + y * 13 + i % 3 * 50 + x * y);
    }
    return .{ .width = width, .height = height, .rgb = rgb };
}

test "gridSize equals the reference implementation" {
    // Width, height, side of a patch, most tokens; width and height wanted.
    for ([_][6]u32{
        .{ 640, 480, 28, 1024, 644, 476 },
        .{ 4000, 3000, 28, 1024, 1008, 756 },
        .{ 3000, 4000, 28, 1024, 756, 1008 },
        .{ 1920, 1080, 28, 1024, 1176, 672 },
        .{ 896, 896, 28, 1024, 896, 896 },
        .{ 897, 896, 28, 1024, 896, 896 },
        // One and a half patches each way: between equals, the larger.
        .{ 42, 42, 28, 1024, 56, 56 },
        // Less than a patch, and hardly any tokens.
        .{ 1, 1, 28, 1024, 28, 28 },
        .{ 1920, 1080, 28, 1, 28, 28 },
        // Extreme shapes. The last one takes 1071 tokens.
        .{ 30, 5000, 28, 256, 28, 4984 },
        .{ 1, 20000, 28, 1024, 28, 20020 },
        .{ 20000, 1, 28, 1024, 20020, 28 },
        .{ 1, 30000, 28, 1024, 28, 29988 },
    }) |case| {
        errdefer std.debug.print("{any}\n", .{case});
        const got = gridSize(case[0], case[1], case[2], case[3]);
        try testing.expectEqual(case[4..6].*, [2]u32{ got.width, got.height });
    }
    // Nonsense must not lead to a size of 0 or a crash either.
    const most = std.math.maxInt(u32);
    for ([_]u32{ 0, 1, most }) |width| for ([_]u32{ 0, 1, most }) |height| for ([_]u32{ 0, 1, 28, most }) |patch| for ([_]u32{ 0, 1, most }) |tokens| {
        const got = gridSize(width, height, patch, tokens);
        try testing.expect(got.width > 0 and got.height > 0);
    };
}

test "resample equals Pillow" {
    for ([_]struct { from: [2]u32, to: [2]u32, crc: u32, filter: Filter = .lanczos }{
        .{ .from = .{ 37, 23 }, .to = .{ 11, 9 }, .crc = 0xa51f8df3 },
        .{ .from = .{ 37, 23 }, .to = .{ 80, 60 }, .crc = 0xc5776305 },
        .{ .from = .{ 37, 23 }, .to = .{ 37, 10 }, .crc = 0xa359e48b },
        .{ .from = .{ 37, 23 }, .to = .{ 10, 23 }, .crc = 0x203543d5 },
        .{ .from = .{ 37, 23 }, .to = .{ 37, 23 }, .crc = 0x4255acaf },
        .{ .from = .{ 37, 23 }, .to = .{ 1, 1 }, .crc = 0xe54d3674 },
        .{ .from = .{ 1, 1 }, .to = .{ 28, 28 }, .crc = 0x98be2c3d },
        // Over 100 times as high as wide: only here the columns come first.
        .{ .from = .{ 3, 400 }, .to = .{ 5, 7 }, .crc = 0xd2f5b41d },
        .{ .from = .{ 3, 400 }, .to = .{ 5, 900 }, .crc = 0x248518c8 },
        .{ .from = .{ 37, 23 }, .to = .{ 11, 9 }, .crc = 0x357673c6, .filter = .bicubic },
        .{ .from = .{ 37, 23 }, .to = .{ 80, 60 }, .crc = 0x599e38a6, .filter = .bicubic },
        .{ .from = .{ 37, 23 }, .to = .{ 37, 10 }, .crc = 0xc9872ab3, .filter = .bicubic },
        .{ .from = .{ 37, 23 }, .to = .{ 10, 23 }, .crc = 0x401e0dfc, .filter = .bicubic },
        .{ .from = .{ 37, 23 }, .to = .{ 1, 1 }, .crc = 0xe54d3674, .filter = .bicubic },
        .{ .from = .{ 1, 1 }, .to = .{ 32, 32 }, .crc = 0x3cd02e1e, .filter = .bicubic },
        .{ .from = .{ 3, 400 }, .to = .{ 5, 7 }, .crc = 0x778708f9, .filter = .bicubic },
        .{ .from = .{ 3, 400 }, .to = .{ 5, 900 }, .crc = 0x64789bf0, .filter = .bicubic },
    }) |case| {
        errdefer std.debug.print("{any} to {any}\n", .{ case.from, case.to });
        var src = try testPicture(case.from[0], case.from[1]);
        defer src.deinit(testing.allocator);
        var got = try resample(testing.allocator, src, case.to[0], case.to[1], case.filter);
        defer got.deinit(testing.allocator);
        try testing.expectEqual(case.to, [2]u32{ got.width, got.height });
        try testing.expectEqual(case.crc, std.hash.Crc32.hash(got.rgb));
    }
}

test "sizes that make no sense are refused" {
    var src = try testPicture(4, 3);
    defer src.deinit(testing.allocator);
    try testing.expectError(error.InvalidPictureSize, resample(testing.allocator, src, 0, 3, .lanczos));
    try testing.expectError(error.InvalidPictureSize, resample(testing.allocator, src, 4, 0, .lanczos));
    const most = std.math.maxInt(u32);
    for ([_][2]u32{ .{ 0, 0 }, .{ 0, 3 }, .{ 4, 4 }, .{ 4, 2 }, .{ most, most } }) |size| {
        const lying: Picture = .{ .width = size[0], .height = size[1], .rgb = src.rgb };
        try testing.expectError(error.InvalidPictureSize, resample(testing.allocator, lying, 2, 2, .bicubic));
    }
}

test "running out of memory" {
    var src = try testPicture(9, 7);
    defer src.deinit(testing.allocator);
    try testing.checkAllAllocationFailures(testing.allocator, struct {
        fn run(gpa: std.mem.Allocator, picture: Picture) !void {
            var got = try resample(gpa, picture, 5, 4, .lanczos);
            got.deinit(gpa);
        }
    }.run, .{src});
}
