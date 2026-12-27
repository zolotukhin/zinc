//! Decode JPEG files: baseline, extended sequential (8 bit) and progressive.
//! @section API Server
//!
//! The pixels equal those of libjpeg-turbo with its default settings, because
//! vision models are trained on pictures that went through it: its accurate
//! integer inverse DCT, triangle upsampling of colour stored at half the
//! resolution, and its 16-bit fixed-point colour conversion.
//!
//! A sequential file is turned into samples block by block. A progressive one
//! spreads every block over several scans, so its coefficients are collected
//! first. Either way there is one plane of samples per component in the end,
//! and the picture is put together from the planes row by row.
const std = @import("std");
const picture = @import("picture.zig");
const Picture = picture.Picture;
const DecodeError = picture.DecodeError;

/// The start-of-image marker and the first byte of the marker after it.
pub const signature = "\xff\xd8\xff";

/// How much work the scans of a progressive file may be, for every block of
/// the picture and counted in coefficients. A small file could ask for
/// thousands of scans over a large picture otherwise. Usual files need about
/// 500, and one that delivers every bit of a block in a scan of its own 2000.
const work_per_block = 2048;
/// What it costs to go to a block, measured in coefficients.
const block_visit = 40;

/// Decode a JPEG file.
/// @param gpa Allocator for the pixels and for the memory used meanwhile.
/// @param bytes The whole file, starting with `signature`.
/// @param limits The largest size to accept.
/// @returns A picture the caller owns, upright by its EXIF orientation.
pub fn decode(gpa: std.mem.Allocator, bytes: []const u8, limits: picture.Limits) DecodeError!Picture {
    if (!std.mem.startsWith(u8, bytes, signature)) return error.CorruptPicture;
    var decoder: Decoder = .{ .gpa = gpa, .bytes = bytes, .at = 2 };
    defer decoder.deinit();
    try decoder.readSegments(limits);
    try decoder.finishBlocks();
    return decoder.render();
}

/// Where the coefficients of a block, stored from low to high frequency, go
/// in its eight rows of eight.
const zigzag = [64]u6{
    0,  1,  8,  16, 9,  2,  3,  10, 17, 24, 32, 25, 18, 11, 4,  5,
    12, 19, 26, 33, 40, 48, 41, 34, 27, 20, 13, 6,  7,  14, 21, 28,
    35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51,
    58, 59, 52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63,
};

const Block = [64]i16;

/// One colour channel of the picture.
const Component = struct {
    id: u8,
    /// Blocks across and down in an MCU, the unit in which a scan of several
    /// components takes turns. The component with the most has full resolution.
    h: u32,
    v: u32,
    /// The quantization table the frame header names, and its content when the
    /// first scan of the component began: a later table is for later scans.
    quant_index: u8,
    quant: ?[64]u16 = null,

    /// Samples that belong to the picture, and the blocks that hold them.
    width: u32 = 0,
    height: u32 = 0,
    blocks_wide: u32 = 0,
    blocks_high: u32 = 0,
    /// Blocks in memory: MCUs reach over the right and lower edge.
    stride: usize = 0,
    rows: usize = 0,
    samples: []u8 = &.{},
    /// Only for progressive files.
    coefficients: []Block = &.{},

    /// The lowest bit the scans have delivered so far, for each coefficient.
    low_bit: [64]u8 = @splat(unseen),

    const unseen = 0xff;

    /// Turn the coefficients of a block into its samples.
    fn finish(self: *const Component, block: *const Block, quant: *const [64]u16, column: usize, row: usize) void {
        inverseDct(block, quant, self.samples[(row * self.stride * 8 + column) * 8 ..], self.stride * 8);
    }
};

const Decoder = struct {
    gpa: std.mem.Allocator,
    bytes: []const u8,
    /// The next unread byte.
    at: usize,

    quant_tables: [4]?[64]u16 = @splat(null),
    /// A table the file never defines has no codes: using it is an error.
    dc_tables: [4]Huffman = @splat(.{}),
    ac_tables: [4]Huffman = @splat(.{}),
    /// MCUs between restart markers, or 0.
    restart_interval: u32 = 0,
    jfif: bool = false,
    adobe_transform: ?u8 = null,
    /// 1 to 8, from the first EXIF segment that has one.
    orientation: ?u8 = null,

    /// The frame header. `count` is 0 until it was read.
    progressive: bool = false,
    width: u32 = 0,
    height: u32 = 0,
    count: usize = 0,
    components: [4]Component = undefined,
    h_max: u32 = 1,
    v_max: u32 = 1,
    /// What is left of the work the scans may be.
    work: u64 = 0,

    fn deinit(self: *Decoder) void {
        for (self.components[0..self.count]) |component| {
            self.gpa.free(component.samples);
            self.gpa.free(component.coefficients);
        }
    }

    /// Read the file up to its end, or until nothing is left to refine.
    fn readSegments(self: *Decoder, limits: picture.Limits) DecodeError!void {
        while (true) {
            const marker = self.nextMarker() orelse return error.CorruptPicture;
            switch (marker) {
                // Stray restart markers and TEM have no content.
                0x01, 0xd0...0xd7 => continue,
                // The end. A progressive file may leave out fine detail, but
                // every component needs a scan.
                0xd9 => {
                    if (self.count == 0) return error.CorruptPicture;
                    for (self.components[0..self.count]) |component| {
                        if (component.low_bit[0] == Component.unseen) return error.CorruptPicture;
                    }
                    return;
                },
                // A second start of image has no content either.
                0xd8 => return error.CorruptPicture,
                else => {},
            }
            const data = try self.segment();
            switch (marker) {
                0xc0, 0xc1, 0xc2 => try self.readFrame(data, marker == 0xc2, limits),
                // Lossless, hierarchical and arithmetic-coded frames, JPEG-LS.
                0xc3, 0xc5...0xcb, 0xcd...0xcf, 0xde, 0xdf, 0xf7 => return error.UnsupportedPictureVariant,
                0xc4 => try self.readHuffmanTables(data),
                0xdb => try self.readQuantTables(data),
                0xdd => {
                    if (data.len != 2) return error.CorruptPicture;
                    self.restart_interval = std.mem.readInt(u16, data[0..2], .big);
                },
                0xda => {
                    try self.readScan(data);
                    if (self.isComplete()) return;
                },
                0xe0 => self.jfif = self.jfif or (data.len >= 14 and std.mem.startsWith(u8, data, "JFIF\x00")),
                0xe1 => self.orientation = self.orientation orelse exifOrientation(data),
                0xee => if (data.len >= 12 and std.mem.startsWith(u8, data, "Adobe")) {
                    self.adobe_transform = data[11];
                },
                else => {},
            }
        }
    }

    /// Whether the last bit of every coefficient was delivered. The end marker
    /// may then be missing; without it, less than that is a file cut short.
    fn isComplete(self: *const Decoder) bool {
        for (self.components[0..self.count]) |component| {
            if (!std.mem.allEqual(u8, &component.low_bit, 0)) return false;
        }
        return true;
    }

    /// Go behind the next marker and return its code, or null at the end of
    /// the file. Bytes that belong to no segment are skipped, and a marker may
    /// have several 0xff bytes in front.
    fn nextMarker(self: *Decoder) ?u8 {
        while (std.mem.findScalarPos(u8, self.bytes, self.at, 0xff)) |start| {
            self.at = start + 1;
            while (self.at < self.bytes.len and self.bytes[self.at] == 0xff) self.at += 1;
            if (self.at == self.bytes.len) return null;
            self.at += 1;
            // 0xff 0x00 is a data byte of a scan, not a marker.
            if (self.bytes[self.at - 1] != 0) return self.bytes[self.at - 1];
        }
        return null;
    }

    /// The content of the segment that starts here, with its length in front.
    fn segment(self: *Decoder) error{CorruptPicture}![]const u8 {
        const rest = self.bytes[self.at..];
        if (rest.len < 2) return error.CorruptPicture;
        const len = std.mem.readInt(u16, rest[0..2], .big);
        if (len < 2 or len > rest.len) return error.CorruptPicture;
        self.at += len;
        return rest[2..len];
    }

    fn readFrame(self: *Decoder, data: []const u8, progressive: bool, limits: picture.Limits) DecodeError!void {
        if (self.count != 0 or data.len < 6) return error.CorruptPicture;
        if (data[0] != 8) return error.UnsupportedPictureVariant;
        const height: u32 = std.mem.readInt(u16, data[1..3], .big);
        const width: u32 = std.mem.readInt(u16, data[3..5], .big);
        const count = data[5];
        if (width == 0) return error.CorruptPicture;
        // A height of 0 promises the real one in a segment behind the first
        // scan. Hardly any encoder or decoder knows it.
        if (height == 0) return error.UnsupportedPictureVariant;
        if (count != 1 and count != 3 and count != 4) return error.UnsupportedPictureVariant;
        if (data.len != 6 + 3 * @as(usize, count)) return error.CorruptPicture;
        try limits.check(width, height);

        const components = self.components[0..count];
        for (components, 0..) |*component, i| {
            const spec = data[6 + 3 * i ..][0..3];
            const h = spec[1] >> 4;
            const v = spec[1] & 0xf;
            if (h < 1 or h > 4 or v < 1 or v > 4 or spec[2] > 3) return error.CorruptPicture;
            component.* = .{ .id = spec[0], .h = h, .v = v, .quant_index = spec[2] };
            self.h_max = @max(self.h_max, h);
            self.v_max = @max(self.v_max, v);
        }
        var needed: u64 = 0;
        var stored: u64 = 0;
        for (components) |*component| {
            component.width = @divCeil(width * component.h, self.h_max);
            component.height = @divCeil(height * component.v, self.v_max);
            component.blocks_wide = @divCeil(component.width, 8);
            component.blocks_high = @divCeil(component.height, 8);
            component.stride = @divCeil(width, 8 * self.h_max) * component.h;
            component.rows = @divCeil(height, 8 * self.v_max) * component.v;
            needed += @as(u64, component.blocks_wide) * component.blocks_high;
            stored += component.stride * component.rows;
        }
        // Every block takes at least one bit of the file. So a tiny file
        // cannot reserve memory for a huge picture.
        if (needed > @as(u64, self.bytes.len) * 8) return error.CorruptPicture;

        self.progressive = progressive;
        self.width = width;
        self.height = height;
        self.count = count;
        self.work = stored * work_per_block;
        for (components) |*component| {
            if (progressive) {
                component.coefficients = try self.gpa.alloc(Block, component.stride * component.rows);
                @memset(component.coefficients, @splat(0));
            } else {
                component.samples = try self.gpa.alloc(u8, component.stride * component.rows * 64);
            }
        }
    }

    fn readQuantTables(self: *Decoder, data: []const u8) error{CorruptPicture}!void {
        var rest = data;
        while (rest.len > 0) {
            const wide = rest[0] >> 4;
            const index = rest[0] & 0xf;
            const len = 64 * (@as(usize, wide) + 1);
            if (wide > 1 or index > 3 or rest.len < 1 + len) return error.CorruptPicture;
            var table: [64]u16 = undefined;
            for (zigzag, 0..) |position, k| {
                table[position] = if (wide == 0) rest[1 + k] else std.mem.readInt(u16, rest[1 + 2 * k ..][0..2], .big);
            }
            self.quant_tables[index] = table;
            rest = rest[1 + len ..];
        }
    }

    fn readHuffmanTables(self: *Decoder, data: []const u8) error{CorruptPicture}!void {
        var rest = data;
        while (rest.len > 0) {
            if (rest.len < 17) return error.CorruptPicture;
            const class = rest[0] >> 4;
            const index = rest[0] & 0xf;
            const counts = rest[1..17];
            var total: usize = 0;
            for (counts) |n| total += n;
            if (class > 1 or index > 3 or total > 256 or rest.len < 17 + total) return error.CorruptPicture;
            const symbols = rest[17..][0..total];
            // A DC symbol is a number of bits. Those of 8-bit files end at 11.
            if (class == 0) for (symbols) |symbol| if (symbol > 15) return error.CorruptPicture;
            const table = if (class == 0) &self.dc_tables[index] else &self.ac_tables[index];
            table.* = try .build(counts, symbols);
            rest = rest[17 + total ..];
        }
    }

    /// Read a scan header and the coded blocks behind it.
    fn readScan(self: *Decoder, data: []const u8) DecodeError!void {
        if (self.count == 0 or data.len < 1) return error.CorruptPicture;
        const count = data[0];
        if (count < 1 or count > self.count or data.len != 4 + 2 * @as(usize, count)) return error.CorruptPicture;
        var scan: Scan = .{ .count = count };
        if (self.progressive) try scan.setRange(data[data.len - 3 ..][0..3].*);

        var used: [4]bool = @splat(false);
        for (scan.parts[0..count], 0..) |*part, i| {
            const id = data[1 + 2 * i];
            const tables = data[2 + 2 * i];
            // Some files give several components the same name. They are then
            // meant in the order of the frame header.
            const index = for (self.components[0..self.count], used[0..self.count], 0..) |*component, taken, at| {
                if (component.id == id and !taken) break at;
            } else return error.CorruptPicture;
            used[index] = true;
            const component = &self.components[index];
            // Outside a progressive file, one scan delivers all of a component.
            if (!self.progressive and component.low_bit[0] != Component.unseen) return error.CorruptPicture;
            @memset(component.low_bit[scan.first .. @as(usize, scan.last) + 1], scan.low);
            if (component.quant == null) component.quant = self.quant_tables[component.quant_index];
            if (tables >> 4 > 3 or tables & 0xf > 3) return error.CorruptPicture;
            part.* = .{
                .component = component,
                .quant = if (component.quant) |*quant| quant else return error.CorruptPicture,
                .dc = &self.dc_tables[tables >> 4],
                .ac = &self.ac_tables[tables & 0xf],
            };
            const blocks: u64 = if (count == 1) @as(u64, component.blocks_wide) * component.blocks_high else component.stride * component.rows;
            const each = @as(u64, scan.last - scan.first) + 1 + block_visit;
            self.work = std.math.sub(u64, self.work, blocks * each) catch return error.CorruptPicture;
        }
        try self.readBlocks(&scan);
    }

    fn readBlocks(self: *Decoder, scan: *const Scan) error{CorruptPicture}!void {
        const parts = scan.parts[0..scan.count];
        // Alone in a scan, a component has only the blocks the picture needs,
        // one per MCU.
        const alone = parts.len == 1;
        const first = parts[0].component;
        const mcus_wide = if (alone) first.blocks_wide else first.stride / first.h;
        const mcus_high = if (alone) first.blocks_high else first.rows / first.v;

        var reader: ScanReader = .{ .bytes = self.bytes, .at = self.at };
        for (0..mcus_wide * mcus_high) |mcu| {
            if (self.restart_interval != 0 and mcu != 0 and mcu % self.restart_interval == 0) {
                // The markers are numbered from 0 to 7 in a circle. Behind one,
                // nothing depends on what was before.
                self.at = reader.at;
                const number: u8 = @intCast((mcu / self.restart_interval - 1) % 8);
                if (self.nextMarker() != 0xd0 + number) return error.CorruptPicture;
                reader = .{ .bytes = self.bytes, .at = self.at };
            }
            for (parts, 0..) |*part, i| {
                const wide = if (alone) 1 else part.component.h;
                const high = if (alone) 1 else part.component.v;
                for (0..high) |y| for (0..wide) |x| {
                    try reader.block(scan, part, &reader.dc[i], mcu % mcus_wide * wide + x, mcu / mcus_wide * high + y);
                };
            }
            if (reader.count < 0) return error.CorruptPicture;
        }
        self.at = reader.at;
    }

    /// Turn the coefficients of a progressive file into samples.
    fn finishBlocks(self: *Decoder) DecodeError!void {
        if (!self.progressive) return;
        for (self.components[0..self.count]) |*component| {
            component.samples = try self.gpa.alloc(u8, component.stride * component.rows * 64);
            const quant = if (component.quant) |*quant| quant else return error.CorruptPicture;
            for (0..component.blocks_high) |row| for (0..component.blocks_wide) |column| {
                component.finish(&component.coefficients[row * component.stride + column], quant, column, row);
            };
            // The next component needs memory for its samples, too.
            self.gpa.free(component.coefficients);
            component.coefficients = &.{};
        }
    }

    /// Put the picture together from the planes.
    fn render(self: *Decoder) DecodeError!Picture {
        const width: usize = self.width;
        const height: usize = self.height;
        const rgb = try self.gpa.alloc(u8, width * height * 3);
        errdefer self.gpa.free(rgb);
        // Room for a row of every component at full width, for one row of
        // pixels, and for the sums of two rows of samples. Doubling a row of
        // an odd width gives one sample more than needed.
        const memory = try self.gpa.alloc(u8, 4 * (width + 1) + 3 * width);
        defer self.gpa.free(memory);
        const sums = try self.gpa.alloc(u16, width);
        defer self.gpa.free(sums);
        const pixels = memory[4 * (width + 1) ..];

        const colours = self.colourModel();
        const orientation = self.orientation orelse 1;
        const target: Placement = .init(orientation, width, height);
        for (0..height) |y| {
            var rows: [4][]const u8 = @splat(&.{});
            for (rows[0..self.count], self.components[0..self.count], 0..) |*row, *component, i| {
                row.* = self.fullRow(component, y, memory[i * (width + 1) ..][0 .. width + 1], sums)[0..width];
            }
            if (orientation == 1) {
                toRgb(colours, rows, rgb[y * width * 3 ..][0 .. width * 3]);
            } else {
                toRgb(colours, rows, pixels);
                target.put(rgb, pixels, y);
            }
        }
        const turned = orientation > 4;
        return .{
            .width = if (turned) self.height else self.width,
            .height = if (turned) self.width else self.height,
            .rgb = rgb,
        };
    }

    /// What the components mean. The rules are libjpeg's.
    fn colourModel(self: *const Decoder) ColourModel {
        const c = &self.components;
        if (self.count == 1) return .grey;
        if (self.count == 4) return if ((self.adobe_transform orelse 0) == 0) .cmyk else .ycck;
        if (self.jfif) return .ycc;
        if (self.adobe_transform) |transform| return if (transform == 0) .rgb else .ycc;
        return if (c[0].id == 'R' and c[1].id == 'G' and c[2].id == 'B') .rgb else .ycc;
    }

    /// Row `y` of the picture in one component, stretched to its full width:
    /// a row of the plane itself, or one made in `buffer`.
    ///
    /// Samples at half the resolution are interpolated: three parts of the
    /// nearest and one part of the next nearest, across, down or both. Other
    /// ratios repeat samples, and so does libjpeg for rows of one or two
    /// samples. The rounding alternates so that it does not add up.
    fn fullRow(self: *const Decoder, component: *const Component, y: usize, buffer: []u8, sums: []u16) []const u8 {
        const stride = component.stride * 8;
        const line = y * component.v / self.v_max;
        const near = component.samples[line * stride ..][0..component.width];
        const half_wide = component.h * 2 == self.h_max;
        const half_high = component.v * 2 == self.v_max;
        if (component.h == self.h_max and component.v == self.v_max) return near;

        if (half_high and (component.h == self.h_max or (half_wide and near.len > 2))) {
            const other = if (y % 2 == 0) line -| 1 else @min(line + 1, component.height - 1);
            const far = component.samples[other * stride ..][0..component.width];
            for (sums[0..near.len], near, far) |*sum, n, f| sum.* = 3 * @as(u16, n) + f;
            if (half_wide) {
                stretch(u16, sums[0..near.len], buffer, 8, 7, 4);
            } else {
                const bias: u16 = if (y % 2 == 0) 1 else 2;
                for (buffer[0..near.len], sums[0..near.len]) |*out, sum| out.* = @truncate((sum + bias) >> 2);
            }
        } else if (component.v == self.v_max and half_wide and near.len > 2) {
            stretch(u8, near, buffer, 1, 2, 2);
        } else {
            for (buffer[0..self.width], 0..) |*out, x| out.* = near[x * component.h / self.h_max];
        }
        return buffer;
    }
};

/// Double a row by interpolation. The samples beyond its ends equal the last
/// ones.
fn stretch(comptime T: type, in: []const T, out: []u8, left_bias: u32, right_bias: u32, comptime shift: u5) void {
    for (in, 0..) |sample, i| {
        const near = 3 * @as(u32, sample);
        out[2 * i] = @truncate((near + in[i -| 1] + left_bias) >> shift);
        out[2 * i + 1] = @truncate((near + in[@min(i + 1, in.len - 1)] + right_bias) >> shift);
    }
}

/// What a scan delivers of its blocks. By default all there is.
const Scan = struct {
    parts: [4]Part = undefined,
    count: usize,
    kind: enum { sequential, first_dc, next_dc, first_ac, next_ac } = .sequential,
    /// The range of coefficients, in file order.
    first: u8 = 0,
    last: u8 = 63,
    /// The lowest bit of them that the scan contains.
    low: u8 = 0,

    const Part = struct { component: *Component, quant: *const [64]u16, dc: *const Huffman, ac: *const Huffman };

    /// In a progressive file, the first scan of a coefficient delivers its
    /// upper bits and every later one a single bit more. The DC coefficients
    /// have scans of their own; only those can contain several components.
    fn setRange(self: *Scan, header: [3]u8) error{CorruptPicture}!void {
        const high = header[2] >> 4;
        self.first = header[0];
        self.last = header[1];
        self.low = header[2] & 0xf;
        if (self.low > 13 or (high != 0 and self.low != high - 1)) return error.CorruptPicture;
        if (self.first == 0) {
            if (self.last != 0) return error.CorruptPicture;
            self.kind = if (high == 0) .first_dc else .next_dc;
        } else {
            if (self.last < self.first or self.last > 63 or self.count != 1) return error.CorruptPicture;
            self.kind = if (high == 0) .first_ac else .next_ac;
        }
    }
};

/// The codes of one Huffman table. Without any, every lookup fails.
const Huffman = struct {
    /// For the next `fast_bits` bits of a scan, the code they start with: its
    /// length times 256 plus its symbol, or 0 if it is longer than that.
    fast: [1 << fast_bits]u16 = @splat(0),
    /// For each length, the end of its codes when 16 bits are read. Codes are
    /// handed out in ascending order, so the first end above the bits read
    /// tells the length.
    ends: [17]u32 = @splat(0),
    /// What to add to a code of each length for the index of its symbol.
    offsets: [17]u32 = @splat(0),
    symbols: [256]u8 = @splat(0),

    const fast_bits = 9;

    fn build(counts: *const [16]u8, symbols: []const u8) error{CorruptPicture}!Huffman {
        var table: Huffman = .{};
        var code: u32 = 0;
        var index: u32 = 0;
        for (counts, 1..) |count, length| {
            table.offsets[length] = index -% code;
            if (code + count > @as(u32, 1) << @intCast(length)) return error.CorruptPicture;
            for (symbols[index..][0..count]) |symbol| {
                table.symbols[index] = symbol;
                if (length <= fast_bits) {
                    const free: u4 = @intCast(fast_bits - length);
                    @memset(table.fast[code << free ..][0 .. @as(usize, 1) << free], @intCast(length << 8 | symbol));
                }
                code += 1;
                index += 1;
            }
            table.ends[length] = code << @intCast(16 - length);
            code <<= 1;
        }
        return table;
    }
};

/// Reads the coded blocks of a scan. A restart marker resets all of it.
const ScanReader = struct {
    bytes: []const u8,
    /// The next byte to load. Never goes past a marker.
    at: usize,
    /// The bits loaded and not used yet, the next one highest; zeros follow.
    window: u64 = 0,
    /// How many there are. Behind the end of the scan the reader delivers
    /// zeros and this drops below 0, which `readBlocks` checks after each MCU.
    count: i32 = 0,
    /// The last DC value of each component, from which the next one differs.
    dc: [4]i32 = @splat(0),
    /// Blocks to come without further codes in an AC scan.
    end_run: u32 = 0,

    /// Read what the scan has of one block.
    fn block(self: *ScanReader, scan: *const Scan, part: *const Scan.Part, dc: *i32, column: usize, row: usize) error{CorruptPicture}!void {
        const component = part.component;
        const index = row * component.stride + column;
        switch (scan.kind) {
            .sequential => {
                var coefficients: Block = @splat(0);
                dc.* +%= self.signed(try self.symbol(part.dc));
                coefficients[0] = @truncate(dc.*);
                try self.allAc(part.ac, &coefficients);
                component.finish(&coefficients, part.quant, column, row);
            },
            .first_dc => {
                dc.* +%= self.signed(try self.symbol(part.dc));
                // A damaged file can make the sum too large for this. `<<` drops
                // the bits that leave the word, in checked builds as well.
                component.coefficients[index][0] = @truncate(dc.* << @intCast(scan.low));
            },
            .next_dc => component.coefficients[index][0] |= @as(i16, @intCast(self.take(1))) << @intCast(scan.low),
            .first_ac => try self.firstAc(scan, part.ac, &component.coefficients[index]),
            .next_ac => try self.nextAc(scan, part.ac, &component.coefficients[index]),
        }
    }

    /// Load bytes until there are more than 56 bits, or the data ends.
    fn refill(self: *ScanReader) void {
        // It ended before.
        if (self.count < 0) return;
        while (self.count <= 56) {
            if (self.at >= self.bytes.len) return;
            const byte = self.bytes[self.at];
            var after = self.at + 1;
            if (byte == 0xff) {
                // A 0 behind it makes it a data byte; else it is a marker.
                while (after < self.bytes.len and self.bytes[after] == 0xff) after += 1;
                self.at = after - 1;
                if (after == self.bytes.len or self.bytes[after] != 0) return;
                after += 1;
            }
            self.window |= @as(u64, byte) << @intCast(56 - self.count);
            self.count += 8;
            self.at = after;
        }
    }

    fn skip(self: *ScanReader, n: u5) void {
        self.window <<= n;
        self.count -= n;
    }

    /// Up to 16 bits as a number.
    fn take(self: *ScanReader, n: u5) u32 {
        if (self.count < n) self.refill();
        const value: u32 = @truncate(self.window >> 1 >> (63 - @as(u6, n)));
        self.skip(n);
        return value;
    }

    /// A number of `n` bits, at most 15, of which half the range is negative:
    /// a first bit of 0 means that 2^n - 1 is to be subtracted.
    fn signed(self: *ScanReader, n: u8) i32 {
        const size: u5 = @intCast(n & 0xf);
        const value: i32 = @intCast(self.take(size));
        return if (value < @as(i32, 1) << size >> 1) value + 1 - (@as(i32, 1) << size) else value;
    }

    /// The symbol of the next Huffman code. At least 16 bits stay loaded
    /// unless the data ends.
    fn symbol(self: *ScanReader, table: *const Huffman) error{CorruptPicture}!u8 {
        if (self.count < 32) self.refill();
        const next: u32 = @truncate(self.window >> 48);
        const entry = table.fast[next >> (16 - Huffman.fast_bits)];
        if (entry != 0) {
            self.skip(@intCast(entry >> 8));
            return @truncate(entry);
        }
        for (Huffman.fast_bits + 1..17) |length| {
            if (next < table.ends[length]) {
                self.skip(@intCast(length));
                return table.symbols[(next >> @intCast(16 - length)) +% table.offsets[length] & 0xff];
            }
        }
        return error.CorruptPicture;
    }

    /// All AC coefficients of a block in a sequential file.
    fn allAc(self: *ScanReader, table: *const Huffman, coefficients: *Block) error{CorruptPicture}!void {
        var k: u32 = 1;
        while (k < 64) : (k += 1) {
            // How many zeros come before the next coefficient, and its size.
            const code = try self.symbol(table);
            const size = code & 0xf;
            if (size == 0 and code != 0xf0) return;
            k += code >> 4;
            if (size == 0) continue;
            if (k > 63) return error.CorruptPicture;
            coefficients[zigzag[k]] = @truncate(self.signed(size));
        }
    }

    /// The upper bits of a range of coefficients. One code can end the range
    /// for this block and for many after it.
    fn firstAc(self: *ScanReader, scan: *const Scan, table: *const Huffman, coefficients: *Block) error{CorruptPicture}!void {
        if (self.end_run > 0) {
            self.end_run -= 1;
            return;
        }
        var k: u32 = scan.first;
        while (k <= scan.last) : (k += 1) {
            const code = try self.symbol(table);
            const run: u4 = @intCast(code >> 4);
            const size = code & 0xf;
            if (size == 0 and run != 15) {
                self.end_run = (@as(u32, 1) << run) - 1 + self.take(run);
                return;
            }
            k += run;
            if (size == 0) continue;
            if (k > scan.last) return error.CorruptPicture;
            coefficients[zigzag[k]] = @truncate(self.signed(size) << @intCast(scan.low));
        }
    }

    /// One more bit for a range of coefficients: a plain bit for each that is
    /// not zero so far, and codes for those that become so now.
    fn nextAc(self: *ScanReader, scan: *const Scan, table: *const Huffman, coefficients: *Block) error{CorruptPicture}!void {
        const bit = @as(i16, 1) << @intCast(scan.low);
        var k: u32 = scan.first;
        if (self.end_run == 0) {
            while (k <= scan.last) : (k += 1) {
                const code = try self.symbol(table);
                var run: u4 = @intCast(code >> 4);
                var value: i16 = 0;
                switch (code & 0xf) {
                    0 => if (run != 15) {
                        self.end_run = (@as(u32, 1) << run) + self.take(run);
                        break;
                    },
                    1 => value = if (self.take(1) == 1) bit else -bit,
                    else => return error.CorruptPicture,
                }
                // The run counts zeros only, and ends in front of another one.
                while (k <= scan.last) : (k += 1) {
                    const coefficient = &coefficients[zigzag[k]];
                    if (coefficient.* != 0) {
                        self.refine(coefficient, bit);
                    } else {
                        if (run == 0) break;
                        run -= 1;
                    }
                }
                if (value == 0) continue;
                if (k > scan.last) return error.CorruptPicture;
                coefficients[zigzag[k]] = value;
            }
        }
        if (self.end_run > 0) {
            while (k <= scan.last) : (k += 1) {
                const coefficient = &coefficients[zigzag[k]];
                if (coefficient.* != 0) self.refine(coefficient, bit);
            }
            self.end_run -= 1;
        }
    }

    fn refine(self: *ScanReader, coefficient: *i16, bit: i16) void {
        if (self.take(1) == 0 or coefficient.* & bit != 0) return;
        coefficient.* +%= if (coefficient.* > 0) bit else -bit;
    }
};

const Lanes = @Vector(8, i32);

/// Turn a block of coefficients into 8x8 samples, the first at `out[0]`.
///
/// This is the accurate integer transform of libjpeg (jidctint.c), whose
/// rounding decides about the exact result: all columns first, keeping two
/// more bits, then all rows. A hostile file can make the numbers overflow.
/// They wrap around then, and the samples are clamped in any case.
fn inverseDct(coefficients: *const Block, quant: *const [64]u16, out: []u8, stride: usize) void {
    var lines: [8]Lanes = undefined;
    for (&lines, 0..) |*line, i| {
        const values: @Vector(8, i16) = coefficients[i * 8 ..][0..8].*;
        const steps: @Vector(8, u16) = quant[i * 8 ..][0..8].*;
        line.* = @as(Lanes, values) *% @as(Lanes, steps);
    }
    inverse8(&lines, 13 - 2);
    transpose(&lines);
    inverse8(&lines, 13 + 2 + 3);
    transpose(&lines);
    for (lines, 0..) |line, i| {
        const centred = @min(@max(line, @as(Lanes, @splat(-128))), @as(Lanes, @splat(127)));
        out[i * stride ..][0..8].* = @as(@Vector(8, u8), @intCast(centred + @as(Lanes, @splat(128))));
    }
}

/// Eight inverse transforms of length 8, one per lane, scaled down by `shift`
/// bits. The factors are products of cosines with 13 fractional bits.
fn inverse8(x: *[8]Lanes, comptime shift: u5) void {
    const times = struct {
        fn times(a: Lanes, comptime factor: i32) Lanes {
            return a *% @as(Lanes, @splat(factor));
        }
    }.times;

    // The even coefficients.
    const turn = times(x[2] +% x[6], 4433);
    const low = turn -% times(x[6], 15137);
    const high = turn +% times(x[2], 6270);
    const sum = times(x[0] +% x[4], 1 << 13);
    const difference = times(x[0] -% x[4], 1 << 13);
    const even = [4]Lanes{ sum +% high, difference +% low, difference -% low, sum -% high };

    // The odd ones.
    const all = times(x[1] +% x[3] +% x[5] +% x[7], 9633);
    const a = times(x[1] +% x[7], -7373);
    const b = times(x[3] +% x[5], -20995);
    const c = times(x[3] +% x[7], -16069) +% all;
    const d = times(x[1] +% x[5], -3196) +% all;
    const odd = [4]Lanes{
        times(x[1], 12299) +% a +% d,
        times(x[3], 25172) +% b +% c,
        times(x[5], 16819) +% b +% d,
        times(x[7], 2446) +% a +% c,
    };

    const half: Lanes = @splat(1 << (shift - 1));
    inline for (0..4) |i| {
        x[i] = (even[i] +% odd[i] +% half) >> @splat(shift);
        x[7 - i] = (even[i] -% odd[i] +% half) >> @splat(shift);
    }
}

/// Swap rows and columns. Interleaving the first four rows with the last four
/// moves every index bit of a value up by one place; three times that, row and
/// column have changed places.
fn transpose(x: *[8]Lanes) void {
    for (0..3) |_| {
        var y: [8]Lanes = undefined;
        inline for (0..4) |i| {
            y[2 * i] = @shuffle(i32, x[i], x[i + 4], [8]i32{ 0, -1, 1, -2, 2, -3, 3, -4 });
            y[2 * i + 1] = @shuffle(i32, x[i], x[i + 4], [8]i32{ 4, -5, 5, -6, 6, -7, 7, -8 });
        }
        x.* = y;
    }
}

const ColourModel = enum { grey, rgb, ycc, cmyk, ycck };

/// Convert a row of samples per component into `out.len / 3` RGB pixels.
fn toRgb(model: ColourModel, rows: [4][]const u8, out: []u8) void {
    for (0..out.len / 3) |x| {
        const pixel = out[x * 3 ..][0..3];
        switch (model) {
            .grey => pixel.* = @splat(rows[0][x]),
            .rgb => pixel.* = .{ rows[0][x], rows[1][x], rows[2][x] },
            .ycc => pixel.* = fromYcc(rows[0][x], rows[1][x], rows[2][x]),
            .cmyk => pixel.* = fromInk(.{ 255 - rows[0][x], 255 - rows[1][x], 255 - rows[2][x] }, rows[3][x]),
            .ycck => pixel.* = fromInk(fromYcc(rows[0][x], rows[1][x], rows[2][x]), rows[3][x]),
        }
    }
}

/// The JFIF colour conversion with 16 fractional bits, as in jdcolor.c.
fn fromYcc(y: i32, cb: i32, cr: i32) [3]u8 {
    const half = 1 << 15;
    const blue = cb - 128;
    const red = cr - 128;
    return .{
        clamp(y + ((91881 * red + half) >> 16)),
        clamp(y + ((-22554 * blue - 46802 * red + half) >> 16)),
        clamp(y + ((116130 * blue + half) >> 16)),
    };
}

fn clamp(value: i32) u8 {
    return @intCast(@min(@max(value, 0), 255));
}

/// Print colours on white paper: `ink` is how much cyan, magenta and yellow
/// there is, `light` how much of the light the black ink leaves. Adobe stores
/// CMYK that way, as light instead of ink, and like Pillow we take every CMYK
/// file for one of Adobe's. The arithmetic is Pillow's, too.
fn fromInk(ink: [3]u8, light: u32) [3]u8 {
    var out: [3]u8 = undefined;
    for (&out, ink) |*o, amount| {
        const product = amount * light + 128;
        o.* = @truncate(light - ((product >> 8) + product >> 8));
    }
    return out;
}

/// Where the pixels of a photo go so that it stands upright. All steps count
/// pixels in the finished picture, which is as wide as the stored one is high
/// for the orientations from 5 on.
const Placement = struct {
    origin: isize,
    along_row: isize,
    along_column: isize,

    fn init(orientation: u8, stored_width: usize, stored_height: usize) Placement {
        const w: isize = @intCast(stored_width);
        const h: isize = @intCast(stored_height);
        return switch (orientation) {
            2 => .{ .origin = w - 1, .along_row = -1, .along_column = w },
            3 => .{ .origin = w * h - 1, .along_row = -1, .along_column = -w },
            4 => .{ .origin = w * (h - 1), .along_row = 1, .along_column = -w },
            5 => .{ .origin = 0, .along_row = h, .along_column = 1 },
            6 => .{ .origin = h - 1, .along_row = h, .along_column = -1 },
            7 => .{ .origin = w * h - 1, .along_row = -h, .along_column = -1 },
            8 => .{ .origin = h * (w - 1), .along_row = -h, .along_column = 1 },
            else => .{ .origin = 0, .along_row = 1, .along_column = w },
        };
    }

    fn put(self: Placement, rgb: []u8, pixels: []const u8, y: usize) void {
        var at = self.origin + self.along_column * @as(isize, @intCast(y));
        for (0..pixels.len / 3) |x| {
            rgb[@as(usize, @intCast(at)) * 3 ..][0..3].* = pixels[x * 3 ..][0..3].*;
            at += self.along_row;
        }
    }
};

/// The orientation tag (1 to 8) of an EXIF segment. Null if it has none, is
/// another kind of segment or is damaged: the picture is fine without it.
fn exifOrientation(data: []const u8) ?u8 {
    const tiff = std.mem.cutPrefix(u8, data, "Exif\x00\x00") orelse return null;
    if (tiff.len < 8) return null;
    const endian: std.builtin.Endian = if (std.mem.startsWith(u8, tiff, "II*\x00")) .little else if (std.mem.startsWith(u8, tiff, "MM\x00*")) .big else return null;
    const directory = std.mem.readInt(u32, tiff[4..8], endian);
    if (directory > tiff.len - 2) return null;
    const count = std.mem.readInt(u16, tiff[directory..][0..2], endian);
    var entries = std.mem.window(u8, tiff[directory + 2 ..], 12, 12);
    for (0..count) |_| {
        const entry = entries.next() orelse return null;
        if (entry.len < 12) return null;
        const tag = std.mem.readInt(u16, entry[0..2], endian);
        const kind = std.mem.readInt(u16, entry[2..4], endian);
        const values = std.mem.readInt(u32, entry[4..8], endian);
        if (tag != 0x0112 or kind != 3 or values != 1) continue;
        const orientation = std.mem.readInt(u16, entry[8..10], endian);
        return if (orientation >= 1 and orientation <= 8) @intCast(orientation) else null;
    }
    return null;
}

const testing = std.testing;

/// Small files from other encoders, with the checksum of the pixels that
/// Pillow (and so libjpeg-turbo) makes of each. The names say how many samples
/// of brightness there are for one of colour, across and down.
const Fixture = struct {
    file: []const u8,
    width: u32 = 23,
    height: u32 = 22,
    crc: u32,

    const grey_restarts: Fixture = .{ .file = @embedFile("testdata/grey_restarts.jpg"), .width = 33, .crc = 0x2aa4cb69 };
    const @"1x1": Fixture = .{ .file = @embedFile("testdata/1x1.jpg"), .crc = 0x115ddcfe };
    const @"2x1": Fixture = .{ .file = @embedFile("testdata/2x1.jpg"), .crc = 0xc4c862e6 };
    const @"2x2": Fixture = .{ .file = @embedFile("testdata/2x2.jpg"), .crc = 0x85c513d2 };
    const @"1x2": Fixture = .{ .file = @embedFile("testdata/1x2.jpg"), .crc = 0x330b1c83 };
    const @"4x1": Fixture = .{ .file = @embedFile("testdata/4x1.jpg"), .crc = 0xec804449 };
    /// The same picture as `2x2` in three scans, one per component.
    const separate: Fixture = .{ .file = @embedFile("testdata/2x2_separate.jpg"), .crc = @"2x2".crc };
    const progressive: Fixture = .{ .file = @embedFile("testdata/2x2_progressive.jpg"), .crc = @"2x2".crc };
    const progressive_restarts: Fixture = .{ .file = @embedFile("testdata/1x1_progressive_restarts.jpg"), .crc = @"1x1".crc };
    const rgb: Fixture = .{ .file = @embedFile("testdata/rgb.jpg"), .crc = 0xffe9f16d };
    const cmyk: Fixture = .{ .file = @embedFile("testdata/cmyk.jpg"), .crc = 0xca19b476 };

    const all = [_]Fixture{ grey_restarts, @"1x1", @"2x1", @"2x2", @"1x2", @"4x1", separate, progressive, progressive_restarts, rgb, cmyk };

    /// Decode a file that must show the fixture's picture.
    fn expect(self: Fixture, file: []const u8) !void {
        var got = try decode(testing.allocator, file, .{});
        defer got.deinit(testing.allocator);
        try testing.expectEqual([2]u32{ self.width, self.height }, [2]u32{ got.width, got.height });
        try testing.expectEqual(self.crc, std.hash.Crc32.hash(got.rgb));
    }

    /// The file with the first `old` replaced by `new`. In these files the
    /// first bytes that look like a marker are one.
    fn with(self: Fixture, arena: std.mem.Allocator, old: []const u8, new: []const u8) ![]const u8 {
        const at = std.mem.find(u8, self.file, old) orelse return error.TestUnexpectedResult;
        return std.mem.concat(arena, u8, &.{ self.file[0..at], new, self.file[at + old.len ..] });
    }
};

fn expectDecodeError(want: DecodeError, file: []const u8) !void {
    try testing.expectError(want, decode(testing.allocator, file, .{}));
}

test "every kind of file gives the pixels of the reference decoder" {
    for (Fixture.all, 0..) |fixture, i| {
        errdefer std.debug.print("fixture {d}\n", .{i});
        try fixture.expect(fixture.file);
    }
}

test "the same picture written differently" {
    var arena_state: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const plain: Fixture = .@"2x2";

    // Extended sequential, which 8-bit files hardly ever say they are.
    try plain.expect(try plain.with(arena, "\xff\xc0", "\xff\xc1"));
    // Fill bytes before a marker, also before the one that ends a scan.
    try plain.expect(try plain.with(arena, "\xff\xda", "\xff\xff\xff\xda"));
    try plain.expect(try plain.with(arena, "\xff\xd9", "\xff\xff\xff\xd9"));
    try Fixture.grey_restarts.expect(try Fixture.grey_restarts.with(arena, "\xff\xd3", "\xff\xff\xd3"));
    // Factors of a lone component, which has nothing to be finer than.
    try Fixture.grey_restarts.expect(try Fixture.grey_restarts.with(arena, "\x00\x21\x01\x01\x11\x00", "\x00\x21\x01\x01\x42\x00"));
    // No end marker, and something behind it.
    for ([_]Fixture{ plain, .separate, .progressive }) |fixture| {
        try fixture.expect(fixture.file[0 .. fixture.file.len - 2]);
        try fixture.expect(try std.mem.concat(arena, u8, &.{ fixture.file, fixture.file }));
    }

    // Without a word from Adobe, the names of the components tell RGB from
    // YCbCr. In a JFIF file it is YCbCr whatever their names, even if they are
    // all the same.
    try Fixture.rgb.expect(try Fixture.rgb.with(arena, "\xff\xee", "\xff\xfe"));
    for ([_]*const [3]u8{ "RGB", "abc", "aaa" }) |ids| {
        var renamed: Fixture = .@"1x1";
        const r, const g, const b = ids.*;
        renamed.file = try renamed.with(arena, "\x03\x01\x11\x00\x02\x11\x01\x03\x11\x01", &.{ 3, r, 0x11, 0, g, 0x11, 1, b, 0x11, 1 });
        renamed.file = try renamed.with(arena, "\x03\x01\x00\x02\x11\x03\x11", &.{ 3, r, 0, g, 0x11, b, 0x11 });
        try renamed.expect(renamed.file);
        if (r == 'a') try renamed.expect(try renamed.with(arena, "\xff\xe0", "\xff\xfe"));
    }
    // The same data as CMYK, and as YCbCr with black.
    const ycck: Fixture = .{ .file = Fixture.cmyk.file, .crc = 0x034350e3 };
    try ycck.expect(try ycck.with(arena, "Adobe\x00\x64\x00\x00\x00\x00\x00", "Adobe\x00\x64\x00\x00\x00\x00\x02"));
}

/// An EXIF segment that tells the orientation and nothing else.
fn testExif(endian: std.builtin.Endian, orientation: u16) [36]u8 {
    var segment: [36]u8 = @splat(0);
    segment[0..10].* = "\xff\xe1\x00\x22Exif\x00\x00".*;
    const tiff = segment[10..];
    tiff[0..2].* = if (endian == .big) "MM".* else "II".*;
    std.mem.writeInt(u16, tiff[2..4], 42, endian);
    // The directory starts at byte 8. It has one entry of one 16-bit value.
    std.mem.writeInt(u32, tiff[4..8], 8, endian);
    std.mem.writeInt(u16, tiff[8..10], 1, endian);
    std.mem.writeInt(u16, tiff[10..12], 0x0112, endian);
    std.mem.writeInt(u16, tiff[12..14], 3, endian);
    std.mem.writeInt(u32, tiff[14..18], 1, endian);
    std.mem.writeInt(u16, tiff[18..20], orientation, endian);
    return segment;
}

test "photos are turned upright" {
    var arena: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena.deinit();
    const fixture: Fixture = .@"2x1";
    var stored = try decode(testing.allocator, fixture.file, .{});
    defer stored.deinit(testing.allocator);
    for (1..9) |orientation| {
        errdefer std.debug.print("orientation {d}\n", .{orientation});
        const exif = testExif(if (orientation % 2 == 0) .little else .big, @intCast(orientation));
        var got = try decode(testing.allocator, try fixture.with(arena.allocator(), "\xff\xd8", "\xff\xd8" ++ exif), .{});
        defer got.deinit(testing.allocator);
        const w = stored.width;
        const h = stored.height;
        try testing.expectEqual(if (orientation < 5) [2]u32{ w, h } else [2]u32{ h, w }, [2]u32{ got.width, got.height });
        for (0..got.height) |y| for (0..got.width) |x| {
            // Where the standard says that this pixel is in the file.
            const column, const row = switch (orientation) {
                1 => .{ x, y },
                2 => .{ w - 1 - x, y },
                3 => .{ w - 1 - x, h - 1 - y },
                4 => .{ x, h - 1 - y },
                5 => .{ y, x },
                6 => .{ y, h - 1 - x },
                7 => .{ w - 1 - y, h - 1 - x },
                8 => .{ w - 1 - y, x },
                else => unreachable,
            };
            try testing.expectEqual(stored.rgb[(row * w + column) * 3 ..][0..3].*, got.rgb[(y * got.width + x) * 3 ..][0..3].*);
        };
    }
}

test "damaged EXIF data is ignored" {
    const good = testExif(.little, 6)[4..].*;
    try testing.expectEqual(6, exifOrientation(&good));
    try testing.expectEqual(null, exifOrientation(testExif(.little, 0)[4..]));
    try testing.expectEqual(null, exifOrientation(testExif(.big, 9)[4..]));
    // Cut off before the end of the entry.
    for (0..28) |len| try testing.expectEqual(null, exifOrientation(good[0..len]));
    // Another byte order, a directory outside the segment or without entries,
    // a value of 32 bits, two values.
    for ([_]struct { usize, u8 }{ .{ 6, 'X' }, .{ 10, 0xff }, .{ 13, 0xff }, .{ 14, 0 }, .{ 18, 4 }, .{ 20, 2 } }) |change| {
        var bad = good;
        bad[change[0]] = change[1];
        try testing.expectEqual(null, exifOrientation(&bad));
    }

    var arena: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena.deinit();
    const fixture: Fixture = .@"2x1";
    try fixture.expect(try fixture.with(arena.allocator(), "\xff\xd8", "\xff\xd8" ++ testExif(.little, 9)));
    try fixture.expect(try fixture.with(arena.allocator(), "\xff\xd8", "\xff\xd8\xff\xe1\x00\x0aExif\x00\x00II"));
}

test "kinds of files that are not supported" {
    var arena_state: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const fixture: Fixture = .@"2x2";
    // Lossless, hierarchical and arithmetic-coded ones, and JPEG-LS.
    for ([_]u8{ 0xc3, 0xc5, 0xc6, 0xc7, 0xc9, 0xca, 0xcb, 0xcd, 0xce, 0xcf, 0xde, 0xf7 }) |marker| {
        try expectDecodeError(error.UnsupportedPictureVariant, try fixture.with(arena, "\xff\xc0", &.{ 0xff, marker }));
    }
    const frame = "\xff\xc0\x00\x11\x08\x00\x16\x00\x17\x03";
    // 12 bits per sample, a height that comes later, two components.
    try expectDecodeError(error.UnsupportedPictureVariant, try fixture.with(arena, frame, "\xff\xc1\x00\x11\x0c\x00\x16\x00\x17\x03"));
    try expectDecodeError(error.UnsupportedPictureVariant, try fixture.with(arena, frame, "\xff\xc0\x00\x11\x08\x00\x00\x00\x17\x03"));
    try expectDecodeError(error.UnsupportedPictureVariant, try fixture.with(arena, frame, "\xff\xc0\x00\x11\x08\x00\x16\x00\x17\x02"));
}

test "damaged files are refused" {
    // Cut off anywhere before the end marker.
    for ([_]Fixture{ .@"2x2", .separate, .progressive }) |fixture| {
        for (0..fixture.file.len - 2) |len| try expectDecodeError(error.CorruptPicture, fixture.file[0..len]);
    }

    var arena_state: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const fixture: Fixture = .@"2x2";
    const sampling = "\x03\x01\x22\x00\x02\x11\x01\x03\x11\x01";
    const scan = "\xff\xda\x00\x0c\x03\x01\x00\x02\x11\x03\x11\x00\x3f\x00";
    const no_codes: [16]u8 = @splat(0);
    for ([_]struct { []const u8, []const u8 }{
        // Tables that are missing, because they became comments.
        .{ "\xff\xc4", "\xff\xfe" },
        .{ "\xff\xdb", "\xff\xfe" },
        // Huffman tables of a class, with a number and of a length that
        // cannot be.
        .{ "\xff\xc4", "\xff\xc4\x00\x13\x20" ++ no_codes ++ "\xff\xc4" },
        .{ "\xff\xc4", "\xff\xc4\x00\x13\x04" ++ no_codes ++ "\xff\xc4" },
        .{ "\xff\xc4", "\xff\xc4\x00\x12\x00" ++ no_codes[1..] ++ "\xff\xc4" },
        // No frame, two frames, two files in one.
        .{ "\xff\xc0", "\xff\xfe" },
        .{ "\xff\xda", "\xff\xc0\x00\x0b\x08\x00\x16\x00\x17\x01\x01\x11\x00\xff\xda" },
        .{ "\xff\xda", "\xff\xd8\xff\xda" },
        // Factors of 0 and of more than 4, a table that cannot exist.
        .{ sampling, "\x03\x01\x02\x00\x02\x11\x01\x03\x11\x01" },
        .{ sampling, "\x03\x01\x25\x00\x02\x11\x01\x03\x11\x01" },
        .{ sampling, "\x03\x01\x22\x04\x02\x11\x01\x03\x11\x01" },
        // Scans of an unknown component, of one twice, of one that is missing,
        // and with tables that cannot exist.
        .{ scan, "\xff\xda\x00\x0c\x03\x01\x00\x02\x11\x04\x11\x00\x3f\x00" },
        .{ scan, "\xff\xda\x00\x0c\x03\x01\x00\x02\x11\x02\x11\x00\x3f\x00" },
        .{ scan, "\xff\xda\x00\x0a\x02\x01\x00\x02\x11\x00\x3f\x00" },
        .{ scan, "\xff\xda\x00\x0c\x03\x01\x40\x02\x11\x03\x11\x00\x3f\x00" },
        .{ scan, "\xff\xda\x00\x0c\x03\x01\x04\x02\x11\x03\x11\x00\x3f\x00" },
        // A scan without any data.
        .{ scan, scan ++ "\xff\xd9" },
    }, 0..) |change, i| {
        errdefer std.debug.print("change {d}\n", .{i});
        try expectDecodeError(error.CorruptPicture, try fixture.with(arena, change[0], change[1]));
    }
    // Restart markers in the wrong order.
    try expectDecodeError(error.CorruptPicture, try Fixture.grey_restarts.with(arena, "\xff\xd3", "\xff\xd4"));
    // The first scan of a sequential file a second time.
    const separate: Fixture = .separate;
    const first = std.mem.find(u8, separate.file, "\xff\xda").?;
    const end = std.mem.findPos(u8, separate.file, first, "\xff\xc4").?;
    try expectDecodeError(error.CorruptPicture, try separate.with(arena, "\xff\xda", try std.mem.concat(arena, u8, &.{ separate.file[first..end], "\xff\xda" })));
    // The end marker comes, but one component has not been there.
    const last = std.mem.findLast(u8, separate.file, "\xff\xda").?;
    try expectDecodeError(error.CorruptPicture, try std.mem.concat(arena, u8, &.{ separate.file[0..last], "\xff\xd9" }));
}

test "a progressive file may end without its last details" {
    const file = Fixture.progressive.file;
    const last = std.mem.findLast(u8, file, "\xff\xda").?;
    const coarse = try std.mem.concat(testing.allocator, u8, &.{ file[0..last], "\xff\xd9" });
    defer testing.allocator.free(coarse);
    var got = try decode(testing.allocator, coarse, .{});
    defer got.deinit(testing.allocator);
    // Without the end marker, it was cut off.
    try expectDecodeError(error.CorruptPicture, file[0..last]);
}

test "Huffman codes of every length" {
    // One code of each length: 0, 10, 110 and so on.
    const symbols = "abcdefghijklmnop";
    const table: Huffman = try .build(&@splat(1), symbols);
    for (symbols, 1..) |symbol, length| {
        const ones = ~(@as(u64, std.math.maxInt(u64)) >> @intCast(length - 1));
        var reader: ScanReader = .{ .bytes = "", .at = 0, .window = ones, .count = 16 };
        try testing.expectEqual(symbol, try reader.symbol(&table));
        try testing.expectEqual(16 - @as(i32, @intCast(length)), reader.count);
    }
    // Ones only are no code of this table.
    var reader: ScanReader = .{ .bytes = "", .at = 0, .window = std.math.maxInt(u64), .count = 16 };
    try testing.expectError(error.CorruptPicture, reader.symbol(&table));

    // More codes than there can be of a length.
    var counts: [16]u8 = @splat(0);
    counts[0] = 3;
    try testing.expectError(error.CorruptPicture, Huffman.build(&counts, "abc"));
    counts = .{ 1, 1, 3 } ++ @as([13]u8, @splat(0));
    try testing.expectError(error.CorruptPicture, Huffman.build(&counts, "abcde"));
}

test "random damage does no harm" {
    var prng: std.Random.DefaultPrng = .init(1);
    const random = prng.random();
    var decoded: usize = 0;
    for (Fixture.all) |fixture| for (0..200) |_| {
        const file = try testing.allocator.dupe(u8, fixture.file);
        defer testing.allocator.free(file);
        for (0..random.uintAtMost(usize, 3)) |_| file[random.uintLessThan(usize, file.len)] = random.int(u8);
        // A size that was hit may be a large one. It must not cost much here.
        var got = decode(testing.allocator, file, .{ .max_pixels = 1 << 16 }) catch continue;
        got.deinit(testing.allocator);
        decoded += 1;
    };
    try testing.expect(decoded > 500);
}

test "a progressive file cannot ask for endless work" {
    var arena_state: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    // Repeating the scan with the upper bits of a few coefficients changes
    // nothing, so nothing is wrong with the file but its length.
    const fixture: Fixture = .progressive;
    const dc = std.mem.find(u8, fixture.file, "\xff\xda").?;
    const table = std.mem.findPos(u8, fixture.file, dc, "\xff\xc4").?;
    const first = std.mem.findPos(u8, fixture.file, table, "\xff\xda").?;
    const end = std.mem.findPos(u8, fixture.file, first, "\xff\xc4").?;
    for ([_]usize{ 10, 1000 }) |times| {
        var file: std.ArrayList(u8) = .empty;
        try file.appendSlice(arena, fixture.file[0..first]);
        for (0..times) |_| try file.appendSlice(arena, fixture.file[first..end]);
        try file.appendSlice(arena, fixture.file[end..]);
        if (times == 10) try fixture.expect(file.items) else try expectDecodeError(error.CorruptPicture, file.items);
    }
}

test "the header is judged before memory is reserved for the picture" {
    const fixture: Fixture = .@"2x2";
    try testing.expectError(error.PictureTooLarge, decode(testing.failing_allocator, fixture.file, .{ .max_side = 22 }));
    try testing.expectError(error.PictureTooLarge, decode(testing.failing_allocator, fixture.file, .{ .max_pixels = 23 * 22 - 1 }));
    // Within the limits, but these few bytes cannot be so many blocks.
    var arena: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena.deinit();
    const huge = try fixture.with(arena.allocator(), "\x08\x00\x16\x00\x17\x03", "\x08\x1f\x40\x1f\x40\x03");
    try testing.expectError(error.CorruptPicture, decode(testing.failing_allocator, huge, .{}));
}

test "running out of memory" {
    for ([_]Fixture{ .@"2x2", .progressive }) |fixture| {
        try testing.checkAllAllocationFailures(testing.allocator, struct {
            fn run(gpa: std.mem.Allocator, file: []const u8) !void {
                var got = try decode(gpa, file, .{});
                got.deinit(gpa);
            }
        }.run, .{fixture.file});
    }
}
