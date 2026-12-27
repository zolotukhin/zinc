//! Which LM-head rows an MTP draft scores. Drafts normally score only the
//! first `rows` token ids: BPE ids run roughly from frequent to rare, so the
//! prefix covers English and code at a fraction of the head's weight traffic.
//! Text in other scripts (Chinese, Japanese, Korean, Cyrillic) lies largely
//! outside that prefix, where a restricted draft can never propose the right
//! token. A request whose prompt or output is mostly outside switches to the
//! complete head for its remaining drafts. The target verifies every draft
//! against the full vocabulary either way, so only speed depends on this.
const std = @import("std");

/// At least 1/8 of the counted tokens outside the prefix selects the full head.
const outside_fraction_denominator: u32 = 8;
/// Generated tokens observed before the output alone can select the full head.
const min_generated: u32 = 16;

pub const DraftVocab = struct {
    /// Restricted draft rows: token ids [0, rows).
    rows: u32,
    /// Complete vocabulary size.
    vocab: u32,
    /// Per-token control/user-defined/unknown flags (empty: no token types).
    /// These ids sit at the end of Qwen vocabularies; chat templates use them in
    /// every prompt, so counting them would switch ordinary English chats.
    special: []const bool = &.{},
    /// False disables the switch (ZINC_MTP_DRAFT_FALLBACK=0).
    fallback: bool = true,
    full: bool = false,
    generated: u32 = 0,
    generated_outside: u32 = 0,

    /// Start a request. The prompt alone can select the full head.
    pub fn begin(self: *DraftVocab, prompt: []const u32) void {
        self.full = false;
        self.generated = 0;
        self.generated_outside = 0;
        if (!self.restricted() or !self.fallback) return;
        var counted: u32 = 0;
        var outside: u32 = 0;
        for (prompt) |id| self.count(id, &counted, &outside);
        self.full = mostlyOutside(counted, outside);
    }

    /// Record tokens committed to the output. After `min_generated` of them
    /// the output can select the full head; the choice then holds for the rest
    /// of the request.
    pub fn observe(self: *DraftVocab, committed: []const u32) void {
        if (self.full or !self.restricted() or !self.fallback) return;
        for (committed) |id| self.count(id, &self.generated, &self.generated_outside);
        if (self.generated >= min_generated) self.full = mostlyOutside(self.generated, self.generated_outside);
    }

    /// Rows the next draft scores.
    pub fn draftRows(self: *const DraftVocab) u32 {
        return if (self.full or !self.restricted()) self.vocab else self.rows;
    }

    fn restricted(self: *const DraftVocab) bool {
        return self.rows > 0 and self.rows < self.vocab;
    }

    fn count(self: *const DraftVocab, id: u32, counted: *u32, outside: *u32) void {
        if (id >= self.vocab or id < self.special.len and self.special[id]) return; // no word, but a picture's token
        counted.* += 1;
        if (id >= self.rows) outside.* += 1;
    }
};

fn mostlyOutside(counted: u32, outside: u32) bool {
    return counted > 0 and @as(u64, outside) * outside_fraction_denominator >= counted;
}

fn testVocab(special: []const bool) DraftVocab {
    return .{ .rows = 100, .vocab = 1000, .special = special };
}

test "English prompts keep the restricted head; template tokens do not count" {
    var special: [1000]bool = @splat(false);
    for (990..1000) |i| special[i] = true;
    var v = testVocab(&special);
    // 6 template tokens (all outside the prefix) around 10 frequent tokens.
    v.begin(&.{ 990, 991, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 992, 993, 994, 995 });
    try std.testing.expect(!v.full);
    try std.testing.expectEqual(@as(u32, 100), v.draftRows());
}

test "the same prompt with template tokens counted would switch" {
    var v = testVocab(&.{});
    v.begin(&.{ 990, 991, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 992, 993, 994, 995 });
    try std.testing.expect(v.full);
}

test "a prompt with an eighth of its text outside selects the full head" {
    var special: [1000]bool = @splat(false);
    var v = testVocab(&special);
    var prompt: [16]u32 = undefined;
    for (&prompt, 0..) |*id, i| id.* = @intCast(i);
    prompt[0] = 500;
    v.begin(&prompt);
    try std.testing.expect(!v.full); // 1 of 16
    prompt[1] = 600;
    v.begin(&prompt);
    try std.testing.expect(v.full); // 2 of 16
    try std.testing.expectEqual(@as(u32, 1000), v.draftRows());
}

test "output outside the prefix switches after 16 tokens and stays switched" {
    var special: [1000]bool = @splat(false);
    var v = testVocab(&special);
    v.begin(&.{ 1, 2, 3, 4 });
    try std.testing.expect(!v.full);
    v.observe(&.{ 500, 501, 502, 503, 504, 505, 506, 507 });
    try std.testing.expect(!v.full); // only 8 generated so far
    v.observe(&.{ 1, 2, 3, 4, 5, 6, 7, 8 });
    try std.testing.expect(v.full); // 8 of 16 outside
    const ones: [200]u32 = @splat(1);
    v.observe(&ones);
    try std.testing.expect(v.full);
    // A new request starts restricted again.
    v.begin(&.{ 1, 2, 3, 4 });
    try std.testing.expect(!v.full);
    try std.testing.expectEqual(@as(u32, 0), v.generated);
}

test "mostly frequent output keeps the restricted head" {
    var special: [1000]bool = @splat(false);
    var v = testVocab(&special);
    v.begin(&.{ 1, 2, 3 });
    v.observe(&.{ 500, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20 });
    try std.testing.expect(!v.full); // 1 of 21
}

test "disabled fallback and unrestricted heads never switch" {
    var special: [1000]bool = @splat(false);
    var off = testVocab(&special);
    off.fallback = false;
    off.begin(&.{ 500, 600, 700 });
    try std.testing.expect(!off.full);
    try std.testing.expectEqual(@as(u32, 100), off.draftRows());

    var whole: DraftVocab = .{ .rows = 1000, .vocab = 1000 };
    whole.begin(&.{ 500, 600, 700 });
    try std.testing.expectEqual(@as(u32, 1000), whole.draftRows());
    var zero: DraftVocab = .{ .rows = 0, .vocab = 1000 };
    try std.testing.expectEqual(@as(u32, 1000), zero.draftRows());
}

test "an empty or all-special prompt keeps the restricted head" {
    var special: [1000]bool = @splat(true);
    var v = testVocab(&special);
    v.begin(&.{});
    try std.testing.expect(!v.full);
    v.begin(&.{ 990, 991, 992 });
    try std.testing.expect(!v.full);
}
