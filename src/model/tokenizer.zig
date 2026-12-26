//! Native BPE tokenizer that reads vocabulary and merge rules from GGUF metadata.
//! @section Tokenization
//! Implements byte-pair encoding directly in Zig using the tokenizer tables
//! embedded in GGUF model files, eliminating external tokenizer dependencies.
const std = @import("std");
const host_io = @import("host_io");
const gguf = @import("gguf.zig");
const tool_format_mod = @import("../server/tool_format.zig");

const log = std.log.scoped(.tokenizer);
const unicode_classes = @import("unicode_classes.zig");

/// Pretokenizer names the reference implementation maps to its `llama3`
/// regex, with ignore_merges set.
const llama3_pre_names = [_][]const u8{ "llama3", "llama-v3", "llama-bpe", "falcon3", "falcon-h1", "pixtral", "midm-2.0", "lfm2", "jina-v5-nano" };

fn isLlama3PreName(name: []const u8) bool {
    for (llama3_pre_names) |candidate| {
        if (std.mem.eql(u8, name, candidate)) return true;
    }
    return false;
}

fn isQwen35LikeName(name: []const u8) bool {
    return std.mem.eql(u8, name, "qwen35") or
        std.mem.eql(u8, name, "qwen4") or
        std.mem.eql(u8, name, "qwen3_5") or
        std.mem.eql(u8, name, "qwen3_5_text") or
        std.mem.eql(u8, name, "qwen36") or
        std.mem.eql(u8, name, "qwen3_6") or
        std.mem.eql(u8, name, "qwen3_6_text");
}

fn resolveSpecialTokenId(declared_id: ?u32, token_to_id: *const std.StringHashMap(u32), token: []const u8) ?u32 {
    return declared_id orelse token_to_id.get(token);
}

/// A native BPE tokenizer backed by vocabulary and merge tables from GGUF metadata.
/// Token texts the reference implementation treats as end-of-generation.
const end_of_generation_token_texts = [_][]const u8{
    "<|eot_id|>",                                      "<|im_end|>", "<|end|>",    "<|return|>",
    "<|call|>",                                        "<|flush|>",  "<|calls|>",  "<end_of_turn>",
    "<|endoftext|>",                                   "</s>",       "<|eom_id|>", "<EOT>",
    "_<EOT>",                                          "[EOT]",      "[EOS]",      "<|end_of_text|>",
    "<end_of_utterance>",                              "<eos>",      "<turn|>",    "<|tool_response>",
    "<\u{FF5C}end\u{2581}of\u{2581}sentence\u{FF5C}>", "[e~[",
};

fn appendUniqueId(list: *std.ArrayList(u32), allocator: std.mem.Allocator, id: u32) !void {
    for (list.items) |existing| {
        if (existing == id) return;
    }
    try list.append(allocator, id);
}

fn removeId(list: *std.ArrayList(u32), id: u32) void {
    var i: usize = 0;
    while (i < list.items.len) {
        if (list.items[i] == id) {
            _ = list.swapRemove(i);
        } else {
            i += 1;
        }
    }
}

/// Build the end-of-generation id set the way the reference implementation
/// does: every vocabulary token whose text is a known end marker, plus the
/// declared EOS and EOT ids; `<|end|>` is dropped when `<|return|>` and
/// `<|call|>` (or `<|calls|>` and `<|flush|>`) exist, because there it only
/// closes a message, and `</s>` is dropped when `<|tool_response>` exists.
fn buildEndOfGenerationIds(
    allocator: std.mem.Allocator,
    token_to_id: *const std.StringHashMap(u32),
    eos_id: u32,
    eot_id: ?u32,
) ![]u32 {
    var ids: std.ArrayList(u32) = .empty;
    errdefer ids.deinit(allocator);
    for (end_of_generation_token_texts) |text| {
        if (token_to_id.get(text)) |id| try appendUniqueId(&ids, allocator, id);
    }
    try appendUniqueId(&ids, allocator, eos_id);
    if (eot_id) |id| try appendUniqueId(&ids, allocator, id);

    if (token_to_id.get("<|end|>")) |end_id| {
        const has_call = token_to_id.contains("<|call|>") or token_to_id.contains("<|calls|>");
        if ((token_to_id.contains("<|return|>") and has_call) or (has_call and token_to_id.contains("<|flush|>"))) {
            removeId(&ids, end_id);
        }
    }
    if (token_to_id.contains("<|tool_response>")) {
        if (token_to_id.get("</s>")) |s_id| removeId(&ids, s_id);
    }
    return ids.toOwnedSlice(allocator);
}

pub const Tokenizer = struct {
    /// Vocabulary: token ID → token bytes
    vocab: []const []const u8,
    /// Reverse map: token bytes → token ID
    token_to_id: std.StringHashMap(u32),
    /// BPE merge rules ordered by priority (lower index = higher priority)
    merges: []const Merge,
    /// Special token IDs
    bos_id: ?u32,
    eos_id: u32,
    /// End-of-turn token id (`tokenizer.ggml.eot_token_id`), when declared.
    /// ATEM (Muse Glimmer) chats terminate turns with `<|eot|>`, which is
    /// distinct from the EOS `<|endoftext|>`-style id.
    eot_id: ?u32 = null,
    /// Whether prompts should be prefixed with BOS automatically.
    prepend_bos: bool,
    /// Whether prompt construction should append EOS.
    add_eos_token: bool = false,
    /// Token scores (used for SentencePiece-style merge priority)
    scores: ?[]const f32,
    /// Chat template string from GGUF metadata, or null
    chat_template: ?[]const u8 = null,
    /// Byte-level BPE pretokenizer style for GPT-2/Qwen-family vocabularies.
    pretokenizer: Pretokenizer = .legacy,
    /// Look a whole pretokenized chunk up in the vocabulary before merging
    /// (the reference implementation's `ignore_merges`), as Qwen4 and Inkling 2 vocabularies expect.
    ignore_merges: bool = false,
    /// SentencePiece (`llama` model) vocabularies prefix a space to each text
    /// fragment that starts the input or follows a special token, as the
    /// reference does unless `tokenizer.ggml.add_space_prefix` is false.
    add_space_prefix: bool = false,
    /// Per-token flag from `tokenizer.ggml.token_type`: true for control,
    /// user-defined and unknown tokens, the only ones the reference tokenizer
    /// matches as special markers. Null when the GGUF has no token types.
    special_token_mask: ?[]bool = null,
    /// End-of-generation token ids, built like the reference implementation's
    /// EOG set: known end tokens by text plus the declared EOS/EOT ids.
    eog_ids: []const u32 = &.{},
    eog_ids_owned: bool = false,
    /// Precomputed "first second" → rank lookup used by applyMerges. Built
    /// once at init so each BPE encode (many per prompt) doesn't rebuild a
    /// 151k-entry hashmap — doing that per call cost multi-minute latency on
    /// the second chat request because cumulative GPA allocator pressure
    /// made each rebuild orders of magnitude slower than the first.
    merge_ranks: std.StringHashMap(u32) = undefined,
    /// Whether merge_ranks has been populated (false for test constructors
    /// that don't go through initFromGGUF).
    merge_ranks_ready: bool = false,
    /// Allocator for owned resources.
    allocator: std.mem.Allocator,

    const Merge = struct {
        first: []const u8,
        second: []const u8,
        rank: u32,
    };

    const Pretokenizer = enum {
        legacy,
        gpt2_ascii,
        gpt2,
        gemma4_bpe,
        /// Reference `gpt-4o`/`llama4` pretokenizer regex (GPT-OSS/Muse Glimmer). Differs from
        /// gpt2_ascii in newline-absorbing punctuation runs, 3-digit caps,
        /// symbol-prefixed words, suffix contractions, and case splitting.
        llama4,
        inkling2,
        /// Reference `qwen35` pretokenizer regex (Qwen 3.5/3.6/3.8): symbol-
        /// prefixed letter-or-mark runs, single digits, newline-absorbing
        /// symbol runs, grouped newline whitespace, Unicode classes.
        qwen35,
        /// Reference `qwen2` pretokenizer regex: as qwen35 but combining marks
        /// are symbols rather than part of letter runs.
        qwen2,
        /// Reference `llama3` pretokenizer regex (Llama 3 `llama-bpe` and its
        /// aliases): the qwen2 regex with runs of up to three numbers.
        llama3,
    };

    /// Read `tokenizer.ggml.token_type` into a per-token flag: true for
    /// unknown (2), control (3) and user-defined (4) tokens.
    /// @param gf Parsed GGUF file.
    /// @param vocab_size Expected entry count; a differently sized array is ignored.
    /// @param allocator Owns the returned mask.
    /// @returns The mask, or null when the GGUF has no usable token types.
    pub fn specialTokenMask(gf: *const gguf.GGUFFile, vocab_size: usize, allocator: std.mem.Allocator) !?[]bool {
        const types_val = gf.metadata.get("tokenizer.ggml.token_type") orelse return null;
        const a = switch (types_val) {
            .array => |a| a,
            else => return null,
        };
        if (a.len != vocab_size) return null;
        const mask = try allocator.alloc(bool, a.len);
        for (a, 0..) |v, i| {
            const t: i64 = switch (v) {
                .int32 => |x| x,
                .uint32 => |x| x,
                .int8 => |x| x,
                .uint8 => |x| x,
                else => 1,
            };
            mask[i] = t == 2 or t == 3 or t == 4;
        }
        return mask;
    }

    /// Initialize a Tokenizer from an open GGUF file.
    /// Reads `tokenizer.ggml.tokens`, `tokenizer.ggml.merges`, token scores, and
    /// special token IDs (BOS, EOS, add-BOS flag) from GGUF metadata.  Also builds
    /// the `merge_ranks` lookup table so that subsequent `encode` calls are fast.
    /// @param gf Parsed GGUF file whose metadata contains the tokenizer tables.
    /// @param allocator Used for all owned heap allocations; pass to `deinit` to free.
    /// @returns An initialized Tokenizer, or an error if required metadata is absent.
    pub fn initFromGGUF(gf: *const gguf.GGUFFile, allocator: std.mem.Allocator) !Tokenizer {
        // Read vocabulary tokens
        const tokens_val = gf.metadata.get("tokenizer.ggml.tokens") orelse {
            return error.NoTokenizerVocab;
        };
        const tokens_array = switch (tokens_val) {
            .array => |a| a,
            else => return error.NoTokenizerVocab,
        };

        const vocab_size = tokens_array.len;
        log.debug("Tokenizer: {d} tokens", .{vocab_size});

        // Build vocab table and reverse map
        const vocab = try allocator.alloc([]const u8, vocab_size);
        errdefer allocator.free(vocab);

        var token_to_id = std.StringHashMap(u32).init(allocator);
        errdefer token_to_id.deinit();

        try token_to_id.ensureTotalCapacity(@intCast(vocab_size));

        for (tokens_array, 0..) |tok_val, i| {
            const tok_str = switch (tok_val) {
                .string => |s| s,
                else => "",
            };
            vocab[i] = tok_str;
            token_to_id.putAssumeCapacity(tok_str, @intCast(i));
        }

        // Read token scores if available (SentencePiece models use scores for merge priority)
        var scores: ?[]const f32 = null;
        if (gf.metadata.get("tokenizer.ggml.scores")) |scores_val| {
            switch (scores_val) {
                .array => |a| {
                    const s = try allocator.alloc(f32, a.len);
                    for (a, 0..) |v, i| {
                        s[i] = switch (v) {
                            .float32 => |f| f,
                            else => 0.0,
                        };
                    }
                    scores = s;
                },
                else => {},
            }
        }

        // Read BPE merges if available
        var merges_list: std.ArrayListAligned(Merge, null) = .empty;
        errdefer merges_list.deinit(allocator);

        const special_token_mask = try specialTokenMask(gf, vocab_size, allocator);
        errdefer if (special_token_mask) |m| allocator.free(m);

        if (gf.metadata.get("tokenizer.ggml.merges")) |merges_val| {
            switch (merges_val) {
                .array => |a| {
                    try merges_list.ensureTotalCapacity(allocator, a.len);
                    for (a, 0..) |merge_val, rank| {
                        const merge_str = switch (merge_val) {
                            .string => |s| s,
                            else => continue,
                        };
                        // Merges are "tokenA tokenB" separated by first space
                        if (std.mem.indexOfScalar(u8, merge_str, ' ')) |sep| {
                            merges_list.appendAssumeCapacity(.{
                                .first = merge_str[0..sep],
                                .second = merge_str[sep + 1 ..],
                                .rank = @intCast(rank),
                            });
                        }
                    }
                    log.debug("Tokenizer: {d} BPE merges", .{merges_list.items.len});
                },
                else => {},
            }
        }

        // Read special token IDs.
        const bos_id = gf.getU32("tokenizer.ggml.bos_token_id");
        const eos_id = gf.getU32("tokenizer.ggml.eos_token_id") orelse 2;
        // Some ATEM GGUFs carry <|eot|> in the vocabulary but omit the
        // optional eot_token_id metadata field. Resolve it from the reverse
        // vocabulary in that case so generation still stops after one turn.
        const eot_id = resolveSpecialTokenId(
            gf.getU32("tokenizer.ggml.eot_token_id"),
            &token_to_id,
            "<|eot|>",
        );
        const model_type = gf.getString("tokenizer.ggml.model") orelse "unknown";
        const architecture = gf.getString("general.architecture") orelse "";
        const pre_name = gf.getString("tokenizer.ggml.pre") orelse "";
        const prepend_bos = gf.getBool("tokenizer.ggml.add_bos_token") orelse blk: {
            // Default: prepend BOS when a BOS token ID is defined.
            // Llama 3 uses GPT2 tokenizer format but requires BOS (128000).
            // Qwen3/3.5 explicitly omit BOS metadata — do NOT prepend.
            // GPT-OSS defines a BOS token but the reference implementation does not prepend it for prompts.
            if (std.mem.eql(u8, architecture, "gpt-oss")) break :blk false;
            if (isQwen35LikeName(architecture) or isQwen35LikeName(pre_name)) break :blk false;
            break :blk bos_id != null;
        };
        const add_eos_token = gf.getBool("tokenizer.ggml.add_eos_token") orelse false;
        const add_space_prefix = std.mem.eql(u8, model_type, "llama") and
            (gf.getBool("tokenizer.ggml.add_space_prefix") orelse true);
        if (bos_id) |id| {
            log.debug("Tokenizer type: {s} | BOS: {d} | prepend_bos={} | EOS: {d} | add_eos={}", .{
                model_type,
                id,
                prepend_bos,
                eos_id,
                add_eos_token,
            });
        } else {
            log.debug("Tokenizer type: {s} | BOS: none | prepend_bos={} | EOS: {d} | add_eos={}", .{
                model_type,
                prepend_bos,
                eos_id,
                add_eos_token,
            });
        }

        const chat_template = gf.getString("tokenizer.chat_template");
        if (chat_template) |tmpl| log.debug("Chat template: {d} chars", .{tmpl.len});
        const pretokenizer: Pretokenizer = if (std.mem.eql(u8, model_type, "gemma4") or std.mem.eql(u8, pre_name, "gemma4"))
            .gemma4_bpe
        else if (std.mem.eql(u8, pre_name, "inkling2"))
            .inkling2
        else if ((std.mem.eql(u8, pre_name, "llama4") or std.mem.eql(u8, pre_name, "gpt-4o")) and merges_list.items.len > 0)
            .llama4
        else if (scores == null and merges_list.items.len > 0 and isQwen35LikeName(pre_name))
            .qwen35
        else if (scores == null and merges_list.items.len > 0 and std.mem.eql(u8, pre_name, "qwen2"))
            .qwen2
        else if (scores == null and merges_list.items.len > 0 and isLlama3PreName(pre_name))
            .llama3
        else if (scores == null and merges_list.items.len > 0 and std.mem.eql(u8, pre_name, "gpt-2"))
            .gpt2
        else if (scores == null and merges_list.items.len > 0 and
            (std.mem.eql(u8, model_type, "gpt2") or
                std.mem.eql(u8, pre_name, "qwen2") or
                isQwen35LikeName(pre_name)))
            .gpt2_ascii
        else
            .legacy;

        const merges_owned = try merges_list.toOwnedSlice(allocator);

        // Precompute "first second" → rank lookup. Populating this at init
        // is O(n) once, vs O(n) every BPE encode call. With ~150k merges
        // and ~10 BPE chunks per chat prompt, the cached path saves ~1.5M
        // key allocations per chat — which matters because repeated per-call
        // rebuilds made each chat after the first hang for minutes.
        var merge_ranks = std.StringHashMap(u32).init(allocator);
        errdefer {
            var it_rank = merge_ranks.iterator();
            while (it_rank.next()) |entry| allocator.free(@constCast(entry.key_ptr.*));
            merge_ranks.deinit();
        }
        try merge_ranks.ensureTotalCapacity(@intCast(merges_owned.len));
        var key_buf: std.ArrayList(u8) = .empty;
        defer key_buf.deinit(allocator);
        for (merges_owned) |merge| {
            key_buf.clearRetainingCapacity();
            try key_buf.appendSlice(allocator, merge.first);
            try key_buf.append(allocator, ' ');
            try key_buf.appendSlice(allocator, merge.second);
            const key_copy = try allocator.dupe(u8, key_buf.items);
            try merge_ranks.put(key_copy, merge.rank);
        }

        const eog_ids = try buildEndOfGenerationIds(allocator, &token_to_id, eos_id, eot_id);

        var tokenizer = Tokenizer{
            .vocab = vocab,
            .token_to_id = token_to_id,
            .merges = merges_owned,
            .scores = scores,
            .bos_id = bos_id,
            .eos_id = eos_id,
            .eot_id = eot_id,
            // Gemma 4 always starts with BOS, whatever add_bos_token says
            // (the reference tokenizer overrides it too; upstream PR 21500).
            .prepend_bos = prepend_bos or (pretokenizer == .gemma4_bpe and bos_id != null),
            .add_eos_token = add_eos_token,
            .chat_template = chat_template,
            .pretokenizer = pretokenizer,
            .ignore_merges = pretokenizer == .inkling2 or pretokenizer == .llama3 or std.mem.eql(u8, pre_name, "qwen4"),
            .add_space_prefix = add_space_prefix,
            .special_token_mask = special_token_mask,
            .eog_ids = eog_ids,
            .eog_ids_owned = true,
            .merge_ranks = merge_ranks,
            .merge_ranks_ready = true,
            .allocator = allocator,
        };
        tokenizer.normalizeSpecialTokenTypes();
        return tokenizer;
    }

    /// GPT-2 byte-to-unicode mapping. Maps each raw byte to a Unicode character.
    /// Printable ASCII (33-126, 161-172, 174-255) maps to itself.
    /// Non-printable bytes (0-32, 127-160, 173) map to U+0100+ range.
    /// This is how GPT-2/Qwen tokenizers represent raw bytes in the vocabulary.
    fn gpt2ByteToUnicode(byte: u8) [4]u8 {
        // Build the codepoint for this byte
        const cp: u21 = switch (byte) {
            // Printable ranges that map to themselves
            '!'...'~', 0xA1...0xAC, 0xAE...0xFF => byte,
            // Non-printable: shift to U+0100+ range
            else => @as(u21, 256) + @as(u21, switch (byte) {
                0...0x20 => byte, // 0-32 → U+0100..U+0120
                0x7F...0xA0 => byte - 0x7F + 33, // 127-160 → U+0121..U+0141
                0xAD => 33 + 34, // 173 → U+0143
                else => byte,
            }),
        };
        // Encode as UTF-8
        var buf: [4]u8 = .{ 0, 0, 0, 0 };
        if (cp < 0x80) {
            buf[0] = @intCast(cp);
            return buf;
        } else if (cp < 0x800) {
            buf[0] = @intCast(0xC0 | (cp >> 6));
            buf[1] = @intCast(0x80 | (cp & 0x3F));
            return buf;
        } else {
            buf[0] = @intCast(0xE0 | (cp >> 12));
            buf[1] = @intCast(0x80 | ((cp >> 6) & 0x3F));
            buf[2] = @intCast(0x80 | (cp & 0x3F));
            return buf;
        }
    }

    fn utf8SequenceLength(byte0: u8) usize {
        if (byte0 < 0x80) return 1;
        if ((byte0 & 0xE0) == 0xC0) return 2;
        if ((byte0 & 0xF0) == 0xE0) return 3;
        if ((byte0 & 0xF8) == 0xF0) return 4;
        return 1;
    }

    /// Encode UTF-8 text into a token ID slice using the tokenizer's own allocator.
    /// Callers must free the returned slice with `freeEncoded`, not an arbitrary request allocator.
    fn encodeChunk(self: *const Tokenizer, text: []const u8) ![]u32 {
        if (text.len == 0) return try self.allocator.alloc(u32, 0);

        // Start with GPT-2 byte-level encoding: each raw byte maps to a Unicode char
        var symbols: std.ArrayList([]const u8) = .empty;
        defer symbols.deinit(self.allocator);
        try symbols.ensureTotalCapacity(self.allocator, text.len);

        // All initial symbols live through the merge pass. Store their bytes
        // together instead of allocating and freeing each character separately.
        // A normalized space needs three bytes; every other initial symbol
        // needs at most three bytes per input byte.
        const initial_capacity = std.math.mul(usize, text.len, 3) catch return error.OutOfMemory;
        const initial_bytes = try self.allocator.alloc(u8, initial_capacity);
        defer self.allocator.free(initial_bytes);
        var initial_end: usize = 0;

        var owned_symbols: std.ArrayList([]u8) = .empty;
        defer {
            for (owned_symbols.items) |sym| self.allocator.free(sym);
            owned_symbols.deinit(self.allocator);
        }

        // SentencePiece and Gemma4 BPE use raw UTF-8 symbols with spaces normalized to ▁.
        // GPT-2/Qwen use byte-level Unicode remapping.
        const use_spm_style_bpe = self.scores != null or self.pretokenizer == .gemma4_bpe;
        if (use_spm_style_bpe) {
            var pos: usize = 0;
            while (pos < text.len) {
                if (text[pos] == ' ') {
                    const copy = initial_bytes[initial_end..][0..3];
                    initial_end += 3;
                    copy[0] = 0xE2;
                    copy[1] = 0x96;
                    copy[2] = 0x81;
                    symbols.appendAssumeCapacity(copy);
                    pos += 1;
                    continue;
                }

                const seq_len = @min(utf8SequenceLength(text[pos]), text.len - pos);
                const copy = initial_bytes[initial_end..][0..seq_len];
                initial_end += seq_len;
                @memcpy(copy, text[pos .. pos + seq_len]);
                symbols.appendAssumeCapacity(copy);
                pos += seq_len;
            }
        } else {
            for (text) |byte| {
                const unicode_char = gpt2ByteToUnicode(byte);
                const len: usize = if (unicode_char[0] < 0x80) 1 else if (unicode_char[0] < 0xE0) 2 else 3;
                const copy = initial_bytes[initial_end..][0..len];
                initial_end += len;
                @memcpy(copy, unicode_char[0..len]);
                symbols.appendAssumeCapacity(copy);
            }
        }

        if (self.ignore_merges) {
            if (self.token_to_id.get(initial_bytes[0..initial_end])) |id|
                return self.allocator.dupe(u32, &.{id});
        }

        // Gemma4 is BPE over raw UTF-8 with spaces normalized to ▁ (the GGUF
        // also carries token scores). Merge by rank like the reference
        // tokenizer: merging by score splits common words (" refrigerator"
        // became " ref" + "riger" + "ator").
        if (self.merges.len > 0) {
            // GPT-2/tiktoken-style merge ranks.
            try self.applyMerges(&symbols);
        } else if (self.scores != null) {
            // SentencePiece-style scored piece merges.
            try self.applySentencePieceMerges(&symbols, &owned_symbols);
        }

        // Convert symbol strings to token IDs
        var tokens: std.ArrayList(u32) = .empty;
        errdefer tokens.deinit(self.allocator);

        for (symbols.items) |sym| {
            if (self.token_to_id.get(sym)) |id| {
                try tokens.append(self.allocator, id);
            } else {
                // Fall back to byte-level tokens for unknown sequences
                for (sym) |byte| {
                    const byte_token = self.findByteToken(byte);
                    try tokens.append(self.allocator, byte_token);
                }
            }
        }

        return try tokens.toOwnedSlice(self.allocator);
    }

    fn isAsciiLetter(byte: u8) bool {
        return (byte >= 'a' and byte <= 'z') or (byte >= 'A' and byte <= 'Z');
    }

    fn isAsciiDigit(byte: u8) bool {
        return byte >= '0' and byte <= '9';
    }

    fn isAsciiSpace(byte: u8) bool {
        return byte == ' ' or byte == '\t' or byte == '\n' or byte == '\r';
    }

    const contractions = [_][]const u8{ "'re", "'ve", "'ll", "'s", "'t", "'m", "'d" };

    fn matchAsciiContraction(text: []const u8, start: usize) usize {
        if (start >= text.len or text[start] != '\'') return 0;
        const rest = text[start..];
        for (contractions) |candidate| {
            if (rest.len >= candidate.len and std.ascii.eqlIgnoreCase(rest[0..candidate.len], candidate)) {
                return candidate.len;
            }
        }
        return 0;
    }

    fn isAsciiUpper(byte: u8) bool {
        return byte >= 'A' and byte <= 'Z';
    }

    fn isAsciiLower(byte: u8) bool {
        return byte >= 'a' and byte <= 'z';
    }

    /// Reference GPT-4o/Llama4 regex, using the same Unicode letter classes
    /// as the reference executable expression: upper = letter outside a-z,
    /// lower = letter outside A-Z. Non-ASCII letters can belong to both.
    fn nextLlama4PretokenChunk(text: []const u8, pos: *usize) []const u8 {
        if (pos.* >= text.len) return text[text.len..text.len];
        const start = pos.*;
        const first = qwenDecode(text, start);
        const after_first = start + first.len;
        const Classes = struct {
            fn upper(cp: u32) bool {
                return qwenIsLetter(cp) and !(cp >= 'a' and cp <= 'z');
            }
            fn lower(cp: u32) bool {
                return qwenIsLetter(cp) and !(cp >= 'A' and cp <= 'Z');
            }
            fn symbol(cp: u32) bool {
                return !qwenIsSpace(cp) and !qwenIsLetter(cp) and !qwenIsNumber(cp);
            }
        };

        // Optional single non-newline, non-letter, non-number prefix, then
        // upper*lower+ | upper+lower*, followed by a contraction suffix.
        const has_prefix = !qwenIsLetter(first.cp) and !qwenIsNumber(first.cp) and
            first.cp != '\r' and first.cp != '\n' and after_first < text.len and
            qwenIsLetter(qwenDecode(text, after_first).cp);
        if (qwenIsLetter(first.cp) or has_prefix) {
            var i = if (has_prefix) after_first else start;
            var last_lower_end: ?usize = null;
            while (i < text.len) {
                const cp = qwenDecode(text, i);
                if (!Classes.upper(cp.cp)) break;
                i += cp.len;
                if (Classes.lower(cp.cp)) last_lower_end = i;
            }
            const upper_end = i;
            while (i < text.len) {
                const cp = qwenDecode(text, i);
                if (!Classes.lower(cp.cp)) break;
                i += cp.len;
            }
            if (i == upper_end) {
                // The first alternative takes priority. Backtrack the greedy
                // upper run to its last lower-compatible code point, if any.
                i = last_lower_end orelse upper_end;
            }
            i += matchAsciiContraction(text, i);
            pos.* = i;
            return text[start..i];
        }

        // Unicode numbers, at most three code points per chunk.
        if (qwenIsNumber(first.cp)) {
            var i = start;
            var count: usize = 0;
            while (i < text.len and count < 3) : (count += 1) {
                const cp = qwenDecode(text, i);
                if (!qwenIsNumber(cp.cp)) break;
                i += cp.len;
            }
            pos.* = i;
            return text[start..i];
        }

        // Optional ASCII space, punctuation/symbols, trailing newlines/slashes.
        if (Classes.symbol(first.cp) or (first.cp == ' ' and after_first < text.len and
            Classes.symbol(qwenDecode(text, after_first).cp)))
        {
            var i = if (first.cp == ' ') after_first else start;
            while (i < text.len) {
                const cp = qwenDecode(text, i);
                if (!Classes.symbol(cp.cp)) break;
                i += cp.len;
            }
            while (i < text.len and (text[i] == '\r' or text[i] == '\n' or text[i] == '/')) : (i += 1) {}
            pos.* = i;
            return text[start..i];
        }

        // Whitespace through the last newline; otherwise leave one complete
        // whitespace code point for the next word, unless at end of text.
        var i = start;
        var last_space_start = start;
        var last_newline_end: ?usize = null;
        while (i < text.len) {
            const cp = qwenDecode(text, i);
            if (!qwenIsSpace(cp.cp)) break;
            last_space_start = i;
            i += cp.len;
            if (cp.cp == '\r' or cp.cp == '\n') last_newline_end = i;
        }
        pos.* = last_newline_end orelse
            (if (i == text.len or last_space_start == start) i else last_space_start);
        return text[start..pos.*];
    }

    fn nextAsciiPretokenChunk(text: []const u8, pos: *usize) []const u8 {
        if (pos.* >= text.len) return text[text.len..text.len];

        const start = pos.*;
        var i = start;

        const const_len = matchAsciiContraction(text, start);
        if (const_len > 0) {
            pos.* = start + const_len;
            return text[start..pos.*];
        }

        if (text[i] == ' ') {
            if (i + 1 < text.len and isAsciiLetter(text[i + 1])) {
                i += 2;
                while (i < text.len and isAsciiLetter(text[i])) : (i += 1) {}
                pos.* = i;
                return text[start..i];
            }
            if (i + 1 < text.len and isAsciiDigit(text[i + 1])) {
                i += 2;
                while (i < text.len and isAsciiDigit(text[i])) : (i += 1) {}
                pos.* = i;
                return text[start..i];
            }
            if (i + 1 < text.len and !isAsciiSpace(text[i + 1]) and !isAsciiLetter(text[i + 1]) and !isAsciiDigit(text[i + 1])) {
                i += 2;
                while (i < text.len and !isAsciiSpace(text[i]) and !isAsciiLetter(text[i]) and !isAsciiDigit(text[i])) : (i += 1) {}
                pos.* = i;
                return text[start..i];
            }
            i += 1;
            while (i < text.len and isAsciiSpace(text[i])) : (i += 1) {}
            pos.* = i;
            return text[start..i];
        }

        if (isAsciiLetter(text[i])) {
            i += 1;
            while (i < text.len and isAsciiLetter(text[i])) : (i += 1) {}
            pos.* = i;
            return text[start..i];
        }

        if (isAsciiDigit(text[i])) {
            i += 1;
            while (i < text.len and isAsciiDigit(text[i])) : (i += 1) {}
            pos.* = i;
            return text[start..i];
        }

        if (isAsciiSpace(text[i])) {
            i += 1;
            while (i < text.len and isAsciiSpace(text[i])) : (i += 1) {}
            pos.* = i;
            return text[start..i];
        }

        i += 1;
        while (i < text.len and !isAsciiSpace(text[i]) and !isAsciiLetter(text[i]) and !isAsciiDigit(text[i])) : (i += 1) {}
        pos.* = i;
        return text[start..i];
    }

    /// A code point decoded for the Qwen pretokenizer and its UTF-8 length.
    /// Invalid or truncated sequences decode as a one-byte `qwen_invalid_cp`,
    /// which has no letter, mark, number or space class.
    const QwenCp = struct { cp: u32, len: usize };
    const qwen_invalid_cp: u32 = 0xFFFF_FFFF;

    fn qwenDecode(text: []const u8, i: usize) QwenCp {
        const b0 = text[i];
        if (b0 < 0x80) return .{ .cp = b0, .len = 1 };
        const n = std.unicode.utf8ByteSequenceLength(b0) catch return .{ .cp = qwen_invalid_cp, .len = 1 };
        if (i + n > text.len) return .{ .cp = qwen_invalid_cp, .len = 1 };
        const cp = std.unicode.utf8Decode(text[i .. i + n]) catch return .{ .cp = qwen_invalid_cp, .len = 1 };
        return .{ .cp = cp, .len = n };
    }

    fn qwenIsSpace(cp: u32) bool {
        if (cp < 0x80) return cp == ' ' or (cp >= 0x09 and cp <= 0x0D);
        return cp != qwen_invalid_cp and unicode_classes.isSpace(cp);
    }

    fn qwenIsLetter(cp: u32) bool {
        if (cp < 0x80) return (cp >= 'a' and cp <= 'z') or (cp >= 'A' and cp <= 'Z');
        return cp != qwen_invalid_cp and unicode_classes.isLetter(cp);
    }

    fn qwenIsNumber(cp: u32) bool {
        if (cp < 0x80) return cp >= '0' and cp <= '9';
        return cp != qwen_invalid_cp and unicode_classes.isNumber(cp);
    }

    const Gpt2Class = enum { letter, number, symbol, space };

    fn gpt2Class(cp: u32) Gpt2Class {
        if (qwenIsLetter(cp)) return .letter;
        if (qwenIsNumber(cp)) return .number;
        if (qwenIsSpace(cp)) return .space;
        return .symbol;
    }

    /// GPT-2 matches lowercase contractions first, then a single optional ASCII
    /// space followed by a run of Unicode letters, numbers or symbols.
    fn nextGpt2PretokenChunk(text: []const u8, pos: *usize) []const u8 {
        const start = pos.*;
        if (start >= text.len) return text[text.len..];
        if (text[start] == '\'') {
            for (contractions) |candidate| {
                if (std.mem.startsWith(u8, text[start..], candidate)) {
                    pos.* += candidate.len;
                    return text[start..pos.*];
                }
            }
        }

        var first = qwenDecode(text, start);
        var end = start + first.len;
        if (first.cp == ' ' and end < text.len) {
            const next = qwenDecode(text, end);
            if (!qwenIsSpace(next.cp)) {
                first = next;
                end += next.len;
            }
        }
        const class = gpt2Class(first.cp);
        var last = start;
        while (end < text.len) {
            const next = qwenDecode(text, end);
            if (gpt2Class(next.cp) != class) break;
            last = end;
            end += next.len;
        }
        // \s+(?!\S) backtracks one whole code point before non-whitespace.
        pos.* = if (class == .space and end < text.len and last > start) last else end;
        return text[start..pos.*];
    }

    fn qwenIsMark(cp: u32) bool {
        return cp >= 0x80 and cp != qwen_invalid_cp and unicode_classes.isMark(cp);
    }

    fn qwenIsWord(cp: u32, marks_in_words: bool) bool {
        return qwenIsLetter(cp) or (marks_in_words and qwenIsMark(cp));
    }

    fn qwenIsSymbol(cp: u32, marks_in_words: bool) bool {
        return !qwenIsSpace(cp) and !qwenIsLetter(cp) and !qwenIsNumber(cp) and
            !(marks_in_words and qwenIsMark(cp));
    }

    /// Qwen-family pretokenizer, matching the reference regex alternative by
    /// alternative (first match at `pos` wins):
    ///   (?i:'s|'t|'re|'ve|'m|'ll|'d) | [^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+ | \p{N} |
    ///    ?[^\s\p{L}\p{M}\p{N}]+[\r\n]* | \s*[\r\n]+ | \s+(?!\S) | \s+
    /// `marks_in_words` selects qwen35 (marks join letter runs); qwen2 matches
    /// letters alone and treats marks as symbols.
    fn nextQwenPretokenChunk(text: []const u8, pos: *usize, marks_in_words: bool) []const u8 {
        if (pos.* >= text.len) return text[text.len..text.len];
        const start = pos.*;

        const contraction = matchAsciiContraction(text, start);
        if (contraction > 0) {
            pos.* = start + contraction;
            return text[start..pos.*];
        }

        const c0 = qwenDecode(text, start);
        const after0 = start + c0.len;

        // [^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+
        const word_start: ?usize = if (qwenIsWord(c0.cp, marks_in_words))
            start
        else if (c0.cp != '\r' and c0.cp != '\n' and !qwenIsNumber(c0.cp) and after0 < text.len and
            qwenIsWord(qwenDecode(text, after0).cp, marks_in_words))
            after0
        else
            null;
        if (word_start) |ws| {
            var i = ws;
            while (i < text.len) {
                const c = qwenDecode(text, i);
                if (!qwenIsWord(c.cp, marks_in_words)) break;
                i += c.len;
            }
            pos.* = i;
            return text[start..i];
        }

        // \p{N}
        if (qwenIsNumber(c0.cp)) {
            pos.* = after0;
            return text[start..after0];
        }

        //  ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*
        const symbol_start: ?usize = if (qwenIsSymbol(c0.cp, marks_in_words))
            start
        else if (c0.cp == ' ' and after0 < text.len and qwenIsSymbol(qwenDecode(text, after0).cp, marks_in_words))
            after0
        else
            null;
        if (symbol_start) |ss| {
            var i = ss;
            while (i < text.len) {
                const c = qwenDecode(text, i);
                if (!qwenIsSymbol(c.cp, marks_in_words)) break;
                i += c.len;
            }
            while (i < text.len and (text[i] == '\r' or text[i] == '\n')) : (i += 1) {}
            pos.* = i;
            return text[start..i];
        }

        // \s*[\r\n]+ | \s+(?!\S) | \s+ over the maximal whitespace run.
        var i = start;
        var last_cp_start = start;
        var newline_end: ?usize = null;
        while (i < text.len) {
            const c = qwenDecode(text, i);
            if (!qwenIsSpace(c.cp)) break;
            last_cp_start = i;
            i += c.len;
            if (c.cp == '\r' or c.cp == '\n') newline_end = i;
        }
        if (newline_end) |end| {
            pos.* = end;
            return text[start..end];
        }
        if (i > start) {
            // A run ending the text, or a single space before a non-space, is
            // one chunk; a longer run leaves its last code point to prefix the
            // next chunk.
            const end = if (i == text.len or last_cp_start == start) i else last_cp_start;
            pos.* = end;
            return text[start..end];
        }

        // Every code point is a word, number, symbol or space; keep the loop
        // advancing regardless.
        pos.* = after0;
        return text[start..after0];
    }

    /// Llama 3 pretokenizer: the reference regex
    ///   (?i:'s|'t|'re|'ve|'m|'ll|'d) | [^\r\n\p{L}\p{N}]?\p{L}+ | \p{N}{1,3} |
    ///    ?[^\s\p{L}\p{N}]+[\r\n]* | \s*[\r\n]+ | \s+(?!\S) | \s+
    /// is the qwen2 regex with `\p{N}{1,3}` in place of `\p{N}`. The qwen2
    /// splitter returns a single number code point only from its `\p{N}`
    /// alternative, so such a chunk is extended to at most three numbers.
    fn nextLlama3PretokenChunk(text: []const u8, pos: *usize) []const u8 {
        const start = pos.*;
        const chunk = nextQwenPretokenChunk(text, pos, false);
        if (chunk.len == 0) return chunk;
        const first = qwenDecode(text, start);
        if (chunk.len != first.len or !qwenIsNumber(first.cp)) return chunk;
        var count: usize = 1;
        while (count < 3 and pos.* < text.len) : (count += 1) {
            const next = qwenDecode(text, pos.*);
            if (!qwenIsNumber(next.cp)) break;
            pos.* += next.len;
        }
        return text[start..pos.*];
    }

    fn nextGemma4PretokenChunk(text: []const u8, pos: *usize) []const u8 {
        if (pos.* >= text.len) return text[text.len..text.len];

        const start = pos.*;
        const is_newline = text[start] == '\n';
        var i = start + 1;
        while (i < text.len and (text[i] == '\n') == is_newline) : (i += 1) {}
        pos.* = i;
        return text[start..i];
    }
    /// Encode UTF-8 text into a sequence of token IDs.
    /// Applies the appropriate pretokenizer (Gemma-4 chunk splitter, GPT-2 word
    /// splitter, or legacy no-split) and then BPE or SentencePiece merges.
    /// The returned slice is owned by the caller; free it with `freeEncoded`.
    /// @param text UTF-8 input to tokenize; an empty string returns an empty slice.
    /// @returns Heap-allocated token ID sequence, or an error on allocation failure.
    pub fn encode(self: *const Tokenizer, text: []const u8) ![]u32 {
        if (text.len == 0) return try self.allocator.alloc(u32, 0);
        if (self.pretokenizer == .gemma4_bpe) {
            var tokens: std.ArrayList(u32) = .empty;
            errdefer tokens.deinit(self.allocator);

            var pos: usize = 0;
            while (pos < text.len) {
                const chunk = nextGemma4PretokenChunk(text, &pos);
                if (chunk.len == 0) break;

                // The reference's direct-vocabulary shortcut is only for
                // newline runs. Other whole-chunk vocabulary entries still
                // require their BPE merges (notably ordinary Gemma </s>).
                if (chunk[0] == '\n') {
                    if (self.token_to_id.get(chunk)) |id| {
                        try tokens.append(self.allocator, id);
                        continue;
                    }
                }

                const chunk_tokens = try self.encodeChunk(chunk);
                defer self.allocator.free(chunk_tokens);
                try tokens.appendSlice(self.allocator, chunk_tokens);
            }

            return try tokens.toOwnedSlice(self.allocator);
        }
        if (self.scores != null or self.merges.len == 0 or self.pretokenizer == .legacy) {
            // encodeWithSpecialTokens calls encode only for the first text
            // fragment and for fragments after a special token, the ones the
            // reference prefixes with a space.
            if (self.add_space_prefix) {
                const prefixed = try self.allocator.alloc(u8, text.len + 1);
                defer self.allocator.free(prefixed);
                prefixed[0] = ' ';
                @memcpy(prefixed[1..], text);
                return self.encodeChunk(prefixed);
            }
            return self.encodeChunk(text);
        }

        var tokens: std.ArrayList(u32) = .empty;
        errdefer tokens.deinit(self.allocator);

        var pos: usize = 0;
        while (pos < text.len) {
            const chunk = switch (self.pretokenizer) {
                .llama4, .inkling2 => nextLlama4PretokenChunk(text, &pos),
                .qwen35 => nextQwenPretokenChunk(text, &pos, true),
                .qwen2 => nextQwenPretokenChunk(text, &pos, false),
                .llama3 => nextLlama3PretokenChunk(text, &pos),
                .gpt2 => nextGpt2PretokenChunk(text, &pos),
                else => nextAsciiPretokenChunk(text, &pos),
            };
            if (chunk.len == 0) break;
            const chunk_tokens = try self.encodeChunk(chunk);
            defer self.allocator.free(chunk_tokens);
            try tokens.appendSlice(self.allocator, chunk_tokens);
        }

        return try tokens.toOwnedSlice(self.allocator);
    }

    /// Release a token slice returned by `encode`.
    pub fn freeEncoded(self: *const Tokenizer, tokens: []u32) void {
        self.allocator.free(tokens);
    }

    /// Encode a prompt and prepend BOS when the model expects it.
    /// The returned slice is allocated with `allocator`, so server routes can use a
    /// per-request allocator while the tokenizer keeps owning its internal scratch buffers.
    /// Special tokens (e.g. `<|start_header_id|>`) are resolved via `token_to_id` rather
    /// than being BPE-encoded character by character.
    pub fn encodePrompt(self: *const Tokenizer, text: []const u8, allocator: std.mem.Allocator) ![]u32 {
        const raw_tokens = try self.encodeWithSpecialTokens(text, allocator);
        defer allocator.free(raw_tokens);

        // Determine whether BOS should be prepended, but avoid duplicating it when
        // the chat template already emitted the BOS token as its first special token.
        var prepend_bos = self.shouldPrependBos();
        if (prepend_bos and raw_tokens.len > 0 and raw_tokens[0] == self.bosId()) {
            prepend_bos = false;
        }

        const bos_extra: usize = if (prepend_bos) 1 else 0;
        const prompt_tokens = try allocator.alloc(u32, raw_tokens.len + bos_extra);

        if (prepend_bos) {
            prompt_tokens[0] = self.bosId();
            @memcpy(prompt_tokens[1..], raw_tokens);
        } else {
            @memcpy(prompt_tokens, raw_tokens);
        }

        return prompt_tokens;
    }

    /// Encode text that may contain special-token markers, without prepending
    /// BOS: for appending a rendered tail to a token sequence the engine holds.
    pub fn encodeAppended(self: *const Tokenizer, text: []const u8, allocator: std.mem.Allocator) ![]u32 {
        return self.encodeWithSpecialTokens(text, allocator);
    }

    /// Apply reference token-type overrides once, before scanning any prompts.
    fn normalizeSpecialTokenTypes(self: *Tokenizer) void {
        const mask = self.special_token_mask orelse return;
        if (self.eos_id < mask.len) mask[self.eos_id] = true;
        if (self.bos_id) |id| if (id < mask.len) {
            mask[id] = true;
        };
        if (self.eot_id) |id| if (id < mask.len) {
            mask[id] = true;
        };
        // A recognized end marker stays special even if the reference removes
        // it from the EOG set, as with GPT-OSS's message-closing <|end|>.
        for (end_of_generation_token_texts) |text| {
            if (self.token_to_id.get(text)) |id| if (id < mask.len) {
                mask[id] = true;
            };
        }
        // Gemma/PaddleOCR override </s> back to NORMAL after promoting end
        // markers. Its original GGUF type may be CONTROL, so excluding it
        // from eog_ids alone does not make special-token scanning correct.
        if (self.token_to_id.contains("<|tool_response>")) {
            if (self.token_to_id.get("</s>")) |id| if (id < mask.len) {
                mask[id] = false;
            };
        }
    }

    /// Whether a vocabulary match for a `<...>` marker counts as a special token.
    /// Vocabularies can hold ordinary BPE tokens shaped like markers (`<>`,
    /// `<?>`, `<()>`). Every pretokenizer uses the normalized token-type mask
    /// to distinguish these from control, user-defined and unknown tokens.
    fn acceptsSpecialMarker(self: *const Tokenizer, id: u32) bool {
        const mask = self.special_token_mask orelse return true;
        return id < mask.len and mask[id];
    }

    /// Vocabulary id for a special-token marker candidate, or null when the
    /// text is not a token or is an ordinary token the scan must leave to BPE.
    fn specialMarkerId(self: *const Tokenizer, candidate: []const u8) ?u32 {
        const id = self.token_to_id.get(candidate) orelse return null;
        return if (self.acceptsSpecialMarker(id)) id else null;
    }

    /// Encode text that may contain special token markers (e.g. `<|...|>`).
    /// Special tokens that exist in the vocabulary are mapped directly to their
    /// token IDs; the remaining text segments are BPE-encoded normally.
    /// The returned slice is allocated with `allocator`.
    fn encodeWithSpecialTokens(self: *const Tokenizer, text: []const u8, allocator: std.mem.Allocator) ![]u32 {
        // Fast path: if there are no potential special token markers, just BPE-encode.
        // Check for both `<|...|>` (GPT-2/Llama) and `<...>` (Gemma) style markers.
        if (std.mem.indexOf(u8, text, "<") == null) {
            const bpe = try self.encode(text);
            defer self.freeEncoded(bpe);
            const out = try allocator.alloc(u32, bpe.len);
            @memcpy(out, bpe);
            return out;
        }

        var tokens: std.ArrayList(u32) = .empty;
        errdefer tokens.deinit(allocator);

        // `pos` is the start of text not yet encoded; `scan` is where the search
        // for the next special-token marker resumes. A `<` that does not open a
        // special token stays in the pending text so pretokenization sees it
        // together with what follows (`<p` is a single Qwen chunk).
        var pos: usize = 0;
        var scan: usize = 0;
        while (scan < text.len) {
            // Look for the next `<` marker (handles both `<|...|>` and `<...>` formats).
            if (std.mem.indexOfPos(u8, text, scan, "<")) |start| {
                // Try `<|...|>` first, then `<...>`
                // Try to match a special token starting at `start`.
                // Checks <|...|> (GPT-2/Llama) first, then <...> (Gemma).
                var special_end: usize = 0;
                var special_id: u32 = 0;
                var found_special = false;
                // Try <|...|> (GPT-2/Llama style)
                if (start + 2 < text.len and text[start + 1] == '|') {
                    if (std.mem.indexOfPos(u8, text, start + 2, "|>")) |pipe_end| {
                        const candidate = text[start .. pipe_end + 2];
                        if (self.specialMarkerId(candidate)) |id| {
                            special_end = pipe_end + 2;
                            special_id = id;
                            found_special = true;
                        }
                    }
                }
                // Try <...> (Gemma style: <start_of_turn>, <end_of_turn>, etc.)
                if (!found_special) {
                    if (std.mem.indexOfPos(u8, text, start + 1, ">")) |gt_pos| {
                        const candidate = text[start .. gt_pos + 1];
                        if (self.specialMarkerId(candidate)) |id| {
                            special_end = gt_pos + 1;
                            special_id = id;
                            found_special = true;
                        }
                    }
                }

                if (found_special) {
                    // BPE-encode any text before this special token.
                    if (start > pos) {
                        const bpe = try self.encode(text[pos..start]);
                        defer self.freeEncoded(bpe);
                        try tokens.appendSlice(allocator, bpe);
                    }
                    try tokens.append(allocator, special_id);
                    pos = special_end;
                    scan = special_end;
                    continue;
                }
                // Not a known special token: keep the `<` in the pending text
                // and resume the marker search after it.
                scan = start + 1;
            } else {
                break;
            }
        }
        if (pos < text.len) {
            // No more special tokens: BPE-encode the rest.
            const bpe = try self.encode(text[pos..]);
            defer self.freeEncoded(bpe);
            try tokens.appendSlice(allocator, bpe);
        }

        return try tokens.toOwnedSlice(allocator);
    }

    /// Initial symbols are consecutive slices of encodeChunk's byte buffer.
    /// A merge can extend the left slice without copying or owning new bytes.
    fn joinedSymbols(left: []const u8, right: []const u8) []const u8 {
        std.debug.assert(@intFromPtr(left.ptr) + left.len == @intFromPtr(right.ptr));
        return left.ptr[0 .. left.len + right.len];
    }

    const MergeKey = struct {
        small: [256]u8 = undefined,
        large: std.ArrayList(u8) = .empty,

        fn deinit(self: *MergeKey, allocator: std.mem.Allocator) void {
            self.large.deinit(allocator);
        }

        fn rank(self: *MergeKey, allocator: std.mem.Allocator, ranks: *const std.StringHashMap(u32), left: []const u8, right: []const u8) !?u32 {
            const len = try std.math.add(usize, left.len + right.len, 1);
            const key = if (len <= self.small.len) self.small[0..len] else blk: {
                try self.large.resize(allocator, len);
                break :blk self.large.items;
            };
            @memcpy(key[0..left.len], left);
            key[left.len] = ' ';
            @memcpy(key[left.len + 1 ..], right);
            return ranks.get(key);
        }
    };

    const MergeCandidate = struct {
        rank: u32,
        left: usize,
        right: usize,
        len: usize,

        fn order(_: void, a: MergeCandidate, b: MergeCandidate) std.math.Order {
            const rank_order = std.math.order(a.rank, b.rank);
            // The full scan chooses the leftmost pair on equal ranks. Original
            // symbol positions remain ordered even after intermediate removals.
            return if (rank_order == .eq) std.math.order(a.left, b.left) else rank_order;
        }
    };

    const MergeQueue = std.PriorityQueue(MergeCandidate, void, MergeCandidate.order);
    const MergeLinks = struct { prev: usize, next: usize };
    const merge_queue_threshold = 32;

    fn queueMerge(self: *const Tokenizer, ranks: *const std.StringHashMap(u32), key: *MergeKey, queue: *MergeQueue, symbols: []const []const u8, left: usize, right: usize) !void {
        if (try key.rank(self.allocator, ranks, symbols[left], symbols[right])) |rank| {
            // maxInt was the old scan's sentinel, so it is never merged.
            if (rank == std.math.maxInt(u32)) return;
            try queue.push(self.allocator, .{
                .rank = rank,
                .left = left,
                .right = right,
                .len = symbols[left].len + symbols[right].len,
            });
        }
    }

    /// Revisit only the two pairs affected by a merge. Old heap entries are
    /// discarded when their symbols are no longer adjacent or have grown.
    fn applyQueuedMerges(self: *const Tokenizer, symbols: *std.ArrayList([]const u8), ranks: *const std.StringHashMap(u32), key: *MergeKey) !void {
        const end = symbols.items.len;
        var queue: MergeQueue = .empty;
        defer queue.deinit(self.allocator);
        for (0..end - 1) |left| {
            try self.queueMerge(ranks, key, &queue, symbols.items, left, left + 1);
        }
        if (queue.count() == 0) return;

        const links = try self.allocator.alloc(MergeLinks, end);
        defer self.allocator.free(links);
        for (links, 0..) |*link, i| {
            link.* = .{ .prev = if (i == 0) end else i - 1, .next = i + 1 };
        }

        while (queue.pop()) |candidate| {
            const left = candidate.left;
            const right = candidate.right;
            const a = symbols.items[left];
            const b = symbols.items[right];
            if (a.len == 0 or b.len == 0 or links[left].next != right or a.len + b.len != candidate.len) continue;

            symbols.items[left] = joinedSymbols(a, b);
            symbols.items[right].len = 0;
            const prev = links[left].prev;
            const next = links[right].next;
            links[left].next = next;
            if (next != end) links[next].prev = left;
            if (prev != end) try self.queueMerge(ranks, key, &queue, symbols.items, prev, left);
            if (next != end) try self.queueMerge(ranks, key, &queue, symbols.items, left, next);
        }

        var count: usize = 0;
        for (symbols.items) |symbol| {
            if (symbol.len == 0) continue;
            symbols.items[count] = symbol;
            count += 1;
        }
        symbols.items.len = count;
    }

    /// Apply BPE merges in priority order (GPT-2/tiktoken style).
    fn applyMerges(self: *const Tokenizer, symbols: *std.ArrayList([]const u8)) !void {
        if (symbols.items.len < 2) return;
        // Rank lookup is precomputed once at init and shared across every BPE
        // encode call — see Tokenizer.merge_ranks for the rationale.
        const merge_ranks = if (self.merge_ranks_ready) &self.merge_ranks else blk: {
            // Fallback for test constructors that synthesize a Tokenizer
            // directly without calling initFromGGUF.
            break :blk null;
        };
        var fallback_ranks: std.StringHashMap(u32) = undefined;
        var fallback_owned = false;
        defer if (fallback_owned) {
            var it = fallback_ranks.iterator();
            while (it.next()) |entry| self.allocator.free(@constCast(entry.key_ptr.*));
            fallback_ranks.deinit();
        };
        const ranks_ptr: *const std.StringHashMap(u32) = merge_ranks orelse blk: {
            fallback_ranks = std.StringHashMap(u32).init(self.allocator);
            fallback_owned = true;
            var kb: std.ArrayList(u8) = .empty;
            defer kb.deinit(self.allocator);
            for (self.merges) |merge| {
                kb.clearRetainingCapacity();
                try kb.appendSlice(self.allocator, merge.first);
                try kb.append(self.allocator, ' ');
                try kb.appendSlice(self.allocator, merge.second);
                const key_copy = try self.allocator.dupe(u8, kb.items);
                errdefer self.allocator.free(key_copy);
                const entry = try fallback_ranks.getOrPut(key_copy);
                if (entry.found_existing) self.allocator.free(key_copy);
                entry.value_ptr.* = merge.rank;
            }
            break :blk &fallback_ranks;
        };

        var key_buf: MergeKey = .{};
        defer key_buf.deinit(self.allocator);

        // Most word chunks are short enough that a scan is cheaper than a
        // heap. Gemma paragraphs and long words avoid quadratic rescanning.
        if (symbols.items.len > merge_queue_threshold) {
            return self.applyQueuedMerges(symbols, ranks_ptr, &key_buf);
        }

        // Repeatedly find and apply the highest-priority (lowest rank) merge
        while (symbols.items.len > 1) {
            var best_rank: u32 = std.math.maxInt(u32);
            var best_pos: usize = 0;

            // Find the pair with the lowest merge rank
            for (0..symbols.items.len - 1) |pos| {
                if (try key_buf.rank(self.allocator, ranks_ptr, symbols.items[pos], symbols.items[pos + 1])) |rank| {
                    if (rank < best_rank) {
                        best_rank = rank;
                        best_pos = pos;
                    }
                }
            }

            if (best_rank == std.math.maxInt(u32)) break; // No more merges possible

            symbols.items[best_pos] = joinedSymbols(symbols.items[best_pos], symbols.items[best_pos + 1]);
            _ = symbols.orderedRemove(best_pos + 1);
        }
    }

    /// Apply SentencePiece-style merges using token scores.
    fn applySentencePieceMerges(self: *const Tokenizer, symbols: *std.ArrayList([]const u8), owned_symbols: *std.ArrayList([]u8)) !void {
        const scores_arr = self.scores orelse return;

        while (symbols.items.len > 1) {
            var best_score: f32 = -std.math.inf(f32);
            var best_pos: usize = 0;
            var found = false;

            for (0..symbols.items.len - 1) |pos| {
                // Try concatenating adjacent symbols and look up the merged token
                const merged = try std.mem.concat(self.allocator, u8, &.{
                    symbols.items[pos],
                    symbols.items[pos + 1],
                });
                defer self.allocator.free(merged);

                if (self.token_to_id.get(merged)) |id| {
                    const score = if (id < scores_arr.len) scores_arr[id] else -std.math.inf(f32);
                    if (score > best_score) {
                        best_score = score;
                        best_pos = pos;
                        found = true;
                    }
                }
            }

            if (!found) break;

            const old_left = symbols.items[best_pos];
            const old_right = symbols.items[best_pos + 1];
            const merged = try std.mem.concat(self.allocator, u8, &.{
                old_left,
                old_right,
            });
            try owned_symbols.append(self.allocator, merged);

            symbols.items[best_pos] = merged;
            _ = symbols.orderedRemove(best_pos + 1);
        }
    }

    /// Find a byte-level fallback token (e.g., "<0x41>" for byte 0x41).
    fn findByteToken(self: *const Tokenizer, byte: u8) u32 {
        // Try common byte token formats
        var buf: [8]u8 = undefined;
        const hex = std.fmt.bufPrint(&buf, "<0x{X:0>2}>", .{byte}) catch return byte;
        if (self.token_to_id.get(hex)) |id| return id;

        // Try lowercase hex
        const hex_lower = std.fmt.bufPrint(&buf, "<0x{x:0>2}>", .{byte}) catch return byte;
        if (self.token_to_id.get(hex_lower)) |id| return id;

        // Last resort: use byte value directly as token ID
        return @as(u32, byte);
    }

    /// Return the model's end-of-sequence token ID as loaded from GGUF metadata.
    pub fn eosId(self: *const Tokenizer) u32 {
        return self.eos_id;
    }

    /// Whether a sampled token ends the current generation turn.
    ///
    /// Always terminates on the configured EOS. Gemma 4 additionally uses
    /// `<eos>=1` and `</s>=212` alongside the primary `<turn|>=106` EOS — we
    /// treat those as EOG too when the chat template is Gemma, but not for
    /// other tokenizers (Qwen token 1 is a plain `"` character).
    pub fn isEndOfGeneration(self: *const Tokenizer, token: u32) bool {
        if (token == self.eos_id) return true;
        for (self.eog_ids) |id| {
            if (id == token) return true;
        }
        const tmpl = self.chat_template orelse return false;
        const is_gemma4 = std.mem.indexOf(u8, tmpl, "<|turn>") != null;
        if (is_gemma4 and (token == 1 or token == 212)) return true;
        // ATEM (Muse Glimmer) turns end with <|eot|>, distinct from EOS.
        // (<|eom|> is NOT end-of-generation: the reasoning channel continues
        // with the final `to=user` message after it.)
        if (self.eot_id) |eot| {
            if (token == eot and std.mem.indexOf(u8, tmpl, "<atem:") != null) return true;
        }
        return false;
    }

    /// Recognize an unconditional leading `{{ bos_token }}` output, including
    /// Jinja whitespace control and multiline spacing (as in MiniCPM5).
    /// This is deliberately not an expression evaluator: a conditional, filter,
    /// or similarly named variable does not establish that BOS will be emitted.
    pub fn templateStartsWithBos(self: *const Tokenizer) bool {
        const tmpl = self.chat_template orelse return false;
        const bos = self.bos_id orelse return false;
        if (bos >= self.vocab.len) return false;
        const whitespace = " \t\r\n\x0b\x0c";
        var rest = std.mem.trimStart(u8, tmpl, whitespace);
        if (!std.mem.startsWith(u8, rest, "{{")) return false;
        rest = rest[2..];
        if (std.mem.startsWith(u8, rest, "-") or std.mem.startsWith(u8, rest, "+")) rest = rest[1..];
        const end = std.mem.indexOf(u8, rest, "}}") orelse return false;
        var expression = rest[0..end];
        if (std.mem.endsWith(u8, expression, "-")) expression = expression[0 .. expression.len - 1];
        return std.mem.eql(u8, std.mem.trim(u8, expression, whitespace), "bos_token");
    }

    /// Return the model's beginning-of-sequence token ID.
    /// Falls back to `eos_id` when no BOS token was found in GGUF metadata.
    pub fn bosId(self: *const Tokenizer) u32 {
        return self.bos_id orelse self.eos_id;
    }

    /// Return true when prompt construction should prepend a BOS token.
    /// Requires both `prepend_bos` (from GGUF metadata) to be set and a valid
    /// `bos_id` to exist; returns false if either condition is absent.
    pub fn shouldPrependBos(self: *const Tokenizer) bool {
        return self.prepend_bos and self.bos_id != null;
    }

    /// Wrap a raw token sequence with BOS/EOS according to the GGUF metadata flags.
    /// Prepends BOS when `shouldPrependBos()` is true and appends EOS when
    /// `add_eos_token` is set.  Allocates the result with the tokenizer's own
    /// allocator; caller is responsible for freeing the returned slice.
    /// @param raw_tokens The BPE-encoded token IDs to wrap.
    /// @returns A newly allocated slice with optional BOS prefix and EOS suffix.
    pub fn preparePromptTokens(self: *const Tokenizer, raw_tokens: []const u32) ![]u32 {
        const prefix_len: usize = if (self.shouldPrependBos()) 1 else 0;
        const suffix_len: usize = if (self.add_eos_token) 1 else 0;
        const prompt_tokens = try self.allocator.alloc(u32, raw_tokens.len + prefix_len + suffix_len);

        var pos: usize = 0;
        if (self.shouldPrependBos()) {
            prompt_tokens[pos] = self.bosId();
            pos += 1;
        }
        @memcpy(prompt_tokens[pos .. pos + raw_tokens.len], raw_tokens);
        pos += raw_tokens.len;
        if (self.add_eos_token) {
            prompt_tokens[pos] = self.eos_id;
        }

        return prompt_tokens;
    }

    /// Decode a single token ID to UTF-8 text, reversing the GPT-2 byte-to-unicode mapping.
    /// Handles SentencePiece word-boundary markers (▁ → space) and passes through
    /// non-ASCII codepoints (CJK, emoji) verbatim.  Returns an empty string for
    /// out-of-range token IDs.
    /// @param token_id Vocabulary index to decode.
    /// @param buf Caller-supplied output buffer; result is a slice into this buffer.
    /// @returns UTF-8 bytes for the token, or an empty slice if the ID is out of range.
    pub fn decodeToken(self: *const Tokenizer, token_id: u32, buf: []u8) []const u8 {
        if (token_id >= self.vocab.len) return "";
        if (self.scores != null or self.pretokenizer == .gemma4_bpe) {
            // Match encodeChunk's raw-UTF-8 vocabulary. GPT-2's byte remapping
            // corrupts Latin-1 characters and drops four-byte code points here.
            const piece = self.vocab[token_id];
            if (piece.len == 6 and std.mem.startsWith(u8, piece, "<0x") and piece[5] == '>') {
                if (buf.len == 0) return "";
                if (std.fmt.parseInt(u8, piece[3..5], 16)) |byte| {
                    buf[0] = byte;
                    return buf[0..1];
                } else |_| {}
            }
            var pos: usize = 0;
            var out: usize = 0;
            while (pos < piece.len and out < buf.len) {
                if (std.mem.startsWith(u8, piece[pos..], "▁")) {
                    buf[out] = ' ';
                    out += 1;
                    pos += "▁".len;
                } else {
                    const length = utf8SequenceLength(piece[pos]);
                    if (length > piece.len - pos or length > buf.len - out) break;
                    @memcpy(buf[out..][0..length], piece[pos..][0..length]);
                    pos += length;
                    out += length;
                }
            }
            return buf[0..out];
        }
        const gpt2_text = self.vocab[token_id];
        var out: usize = 0;
        var i: usize = 0;
        while (i < gpt2_text.len and out < buf.len) {
            // Parse one UTF-8 codepoint from the GPT-2 encoded token
            const byte0 = gpt2_text[i];
            var cp: u21 = 0;
            var cp_len: usize = 1;
            if (byte0 < 0x80) {
                cp = byte0;
            } else if (byte0 < 0xE0 and i + 1 < gpt2_text.len) {
                cp = (@as(u21, byte0 & 0x1F) << 6) | @as(u21, gpt2_text[i + 1] & 0x3F);
                cp_len = 2;
            } else if (byte0 < 0xF0 and i + 2 < gpt2_text.len) {
                cp = (@as(u21, byte0 & 0x0F) << 12) | (@as(u21, gpt2_text[i + 1] & 0x3F) << 6) | @as(u21, gpt2_text[i + 2] & 0x3F);
                cp_len = 3;
            } else {
                i += 1;
                continue;
            }
            i += cp_len;
            // Reverse the GPT-2 byte-to-unicode mapping
            const orig_byte: u8 = if (cp < 256) blk: {
                // Direct mapping: printable ASCII and high bytes
                break :blk @intCast(cp);
            } else if (cp >= 256 and cp < 256 + 33) blk: {
                // 0-32 were mapped to U+0100..U+0120
                break :blk @intCast(cp - 256);
            } else if (cp >= 256 + 33 and cp < 256 + 33 + 34) blk: {
                // 127-160 were mapped to U+0121..U+0142
                break :blk @intCast(cp - 256 - 33 + 0x7F);
            } else if (cp == 256 + 33 + 34) blk: {
                // 173 (0xAD) was mapped to U+0143
                break :blk 0xAD;
            } else if (cp == 0x2581) blk: {
                // SentencePiece word boundary marker (▁) → space
                break :blk ' ';
            } else blk: {
                // Pass through raw UTF-8 for non-ASCII codepoints (CJK, emoji, etc.)
                // instead of replacing with '?'
                if (cp_len <= buf.len - out) {
                    @memcpy(buf[out..][0..cp_len], gpt2_text[i - cp_len ..][0..cp_len]);
                    out += cp_len;
                    continue;
                }
                break :blk '?';
            };
            buf[out] = orig_byte;
            out += 1;
        }
        return buf[0..out];
    }

    /// Options controlling chat template rendering behavior.
    /// Reasoning effort a template can state: Qwen4's names no `medium`, Muse
    /// Glimmer 1.5's no `off`, and only Inkling 2's a `minimal`.
    pub const ReasoningEffort = enum {
        off,
        minimal,
        low,
        medium,
        high,
        xhigh,

        pub fn parse(text: []const u8) ?ReasoningEffort {
            return std.meta.stringToEnum(ReasoningEffort, text);
        }

        /// A request's `reasoning_effort`: one of these levels, OpenAI's
        /// `none` for `off`, or `max` for the highest. A template that lacks a
        /// level states its nearest one.
        pub fn fromRequest(text: []const u8) ?ReasoningEffort {
            if (parse(text)) |effort| return effort;
            if (std.mem.eql(u8, text, "none")) return .off;
            if (std.mem.eql(u8, text, "max")) return .xhigh;
            return null;
        }
    };

    pub const ChatTemplateOptions = struct {
        enable_thinking: ?bool = null,
        /// Effort stated in the system turn of templates that render one. Null
        /// states the template's default: `high` for Qwen4, which ignores this
        /// when thinking is off, and `xhigh` for Muse Glimmer 1.5, or its
        /// lowest when `enable_thinking` is false.
        reasoning_effort: ?ReasoningEffort = null,
        add_generation_prompt: bool = true,
        /// Date exposed to templates that request `strftime_now`, in ISO form.
        /// Null uses the current UTC date, matching the reference Jinja runtime.
        current_date: ?[]const u8 = null,
        /// When true, skip the thinking template entirely even if the tokenizer supports it.
        skip_thinking_template: bool = false,
        /// Tool definitions to render into the system message. Empty slice = no tools.
        tools: []const tool_format_mod.ToolDefinition = &.{},
        /// When true, add a native tool-template reminder that the next assistant
        /// turn must contain tool calls instead of prose.
        require_tool_call: bool = false,
        /// When set, prefill the assistant turn as a single tool call for this
        /// function name. The model then completes only the JSON arguments.
        forced_tool_call_name: ?[]const u8 = null,
        /// Optional first required argument key to prefill for single forced
        /// tool calls. This starts generation inside the value slot instead of
        /// letting the model choose an empty arguments object.
        forced_tool_call_first_arg_name: ?[]const u8 = null,
        /// The format renderer to use for tool definitions and tool result messages.
        tool_format: ?tool_format_mod.ToolFormat = null,
        /// Allocator used for transient tool-rendering scratch buffers. Required
        /// when `tool_format` is set or `tools.len > 0`; ignored otherwise.
        tool_render_allocator: ?std.mem.Allocator = null,
    };

    const tool_call_required_note = "\nTool choice is required. The assistant response must contain one or more <tool_call>...</tool_call> blocks and no prose outside tool calls.\n";

    fn appendBytes(dst: []u8, pos: *usize, text: []const u8) !void {
        if (pos.* + text.len > dst.len) return error.BufferTooSmall;
        @memcpy(dst[pos.*..][0..text.len], text);
        pos.* += text.len;
    }

    fn appendTrimmed(dst: []u8, pos: *usize, text: []const u8) !void {
        const trimmed = std.mem.trim(u8, text, " \t\r\n");
        if (pos.* + trimmed.len > dst.len) return error.BufferTooSmall;
        @memcpy(dst[pos.*..][0..trimmed.len], trimmed);
        pos.* += trimmed.len;
    }

    fn currentUtcDate(buf: *[10]u8) []const u8 {
        const now: i64 = host_io.timestamp();
        const seconds: u64 = @intCast(@max(now, 0));
        const year_day = (std.time.epoch.EpochSeconds{ .secs = seconds }).getEpochDay().calculateYearDay();
        const month_day = year_day.calculateMonthDay();
        return std.fmt.bufPrint(
            buf,
            "{d:0>4}-{d:0>2}-{d:0>2}",
            .{ year_day.year, month_day.month.numeric(), month_day.day_index + 1 },
        ) catch unreachable;
    }

    fn appendGemma4ThinkingStripped(dst: []u8, pos: *usize, text: []const u8) !void {
        var src_pos: usize = 0;
        var wrote_any = false;
        while (src_pos < text.len) {
            if (std.mem.indexOfPos(u8, text, src_pos, "<|channel>")) |open_idx| {
                const chunk = if (wrote_any) text[src_pos..open_idx] else std.mem.trimStart(u8, text[src_pos..open_idx], " \t\r\n");
                if (pos.* + chunk.len > dst.len) return error.BufferTooSmall;
                @memcpy(dst[pos.*..][0..chunk.len], chunk);
                pos.* += chunk.len;
                wrote_any = wrote_any or chunk.len > 0;

                if (std.mem.indexOfPos(u8, text, open_idx, "<channel|>")) |close_idx| {
                    src_pos = close_idx + "<channel|>".len;
                } else {
                    break;
                }
            } else {
                const chunk = if (wrote_any) std.mem.trimEnd(u8, text[src_pos..], " \t\r\n") else std.mem.trim(u8, text[src_pos..], " \t\r\n");
                if (pos.* + chunk.len > dst.len) return error.BufferTooSmall;
                @memcpy(dst[pos.*..][0..chunk.len], chunk);
                pos.* += chunk.len;
                break;
            }
        }
    }

    /// Return whether the model's chat template supports an explicit thinking toggle.
    pub fn supportsThinkingToggle(self: *const Tokenizer) bool {
        if (self.detectTemplateKind() == .inkling2) return true;
        return if (self.chat_template) |tmpl|
            std.mem.indexOf(u8, tmpl, "enable_thinking") != null and
                (std.mem.indexOf(u8, tmpl, "<think>") != null or
                    std.mem.indexOf(u8, tmpl, "<|think|>") != null)
        else
            false;
    }

    /// Format a conversation into a model prompt using the embedded chat template.
    /// Convenience wrapper around `applyChatTemplateWithOptions` with default options.
    /// @param roles Parallel slice of role strings (e.g. "user", "assistant", "system").
    /// @param contents Parallel slice of message body strings.
    /// @param buf Caller-supplied output buffer that receives the formatted prompt.
    /// @returns A slice of `buf` containing the rendered prompt.
    pub fn applyChatTemplate(self: *const Tokenizer, roles: []const []const u8, contents: []const []const u8, buf: []u8) ![]const u8 {
        return self.applyChatTemplateWithOptions(roles, contents, .{}, buf);
    }

    /// Whether the embedded template is Qwen4's (GGUF `qwen4exp`): ChatML turns
    /// behind a system turn that names the reasoning effort. Qwen4 computes
    /// that turn (`'Reasoning effort is set to ' + effort`), so the phrase ends
    /// a string literal. Qwen 3.8's template also contains the phrase, but only
    /// inside literal instructions that go on ("... set to xhigh. Please ...")
    /// and that it emits only while thinking is on; matching the phrase alone
    /// gave Qwen 3.8 prompts Qwen4's extra system turn. Either quote style and
    /// any spacing around the `+` are accepted.
    pub fn isQwen4Template(self: *const Tokenizer) bool {
        const tmpl = self.chat_template orelse return false;
        const phrase = "Reasoning effort is set to ";
        var rest = tmpl;
        while (std.mem.indexOf(u8, rest, phrase)) |at| {
            rest = rest[at + phrase.len ..];
            if (rest.len > 0 and (rest[0] == '\'' or rest[0] == '"')) return true;
        }
        return false;
    }

    /// Qwen4's chat template. Every prompt opens with a system turn that names
    /// the reasoning effort and carries the tool definitions; a request's own
    /// system or developer message follows as a second system turn. Assistant
    /// turns hold their reasoning between `<think>` and `</think>`, which
    /// stay empty when there is none, and tool results are `tool` turns.
    /// Thinking off (and unset, like the other Qwen templates here) states
    /// `off`; thinking on states the request's `reasoning_effort`, else the
    /// template's default `high`.
    fn applyQwen4Template(roles: []const []const u8, contents: []const []const u8, options: ChatTemplateOptions, buf: []u8) ![]const u8 {
        var pos: usize = 0;
        const thinking = !options.skip_thinking_template and (options.enable_thinking orelse false);
        const effort: []const u8 = if (!thinking) "off" else switch (options.reasoning_effort orelse .high) {
            .off, .medium, .high => "high",
            .minimal, .low => "low",
            .xhigh => "xhigh",
        };
        try appendBytes(buf, &pos, "<|im_start|>system\nReasoning effort is set to ");
        try appendBytes(buf, &pos, effort);
        try appendBytes(buf, &pos, ".");
        if (options.tools.len > 0 and options.tool_format != null) {
            const a = options.tool_render_allocator orelse return error.MissingToolRenderAllocator;
            var definitions: std.ArrayList(u8) = .empty;
            defer definitions.deinit(a);
            try options.tool_format.?.renderToolDefinitions(options.tools, &definitions, a);
            try appendBytes(buf, &pos, "\n\n");
            try appendBytes(buf, &pos, definitions.items);
            if (options.require_tool_call) try appendBytes(buf, &pos, tool_call_required_note);
        }
        try appendBytes(buf, &pos, "<|im_end|>\n");
        for (roles, contents) |role, content| {
            if (std.mem.eql(u8, role, "assistant")) {
                // History arrives with its reasoning, possibly empty, as a
                // leading think block; the template trims both parts.
                const turn = splitLeadingThink(content);
                try appendBytes(buf, &pos, "<|im_start|>assistant\n<think>");
                try appendBytes(buf, &pos, if (turn) |t| t.reasoning else "");
                try appendBytes(buf, &pos, "</think>");
                try appendBytes(buf, &pos, if (turn) |t| t.answer else std.mem.trim(u8, content, " \t\r\n"));
                try appendBytes(buf, &pos, "<|im_end|>\n");
            } else if (std.mem.eql(u8, role, "tool")) {
                try appendBytes(buf, &pos, "<|im_start|>tool\n");
                try appendBytes(buf, &pos, content);
                try appendBytes(buf, &pos, "\n<|im_end|>\n");
            } else {
                try appendBytes(buf, &pos, "<|im_start|>");
                try appendBytes(buf, &pos, if (std.mem.eql(u8, role, "developer")) "system" else role);
                try appendBytes(buf, &pos, "\n");
                try appendBytes(buf, &pos, content);
                try appendBytes(buf, &pos, "<|im_end|>\n");
            }
        }
        if (options.add_generation_prompt) {
            try appendBytes(buf, &pos, if (thinking) "<|im_start|>assistant\n<think>" else "<|im_start|>assistant\n<think></think>");
        }
        return buf[0..pos];
    }

    const ThinkSplit = struct { reasoning: []const u8, answer: []const u8 };

    /// An assistant turn that opens with a closed `<think>` block: the
    /// reasoning in it and the answer after it, both trimmed. Null without one.
    fn splitLeadingThink(content: []const u8) ?ThinkSplit {
        const ws = " \t\r\n";
        const text = std.mem.trimStart(u8, content, ws);
        if (!std.mem.startsWith(u8, text, "<think>")) return null;
        const close = std.mem.indexOf(u8, text, "</think>") orelse return null;
        return .{
            .reasoning = std.mem.trim(u8, text["<think>".len..close], ws),
            .answer = std.mem.trim(u8, text[close + "</think>".len ..], ws),
        };
    }

    /// Whether the embedded template is Muse Glimmer 1.5's. It speaks 1.0's
    /// turn protocol (`.atem`) behind another system turn: its own opening
    /// line, a numeric reasoning strength and a description of the recipients.
    pub fn isMuseGlimmer15Template(self: *const Tokenizer) bool {
        const tmpl = self.chat_template orelse return false;
        return self.detectTemplateKind() == .atem and std.mem.indexOf(u8, tmpl, "reasoning_effort_map") != null;
    }

    /// Whether the chat template states a request's `reasoning_effort`.
    pub fn statesReasoningEffort(self: *const Tokenizer) bool {
        return self.isQwen4Template() or self.isMuseGlimmer15Template() or self.detectTemplateKind() == .inkling2;
    }

    /// Caller text as Glimmer 1.5's template writes it: control sequences are
    /// broken up so that they cannot be tokenized as structure and, in the
    /// instructions, "reasoning effort" becomes "reasoning strength".
    fn appendMuseText(buf: []u8, pos: *usize, text: []const u8, instructions: bool) !void {
        const swaps = [_][2][]const u8{
            .{ "<|", "< |" },
            .{ "<image>", "< image>" },
            .{ "<video>", "< video>" },
            .{ "Reasoning effort", "Reasoning strength" },
            .{ "Reasoning Effort", "Reasoning Strength" },
            .{ "reasoning effort", "reasoning strength" },
            .{ "REASONING EFFORT", "REASONING STRENGTH" },
        };
        var done: usize = 0;
        var i: usize = 0;
        while (i < text.len) {
            const swap = for (swaps[0..if (instructions) swaps.len else 3]) |s| {
                if (std.mem.startsWith(u8, text[i..], s[0])) break s;
            } else {
                i += 1;
                continue;
            };
            try appendBytes(buf, pos, text[done..i]);
            try appendBytes(buf, pos, swap[1]);
            i += swap[0].len;
            done = i;
        }
        try appendBytes(buf, pos, text[done..]);
    }

    /// The tools for the prompt of a model that gives every call a message of
    /// its own (`channel_tools.zig`).
    fn channelTools(options: ChatTemplateOptions) []const tool_format_mod.ToolDefinition {
        const format = options.tool_format orelse return &.{};
        return if (format.channel_calls) options.tools else &.{};
    }

    fn appendToolDefinitions(buf: []u8, pos: *usize, dialect: tool_format_mod.channel_tools.Dialect, tools: []const tool_format_mod.ToolDefinition, options: ChatTemplateOptions) !void {
        const a = options.tool_render_allocator orelse return error.MissingToolRenderAllocator;
        var text: std.ArrayList(u8) = .empty;
        defer text.deinit(a);
        try tool_format_mod.channel_tools.appendDefinitions(dialect, &text, a, tools, options.require_tool_call);
        try appendBytes(buf, pos, text.items);
    }

    /// Muse Glimmer 1.5's chat template. The model always reasons
    /// first, on the `self` channel; the system turn states how much. That is
    /// the request's `reasoning_effort`, else the template's default (`xhigh`),
    /// or the lowest strength when thinking is off.
    fn applyMuseGlimmer15Template(roles: []const []const u8, contents: []const []const u8, options: ChatTemplateOptions, buf: []u8) ![]const u8 {
        const strength: []const u8 = if (options.reasoning_effort) |effort| switch (effort) {
            .off, .minimal, .low => "8",
            .medium => "32",
            .high => "256",
            .xhigh => "512",
        } else if (options.enable_thinking orelse true) "512" else "8";
        var pos: usize = 0;
        var date_buf: [10]u8 = undefined;
        try appendBytes(buf, &pos, "<|start|>system<|message|>You are an open source large language model trained by Meta Superintelligence Labs\n\nKnowledge cutoff: 2026-02-28.\n\nCurrent date: ");
        try appendBytes(buf, &pos, options.current_date orelse currentUtcDate(&date_buf));
        try appendBytes(buf, &pos, ".\n\n");
        // An opening system or developer turn is the instructions.
        var first: usize = 0;
        var states_strength = false;
        if (roles.len > 0 and (std.mem.eql(u8, roles[0], "system") or std.mem.eql(u8, roles[0], "developer"))) {
            first = 1;
            if (contents[0].len > 0) {
                const start = pos;
                try appendMuseText(buf, &pos, contents[0], true);
                states_strength = std.ascii.findIgnoreCase(buf[start..pos], "reasoning strength:") != null;
                try appendBytes(buf, &pos, "\n\n");
            }
        }
        const tools = channelTools(options);
        if (tools.len > 0) {
            try appendToolDefinitions(buf, &pos, .glimmer, tools, options);
            try appendBytes(buf, &pos, "\n\n");
        }
        if (!states_strength) {
            try appendBytes(buf, &pos, "Reasoning strength: ");
            try appendBytes(buf, &pos, strength);
            try appendBytes(buf, &pos, ".\n\n");
        }
        try appendBytes(buf, &pos, "Use the appropriate recipient for each message:\n\n" ++
            "- \"self\": private reasoning and tool planning.\n" ++
            "- \"commentary\": user-visible intermediate updates while the assistant will continue working, including messages sent to the user before or between tool calls.\n");
        if (tools.len > 0) try appendBytes(buf, &pos, "- \"tool\" or \"[tool name]\": the name of the tool to call.\n");
        try appendBytes(buf, &pos, "- \"user\": messages that end the assistant turn, such as a completed response or clarification question that waits for the user's reply; do not use for pre-tool updates or partial responses.\n\n" ++
            "# Valid recipients: \"self\", \"commentary\", ");
        if (tools.len > 0) {
            try appendBytes(buf, &pos, "\"[func_name] (e.g., ");
            try appendMuseText(buf, &pos, tools[0].name, false);
            try appendBytes(buf, &pos, ")\", ");
        }
        try appendBytes(buf, &pos, "\"user\".<|eot|>");
        for (roles[first..], contents[first..]) |role, content| {
            if (role.len == 0) {
                // A turn that is whole already: calls and their results.
                try appendBytes(buf, &pos, content);
                continue;
            }
            if (std.mem.eql(u8, role, "assistant")) {
                // History arrives with its reasoning as a leading think block.
                const turn = splitLeadingThink(content);
                const reasoning: []const u8 = if (turn) |t| t.reasoning else "";
                const answer = if (turn) |t| t.answer else content;
                if (reasoning.len > 0) {
                    try appendBytes(buf, &pos, "<|start|>assistant to=self<|message|>");
                    try appendMuseText(buf, &pos, reasoning, false);
                    try appendBytes(buf, &pos, "<|eom|>");
                }
                if (answer.len == 0 and reasoning.len > 0) continue;
                try appendBytes(buf, &pos, "<|start|>assistant to=user<|message|>");
                try appendMuseText(buf, &pos, answer, false);
            } else {
                try appendBytes(buf, &pos, "<|start|>");
                try appendBytes(buf, &pos, role);
                try appendBytes(buf, &pos, "<|message|>");
                try appendMuseText(buf, &pos, content, false);
            }
            try appendBytes(buf, &pos, "<|eot|>");
        }
        if (options.add_generation_prompt) try appendBytes(buf, &pos, "<|start|>assistant");
        return buf[0..pos];
    }

    /// The level Inkling 2's template states: the request's `reasoning_effort`,
    /// else `high`, or none when thinking is off. The model reasons a little
    /// even at 0.
    fn inklingEffort(options: ChatTemplateOptions) []const u8 {
        return if (options.reasoning_effort) |effort| switch (effort) {
            .off => "0",
            .minimal => "0.1",
            .low => "0.2",
            .medium => "0.7",
            .high => "0.9",
            .xhigh => "0.99",
        } else if (options.enable_thinking orelse true) "0.9" else "0";
    }

    fn appendInklingEffort(buf: []u8, effort: []const u8) !usize {
        const rendered = std.fmt.bufPrint(buf, "<|message_system|><|content_text|>Thinking effort level: {s}<|end_message|>", .{effort}) catch return error.BufferTooSmall;
        return rendered.len;
    }

    /// Format a conversation into a model prompt with fine-grained rendering control.
    /// Dispatches to the appropriate template renderer (ChatML, Llama-3, Gemma, OpenAI-MoE,
    /// or generic) based on `detectTemplateKind()`.  Supports optional thinking tags,
    /// tool definitions, forced tool-call prefills, and generation-prompt suffixes.
    /// @param roles Parallel slice of role strings (e.g. "user", "assistant", "system").
    /// @param contents Parallel slice of message body strings.
    /// @param options Rendering options; see `ChatTemplateOptions` for details.
    /// @param buf Caller-supplied output buffer that receives the formatted prompt.
    /// @returns A slice of `buf` containing the rendered prompt.
    pub fn applyChatTemplateWithOptions(self: *const Tokenizer, roles: []const []const u8, contents: []const []const u8, options: ChatTemplateOptions, buf: []u8) ![]const u8 {
        var pos: usize = 0;
        const template_kind = self.detectTemplateKind();
        const supports_thinking = self.supportsThinkingToggle();
        const n = @min(roles.len, contents.len);
        switch (template_kind) {
            .chatml => {
                if (self.isQwen4Template()) return applyQwen4Template(roles[0..n], contents[0..n], options, buf);
                if (self.templateStartsWithBos()) {
                    const bos_text = self.vocab[self.bos_id.?];
                    if (pos + bos_text.len > buf.len) return error.BufferTooSmall;
                    @memcpy(buf[pos .. pos + bos_text.len], bos_text);
                    pos += bos_text.len;
                }
                // Tool rendering uses a caller-supplied allocator for transient
                // scratch buffers. When neither tools nor a tool_format are set
                // (the common path), tool_alloc is never touched, so the field
                // is permitted to be null in that case.
                const needs_tool_alloc = options.tool_format != null or options.tools.len > 0;
                const tool_alloc: std.mem.Allocator = if (needs_tool_alloc)
                    options.tool_render_allocator orelse return error.MissingToolRenderAllocator
                else
                    undefined;

                var tools_rendered = false;
                var i: usize = 0;
                while (i < n) : (i += 1) {
                    const is_tool = std.mem.eql(u8, roles[i], "tool");

                    if (is_tool and options.tool_format != null) {
                        // Aggregate consecutive tool results into a single user turn.
                        const prev_was_tool = i > 0 and std.mem.eql(u8, roles[i - 1], "tool");
                        if (!prev_was_tool) {
                            const open = std.fmt.bufPrint(buf[pos..], "<|im_start|>user\n", .{}) catch return error.BufferTooSmall;
                            pos += open.len;
                        }

                        var trbuf: std.ArrayList(u8) = .empty;
                        defer trbuf.deinit(tool_alloc);
                        try options.tool_format.?.renderToolResultMessage("", contents[i], &trbuf, tool_alloc);
                        if (pos + trbuf.items.len > buf.len) return error.BufferTooSmall;
                        @memcpy(buf[pos .. pos + trbuf.items.len], trbuf.items);
                        pos += trbuf.items.len;

                        // Close user turn only when next message is not also a tool.
                        const next_is_tool = (i + 1 < n) and std.mem.eql(u8, roles[i + 1], "tool");
                        if (!next_is_tool) {
                            const close = std.fmt.bufPrint(buf[pos..], "<|im_end|>\n", .{}) catch return error.BufferTooSmall;
                            pos += close.len;
                        }
                        continue;
                    }

                    const prepend_tools = !tools_rendered and options.tools.len > 0 and options.tool_format != null and
                        options.tool_format.?.native_xml and (std.mem.eql(u8, roles[i], "system") or std.mem.eql(u8, roles[i], "developer"));
                    const header = std.fmt.bufPrint(buf[pos..], "<|im_start|>{s}\n{s}", .{ roles[i], if (prepend_tools) @as([]const u8, "") else contents[i] }) catch return error.BufferTooSmall;
                    pos += header.len;

                    // Inject tool definitions into the first system/developer message.
                    if (!tools_rendered and options.tools.len > 0 and options.tool_format != null and
                        (std.mem.eql(u8, roles[i], "system") or std.mem.eql(u8, roles[i], "developer")))
                    {
                        var tool_buf: std.ArrayList(u8) = .empty;
                        defer tool_buf.deinit(tool_alloc);
                        try options.tool_format.?.renderToolDefinitions(options.tools, &tool_buf, tool_alloc);
                        if (pos + tool_buf.items.len > buf.len) return error.BufferTooSmall;
                        @memcpy(buf[pos .. pos + tool_buf.items.len], tool_buf.items);
                        pos += tool_buf.items.len;
                        if (options.require_tool_call) {
                            try appendBytes(buf, &pos, tool_call_required_note);
                        }
                        if (prepend_tools) {
                            const tail = std.fmt.bufPrint(buf[pos..], "\n\n{s}", .{contents[i]}) catch return error.BufferTooSmall;
                            pos += tail.len;
                        }
                        tools_rendered = true;
                    }

                    const close = std.fmt.bufPrint(buf[pos..], "<|im_end|>\n", .{}) catch return error.BufferTooSmall;
                    pos += close.len;
                }
                // If no system message but tools provided, add a synthetic system turn.
                if (!tools_rendered and options.tools.len > 0 and options.tool_format != null) {
                    const open = std.fmt.bufPrint(buf[pos..], "<|im_start|>system", .{}) catch return error.BufferTooSmall;
                    pos += open.len;
                    var tool_buf: std.ArrayList(u8) = .empty;
                    defer tool_buf.deinit(tool_alloc);
                    try options.tool_format.?.renderToolDefinitions(options.tools, &tool_buf, tool_alloc);
                    if (pos + tool_buf.items.len > buf.len) return error.BufferTooSmall;
                    @memcpy(buf[pos .. pos + tool_buf.items.len], tool_buf.items);
                    pos += tool_buf.items.len;
                    if (options.require_tool_call) {
                        try appendBytes(buf, &pos, tool_call_required_note);
                    }
                    const close = std.fmt.bufPrint(buf[pos..], "<|im_end|>\n", .{}) catch return error.BufferTooSmall;
                    pos += close.len;
                }
                if (options.add_generation_prompt) {
                    const suffix = if (options.forced_tool_call_name) |tool_name| blk: {
                        if (options.forced_tool_call_first_arg_name) |arg_name| {
                            break :blk std.fmt.bufPrint(buf[pos..], "<|im_start|>assistant\n<tool_call>\n{{\"name\":\"{s}\",\"arguments\":{{\"{s}\":", .{ tool_name, arg_name }) catch return error.BufferTooSmall;
                        }
                        break :blk std.fmt.bufPrint(buf[pos..], "<|im_start|>assistant\n<tool_call>\n{{\"name\":\"{s}\",\"arguments\":", .{tool_name}) catch return error.BufferTooSmall;
                    } else if (supports_thinking and !options.skip_thinking_template) blk: {
                        if (options.enable_thinking orelse false) {
                            break :blk std.fmt.bufPrint(buf[pos..], "<|im_start|>assistant\n<think>\n", .{}) catch return error.BufferTooSmall;
                        }
                        break :blk std.fmt.bufPrint(buf[pos..], "<|im_start|>assistant\n<think>\n\n</think>\n\n", .{}) catch return error.BufferTooSmall;
                    } else std.fmt.bufPrint(buf[pos..], "<|im_start|>assistant\n", .{}) catch return error.BufferTooSmall;
                    pos += suffix.len;
                }
            },
            .llama3 => {
                const header = std.fmt.bufPrint(buf[pos..], "<|begin_of_text|>", .{}) catch return error.BufferTooSmall;
                pos += header.len;
                for (0..n) |i| {
                    const written = std.fmt.bufPrint(buf[pos..], "<|start_header_id|>{s}<|end_header_id|>\n\n{s}<|eot_id|>", .{ roles[i], contents[i] }) catch return error.BufferTooSmall;
                    pos += written.len;
                }
                if (options.add_generation_prompt) {
                    const suffix = std.fmt.bufPrint(buf[pos..], "<|start_header_id|>assistant<|end_header_id|>\n\n", .{}) catch return error.BufferTooSmall;
                    pos += suffix.len;
                }
            },
            .gemma => {
                // Gemma format: <bos> + per-message <turn_start>role\ncontent<turn_end>\n
                // Gemma 2/3 use <start_of_turn>/<end_of_turn>, Gemma 4 uses <|turn>/<turn|>.
                const tmpl = self.chat_template orelse "";
                const is_gemma4 = std.mem.indexOf(u8, tmpl, "<|turn>") != null;
                const turn_start: []const u8 = if (is_gemma4) "<|turn>" else "<start_of_turn>";
                const turn_end: []const u8 = if (is_gemma4) "<turn|>" else "<end_of_turn>";
                const bos = std.fmt.bufPrint(buf[pos..], "<bos>", .{}) catch return error.BufferTooSmall;
                pos += bos.len;
                if (is_gemma4) {
                    var start_idx: usize = 0;
                    const thinking_enabled = options.enable_thinking orelse false;
                    const native_tools = options.tool_format != null and options.tool_format.?.native_gemma;
                    const legacy_tools = native_tools and options.tool_format.?.gemma_legacy_tool_template;
                    const has_tools = native_tools and options.tools.len > 0;
                    const has_leading_system = n > 0 and
                        (std.mem.eql(u8, roles[0], "system") or std.mem.eql(u8, roles[0], "developer"));
                    if (thinking_enabled or has_leading_system or has_tools) {
                        const system_turn = std.fmt.bufPrint(buf[pos..], "{s}system\n", .{turn_start}) catch return error.BufferTooSmall;
                        pos += system_turn.len;
                        if (thinking_enabled) {
                            const think_token = std.fmt.bufPrint(buf[pos..], "<|think|>{s}", .{if (has_tools and !legacy_tools) @as([]const u8, "\n") else ""}) catch return error.BufferTooSmall;
                            pos += think_token.len;
                        }
                        if (has_leading_system) {
                            try appendTrimmed(buf, &pos, contents[0]);
                            start_idx = 1;
                        }
                        if (has_tools) {
                            const a = options.tool_render_allocator orelse return error.MissingToolRenderAllocator;
                            var definitions: std.ArrayList(u8) = .empty;
                            defer definitions.deinit(a);
                            try options.tool_format.?.renderToolDefinitions(options.tools, &definitions, a);
                            if (options.require_tool_call) try definitions.appendSlice(a, "\nUse one of the declared functions in your response.\n");
                            if (pos + definitions.items.len > buf.len) return error.BufferTooSmall;
                            @memcpy(buf[pos..][0..definitions.items.len], definitions.items);
                            pos += definitions.items.len;
                        }
                        const system_end = std.fmt.bufPrint(buf[pos..], "{s}\n", .{turn_end}) catch return error.BufferTooSmall;
                        pos += system_end.len;
                    }
                    var model_turn_open = false;
                    var last_was_tool_response = false;
                    for (start_idx..n) |i| {
                        const is_tool = native_tools and std.mem.eql(u8, roles[i], "tool");
                        const is_model = std.mem.eql(u8, roles[i], "assistant");
                        if (is_tool) {
                            if (!model_turn_open) return error.InvalidToolHistory;
                            // prepareChatForTokenizer resolved the call ID and
                            // rendered this native response inside its model turn.
                            try appendTrimmed(buf, &pos, contents[i]);
                            last_was_tool_response = true;
                            if (i + 1 < n and !std.mem.eql(u8, roles[i + 1], "tool") and !std.mem.eql(u8, roles[i + 1], "assistant")) {
                                const end = std.fmt.bufPrint(buf[pos..], "{s}\n", .{turn_end}) catch return error.BufferTooSmall;
                                pos += end.len;
                                model_turn_open = false;
                            }
                            continue;
                        }
                        const rendered_role = if (is_model) "model" else roles[i];
                        if (!is_model or !model_turn_open or (legacy_tools and last_was_tool_response)) {
                            const prefix = std.fmt.bufPrint(buf[pos..], "{s}{s}\n", .{ turn_start, rendered_role }) catch return error.BufferTooSmall;
                            pos += prefix.len;
                        }
                        const has_calls = native_tools and is_model and std.mem.indexOf(u8, contents[i], "<|tool_call>") != null;
                        if (is_model and !has_calls) try appendGemma4ThinkingStripped(buf, &pos, contents[i]) else try appendTrimmed(buf, &pos, contents[i]);
                        last_was_tool_response = false;
                        const continues = native_tools and is_model and (has_calls or (i + 1 < n and std.mem.eql(u8, roles[i + 1], "assistant")));
                        if (continues) {
                            model_turn_open = true;
                            if (has_calls and (i + 1 == n or !std.mem.eql(u8, roles[i + 1], "tool"))) {
                                const response_start = std.fmt.bufPrint(buf[pos..], "<|tool_response>", .{}) catch return error.BufferTooSmall;
                                pos += response_start.len;
                            }
                        } else {
                            const suffix = std.fmt.bufPrint(buf[pos..], "{s}\n", .{turn_end}) catch return error.BufferTooSmall;
                            pos += suffix.len;
                            model_turn_open = false;
                        }
                    }
                    if (options.add_generation_prompt and !model_turn_open) {
                        const suffix = std.fmt.bufPrint(buf[pos..], "{s}model\n", .{turn_start}) catch return error.BufferTooSmall;
                        pos += suffix.len;
                        if (!options.skip_thinking_template and !thinking_enabled) {
                            const channel = std.fmt.bufPrint(buf[pos..], "<|channel>thought\n<channel|>", .{}) catch return error.BufferTooSmall;
                            pos += channel.len;
                        }
                    } else if (options.add_generation_prompt and last_was_tool_response and (legacy_tools != thinking_enabled)) {
                        const channel = std.fmt.bufPrint(buf[pos..], "<|channel>thought\n{s}", .{if (legacy_tools) @as([]const u8, "<channel|>") else ""}) catch return error.BufferTooSmall;
                        pos += channel.len;
                    }
                } else {
                    for (0..n) |i| {
                        const written = std.fmt.bufPrint(buf[pos..], "{s}{s}\n{s}{s}\n", .{ turn_start, roles[i], contents[i], turn_end }) catch return error.BufferTooSmall;
                        pos += written.len;
                    }
                    if (options.add_generation_prompt) {
                        const suffix = std.fmt.bufPrint(buf[pos..], "{s}model\n", .{turn_start}) catch return error.BufferTooSmall;
                        pos += suffix.len;
                    }
                }
            },
            .openai_moe => {
                // OpenAI MoE (gpt-oss): <|start|>role<|message|>content<|end|>
                for (0..n) |i| {
                    const end_tag = if (std.mem.eql(u8, roles[i], "assistant")) "<|return|>" else "<|end|>";
                    const written = std.fmt.bufPrint(buf[pos..], "<|start|>{s}<|message|>{s}{s}", .{ roles[i], contents[i], end_tag }) catch return error.BufferTooSmall;
                    pos += written.len;
                }
                if (options.add_generation_prompt) {
                    const channel = if (options.enable_thinking orelse false) "analysis" else "final";
                    const suffix = std.fmt.bufPrint(buf[pos..], "<|start|>assistant<|channel|>{s}<|message|>", .{channel}) catch return error.BufferTooSmall;
                    pos += suffix.len;
                }
            },
            .atem => {
                if (self.isMuseGlimmer15Template()) return applyMuseGlimmer15Template(roles[0..n], contents[0..n], options, buf);
                // ATEM (Muse Glimmer 1.0): <|start|>role<|message|>content<|eot|>,
                // assistant turns carry a `to=` recipient, reasoning streams on
                // the `to=self` channel ending with <|eom|>. Mirrors the GGUF
                // Jinja for the no-tools path, including its `strftime_now`
                // current-date line.
                const meta_tail = "\n\n# Valid recipients: \"self\", \"user\".<|eot|>";
                const reasoning_line = "\n\nReasoning strength: high.";
                var has_system = false;
                for (0..n) |i| {
                    if (std.mem.eql(u8, roles[i], "system")) has_system = true;
                }
                if (!has_system) {
                    var date_buf: [10]u8 = undefined;
                    const current_date = options.current_date orelse currentUtcDate(&date_buf);
                    const written = std.fmt.bufPrint(
                        buf[pos..],
                        "<|start|>system<|message|>You are a helpful AI assistant.\nKnowledge cutoff: 2026-01-04.\nCurrent date: {s}.{s}{s}",
                        .{ current_date, reasoning_line, meta_tail },
                    ) catch return error.BufferTooSmall;
                    pos += written.len;
                }
                for (0..n) |i| {
                    if (std.mem.eql(u8, roles[i], "system")) {
                        // Skip the injected reasoning directive when the caller
                        // already wrote one (either spelling), like the Jinja's
                        // "Reasoning effort" -> "Reasoning strength" normalize +
                        // containment check.
                        const has_reasoning_directive =
                            std.ascii.findIgnoreCase(contents[i], "reasoning strength") != null or
                            std.ascii.findIgnoreCase(contents[i], "reasoning effort") != null;
                        const written = std.fmt.bufPrint(
                            buf[pos..],
                            "<|start|>system<|message|>{s}{s}{s}",
                            .{ contents[i], if (has_reasoning_directive) "" else reasoning_line, meta_tail },
                        ) catch return error.BufferTooSmall;
                        pos += written.len;
                    } else if (std.mem.eql(u8, roles[i], "assistant")) {
                        const written = std.fmt.bufPrint(buf[pos..], "<|start|>assistant to=user<|message|>{s}<|eot|>", .{contents[i]}) catch return error.BufferTooSmall;
                        pos += written.len;
                    } else {
                        const written = std.fmt.bufPrint(buf[pos..], "<|start|>{s}<|message|>{s}<|eot|>", .{ roles[i], contents[i] }) catch return error.BufferTooSmall;
                        pos += written.len;
                    }
                }
                if (options.add_generation_prompt) {
                    const suffix = "<|start|>assistant";
                    if (pos + suffix.len > buf.len) return error.BufferTooSmall;
                    @memcpy(buf[pos..][0..suffix.len], suffix);
                    pos += suffix.len;
                }
            },
            .inkling2 => {
                const tools = channelTools(options);
                if (tools.len > 0) try appendToolDefinitions(buf, &pos, .inkling, tools, options);
                var effort_emitted = false;
                const effort = inklingEffort(options);
                for (0..n) |i| {
                    const role = roles[i];
                    const system = std.mem.eql(u8, role, "system") or std.mem.eql(u8, role, "developer");
                    if (!system and !effort_emitted) {
                        pos += try appendInklingEffort(buf[pos..], effort);
                        effort_emitted = true;
                    }
                    if (role.len == 0) {
                        // A turn that is whole already: calls and their results.
                        try appendBytes(buf, &pos, contents[i]);
                        continue;
                    }
                    const speaker: []const u8 = if (system)
                        "system"
                    else if (std.mem.eql(u8, role, "user"))
                        "user"
                    else if (std.mem.eql(u8, role, "assistant"))
                        "model"
                    else if (std.mem.eql(u8, role, "tool"))
                        "tool"
                    else
                        return error.InvalidChatRole;
                    const model = std.mem.eql(u8, speaker, "model");
                    // History arrives with its reasoning as a leading think block.
                    const turn: ?ThinkSplit = if (model) splitLeadingThink(contents[i]) else null;
                    const text = if (turn) |t| t.answer else contents[i];
                    const reasoning = if (turn) |t| t.reasoning else "";
                    if (reasoning.len > 0) {
                        try appendBytes(buf, &pos, "<|message_model|><|content_thinking|>");
                        try appendBytes(buf, &pos, reasoning);
                        try appendBytes(buf, &pos, "<|end_message|>");
                    }
                    if (text.len > 0 or reasoning.len == 0) {
                        const line = std.fmt.bufPrint(buf[pos..], "<|message_{s}|><|content_text|>{s}<|end_message|>", .{ speaker, text }) catch return error.BufferTooSmall;
                        pos += line.len;
                    }
                    if (model) try appendBytes(buf, &pos, "<|content_model_end_sampling|>");
                }
                if (!effort_emitted) pos += try appendInklingEffort(buf[pos..], effort);
            },
            .generic => {
                for (0..n) |i| {
                    const written = std.fmt.bufPrint(buf[pos..], "[{s}]: {s}\n", .{ roles[i], contents[i] }) catch return error.BufferTooSmall;
                    pos += written.len;
                }
            },
        }
        return buf[0..pos];
    }

    /// Enumeration of recognized chat-template families used for prompt formatting.
    /// `generic` is the fallback for templates that do not match any known pattern.
    pub const TemplateKind = enum { chatml, llama3, gemma, openai_moe, atem, inkling2, generic };

    /// Return the detected chat template kind as a human-readable string (e.g. "chatml", "openai_moe").
    pub fn detectTemplateKindName(self: *const Tokenizer) []const u8 {
        return @tagName(self.detectTemplateKind());
    }

    /// Classify the embedded chat template into a known family. Used by the
    /// chat completions path to pick the right special tokens, generation
    /// suffix, and tool-call format. Returns `.chatml` when no template is
    /// embedded (the safest default for most Qwen-family GGUFs).
    pub fn detectTemplateKind(self: *const Tokenizer) TemplateKind {
        const tmpl = self.chat_template orelse return .chatml;
        if (std.mem.indexOf(u8, tmpl, "<|content_model_end_sampling|>") != null and
            std.mem.indexOf(u8, tmpl, "<|message_model|>") != null) return .inkling2;
        if (std.mem.indexOf(u8, tmpl, "im_start") != null) return .chatml;
        if (std.mem.indexOf(u8, tmpl, "start_header_id") != null) return .llama3;
        if (std.mem.indexOf(u8, tmpl, "start_of_turn") != null or
            std.mem.indexOf(u8, tmpl, "<|turn>") != null) return .gemma;
        // ATEM (Muse Glimmer) also uses <|start|>/<|message|>, so match its
        // unique tool-call marker before the gpt-oss harmony check.
        if (std.mem.indexOf(u8, tmpl, "<atem:") != null) return .atem;
        if (std.mem.indexOf(u8, tmpl, "<|start|>") != null and
            std.mem.indexOf(u8, tmpl, "<|message|>") != null) return .openai_moe;
        return .generic;
    }

    /// Release all tokenizer-owned resources: vocabulary, reverse-lookup map, merges, merge-rank cache, and optional score arrays.
    pub fn deinit(self: *Tokenizer) void {
        if (self.merge_ranks_ready) {
            var it = self.merge_ranks.iterator();
            while (it.next()) |entry| self.allocator.free(@constCast(entry.key_ptr.*));
            self.merge_ranks.deinit();
            self.merge_ranks_ready = false;
        }
        if (self.scores) |s| self.allocator.free(s);
        if (self.special_token_mask) |m| self.allocator.free(m);
        if (self.eog_ids_owned) self.allocator.free(self.eog_ids);
        self.allocator.free(self.merges);
        self.token_to_id.deinit();
        self.allocator.free(self.vocab);
    }
};

test "Tokenizer findByteToken" {
    var tok = Tokenizer{
        .vocab = &.{},
        .token_to_id = std.StringHashMap(u32).init(std.testing.allocator),
        .merges = &.{},
        .scores = null,
        .bos_id = 1,
        .eos_id = 2,
        .prepend_bos = true,
        .allocator = std.testing.allocator,
    };
    defer tok.token_to_id.deinit();

    // With empty vocab, should fall back to byte value
    try std.testing.expectEqual(@as(u32, 65), tok.findByteToken(65));
}

test "shouldPrependBos is false when BOS metadata is absent" {
    var tok = Tokenizer{
        .vocab = &.{},
        .token_to_id = std.StringHashMap(u32).init(std.testing.allocator),
        .merges = &.{},
        .scores = null,
        .bos_id = null,
        .eos_id = 2,
        .prepend_bos = false,
        .allocator = std.testing.allocator,
    };
    defer tok.token_to_id.deinit();

    try std.testing.expect(!tok.shouldPrependBos());
    try std.testing.expectEqual(@as(u32, 2), tok.bosId());
}

test "templateStartsWithBos only for templates that open with bos_token" {
    var tok = Tokenizer{
        .vocab = &.{ "<s>", "</s>" },
        .token_to_id = std.StringHashMap(u32).init(std.testing.allocator),
        .merges = &.{},
        .scores = null,
        .bos_id = 0,
        .eos_id = 1,
        .prepend_bos = false,
        .allocator = std.testing.allocator,
    };
    defer tok.token_to_id.deinit();

    for ([_][]const u8{
        "{{- bos_token }}{%- for message in messages %}<|im_start|>",
        "\n{{ bos_token }}<|im_start|>",
        "{{bos_token}}<|im_start|>",
        "{{+ bos_token }}<|im_start|>",
        "{{-\n\tbos_token\r\n-}}<|im_start|>",
    }) |template| {
        tok.chat_template = template;
        try std.testing.expect(tok.templateStartsWithBos());
    }
    for ([_][]const u8{
        "{%- for message in messages %}<|im_start|>{{ bos_token }}",
        "{{- bos_token if false else '' }}<|im_start|>",
        "{{ bos_token_id }}<|im_start|>",
        "{{ bos_token | replace('<s>', '') }}<|im_start|>",
        "{{ bos_token + 'other' }}<|im_start|>",
        "{{- bos_token",
        "{{ --bos_token }}<|im_start|>",
        "{{ bos_token +}}<|im_start|>",
    }) |template| {
        tok.chat_template = template;
        try std.testing.expect(!tok.templateStartsWithBos());
    }
    tok.chat_template = null;
    try std.testing.expect(!tok.templateStartsWithBos());
    tok.chat_template = "{{- bos_token }}<|im_start|>";
    tok.bos_id = null;
    try std.testing.expect(!tok.templateStartsWithBos());
    tok.bos_id = 2;
    try std.testing.expect(!tok.templateStartsWithBos());
}

test "ChatML renders and encodes an explicit BOS exactly once" {
    const vocab = [_][]const u8{ "<s>", "</s>", "<|im_start|>", "<|im_end|>", "h", "i" };
    var tok = Tokenizer{
        .vocab = &vocab,
        .token_to_id = std.StringHashMap(u32).init(std.testing.allocator),
        .merges = &.{},
        .scores = null,
        .bos_id = 0,
        .eos_id = 1,
        // MiniCPM5 disables automatic BOS but explicitly emits it in Jinja.
        .prepend_bos = false,
        .allocator = std.testing.allocator,
    };
    defer tok.token_to_id.deinit();
    for (vocab, 0..) |text, id| try tok.token_to_id.put(text, @intCast(id));

    const turns = "{%- for message in messages %}<|im_start|>{{ message['role'] }}\n{{ message['content'] }}<|im_end|>\n{% endfor %}{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}";
    const expected = "<s><|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n";
    var buf: [256]u8 = undefined;
    for ([_][]const u8{ "{{- bos_token }}" ++ turns, "{{-\n\tbos_token -}}" ++ turns }) |template| {
        tok.chat_template = template;
        const rendered = try tok.applyChatTemplate(&.{"user"}, &.{"hi"}, &buf);
        // Golden text from the corresponding Jinja render, before encoding.
        try std.testing.expectEqualStrings(expected, rendered);
        const ids = try tok.encodePrompt(rendered, std.testing.allocator);
        defer std.testing.allocator.free(ids);
        try std.testing.expectEqual(@as(u32, 0), ids[0]);
        try std.testing.expectEqual(@as(usize, 1), std.mem.count(u32, ids, &.{0}));
        tok.prepend_bos = true;
        const auto_ids = try tok.encodePrompt(rendered, std.testing.allocator);
        defer std.testing.allocator.free(auto_ids);
        try std.testing.expectEqualSlices(u32, ids, auto_ids);
        tok.prepend_bos = false;

        const history = try tok.applyChatTemplateWithOptions(&.{"user"}, &.{"hi"}, .{ .add_generation_prompt = false }, &buf);
        try std.testing.expectEqualStrings("<s><|im_start|>user\nhi<|im_end|>\n", history);
        var tiny: [2]u8 = undefined;
        try std.testing.expectError(error.BufferTooSmall, tok.applyChatTemplate(&.{"user"}, &.{"hi"}, &tiny));
    }

    tok.chat_template = "{{- bos_token if false else '' }}" ++ turns;
    const suppressed = try tok.applyChatTemplate(&.{"user"}, &.{"hi"}, &buf);
    try std.testing.expectEqualStrings(expected[3..], suppressed);
    const suppressed_ids = try tok.encodePrompt(suppressed, std.testing.allocator);
    defer std.testing.allocator.free(suppressed_ids);
    try std.testing.expectEqual(@as(u32, 2), suppressed_ids[0]);

    // Raw completions still follow metadata rather than the chat template.
    const raw_ids = try tok.encodePrompt("hi", std.testing.allocator);
    defer std.testing.allocator.free(raw_ids);
    try std.testing.expectEqualSlices(u32, &.{ 4, 5 }, raw_ids);
    tok.prepend_bos = true;
    const raw_auto_ids = try tok.encodePrompt("hi", std.testing.allocator);
    defer std.testing.allocator.free(raw_auto_ids);
    try std.testing.expectEqualSlices(u32, &.{ 0, 4, 5 }, raw_auto_ids);
}

test "initFromGGUF populates merge_ranks cache when merges are present" {
    // Regression guard for the BPE merge-rank cache. If initFromGGUF ever
    // stops populating merge_ranks, every applyMerges call will hit the
    // fallback path and rebuild a 151k-entry hashmap per chat chunk —
    // which made each chat request after the first take tens of minutes.
    const allocator = std.testing.allocator;

    var gf = gguf.GGUFFile{
        .version = .v3,
        .tensor_count = 0,
        .metadata = .{},
        .tensors = .empty,
        .tensor_data_offset = 0,
        .allocator = allocator,
    };
    defer gf.deinit();

    const tokens = try allocator.alloc(gguf.MetadataValue, 4);
    tokens[0] = .{ .string = try allocator.dupe(u8, "a") };
    tokens[1] = .{ .string = try allocator.dupe(u8, "b") };
    tokens[2] = .{ .string = try allocator.dupe(u8, "ab") };
    tokens[3] = .{ .string = try allocator.dupe(u8, "c") };

    const merges = try allocator.alloc(gguf.MetadataValue, 1);
    merges[0] = .{ .string = try allocator.dupe(u8, "a b") };

    try gf.metadata.put(allocator, try allocator.dupe(u8, "tokenizer.ggml.tokens"), .{ .array = tokens });
    try gf.metadata.put(allocator, try allocator.dupe(u8, "tokenizer.ggml.merges"), .{ .array = merges });
    try gf.metadata.put(allocator, try allocator.dupe(u8, "tokenizer.ggml.model"), .{ .string = try allocator.dupe(u8, "gpt2") });
    try gf.metadata.put(allocator, try allocator.dupe(u8, "general.architecture"), .{ .string = try allocator.dupe(u8, "qwen35") });
    try gf.metadata.put(allocator, try allocator.dupe(u8, "tokenizer.ggml.eos_token_id"), .{ .uint32 = 3 });

    var tok = try Tokenizer.initFromGGUF(&gf, allocator);
    defer tok.deinit();

    try std.testing.expect(tok.merge_ranks_ready);
    try std.testing.expectEqual(@as(u32, 0), tok.merge_ranks.get("a b").?);
}

test "initFromGGUF omits BOS for qwen35 family (no BOS in GGUF)" {
    const allocator = std.testing.allocator;

    var gf = gguf.GGUFFile{
        .version = .v3,
        .tensor_count = 0,
        .metadata = .{},
        .tensors = .empty,
        .tensor_data_offset = 0,
        .allocator = allocator,
    };
    defer gf.deinit();

    const tokens = try allocator.alloc(gguf.MetadataValue, 3);
    tokens[0] = .{ .string = try allocator.dupe(u8, "a") };
    tokens[1] = .{ .string = try allocator.dupe(u8, "b") };
    tokens[2] = .{ .string = try allocator.dupe(u8, "c") };

    try gf.metadata.put(allocator, try allocator.dupe(u8, "tokenizer.ggml.tokens"), .{ .array = tokens });
    try gf.metadata.put(allocator, try allocator.dupe(u8, "tokenizer.ggml.model"), .{ .string = try allocator.dupe(u8, "gpt2") });
    try gf.metadata.put(allocator, try allocator.dupe(u8, "general.architecture"), .{ .string = try allocator.dupe(u8, "qwen35") });
    try gf.metadata.put(allocator, try allocator.dupe(u8, "tokenizer.ggml.eos_token_id"), .{ .uint32 = 2 });

    var tok = try Tokenizer.initFromGGUF(&gf, allocator);
    defer tok.deinit();

    // Qwen3.5 GGUFs omit BOS metadata — should NOT prepend BOS
    try std.testing.expect(!tok.shouldPrependBos());
}

test "initFromGGUF omits BOS and uses BPE for qwen3_5 aliases" {
    const allocator = std.testing.allocator;

    var gf = gguf.GGUFFile{
        .version = .v3,
        .tensor_count = 0,
        .metadata = .{},
        .tensors = .empty,
        .tensor_data_offset = 0,
        .allocator = allocator,
    };
    defer gf.deinit();

    const tokens = try allocator.alloc(gguf.MetadataValue, 4);
    tokens[0] = .{ .string = try allocator.dupe(u8, "a") };
    tokens[1] = .{ .string = try allocator.dupe(u8, "b") };
    tokens[2] = .{ .string = try allocator.dupe(u8, "ab") };
    tokens[3] = .{ .string = try allocator.dupe(u8, "c") };

    const merges = try allocator.alloc(gguf.MetadataValue, 1);
    merges[0] = .{ .string = try allocator.dupe(u8, "a b") };

    try gf.metadata.put(allocator, try allocator.dupe(u8, "tokenizer.ggml.tokens"), .{ .array = tokens });
    try gf.metadata.put(allocator, try allocator.dupe(u8, "tokenizer.ggml.merges"), .{ .array = merges });
    try gf.metadata.put(allocator, try allocator.dupe(u8, "tokenizer.ggml.model"), .{ .string = try allocator.dupe(u8, "gpt2") });
    try gf.metadata.put(allocator, try allocator.dupe(u8, "tokenizer.ggml.pre"), .{ .string = try allocator.dupe(u8, "qwen3_5") });
    try gf.metadata.put(allocator, try allocator.dupe(u8, "general.architecture"), .{ .string = try allocator.dupe(u8, "qwen3_5") });
    try gf.metadata.put(allocator, try allocator.dupe(u8, "tokenizer.ggml.bos_token_id"), .{ .uint32 = 0 });
    try gf.metadata.put(allocator, try allocator.dupe(u8, "tokenizer.ggml.eos_token_id"), .{ .uint32 = 3 });

    var tok = try Tokenizer.initFromGGUF(&gf, allocator);
    defer tok.deinit();

    try std.testing.expect(!tok.shouldPrependBos());
    try std.testing.expectEqual(Tokenizer.Pretokenizer.qwen35, tok.pretokenizer);
}

test "initFromGGUF omits BOS for gpt-oss prompts by default" {
    const allocator = std.testing.allocator;

    var gf = gguf.GGUFFile{
        .version = .v3,
        .tensor_count = 0,
        .metadata = .{},
        .tensors = .empty,
        .tensor_data_offset = 0,
        .allocator = allocator,
    };
    defer gf.deinit();

    const tokens = try allocator.alloc(gguf.MetadataValue, 3);
    tokens[0] = .{ .string = try allocator.dupe(u8, "a") };
    tokens[1] = .{ .string = try allocator.dupe(u8, "b") };
    tokens[2] = .{ .string = try allocator.dupe(u8, "c") };

    try gf.metadata.put(allocator, try allocator.dupe(u8, "tokenizer.ggml.tokens"), .{ .array = tokens });
    try gf.metadata.put(allocator, try allocator.dupe(u8, "tokenizer.ggml.model"), .{ .string = try allocator.dupe(u8, "gpt2") });
    try gf.metadata.put(allocator, try allocator.dupe(u8, "general.architecture"), .{ .string = try allocator.dupe(u8, "gpt-oss") });
    try gf.metadata.put(allocator, try allocator.dupe(u8, "tokenizer.ggml.bos_token_id"), .{ .uint32 = 199998 });
    try gf.metadata.put(allocator, try allocator.dupe(u8, "tokenizer.ggml.eos_token_id"), .{ .uint32 = 200002 });

    var tok = try Tokenizer.initFromGGUF(&gf, allocator);
    defer tok.deinit();

    try std.testing.expect(!tok.shouldPrependBos());
}

test "initFromGGUF prepends BOS for gemma4 even when add_bos_token=false" {
    const allocator = std.testing.allocator;

    var gf = gguf.GGUFFile{
        .version = .v3,
        .tensor_count = 0,
        .metadata = .{},
        .tensors = .empty,
        .tensor_data_offset = 0,
        .allocator = allocator,
    };
    defer gf.deinit();

    const tokens = try allocator.alloc(gguf.MetadataValue, 3);
    tokens[0] = .{ .string = try allocator.dupe(u8, "a") };
    tokens[1] = .{ .string = try allocator.dupe(u8, "b") };
    tokens[2] = .{ .string = try allocator.dupe(u8, "<bos>") };

    try gf.metadata.put(allocator, try allocator.dupe(u8, "tokenizer.ggml.tokens"), .{ .array = tokens });
    try gf.metadata.put(allocator, try allocator.dupe(u8, "tokenizer.ggml.model"), .{ .string = try allocator.dupe(u8, "gemma4") });
    try gf.metadata.put(allocator, try allocator.dupe(u8, "general.architecture"), .{ .string = try allocator.dupe(u8, "gemma4") });
    try gf.metadata.put(allocator, try allocator.dupe(u8, "tokenizer.ggml.bos_token_id"), .{ .uint32 = 2 });
    try gf.metadata.put(allocator, try allocator.dupe(u8, "tokenizer.ggml.eos_token_id"), .{ .uint32 = 1 });
    try gf.metadata.put(allocator, try allocator.dupe(u8, "tokenizer.ggml.add_bos_token"), .{ .bool_ = false });

    var tok = try Tokenizer.initFromGGUF(&gf, allocator);
    defer tok.deinit();

    try std.testing.expect(tok.shouldPrependBos());
}

test "initFromGGUF respects gemma4 add_bos_token=true" {
    const allocator = std.testing.allocator;

    var gf = gguf.GGUFFile{
        .version = .v3,
        .tensor_count = 0,
        .metadata = .{},
        .tensors = .empty,
        .tensor_data_offset = 0,
        .allocator = allocator,
    };
    defer gf.deinit();

    const tokens = try allocator.alloc(gguf.MetadataValue, 3);
    tokens[0] = .{ .string = try allocator.dupe(u8, "a") };
    tokens[1] = .{ .string = try allocator.dupe(u8, "b") };
    tokens[2] = .{ .string = try allocator.dupe(u8, "<bos>") };

    try gf.metadata.put(allocator, try allocator.dupe(u8, "tokenizer.ggml.tokens"), .{ .array = tokens });
    try gf.metadata.put(allocator, try allocator.dupe(u8, "tokenizer.ggml.model"), .{ .string = try allocator.dupe(u8, "gemma4") });
    try gf.metadata.put(allocator, try allocator.dupe(u8, "general.architecture"), .{ .string = try allocator.dupe(u8, "gemma4") });
    try gf.metadata.put(allocator, try allocator.dupe(u8, "tokenizer.ggml.bos_token_id"), .{ .uint32 = 2 });
    try gf.metadata.put(allocator, try allocator.dupe(u8, "tokenizer.ggml.eos_token_id"), .{ .uint32 = 1 });
    try gf.metadata.put(allocator, try allocator.dupe(u8, "tokenizer.ggml.add_bos_token"), .{ .bool_ = true });

    var tok = try Tokenizer.initFromGGUF(&gf, allocator);
    defer tok.deinit();

    try std.testing.expect(tok.shouldPrependBos());
}

test "preparePromptTokens skips BOS when prepend_bos is false" {
    var tok = Tokenizer{
        .vocab = &.{},
        .token_to_id = std.StringHashMap(u32).init(std.testing.allocator),
        .merges = &.{},
        .bos_id = @as(u32, 11),
        .eos_id = 42,
        .prepend_bos = false,
        .scores = null,
        .allocator = std.testing.allocator,
    };
    defer tok.token_to_id.deinit();

    const raw = [_]u32{ 760, 6511, 314, 9338, 369 };
    const prompt = try tok.preparePromptTokens(&raw);
    defer std.testing.allocator.free(prompt);

    try std.testing.expectEqualSlices(u32, &raw, prompt);
}

test "preparePromptTokens prepends BOS when prepend_bos is true" {
    var tok = Tokenizer{
        .vocab = &.{},
        .token_to_id = std.StringHashMap(u32).init(std.testing.allocator),
        .merges = &.{},
        .bos_id = 1,
        .eos_id = 2,
        .prepend_bos = true,
        .scores = null,
        .allocator = std.testing.allocator,
    };
    defer tok.token_to_id.deinit();

    const raw = [_]u32{ 10, 20, 30 };
    const prompt = try tok.preparePromptTokens(&raw);
    defer std.testing.allocator.free(prompt);

    try std.testing.expectEqual(@as(usize, 4), prompt.len);
    try std.testing.expectEqual(@as(u32, 1), prompt[0]);
    try std.testing.expectEqualSlices(u32, &raw, prompt[1..]);
}

test "decodeToken converts GPT-2 leading-space marker back to ASCII space" {
    const vocab = [_][]const u8{"\xC4\xA0Paris"};
    var tok = Tokenizer{
        .vocab = &vocab,
        .token_to_id = std.StringHashMap(u32).init(std.testing.allocator),
        .merges = &.{},
        .scores = null,
        .bos_id = 1,
        .eos_id = 2,
        .prepend_bos = true,
        .allocator = std.testing.allocator,
    };
    defer tok.token_to_id.deinit();

    var buf: [32]u8 = undefined;
    const decoded = tok.decodeToken(0, &buf);
    try std.testing.expectEqualStrings(" Paris", decoded);
}

test "decodeToken converts GPT-2 remapped newline back to byte 0x0A" {
    const vocab = [_][]const u8{"\xC4\x8A"};
    var tok = Tokenizer{
        .vocab = &vocab,
        .token_to_id = std.StringHashMap(u32).init(std.testing.allocator),
        .merges = &.{},
        .scores = null,
        .bos_id = 1,
        .eos_id = 2,
        .prepend_bos = true,
        .allocator = std.testing.allocator,
    };
    defer tok.token_to_id.deinit();

    var buf: [8]u8 = undefined;
    const decoded = tok.decodeToken(0, &buf);
    try std.testing.expectEqualStrings("\n", decoded);
}

test "raw UTF-8 vocabularies preserve Latin-1 CJK emoji and whitespace markers" {
    const vocab = [_][]const u8{ "▁café▁東京▁🚀", "<0xC3>", "<0xa9>", "<0x0A>" };
    var tok = Tokenizer{
        .vocab = &vocab,
        .token_to_id = std.StringHashMap(u32).init(std.testing.allocator),
        .merges = &.{},
        .scores = null,
        .bos_id = null,
        .eos_id = 99,
        .prepend_bos = false,
        .pretokenizer = .gemma4_bpe,
        .allocator = std.testing.allocator,
    };
    defer tok.token_to_id.deinit();
    var buf: [64]u8 = undefined;
    const expected = " café 東京 🚀";
    try std.testing.expectEqualStrings(expected, tok.decodeToken(0, &buf));
    for (0..expected.len + 1) |capacity| {
        const decoded = tok.decodeToken(0, buf[0..capacity]);
        try std.testing.expect(std.unicode.utf8ValidateSlice(decoded));
        try std.testing.expect(std.mem.startsWith(u8, expected, decoded));
    }
    var combined: [3]u8 = undefined;
    for (1..4) |id| combined[id - 1] = tok.decodeToken(@intCast(id), &buf)[0];
    try std.testing.expectEqualStrings("é\n", &combined);
    try std.testing.expectEqualStrings("", tok.decodeToken(1, buf[0..0]));
    // SentencePiece's scored vocabulary uses the same raw bytes.
    tok.pretokenizer = .legacy;
    tok.scores = &.{ 0, 0, 0, 0 };
    try std.testing.expectEqualStrings(expected, tok.decodeToken(0, &buf));
}

test "SentencePiece prompts get the reference space prefix at the start and after special tokens" {
    const vocab = [_][]const u8{ "<unk>", "<s>", "</s>", "\u{2581}", "\u{2581}i", "ed", "i", "e", "d", "\u{2581}\u{2581}", "<" };
    const scores = [_]f32{ 0, 0, 0, 0, 5, 4, 0, 0, 0, 3, 0 };
    var tok = Tokenizer{
        .vocab = &vocab,
        .token_to_id = std.StringHashMap(u32).init(std.testing.allocator),
        .merges = &.{},
        .scores = &scores,
        .bos_id = 1,
        .eos_id = 2,
        .prepend_bos = true,
        .add_space_prefix = true,
        .allocator = std.testing.allocator,
    };
    defer tok.token_to_id.deinit();
    for (vocab, 0..) |text, id| try tok.token_to_id.put(text, @intCast(id));

    const cases = [_]struct { text: []const u8, ids: []const u32 }{
        // The reference fixture "ied 4 ½ months" starts with "▁i" + "ed", not "ied".
        .{ .text = "ied", .ids = &.{ 1, 4, 5 } },
        .{ .text = " ", .ids = &.{ 1, 9 } },
        .{ .text = "", .ids = &.{1} },
        // Text after a special token is prefixed again.
        .{ .text = "ied</s>ied", .ids = &.{ 1, 4, 5, 2, 4, 5 } },
        // Never mid-text: a space or a `<` that opens no special token adds no prefix.
        .{ .text = "ied ied", .ids = &.{ 1, 4, 5, 4, 5 } },
        .{ .text = "ied<ied", .ids = &.{ 1, 4, 5, 10, 6, 5 } },
    };
    for (cases) |case| {
        const ids = try tok.encodePrompt(case.text, std.testing.allocator);
        defer std.testing.allocator.free(ids);
        try std.testing.expectEqualSlices(u32, case.ids, ids);
    }
    const empty = try tok.encodeAppended("", std.testing.allocator);
    defer std.testing.allocator.free(empty);
    try std.testing.expectEqual(@as(usize, 0), empty.len);

    // Server routes encode a prompt tail separately and splice it after the
    // cached tokens, always at a special-token boundary; the result must equal
    // encoding the whole prompt.
    const splices = [_]struct { prefix: []const u8, tail: []const u8 }{
        .{ .prefix = "ied", .tail = "</s>ied ied" },
        .{ .prefix = "ied</s>ied", .tail = "</s> ied" },
        .{ .prefix = "<s>ied ", .tail = "</s></s>ied" },
    };
    for (splices) |splice| {
        const whole_text = try std.mem.concat(std.testing.allocator, u8, &.{ splice.prefix, splice.tail });
        defer std.testing.allocator.free(whole_text);
        const whole = try tok.encodePrompt(whole_text, std.testing.allocator);
        defer std.testing.allocator.free(whole);
        const head = try tok.encodePrompt(splice.prefix, std.testing.allocator);
        defer std.testing.allocator.free(head);
        const tail = try tok.encodeAppended(splice.tail, std.testing.allocator);
        defer std.testing.allocator.free(tail);
        const joined = try std.mem.concat(std.testing.allocator, u32, &.{ head, tail });
        defer std.testing.allocator.free(joined);
        try std.testing.expectEqualSlices(u32, whole, joined);
    }

    tok.add_space_prefix = false;
    const plain = try tok.encodePrompt("ied", std.testing.allocator);
    defer std.testing.allocator.free(plain);
    try std.testing.expectEqualSlices(u32, &.{ 1, 6, 5 }, plain);
}

test "a byte-level BPE vocabulary ignores the space prefix flag" {
    const vocab = [_][]const u8{ "h", "i", "hi", "\u{0120}", "\u{0120}hi" };
    var tok = Tokenizer{
        .vocab = &vocab,
        .token_to_id = std.StringHashMap(u32).init(std.testing.allocator),
        .merges = &.{ .{ .first = "h", .second = "i", .rank = 0 }, .{ .first = "\u{0120}", .second = "hi", .rank = 1 } },
        .scores = null,
        .bos_id = null,
        .eos_id = 0,
        .prepend_bos = false,
        .pretokenizer = .qwen2,
        .allocator = std.testing.allocator,
    };
    defer tok.token_to_id.deinit();
    for (vocab, 0..) |text, id| try tok.token_to_id.put(text, @intCast(id));
    for ([_]bool{ false, true }) |flag| {
        tok.add_space_prefix = flag;
        const ids = try tok.encodePrompt("hi hi", std.testing.allocator);
        defer std.testing.allocator.free(ids);
        try std.testing.expectEqualSlices(u32, &.{ 2, 4 }, ids);
    }
}

test "initFromGGUF adds the space prefix only for SentencePiece vocabularies that do not turn it off" {
    const allocator = std.testing.allocator;
    const cases = [_]struct { model: []const u8, flag: ?bool, expected: bool }{
        .{ .model = "llama", .flag = null, .expected = true },
        .{ .model = "llama", .flag = true, .expected = true },
        // Gemma 2/3 GGUFs use the llama model with add_space_prefix = false.
        .{ .model = "llama", .flag = false, .expected = false },
        .{ .model = "gpt2", .flag = null, .expected = false },
        .{ .model = "gpt2", .flag = true, .expected = false },
    };
    for (cases) |case| {
        var gf = gguf.GGUFFile{
            .version = .v3,
            .tensor_count = 0,
            .metadata = .{},
            .tensors = .empty,
            .tensor_data_offset = 0,
            .allocator = allocator,
        };
        defer gf.deinit();
        const names = [_][]const u8{ "a", "b", "ab" };
        const tokens = try allocator.alloc(gguf.MetadataValue, names.len);
        for (names, 0..) |name, i| tokens[i] = .{ .string = try allocator.dupe(u8, name) };
        try gf.metadata.put(allocator, try allocator.dupe(u8, "tokenizer.ggml.tokens"), .{ .array = tokens });
        try gf.metadata.put(allocator, try allocator.dupe(u8, "tokenizer.ggml.model"), .{ .string = try allocator.dupe(u8, case.model) });
        if (case.flag) |flag| try gf.metadata.put(allocator, try allocator.dupe(u8, "tokenizer.ggml.add_space_prefix"), .{ .bool_ = flag });
        var tok = try Tokenizer.initFromGGUF(&gf, allocator);
        defer tok.deinit();
        try std.testing.expectEqual(case.expected, tok.add_space_prefix);
    }
}

test "encodePrompt supports distinct tokenizer and output allocators" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();

    var tok = Tokenizer{
        .vocab = &.{ "h", "i" },
        .token_to_id = std.StringHashMap(u32).init(arena.allocator()),
        .merges = &.{},
        .scores = null,
        .bos_id = 1,
        .eos_id = 2,
        .prepend_bos = true,
        .allocator = arena.allocator(),
    };
    defer tok.token_to_id.deinit();

    try tok.token_to_id.put("h", 10);
    try tok.token_to_id.put("i", 11);

    const prompt_tokens = try tok.encodePrompt("hi", std.testing.allocator);
    defer std.testing.allocator.free(prompt_tokens);

    try std.testing.expectEqualSlices(u32, &.{ 1, 10, 11 }, prompt_tokens);
}

test "applyChatTemplate ChatML format" {
    const tok = Tokenizer{
        .vocab = &.{},
        .token_to_id = std.StringHashMap(u32).init(std.testing.allocator),
        .merges = &.{},
        .scores = null,
        .bos_id = 1,
        .eos_id = 2,
        .prepend_bos = true,
        .chat_template = null, // null defaults to ChatML
        .allocator = std.testing.allocator,
    };
    var buf: [1024]u8 = undefined;
    const roles = [_][]const u8{"user"};
    const contents = [_][]const u8{"Hello"};
    const result = try tok.applyChatTemplate(&roles, &contents, &buf);
    try std.testing.expect(std.mem.indexOf(u8, result, "<|im_start|>user") != null);
    try std.testing.expect(std.mem.indexOf(u8, result, "Hello") != null);
    try std.testing.expect(std.mem.indexOf(u8, result, "<|im_end|>") != null);
    try std.testing.expect(std.mem.indexOf(u8, result, "<|im_start|>assistant") != null);
}

test "applyChatTemplate with im_start template uses ChatML" {
    const tok = Tokenizer{
        .vocab = &.{},
        .token_to_id = std.StringHashMap(u32).init(std.testing.allocator),
        .merges = &.{},
        .scores = null,
        .bos_id = 1,
        .eos_id = 2,
        .prepend_bos = true,
        .chat_template = "{%- for m in messages %}<|im_start|>{{m.role}}\n{{m.content}}<|im_end|>{%- endfor %}",
        .allocator = std.testing.allocator,
    };
    var buf: [1024]u8 = undefined;
    const roles = [_][]const u8{ "system", "user" };
    const contents = [_][]const u8{ "You help.", "Hi" };
    const result = try tok.applyChatTemplate(&roles, &contents, &buf);
    // Should have both messages
    try std.testing.expect(std.mem.indexOf(u8, result, "system") != null);
    try std.testing.expect(std.mem.indexOf(u8, result, "You help.") != null);
    try std.testing.expect(std.mem.indexOf(u8, result, "Hi") != null);
}

test "Qwen4 chat template matches the GGUF template's Jinja render" {
    // Expected prompts rendered by Jinja2 from Qwen4-35B-A3B's embedded template.
    // Detection needs only its reasoning-effort system turn.
    var tok = Tokenizer{
        .vocab = &.{},
        .token_to_id = std.StringHashMap(u32).init(std.testing.allocator),
        .merges = &.{},
        .scores = null,
        .bos_id = null,
        .eos_id = 2,
        .prepend_bos = false,
        .chat_template = "{{- '<|im_start|>system\\n' + 'Reasoning effort is set to ' + effort + '.' -}} enable_thinking <think> <function=",
        .allocator = std.testing.allocator,
    };
    defer tok.token_to_id.deinit();
    try std.testing.expect(tok.isQwen4Template());
    try std.testing.expect(tok.supportsThinkingToggle());
    var buf: [4096]u8 = undefined;
    const Case = struct { roles: []const []const u8, contents: []const []const u8, thinking: bool, expected: []const u8 };
    const cases = [_]Case{
        .{ .roles = &.{"user"}, .contents = &.{"Hi"}, .thinking = false, .expected = "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think></think>" },
        .{ .roles = &.{ "system", "user" }, .contents = &.{ "Be brief.", "Hi" }, .thinking = true, .expected = "<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n<|im_start|>system\nBe brief.<|im_end|>\n<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think>" },
        // The server sends assistant history inside an empty think envelope.
        .{ .roles = &.{ "user", "assistant", "user" }, .contents = &.{ "Capital of France?", "<think>\n\n</think>\n\nParis.", "And Spain?" }, .thinking = false, .expected = "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n<|im_start|>user\nCapital of France?<|im_end|>\n<|im_start|>assistant\n<think></think>Paris.<|im_end|>\n<|im_start|>user\nAnd Spain?<|im_end|>\n<|im_start|>assistant\n<think></think>" },
        .{ .roles = &.{ "user", "assistant", "user" }, .contents = &.{ "2+2?", "<think>\nAdd them.\n</think>\n\n4", "3+3?" }, .thinking = true, .expected = "<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n<|im_start|>user\n2+2?<|im_end|>\n<|im_start|>assistant\n<think>Add them.</think>4<|im_end|>\n<|im_start|>user\n3+3?<|im_end|>\n<|im_start|>assistant\n<think>" },
        .{ .roles = &.{ "developer", "user" }, .contents = &.{ "Use tools.", "Hi" }, .thinking = false, .expected = "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n<|im_start|>system\nUse tools.<|im_end|>\n<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think></think>" },
    };
    for (cases) |case| {
        const got = try tok.applyChatTemplateWithOptions(case.roles, case.contents, .{ .enable_thinking = case.thinking }, &buf);
        try std.testing.expectEqualStrings(case.expected, got);
    }
    // Unset thinking renders like thinking off.
    const unset = try tok.applyChatTemplateWithOptions(&.{"user"}, &.{"Hi"}, .{}, &buf);
    try std.testing.expectEqualStrings("<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think></think>", unset);

    // Tools: the definitions join the effort turn; calls replay in history
    // (as routes renders them) and results come back as tool turns.
    const tools = [_]tool_format_mod.ToolDefinition{.{
        .name = "get_weather",
        .description = "Get the weather.",
        .parameters_json = "{\"type\": \"object\", \"properties\": {\"city\": {\"type\": \"string\"}}, \"required\": [\"city\"]}",
    }};
    const call = "<think>\n\n</think>\n\n<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n</function>\n</tool_call>\n";
    const got = try tok.applyChatTemplateWithOptions(&.{ "user", "assistant", "tool" }, &.{ "Weather in Paris?", call, "Sunny" }, .{
        .enable_thinking = false,
        .tools = &tools,
        .tool_format = tool_format_mod.forTokenizer(&tok),
        .tool_render_allocator = std.testing.allocator,
    }, &buf);
    try std.testing.expectEqualStrings("<|im_start|>system\nReasoning effort is set to off.\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n{\"type\": \"function\", \"function\": {\"name\": \"get_weather\", \"description\": \"Get the weather.\", \"parameters\": {\"type\": \"object\", \"properties\": {\"city\": {\"type\": \"string\"}}, \"required\": [\"city\"]}}}\n</tools>\n\nIf you choose to call a function, use exactly this format:\n<tool_call>\n<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n</tool_call><|im_end|>\n<|im_start|>user\nWeather in Paris?<|im_end|>\n<|im_start|>assistant\n<think></think><tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n</function>\n</tool_call><|im_end|>\n<|im_start|>tool\nSunny\n<|im_end|>\n<|im_start|>assistant\n<think></think>", got);
}

test "Qwen 3.8 template is not Qwen4's and renders like its Jinja template" {
    // Qwen3.8-27B's embedded template names the reasoning effort only inside
    // literal instructions that it emits while thinking is on. Expected
    // prompts were rendered by Jinja2 from that template with thinking off.
    var tok = Tokenizer{
        .vocab = &.{},
        .token_to_id = std.StringHashMap(u32).init(std.testing.allocator),
        .merges = &.{},
        .scores = null,
        .bos_id = null,
        .eos_id = 2,
        .prepend_bos = false,
        // Verbatim lines of Qwen3.8-27B-Q4_K_M.gguf's tokenizer.chat_template.
        .chat_template =
        \\{%- set reasoning_instructions = '' %}
        \\{%- if enable_thinking is undefined or enable_thinking is true %}
        \\    {%- set resolved_reasoning_effort = reasoning_effort|default('xhigh') %}
        \\    {%- if resolved_reasoning_effort == 'xhigh' %}
        \\        {%- set reasoning_instructions = 'Reasoning effort is set to xhigh. Please think carefully through the task, validate key assumptions, consider plausible alternatives, and prioritize correctness, consistency, and clarity in the final answer.' %}
        \\    {%- elif resolved_reasoning_effort == 'low' %}
        \\        {%- set reasoning_instructions = 'Reasoning effort is set to low. Keep your thinking brief and focused, moving directly to the conclusion without unnecessary elaboration.' %}
        \\    {%- endif %}
        \\{%- endif %}
        \\    {{- '<|im_start|>system\n' }}
        \\    {%- if reasoning_instructions %}
        \\        {{- reasoning_instructions + '\n\n' }}
        \\    {%- endif %}
        \\{%- if add_generation_prompt %}
        \\    {{- '<|im_start|>assistant\n' }}
        \\    {%- if enable_thinking is defined and enable_thinking is false %}
        \\        {{- '<think>\n\n</think>\n\n' }}
        \\    {%- else %}
        \\        {{- '<think>\n' }}
        \\    {%- endif %}
        \\{%- endif %}
        ,
        .allocator = std.testing.allocator,
    };
    defer tok.token_to_id.deinit();
    try std.testing.expect(!tok.isQwen4Template());
    try std.testing.expect(tok.supportsThinkingToggle());
    var buf: [4096]u8 = undefined;
    const Case = struct { roles: []const []const u8, contents: []const []const u8, expected: []const u8 };
    const cases = [_]Case{
        .{ .roles = &.{"user"}, .contents = &.{"Hi"}, .expected = "<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n" },
        .{ .roles = &.{ "system", "user" }, .contents = &.{ "Be brief.", "Hi" }, .expected = "<|im_start|>system\nBe brief.<|im_end|>\n<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n" },
    };
    for (cases) |case| {
        const got = try tok.applyChatTemplateWithOptions(case.roles, case.contents, .{ .enable_thinking = false }, &buf);
        try std.testing.expectEqualStrings(case.expected, got);
    }
}

test "Qwen4 template detection accepts either quote style and any spacing" {
    var tok = Tokenizer{
        .vocab = &.{},
        .token_to_id = std.StringHashMap(u32).init(std.testing.allocator),
        .merges = &.{},
        .scores = null,
        .bos_id = null,
        .eos_id = 2,
        .prepend_bos = false,
        .chat_template = null,
        .allocator = std.testing.allocator,
    };
    defer tok.token_to_id.deinit();
    const Case = struct { template: []const u8, qwen4: bool };
    const cases = [_]Case{
        .{ .template = "{{- '<|im_start|>system\\n' + 'Reasoning effort is set to ' + effort + '.' -}}", .qwen4 = true },
        .{ .template = "{{- \"<|im_start|>system\\n\" + \"Reasoning effort is set to \" + effort + \".\" -}}", .qwen4 = true },
        .{ .template = "{{- 'Reasoning effort is set to '+effort -}}", .qwen4 = true },
        .{ .template = "{%- set r = 'Reasoning effort is set to low. Keep your thinking brief.' %}", .qwen4 = false },
        .{ .template = "Reasoning effort is set to ", .qwen4 = false },
        .{ .template = "{{- '<|im_start|>system\\n' }}", .qwen4 = false },
    };
    for (cases) |case| {
        tok.chat_template = case.template;
        try std.testing.expectEqual(case.qwen4, tok.isQwen4Template());
    }
}

test "Inkling renders the effort after system messages and before the user" {
    const tok = Tokenizer{
        .vocab = &.{},
        .token_to_id = undefined,
        .merges = &.{},
        .scores = null,
        .bos_id = null,
        .eos_id = 200006,
        .prepend_bos = false,
        .allocator = std.testing.allocator,
        .chat_template = "<|message_model|><|content_model_end_sampling|>",
    };
    var buf: [512]u8 = undefined;
    const text = try tok.applyChatTemplateWithOptions(
        &.{ "system", "user" },
        &.{ "Be precise.", "Hi" },
        .{ .enable_thinking = false },
        &buf,
    );
    try std.testing.expectEqualStrings(
        "<|message_system|><|content_text|>Be precise.<|end_message|>" ++
            "<|message_system|><|content_text|>Thinking effort level: 0<|end_message|>" ++
            "<|message_user|><|content_text|>Hi<|end_message|>",
        text,
    );
}

test "Inkling encodes special markers, direct vocabulary entries and merged text" {
    const vocab = [_][]const u8{ "<|message_user|>", "Hello", "h", "i", "hi", "<0x7A>" };
    var tok = Tokenizer{
        .vocab = &vocab,
        .token_to_id = std.StringHashMap(u32).init(std.testing.allocator),
        .merges = &.{.{ .first = "h", .second = "i", .rank = 0 }},
        .scores = null,
        .bos_id = null,
        .eos_id = 0,
        .prepend_bos = false,
        .pretokenizer = .inkling2,
        .ignore_merges = true,
        .allocator = std.testing.allocator,
    };
    defer tok.token_to_id.deinit();
    for (vocab, 0..) |text, id| try tok.token_to_id.put(text, @intCast(id));

    const direct = try tok.encodeWithSpecialTokens("<|message_user|>Hello", std.testing.allocator);
    defer std.testing.allocator.free(direct);
    try std.testing.expectEqualSlices(u32, &.{ 0, 1 }, direct);

    const merged = try tok.encodeWithSpecialTokens("<|message_user|>hiz", std.testing.allocator);
    defer std.testing.allocator.free(merged);
    try std.testing.expectEqualSlices(u32, &.{ 0, 4, 5 }, merged);
}

test "applyChatTemplate openai_moe defaults generation to final channel" {
    var tok = Tokenizer{
        .vocab = &.{},
        .token_to_id = std.StringHashMap(u32).init(std.testing.allocator),
        .merges = &.{},
        .scores = null,
        .bos_id = null,
        .eos_id = 200002,
        .prepend_bos = false,
        .chat_template = "<|start|>{{ role }}<|message|>{{ content }}<|end|>",
        .allocator = std.testing.allocator,
    };
    defer tok.token_to_id.deinit();

    var buf: [256]u8 = undefined;
    const roles = [_][]const u8{"user"};
    const contents = [_][]const u8{"Hello"};
    const result = try tok.applyChatTemplate(&roles, &contents, &buf);

    try std.testing.expectEqualStrings(
        "<|start|>user<|message|>Hello<|end|><|start|>assistant<|channel|>final<|message|>",
        result,
    );
}

test "applyChatTemplate openai_moe can request analysis channel" {
    var tok = Tokenizer{
        .vocab = &.{},
        .token_to_id = std.StringHashMap(u32).init(std.testing.allocator),
        .merges = &.{},
        .scores = null,
        .bos_id = null,
        .eos_id = 200002,
        .prepend_bos = false,
        .chat_template = "<|start|>{{ role }}<|message|>{{ content }}<|end|>",
        .allocator = std.testing.allocator,
    };
    defer tok.token_to_id.deinit();

    var buf: [256]u8 = undefined;
    const roles = [_][]const u8{"user"};
    const contents = [_][]const u8{"Hello"};
    const result = try tok.applyChatTemplateWithOptions(&roles, &contents, .{ .enable_thinking = true }, &buf);

    try std.testing.expectEqualStrings(
        "<|start|>user<|message|>Hello<|end|><|start|>assistant<|channel|>analysis<|message|>",
        result,
    );
}

test "llama4 pretokenizer matches Muse Glimmer ASCII chunk boundaries" {
    const input = "camelCase 1234 can't.\n";
    const expected = [_][]const u8{ "camel", "Case", " ", "123", "4", " can't", ".\n" };
    var pos: usize = 0;
    for (expected) |want| {
        try std.testing.expectEqualStrings(want, Tokenizer.nextLlama4PretokenChunk(input, &pos));
    }
    try std.testing.expectEqual(input.len, pos);
}

test "GPT4o and Llama4 Unicode chunks match the reference regex" {
    const Case = struct { input: []const u8, chunks: []const []const u8 };
    const Fixture = struct { pattern: []const u8, cases: []const Case };
    const fixture = try std.json.parseFromSlice(Fixture, std.testing.allocator, @embedFile("fixtures/gpt4o-chunks.json"), .{});
    defer fixture.deinit();
    for (fixture.value.cases) |case| {
        var pos: usize = 0;
        for (case.chunks) |expected| {
            try std.testing.expectEqualStrings(expected, Tokenizer.nextLlama4PretokenChunk(case.input, &pos));
        }
        try std.testing.expectEqual(case.input.len, pos);
    }
}

test "initFromGGUF selects the named GPT pretokenizer and preserves the ASCII fallback" {
    const allocator = std.testing.allocator;
    const cases = [_]struct { name: []const u8, expected: Tokenizer.Pretokenizer, ignore_merges: bool = false }{
        .{ .name = "gpt-4o", .expected = .llama4 },
        .{ .name = "llama4", .expected = .llama4 },
        .{ .name = "gpt-2", .expected = .gpt2 },
        .{ .name = "qwen35", .expected = .qwen35 },
        // The reference implementation maps `qwen4` to the Qwen3.5 regex with ignore_merges.
        .{ .name = "qwen4", .expected = .qwen35, .ignore_merges = true },
        // The reference implementation maps these names to its llama3 regex with ignore_merges.
        .{ .name = "llama-bpe", .expected = .llama3, .ignore_merges = true },
        .{ .name = "llama3", .expected = .llama3, .ignore_merges = true },
        .{ .name = "llama-v3", .expected = .llama3, .ignore_merges = true },
        .{ .name = "falcon3", .expected = .llama3, .ignore_merges = true },
        .{ .name = "falcon-h1", .expected = .llama3, .ignore_merges = true },
        .{ .name = "pixtral", .expected = .llama3, .ignore_merges = true },
        .{ .name = "midm-2.0", .expected = .llama3, .ignore_merges = true },
        .{ .name = "lfm2", .expected = .llama3, .ignore_merges = true },
        .{ .name = "jina-v5-nano", .expected = .llama3, .ignore_merges = true },
        .{ .name = "unknown", .expected = .gpt2_ascii },
    };
    for (cases) |case| {
        var gf = gguf.GGUFFile{
            .version = .v3,
            .tensor_count = 0,
            .metadata = .{},
            .tensors = .empty,
            .tensor_data_offset = 0,
            .allocator = allocator,
        };
        defer gf.deinit();
        const names = [_][]const u8{ "a", "b", "ab" };
        const tokens = try allocator.alloc(gguf.MetadataValue, names.len);
        for (names, 0..) |name, i| tokens[i] = .{ .string = try allocator.dupe(u8, name) };
        try gf.metadata.put(allocator, try allocator.dupe(u8, "tokenizer.ggml.tokens"), .{ .array = tokens });
        const merges = try allocator.alloc(gguf.MetadataValue, 1);
        merges[0] = .{ .string = try allocator.dupe(u8, "a b") };
        try gf.metadata.put(allocator, try allocator.dupe(u8, "tokenizer.ggml.merges"), .{ .array = merges });
        try gf.metadata.put(allocator, try allocator.dupe(u8, "tokenizer.ggml.model"), .{ .string = try allocator.dupe(u8, "gpt2") });
        try gf.metadata.put(allocator, try allocator.dupe(u8, "tokenizer.ggml.pre"), .{ .string = try allocator.dupe(u8, case.name) });
        var tok = try Tokenizer.initFromGGUF(&gf, allocator);
        defer tok.deinit();
        try std.testing.expectEqual(case.expected, tok.pretokenizer);
        try std.testing.expectEqual(case.ignore_merges, tok.ignore_merges);
    }
}

test "special token id falls back to the vocabulary" {
    var token_to_id = std.StringHashMap(u32).init(std.testing.allocator);
    defer token_to_id.deinit();
    try token_to_id.put("<|eot|>", 200021);

    try std.testing.expectEqual(@as(?u32, 7), resolveSpecialTokenId(7, &token_to_id, "<|eot|>"));
    try std.testing.expectEqual(@as(?u32, 200021), resolveSpecialTokenId(null, &token_to_id, "<|eot|>"));
    try std.testing.expectEqual(@as(?u32, null), resolveSpecialTokenId(null, &token_to_id, "<|missing|>"));
}

test "applyChatTemplate ATEM emits Muse Glimmer turn protocol" {
    var tok = Tokenizer{
        .vocab = &.{},
        .token_to_id = std.StringHashMap(u32).init(std.testing.allocator),
        .merges = &.{},
        .scores = null,
        .bos_id = null,
        .eos_id = 200020,
        .eot_id = 200021,
        .prepend_bos = false,
        .chat_template = "<atem:tool_call><|start|>{{ role }}<|message|>{{ content }}<|eot|>",
        .allocator = std.testing.allocator,
    };
    defer tok.token_to_id.deinit();

    var buf: [1024]u8 = undefined;
    const roles = [_][]const u8{"user"};
    const contents = [_][]const u8{"Hello"};
    const result = try tok.applyChatTemplateWithOptions(&roles, &contents, .{ .current_date = "2026-09-01" }, &buf);

    try std.testing.expectEqual(Tokenizer.TemplateKind.atem, tok.detectTemplateKind());
    try std.testing.expectEqualStrings(
        "<|start|>system<|message|>You are a helpful AI assistant.\n" ++
            "Knowledge cutoff: 2026-01-04.\n" ++
            "Current date: 2026-09-01.\n\nReasoning strength: high.\n\n" ++
            "# Valid recipients: \"self\", \"user\".<|eot|>" ++
            "<|start|>user<|message|>Hello<|eot|><|start|>assistant",
        result,
    );
    try std.testing.expect(tok.isEndOfGeneration(200021));
    try std.testing.expect(!tok.isEndOfGeneration(200022));
}

test "applyChatTemplate renders Muse Glimmer 1.5's system turn, strength and replayed reasoning" {
    var tok = Tokenizer{
        .vocab = &.{},
        .token_to_id = std.StringHashMap(u32).init(std.testing.allocator),
        .merges = &.{},
        .scores = null,
        .bos_id = null,
        .eos_id = 200001,
        .eot_id = 200008,
        .prepend_bos = false,
        .chat_template = "{%- set reasoning_effort_map = {'low': 8} -%}<atem:function_calls><|start|>{{ role }}<|message|>{{ content }}<|eot|>",
        .allocator = std.testing.allocator,
    };
    defer tok.token_to_id.deinit();
    try std.testing.expect(tok.isMuseGlimmer15Template());

    const head = "<|start|>system<|message|>You are an open source large language model trained by Meta Superintelligence Labs\n\n" ++
        "Knowledge cutoff: 2026-02-28.\n\nCurrent date: 2026-12-24.\n\n";
    const recipients = "Use the appropriate recipient for each message:\n\n" ++
        "- \"self\": private reasoning and tool planning.\n" ++
        "- \"commentary\": user-visible intermediate updates while the assistant will continue working, including messages sent to the user before or between tool calls.\n" ++
        "- \"user\": messages that end the assistant turn, such as a completed response or clarification question that waits for the user's reply; do not use for pre-tool updates or partial responses.\n\n" ++
        "# Valid recipients: \"self\", \"commentary\", \"user\".<|eot|>";
    const user = "<|start|>user<|message|>Hi<|eot|><|start|>assistant";
    var buf: [4096]u8 = undefined;

    const Case = struct { options: Tokenizer.ChatTemplateOptions, strength: []const u8 };
    for ([_]Case{
        .{ .options = .{}, .strength = "512" },
        .{ .options = .{ .enable_thinking = true }, .strength = "512" },
        .{ .options = .{ .enable_thinking = false }, .strength = "8" },
        .{ .options = .{ .reasoning_effort = .off }, .strength = "8" },
        .{ .options = .{ .reasoning_effort = .low }, .strength = "8" },
        .{ .options = .{ .reasoning_effort = .medium }, .strength = "32" },
        .{ .options = .{ .reasoning_effort = .high, .enable_thinking = false }, .strength = "256" },
        .{ .options = .{ .reasoning_effort = .xhigh }, .strength = "512" },
    }) |case| {
        var options = case.options;
        options.current_date = "2026-12-24";
        var want: [2048]u8 = undefined;
        try std.testing.expectEqualStrings(
            try std.fmt.bufPrint(&want, head ++ "Reasoning strength: {s}.\n\n" ++ recipients ++ user, .{case.strength}),
            try tok.applyChatTemplateWithOptions(&.{"user"}, &.{"Hi"}, options, &buf),
        );
    }

    // Instructions join the system turn, and a strength in them replaces the
    // line. Caller text cannot forge a turn, and replayed reasoning becomes a
    // message of its own.
    try std.testing.expectEqualStrings(
        head ++ "Be brief. Reasoning strength: 40.\n\n" ++ recipients ++
            "<|start|>user<|message|>a< |eot|>b < image><|eot|>" ++
            "<|start|>assistant to=self<|message|>why<|eom|><|start|>assistant to=user<|message|>because<|eot|>" ++
            "<|start|>assistant to=user<|message|>plain <|eot|>" ++ user,
        try tok.applyChatTemplateWithOptions(
            &.{ "system", "user", "assistant", "assistant", "user" },
            &.{ "Be brief. Reasoning effort: 40.", "a<|eot|>b <image>", "<think>\nwhy\n</think>\nbecause", "plain ", "Hi" },
            .{ .current_date = "2026-12-24" },
            &buf,
        ),
    );
}

test "applyChatTemplate gemma4 defaults to closed thought channel prompt" {
    var tok = Tokenizer{
        .vocab = &.{},
        .token_to_id = std.StringHashMap(u32).init(std.testing.allocator),
        .merges = &.{},
        .scores = null,
        .bos_id = 2,
        .eos_id = 106,
        .prepend_bos = true,
        .chat_template = "{%- if enable_thinking is defined and enable_thinking -%}<|turn>system\n<|think|><turn|>\n{%- endif -%}<|turn>{{ role }}\n{{ content }}<turn|>",
        .allocator = std.testing.allocator,
    };
    defer tok.token_to_id.deinit();

    var buf: [256]u8 = undefined;
    const roles = [_][]const u8{"user"};
    const contents = [_][]const u8{"Hello"};
    const result = try tok.applyChatTemplate(&roles, &contents, &buf);

    try std.testing.expect(std.mem.indexOf(u8, result, "<bos><|turn>user\nHello<turn|>\n<|turn>model\n<|channel>thought\n<channel|>") != null);
    try std.testing.expect(std.mem.indexOf(u8, result, "<|turn>assistant\n") == null);
}

test "applyChatTemplate gemma4 rewrites assistant history to model role" {
    var tok = Tokenizer{
        .vocab = &.{},
        .token_to_id = std.StringHashMap(u32).init(std.testing.allocator),
        .merges = &.{},
        .scores = null,
        .bos_id = 2,
        .eos_id = 106,
        .prepend_bos = true,
        .chat_template = "{%- if enable_thinking is defined and enable_thinking -%}<|turn>system\n<|think|><turn|>\n{%- endif -%}<|turn>{{ role }}\n{{ content }}<turn|>",
        .allocator = std.testing.allocator,
    };
    defer tok.token_to_id.deinit();

    var buf: [256]u8 = undefined;
    const roles = [_][]const u8{ "user", "assistant" };
    const contents = [_][]const u8{ "Hello", "Hi there" };
    const result = try tok.applyChatTemplateWithOptions(&roles, &contents, .{ .add_generation_prompt = false }, &buf);

    try std.testing.expect(std.mem.indexOf(u8, result, "<|turn>assistant\n") == null);
    try std.testing.expect(std.mem.indexOf(u8, result, "<|turn>model\nHi there<turn|>\n") != null);
}

test "applyChatTemplate gemma4 thinking mode emits synthetic system turn" {
    var tok = Tokenizer{
        .vocab = &.{},
        .token_to_id = std.StringHashMap(u32).init(std.testing.allocator),
        .merges = &.{},
        .scores = null,
        .bos_id = 2,
        .eos_id = 106,
        .prepend_bos = true,
        .chat_template = "{%- if enable_thinking is defined and enable_thinking -%}<|turn>system\n<|think|><turn|>\n{%- endif -%}<|turn>{{ role }}\n{{ content }}<turn|>",
        .allocator = std.testing.allocator,
    };
    defer tok.token_to_id.deinit();

    var buf: [256]u8 = undefined;
    const roles = [_][]const u8{"user"};
    const contents = [_][]const u8{"Hello"};
    const result = try tok.applyChatTemplateWithOptions(&roles, &contents, .{ .enable_thinking = true }, &buf);

    try std.testing.expect(std.mem.indexOf(u8, result, "<bos><|turn>system\n<|think|><turn|>\n<|turn>user\nHello<turn|>\n<|turn>model\n") != null);
    try std.testing.expect(std.mem.indexOf(u8, result, "<|channel>thought\n<channel|>") == null);
}

test "applyChatTemplate llama3 template uses header tokens" {
    const tok = Tokenizer{
        .vocab = &.{},
        .token_to_id = std.StringHashMap(u32).init(std.testing.allocator),
        .merges = &.{},
        .scores = null,
        .bos_id = 1,
        .eos_id = 2,
        .prepend_bos = true,
        .chat_template = "{% for message in messages %}<|start_header_id|>{{ message['role'] }}<|end_header_id|>\n\n{{ message['content'] }}<|eot_id|>{% endfor %}",
        .allocator = std.testing.allocator,
    };
    var buf: [1024]u8 = undefined;
    const roles = [_][]const u8{ "system", "user" };
    const contents = [_][]const u8{ "You help.", "Hi" };
    const result = try tok.applyChatTemplate(&roles, &contents, &buf);
    try std.testing.expect(std.mem.indexOf(u8, result, "<|begin_of_text|>") != null);
    try std.testing.expect(std.mem.indexOf(u8, result, "<|start_header_id|>system<|end_header_id|>") != null);
    try std.testing.expect(std.mem.indexOf(u8, result, "You help.<|eot_id|>") != null);
    try std.testing.expect(std.mem.indexOf(u8, result, "<|start_header_id|>user<|end_header_id|>") != null);
    try std.testing.expect(std.mem.indexOf(u8, result, "Hi<|eot_id|>") != null);
    try std.testing.expect(std.mem.indexOf(u8, result, "<|start_header_id|>assistant<|end_header_id|>") != null);
}

test "applyChatTemplate qwen thinking template emits empty think block for generation" {
    var tok = Tokenizer{
        .vocab = &.{},
        .token_to_id = std.StringHashMap(u32).init(std.testing.allocator),
        .merges = &.{},
        .scores = null,
        .bos_id = 1,
        .eos_id = 2,
        .prepend_bos = true,
        .chat_template =
        \\{%- if add_generation_prompt %}
        \\  {{- '<|im_start|>assistant\n' }}
        \\  {%- if enable_thinking is defined and enable_thinking is true %}
        \\    {{- '<think>\n' }}
        \\  {%- else %}
        \\    {{- '<think>\n\n</think>\n\n' }}
        \\  {%- endif %}
        \\{%- endif %}
        ,
        .allocator = std.testing.allocator,
    };
    defer tok.token_to_id.deinit();

    var buf: [1024]u8 = undefined;
    const roles = [_][]const u8{"user"};
    const contents = [_][]const u8{"Hello"};
    const result = try tok.applyChatTemplate(&roles, &contents, &buf);
    try std.testing.expect(std.mem.indexOf(u8, result, "<|im_start|>user\nHello<|im_end|>\n") != null);
    try std.testing.expect(std.mem.endsWith(u8, result, "<|im_start|>assistant\n<think>\n\n</think>\n\n"));
}

test "applyChatTemplateWithOptions emits open think block when enabled" {
    var tok = Tokenizer{
        .vocab = &.{},
        .token_to_id = std.StringHashMap(u32).init(std.testing.allocator),
        .merges = &.{},
        .scores = null,
        .bos_id = 1,
        .eos_id = 2,
        .prepend_bos = true,
        .chat_template =
        \\{%- if add_generation_prompt %}
        \\  {{- '<|im_start|>assistant\n' }}
        \\  {%- if enable_thinking is defined and enable_thinking is true %}
        \\    {{- '<think>\n' }}
        \\  {%- else %}
        \\    {{- '<think>\n\n</think>\n\n' }}
        \\  {%- endif %}
        \\{%- endif %}
        ,
        .allocator = std.testing.allocator,
    };
    defer tok.token_to_id.deinit();

    var buf: [1024]u8 = undefined;
    const roles = [_][]const u8{"user"};
    const contents = [_][]const u8{"Hello"};
    const result = try tok.applyChatTemplateWithOptions(&roles, &contents, .{ .enable_thinking = true }, &buf);
    try std.testing.expect(std.mem.indexOf(u8, result, "<|im_start|>user\nHello<|im_end|>\n") != null);
    try std.testing.expect(std.mem.endsWith(u8, result, "<|im_start|>assistant\n<think>\n"));
    try std.testing.expect(std.mem.indexOf(u8, result, "</think>") == null);
}

test "supportsThinkingToggle detects qwen enable_thinking templates" {
    var tok = Tokenizer{
        .vocab = &.{},
        .token_to_id = std.StringHashMap(u32).init(std.testing.allocator),
        .merges = &.{},
        .scores = null,
        .bos_id = 1,
        .eos_id = 2,
        .prepend_bos = true,
        .chat_template =
        \\{%- if add_generation_prompt %}
        \\  {{- '<|im_start|>assistant\n' }}
        \\  {%- if enable_thinking is defined and enable_thinking is true %}
        \\    {{- '<think>\n' }}
        \\  {%- else %}
        \\    {{- '<think>\n\n</think>\n\n' }}
        \\  {%- endif %}
        \\{%- endif %}
        ,
        .allocator = std.testing.allocator,
    };
    defer tok.token_to_id.deinit();
    try std.testing.expect(tok.supportsThinkingToggle());
}

test "applyChatTemplate non-ChatML fallback" {
    const tok = Tokenizer{
        .vocab = &.{},
        .token_to_id = std.StringHashMap(u32).init(std.testing.allocator),
        .merges = &.{},
        .scores = null,
        .bos_id = 1,
        .eos_id = 2,
        .prepend_bos = true,
        .chat_template = "some other template without im tags",
        .allocator = std.testing.allocator,
    };
    var buf: [1024]u8 = undefined;
    const roles = [_][]const u8{"user"};
    const contents = [_][]const u8{"test"};
    const result = try tok.applyChatTemplate(&roles, &contents, &buf);
    // Should use [role]: content format
    try std.testing.expect(std.mem.indexOf(u8, result, "[user]: test") != null);
    // Should NOT have ChatML tags
    try std.testing.expect(std.mem.indexOf(u8, result, "im_start") == null);
}

test "applyChatTemplateWithOptions can omit generation prompt" {
    var tok = Tokenizer{
        .vocab = &.{},
        .token_to_id = std.StringHashMap(u32).init(std.testing.allocator),
        .merges = &.{},
        .bos_id = null,
        .eos_id = 2,
        .prepend_bos = false,
        .scores = null,
        .chat_template = null,
        .allocator = std.testing.allocator,
    };
    defer tok.token_to_id.deinit();

    const roles = [_][]const u8{ "user", "assistant" };
    const contents = [_][]const u8{ "hello", "world" };
    var buf: [256]u8 = undefined;
    const result = try tok.applyChatTemplateWithOptions(&roles, &contents, .{ .add_generation_prompt = false }, &buf);
    try std.testing.expectEqualStrings("<|im_start|>user\nhello<|im_end|>\n<|im_start|>assistant\nworld<|im_end|>\n", result);
}

test "applyChatTemplate empty messages" {
    const tok = Tokenizer{
        .vocab = &.{},
        .token_to_id = std.StringHashMap(u32).init(std.testing.allocator),
        .merges = &.{},
        .scores = null,
        .bos_id = 1,
        .eos_id = 2,
        .prepend_bos = true,
        .chat_template = null,
        .allocator = std.testing.allocator,
    };
    var buf: [1024]u8 = undefined;
    const roles = [_][]const u8{};
    const contents = [_][]const u8{};
    const result = try tok.applyChatTemplate(&roles, &contents, &buf);
    // Should just have the assistant prefix
    try std.testing.expectEqualStrings("<|im_start|>assistant\n", result);
}

/// Independent copy of the original full scan, including copied merge bytes.
/// Compare complete pieces so rank ties and stale queue entries cannot hide
/// behind equivalent decoded text or a token hash.
fn expectRankedMergesMatchScan(allocator: std.mem.Allocator, text: []const u8, ranks: *const std.StringHashMap(u32)) !void {
    var actual: std.ArrayList([]const u8) = .empty;
    defer actual.deinit(allocator);
    var expected: std.ArrayList([]const u8) = .empty;
    defer expected.deinit(allocator);
    var owned: std.ArrayList([]u8) = .empty;
    defer {
        for (owned.items) |piece| allocator.free(piece);
        owned.deinit(allocator);
    }
    for (0..text.len) |i| {
        try actual.append(allocator, text[i .. i + 1]);
        try expected.append(allocator, text[i .. i + 1]);
    }
    var tok = Tokenizer{
        .vocab = &.{},
        .token_to_id = std.StringHashMap(u32).init(allocator),
        .merges = &.{},
        .scores = null,
        .bos_id = null,
        .eos_id = 0,
        .prepend_bos = false,
        .merge_ranks = ranks.*,
        .merge_ranks_ready = true,
        .allocator = allocator,
    };
    try tok.applyMerges(&actual);

    var key: std.ArrayList(u8) = .empty;
    defer key.deinit(allocator);
    while (expected.items.len > 1) {
        var best_rank: u32 = std.math.maxInt(u32);
        var best_pos: usize = 0;
        for (0..expected.items.len - 1) |i| {
            key.clearRetainingCapacity();
            try key.appendSlice(allocator, expected.items[i]);
            try key.append(allocator, ' ');
            try key.appendSlice(allocator, expected.items[i + 1]);
            if (ranks.get(key.items)) |rank| {
                if (rank < best_rank) {
                    best_rank = rank;
                    best_pos = i;
                }
            }
        }
        if (best_rank == std.math.maxInt(u32)) break;
        const merged = try std.mem.concat(allocator, u8, &.{ expected.items[best_pos], expected.items[best_pos + 1] });
        errdefer allocator.free(merged);
        try owned.append(allocator, merged);
        expected.items[best_pos] = merged;
        _ = expected.orderedRemove(best_pos + 1);
    }
    try std.testing.expectEqual(expected.items.len, actual.items.len);
    for (expected.items, actual.items) |a, b| try std.testing.expectEqualStrings(a, b);
}

test "ranked merges preserve leftmost ties and invalidate overlapping pairs" {
    var ranks = std.StringHashMap(u32).init(std.testing.allocator);
    defer ranks.deinit();
    try ranks.put("a a", 0);
    try ranks.put("a b", 0);
    try ranks.put("b a", 0);
    try ranks.put("b c", 0);
    try ranks.put("aa a", 1);
    try ranks.put("a ab", 1);
    try ranks.put("aa aa", 2);
    try ranks.put("ab a", 2);
    try ranks.put("c a", std.math.maxInt(u32));
    const cases = [_][]const u8{
        "",                                                                  "a",                                                                 "aaaaaaa", "aabcaba", "abcabcabcabcabcabcabcabcabcabcabcabcabcabcabcabcabc",
        "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa", "ccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccc",
    };
    for (cases) |text| try expectRankedMergesMatchScan(std.testing.allocator, text, &ranks);
}

test "ranked merges match full scan on randomized rules and inputs" {
    const allocator = std.testing.allocator;
    var ranks = std.StringHashMap(u32).init(allocator);
    defer {
        var it = ranks.iterator();
        while (it.next()) |entry| allocator.free(entry.key_ptr.*);
        ranks.deinit();
    }
    var rng = std.Random.DefaultPrng.init(0x4d4552474553);
    const random = rng.random();
    var word: [5]u8 = undefined;
    var combinations: usize = 1;
    // Include every split of many overlapping pieces, with repeated ranks.
    for (1..word.len + 1) |len| {
        combinations *= 3;
        for (0..combinations) |code| {
            var remaining = code;
            for (word[0..len]) |*byte| {
                byte.* = 'a' + @as(u8, @intCast(remaining % 3));
                remaining /= 3;
            }
            for (1..len) |split| {
                if (random.boolean()) continue;
                const key = try std.mem.concat(allocator, u8, &.{ word[0..split], " ", word[split..len] });
                errdefer allocator.free(key);
                try ranks.put(key, random.uintLessThan(u32, 16));
            }
        }
    }
    var text: [160]u8 = undefined;
    for (0..128) |trial| {
        const len = if (trial <= Tokenizer.merge_queue_threshold + 1) trial else random.uintLessThan(usize, text.len + 1);
        for (text[0..len]) |*byte| byte.* = 'a' + random.uintLessThan(u8, 3);
        try expectRankedMergesMatchScan(allocator, text[0..len], &ranks);
    }
}

fn checkMergeAllocationFailures(allocator: std.mem.Allocator, ranks: *const std.StringHashMap(u32), text: []const u8) !void {
    var symbols: std.ArrayList([]const u8) = .empty;
    defer symbols.deinit(allocator);
    for (0..text.len) |i| try symbols.append(allocator, text[i .. i + 1]);
    var tok = Tokenizer{
        .vocab = &.{},
        .token_to_id = std.StringHashMap(u32).init(allocator),
        .merges = &.{},
        .scores = null,
        .bos_id = null,
        .eos_id = 0,
        .prepend_bos = false,
        .merge_ranks = ranks.*,
        .merge_ranks_ready = true,
        .allocator = allocator,
    };
    try tok.applyMerges(&symbols);
    try std.testing.expectEqual(@as(usize, 1), symbols.items.len);
    try std.testing.expectEqualStrings(text, symbols.items[0]);
}

test "ranked merges handle large keys and clean up every allocation failure" {
    const allocator = std.testing.allocator;
    var ranks = std.StringHashMap(u32).init(allocator);
    defer {
        var it = ranks.iterator();
        while (it.next()) |entry| allocator.free(entry.key_ptr.*);
        ranks.deinit();
    }
    const text: [1024]u8 = @splat('a');
    var len: usize = 1;
    while (len < text.len) : (len *= 2) {
        const key = try std.mem.concat(allocator, u8, &.{ text[0..len], " ", text[0..len] });
        errdefer allocator.free(key);
        try ranks.put(key, @intCast(len));
    }
    try expectRankedMergesMatchScan(allocator, &text, &ranks);
    // Force growth through allocation so in-place resize availability cannot
    // change which failure index is exercised between runs.
    var no_resize = std.testing.FailingAllocator.init(allocator, .{ .resize_fail_index = 0 });
    try std.testing.checkAllAllocationFailures(no_resize.allocator(), checkMergeAllocationFailures, .{ &ranks, &text });
}

fn checkEncodeMergeAllocationFailures(allocator: std.mem.Allocator, source: Tokenizer, text: []const u8) !void {
    var tok = source;
    tok.allocator = allocator;
    const ids = try tok.encodePrompt(text, allocator);
    defer allocator.free(ids);
    try std.testing.expectEqualSlices(u32, &.{1}, ids);
}

test "prompt encoding cleans up queued merges and fallback ranks on allocation failure" {
    const allocator = std.testing.allocator;
    const text: [1024]u8 = @splat('a');
    var merges: [11]Tokenizer.Merge = undefined;
    var len: usize = 1;
    for (merges[0..10]) |*merge| {
        merge.* = .{ .first = text[0..len], .second = text[0..len], .rank = @intCast(len) };
        len *= 2;
    }
    // Duplicate pair keys must retain the last rank without leaking a key.
    merges[10] = merges[0];
    var tok = Tokenizer{
        .vocab = &.{ "a", &text },
        .token_to_id = std.StringHashMap(u32).init(allocator),
        .merges = &merges,
        .scores = null,
        .bos_id = null,
        .eos_id = 0,
        .prepend_bos = false,
        .allocator = allocator,
    };
    defer tok.token_to_id.deinit();
    try tok.token_to_id.put("a", 0);
    try tok.token_to_id.put(&text, 1);
    var no_resize = std.testing.FailingAllocator.init(allocator, .{ .resize_fail_index = 0 });
    try std.testing.checkAllAllocationFailures(no_resize.allocator(), checkEncodeMergeAllocationFailures, .{ tok, &text });
}

test "encode frees temporary buffers for BPE merges" {
    const vocab = [_][]const u8{ "h", "i", "hi" };
    const merges = [_]Tokenizer.Merge{.{
        .first = "h",
        .second = "i",
        .rank = 0,
    }};
    var tok = Tokenizer{
        .vocab = &vocab,
        .token_to_id = std.StringHashMap(u32).init(std.testing.allocator),
        .merges = &merges,
        .scores = null,
        .bos_id = 1,
        .eos_id = 2,
        .prepend_bos = true,
        .allocator = std.testing.allocator,
    };
    defer tok.token_to_id.deinit();

    try tok.token_to_id.put("h", 0);
    try tok.token_to_id.put("i", 1);
    try tok.token_to_id.put("hi", 2);

    const tokens = try tok.encode("hi");
    defer std.testing.allocator.free(tokens);

    try std.testing.expectEqual(@as(usize, 1), tokens.len);
    try std.testing.expectEqual(@as(u32, 2), tokens[0]);
}

test "encode frees temporary buffers for sentencepiece merges" {
    const vocab = [_][]const u8{ "a", "b", "ab" };
    const scores = try std.testing.allocator.dupe(f32, &[_]f32{ -1.0, -1.0, 2.0 });
    var tok = Tokenizer{
        .vocab = &vocab,
        .token_to_id = std.StringHashMap(u32).init(std.testing.allocator),
        .merges = &.{},
        .scores = scores,
        .bos_id = 1,
        .eos_id = 2,
        .prepend_bos = true,
        .allocator = std.testing.allocator,
    };
    defer tok.token_to_id.deinit();
    defer std.testing.allocator.free(scores);

    try tok.token_to_id.put("a", 0);
    try tok.token_to_id.put("b", 1);
    try tok.token_to_id.put("ab", 2);

    const tokens = try tok.encode("ab");
    defer std.testing.allocator.free(tokens);

    try std.testing.expectEqual(@as(usize, 1), tokens.len);
    try std.testing.expectEqual(@as(u32, 2), tokens[0]);
}

test "encode gemma4_bpe normalizes spaces to ▁ before BPE merges" {
    const vocab = [_][]const u8{ "▁", "a", "b", "▁a", "▁ab" };
    const merges = [_]Tokenizer.Merge{
        .{ .first = "▁", .second = "a", .rank = 0 },
        .{ .first = "▁a", .second = "b", .rank = 1 },
    };
    var tok = Tokenizer{
        .vocab = &vocab,
        .token_to_id = std.StringHashMap(u32).init(std.testing.allocator),
        .merges = &merges,
        .scores = null,
        .bos_id = null,
        .eos_id = 0,
        .prepend_bos = false,
        .pretokenizer = .gemma4_bpe,
        .allocator = std.testing.allocator,
    };
    defer tok.token_to_id.deinit();

    try tok.token_to_id.put("▁", 0);
    try tok.token_to_id.put("a", 1);
    try tok.token_to_id.put("b", 2);
    try tok.token_to_id.put("▁a", 3);
    try tok.token_to_id.put("▁ab", 4);

    const tokens = try tok.encode(" ab");
    defer std.testing.allocator.free(tokens);

    try std.testing.expectEqualSlices(u32, &.{4}, tokens);
}

test "Gemma ordinary angle-bracket tokens stay in the surrounding BPE text" {
    const allocator = std.testing.allocator;
    const vocab = [_][]const u8{ "▁", "<", ">", "&", "<>", "▁<", ">&", "<bos>" };
    const merges = [_]Tokenizer.Merge{
        .{ .first = "▁", .second = "<", .rank = 0 },
        .{ .first = ">", .second = "&", .rank = 1 },
        .{ .first = "<", .second = ">", .rank = 2 },
    };
    var special: [vocab.len]bool = @splat(false);
    special[7] = true;
    var tok = Tokenizer{
        .vocab = &vocab,
        .token_to_id = std.StringHashMap(u32).init(allocator),
        .merges = &merges,
        .scores = null,
        .bos_id = null,
        .eos_id = 0,
        .prepend_bos = false,
        .pretokenizer = .gemma4_bpe,
        .special_token_mask = &special,
        .allocator = allocator,
    };
    defer tok.token_to_id.deinit();
    for (vocab, 0..) |piece, i| try tok.token_to_id.put(piece, @intCast(i));
    const ids = try tok.encodePrompt("<bos> <>&", allocator);
    defer allocator.free(ids);
    try std.testing.expectEqualSlices(u32, &.{ 7, 5, 6 }, ids);
}

test "declared and inferred special IDs override ordinary token types" {
    const allocator = std.testing.allocator;
    const vocab = [_][]const u8{ "<bos>", "<eos>", "<turn|>", "</s>" };
    var special: [vocab.len]bool = @splat(false);
    var tok = Tokenizer{
        .vocab = &vocab,
        .token_to_id = std.StringHashMap(u32).init(allocator),
        .merges = &.{},
        .scores = null,
        .bos_id = 0,
        .eos_id = 1,
        .eot_id = 2,
        .eog_ids = &.{3},
        .prepend_bos = true,
        .pretokenizer = .gemma4_bpe,
        .special_token_mask = &special,
        .allocator = allocator,
    };
    defer tok.token_to_id.deinit();
    for (vocab, 0..) |piece, i| try tok.token_to_id.put(piece, @intCast(i));
    tok.normalizeSpecialTokenTypes();
    const ids = try tok.encodePrompt("<bos><eos><turn|></s>", allocator);
    defer allocator.free(ids);
    try std.testing.expectEqualSlices(u32, &.{ 0, 1, 2, 3 }, ids);
}

test "encode gemma4_bpe keeps newline runs as direct tokens when present" {
    const vocab = [_][]const u8{ "\n\n", "\n", "a" };
    const merges = [_]Tokenizer.Merge{};
    var tok = Tokenizer{
        .vocab = &vocab,
        .token_to_id = std.StringHashMap(u32).init(std.testing.allocator),
        .merges = &merges,
        .scores = null,
        .bos_id = null,
        .eos_id = 0,
        .prepend_bos = false,
        .pretokenizer = .gemma4_bpe,
        .allocator = std.testing.allocator,
    };
    defer tok.token_to_id.deinit();

    try tok.token_to_id.put("\n\n", 0);
    try tok.token_to_id.put("\n", 1);
    try tok.token_to_id.put("a", 2);

    const tokens = try tok.encode("\n\n");
    defer std.testing.allocator.free(tokens);

    try std.testing.expectEqualSlices(u32, &.{0}, tokens);
}

test "encode gemma4_bpe applies merges to ordinary whole vocabulary chunks" {
    const allocator = std.testing.allocator;
    const vocab = [_][]const u8{ "<", "/", "s", ">", "</s>" };
    var tok = Tokenizer{
        .vocab = &vocab,
        .token_to_id = std.StringHashMap(u32).init(allocator),
        .merges = &.{},
        .scores = null,
        .bos_id = null,
        .eos_id = 0,
        .prepend_bos = false,
        .pretokenizer = .gemma4_bpe,
        .allocator = allocator,
    };
    defer tok.token_to_id.deinit();
    for (vocab, 0..) |piece, i| try tok.token_to_id.put(piece, @intCast(i));
    const ids = try tok.encode("</s>");
    defer allocator.free(ids);
    try std.testing.expectEqualSlices(u32, &.{ 0, 1, 2, 3 }, ids);
}

test "encode gemma4_bpe merges by rank even when token scores exist" {
    const vocab = [_][]const u8{ "a", "b", "c", "ab", "bc" };
    const merges = [_]Tokenizer.Merge{
        .{ .first = "a", .second = "b", .rank = 0 },
        .{ .first = "b", .second = "c", .rank = 1 },
    };
    const scores = try std.testing.allocator.dupe(f32, &[_]f32{
        -1.0, // a
        -1.0, // b
        -1.0, // c
        0.5, // ab
        2.0, // bc
    });
    defer std.testing.allocator.free(scores);

    var tok = Tokenizer{
        .vocab = &vocab,
        .token_to_id = std.StringHashMap(u32).init(std.testing.allocator),
        .merges = &merges,
        .scores = scores,
        .bos_id = null,
        .eos_id = 0,
        .prepend_bos = false,
        .pretokenizer = .gemma4_bpe,
        .allocator = std.testing.allocator,
    };
    defer tok.token_to_id.deinit();

    try tok.token_to_id.put("a", 0);
    try tok.token_to_id.put("b", 1);
    try tok.token_to_id.put("c", 2);
    try tok.token_to_id.put("ab", 3);
    try tok.token_to_id.put("bc", 4);

    const tokens = try tok.encode("abc");
    defer std.testing.allocator.free(tokens);

    try std.testing.expectEqualSlices(u32, &.{ 3, 2 }, tokens);
}

test "encodeWithSpecialTokens maps known special tokens to their IDs" {
    // Build a small vocabulary: single-char GPT-2 tokens + two special tokens.
    // GPT-2 BPE stores printable ASCII as-is, so "h"/"i" match the byte encoding.
    const vocab = [_][]const u8{ "h", "i", "<|special|>" };
    var tok = Tokenizer{
        .vocab = &vocab,
        .token_to_id = std.StringHashMap(u32).init(std.testing.allocator),
        .merges = &.{},
        .scores = null,
        .bos_id = null,
        .eos_id = 2,
        .prepend_bos = false,
        .allocator = std.testing.allocator,
    };
    defer tok.token_to_id.deinit();

    try tok.token_to_id.put("h", 0);
    try tok.token_to_id.put("i", 1);
    try tok.token_to_id.put("<|special|>", 2);

    const tokens = try tok.encodeWithSpecialTokens("hi<|special|>hi", std.testing.allocator);
    defer std.testing.allocator.free(tokens);

    // Expect: h(0), i(1), <|special|>(2), h(0), i(1)
    try std.testing.expectEqualSlices(u32, &.{ 0, 1, 2, 0, 1 }, tokens);
}

test "encodeWithSpecialTokens falls back for unknown <|...|> patterns" {
    const vocab = [_][]const u8{ "h", "i" };
    var tok = Tokenizer{
        .vocab = &vocab,
        .token_to_id = std.StringHashMap(u32).init(std.testing.allocator),
        .merges = &.{},
        .scores = null,
        .bos_id = null,
        .eos_id = 1,
        .prepend_bos = false,
        .allocator = std.testing.allocator,
    };
    defer tok.token_to_id.deinit();

    try tok.token_to_id.put("h", 0);
    try tok.token_to_id.put("i", 1);

    // <|nope|> is not in the vocab, so it should be BPE-encoded character by character.
    const tokens = try tok.encodeWithSpecialTokens("h<|nope|>i", std.testing.allocator);
    defer std.testing.allocator.free(tokens);

    // First and last token must be h(0) and i(1); middle tokens are byte-fallback.
    try std.testing.expect(tokens.len > 2);
    try std.testing.expectEqual(@as(u32, 0), tokens[0]);
    try std.testing.expectEqual(@as(u32, 1), tokens[tokens.len - 1]);
}

test "encodeWithSpecialTokens fast path when no special markers present" {
    const vocab = [_][]const u8{ "h", "i" };
    var tok = Tokenizer{
        .vocab = &vocab,
        .token_to_id = std.StringHashMap(u32).init(std.testing.allocator),
        .merges = &.{},
        .scores = null,
        .bos_id = null,
        .eos_id = 1,
        .prepend_bos = false,
        .allocator = std.testing.allocator,
    };
    defer tok.token_to_id.deinit();

    try tok.token_to_id.put("h", 0);
    try tok.token_to_id.put("i", 1);

    const tokens = try tok.encodeWithSpecialTokens("hi", std.testing.allocator);
    defer std.testing.allocator.free(tokens);

    try std.testing.expectEqualSlices(u32, &.{ 0, 1 }, tokens);
}

test "encodePrompt skips duplicate BOS when chat template already emits it" {
    // Simulate Llama 3 scenario: BOS is token 100, and the text starts with <|begin_of_text|>.
    const vocab = [_][]const u8{ "h", "i", "<|begin_of_text|>" };
    var tok = Tokenizer{
        .vocab = &vocab,
        .token_to_id = std.StringHashMap(u32).init(std.testing.allocator),
        .merges = &.{},
        .scores = null,
        .bos_id = 2, // <|begin_of_text|> is token 2 in our mini vocab
        .eos_id = 1,
        .prepend_bos = true,
        .allocator = std.testing.allocator,
    };
    defer tok.token_to_id.deinit();

    try tok.token_to_id.put("h", 0);
    try tok.token_to_id.put("i", 1);
    try tok.token_to_id.put("<|begin_of_text|>", 2);

    const tokens = try tok.encodePrompt("<|begin_of_text|>hi", std.testing.allocator);
    defer std.testing.allocator.free(tokens);

    // BOS (2) should appear exactly once, not twice.
    try std.testing.expectEqualSlices(u32, &.{ 2, 0, 1 }, tokens);
}

test "encodePrompt prepends BOS when text has no leading special BOS" {
    const vocab = [_][]const u8{ "h", "i", "<|special|>" };
    var tok = Tokenizer{
        .vocab = &vocab,
        .token_to_id = std.StringHashMap(u32).init(std.testing.allocator),
        .merges = &.{},
        .scores = null,
        .bos_id = 2,
        .eos_id = 1,
        .prepend_bos = true,
        .allocator = std.testing.allocator,
    };
    defer tok.token_to_id.deinit();

    try tok.token_to_id.put("h", 0);
    try tok.token_to_id.put("i", 1);
    try tok.token_to_id.put("<|special|>", 2);

    const tokens = try tok.encodePrompt("hi", std.testing.allocator);
    defer std.testing.allocator.free(tokens);

    // BOS (2) should be prepended since the text doesn't start with a BOS token.
    try std.testing.expectEqualSlices(u32, &.{ 2, 0, 1 }, tokens);
}

test "encodeWithSpecialTokens handles consecutive special tokens" {
    const vocab = [_][]const u8{ "<|a|>", "<|b|>", "<|c|>" };
    var tok = Tokenizer{
        .vocab = &vocab,
        .token_to_id = std.StringHashMap(u32).init(std.testing.allocator),
        .merges = &.{},
        .scores = null,
        .bos_id = null,
        .eos_id = 0,
        .prepend_bos = false,
        .allocator = std.testing.allocator,
    };
    defer tok.token_to_id.deinit();

    try tok.token_to_id.put("<|a|>", 0);
    try tok.token_to_id.put("<|b|>", 1);
    try tok.token_to_id.put("<|c|>", 2);

    const tokens = try tok.encodeWithSpecialTokens("<|a|><|b|><|c|>", std.testing.allocator);
    defer std.testing.allocator.free(tokens);

    try std.testing.expectEqualSlices(u32, &.{ 0, 1, 2 }, tokens);
}

test "applyChatTemplateWithOptions chatml renders tool definitions in system message" {
    const tool_format_mod_t = @import("../server/tool_format.zig");
    var tok = Tokenizer{
        .vocab = &.{},
        .token_to_id = std.StringHashMap(u32).init(std.testing.allocator),
        .merges = &.{},
        .scores = null,
        .bos_id = null,
        .eos_id = 2,
        .prepend_bos = false,
        .chat_template = null, // null → chatml
        .allocator = std.testing.allocator,
    };
    defer tok.token_to_id.deinit();

    const tools = [_]tool_format_mod_t.ToolDefinition{.{
        .name = "get_weather",
        .description = "Get the weather",
        .parameters_json = "{\"type\":\"object\",\"properties\":{}}",
    }};

    const roles = [_][]const u8{ "system", "user" };
    const contents = [_][]const u8{ "You are helpful.", "What's the weather?" };
    var buf: [4096]u8 = undefined;
    const result = try tok.applyChatTemplateWithOptions(&roles, &contents, .{
        .add_generation_prompt = false,
        .tools = &tools,
        .tool_format = tool_format_mod_t.chatmlToolFormat(),
        .tool_render_allocator = std.testing.allocator,
    }, &buf);

    // System message should contain the tool definitions header.
    try std.testing.expect(std.mem.indexOf(u8, result, "# Tools") != null);
    // The system close tag must come after the tool block.
    const tools_pos = std.mem.indexOf(u8, result, "# Tools").?;
    const end_pos = std.mem.indexOfPos(u8, result, tools_pos, "<|im_end|>").?;
    try std.testing.expect(end_pos > tools_pos);
}

test "applyChatTemplateWithOptions chatml renders tool result messages aggregated in user turn" {
    const tool_format_mod_t = @import("../server/tool_format.zig");
    var tok = Tokenizer{
        .vocab = &.{},
        .token_to_id = std.StringHashMap(u32).init(std.testing.allocator),
        .merges = &.{},
        .scores = null,
        .bos_id = null,
        .eos_id = 2,
        .prepend_bos = false,
        .chat_template = null,
        .allocator = std.testing.allocator,
    };
    defer tok.token_to_id.deinit();

    const roles = [_][]const u8{ "user", "assistant", "tool", "tool" };
    const contents = [_][]const u8{ "Call weather.", "Sure!", "sunny", "warm" };
    var buf: [4096]u8 = undefined;
    const result = try tok.applyChatTemplateWithOptions(&roles, &contents, .{
        .add_generation_prompt = false,
        .tool_format = tool_format_mod_t.chatmlToolFormat(),
        .tool_render_allocator = std.testing.allocator,
    }, &buf);

    // Both tool results should appear inside a single <|im_start|>user turn.
    try std.testing.expect(std.mem.indexOf(u8, result, "<tool_response>") != null);
    // "sunny" and "warm" should both be present.
    try std.testing.expect(std.mem.indexOf(u8, result, "sunny") != null);
    try std.testing.expect(std.mem.indexOf(u8, result, "warm") != null);
    // Only one <|im_start|>user from the tool aggregation (plus the first user turn).
    // Consecutive tool messages should produce exactly one extra user start.
    var user_turn_count: usize = 0;
    var search_pos: usize = 0;
    while (std.mem.indexOfPos(u8, result, search_pos, "<|im_start|>user")) |p| {
        user_turn_count += 1;
        search_pos = p + 1;
    }
    try std.testing.expectEqual(@as(usize, 2), user_turn_count);
}

test "GPT-2 pretokenizer matches reference chunk boundaries" {
    const cases = [_]struct { input: []const u8, chunks: []const []const u8 }{
        .{ .input = "  Hello", .chunks = &.{ " ", " Hello" } },
        .{ .input = " café１２ ☕!", .chunks = &.{ " café", "１２", " ☕!" } },
        .{ .input = "I'm I'M you'll", .chunks = &.{ "I", "'m", " I", "'", "M", " you", "'ll" } },
        .{ .input = "a\t\u{a0}b  ", .chunks = &.{ "a", "\t", "\u{a0}", "b", "  " } },
    };
    for (cases) |case| {
        var pos: usize = 0;
        for (case.chunks) |expected| {
            try std.testing.expectEqualStrings(expected, Tokenizer.nextGpt2PretokenChunk(case.input, &pos));
        }
        try std.testing.expectEqual(case.input.len, pos);
    }
}

test "qwen35 pretokenizer matches the reference chunk boundaries" {
    const cases = [_]struct { input: []const u8, chunks: []const []const u8 }{
        .{ .input = "<p align=\"center\">\n  <img width=\"360\">", .chunks = &.{ "<p", " align", "=\"", "center", "\">\n", " ", " <", "img", " width", "=\"", "3", "6", "0", "\">" } },
        .{ .input = "</p>\n\n# ZINC\n\nFast, it's", .chunks = &.{ "</", "p", ">\n\n", "#", " ZINC", "\n\n", "Fast", ",", " it", "'s" } },
        .{ .input = "a  b\t\tc   ", .chunks = &.{ "a", " ", " b", "\t", "\tc", "   " } },
        .{ .input = "\u{4F60}\u{597D}\u{FF0C}\u{4E16}\u{754C}\u{3002}", .chunks = &.{ "\u{4F60}\u{597D}", "\u{FF0C}\u{4E16}\u{754C}", "\u{3002}" } },
        .{ .input = "e\u{0301}x \u{FF11}2", .chunks = &.{ "e\u{0301}x", " ", "\u{FF11}", "2" } },
    };
    for (cases) |case| {
        var pos: usize = 0;
        for (case.chunks) |want| {
            try std.testing.expectEqualStrings(want, Tokenizer.nextQwenPretokenChunk(case.input, &pos, true));
        }
        try std.testing.expectEqual(case.input.len, pos);
    }
}

test "qwen2 pretokenizer treats combining marks as symbols" {
    const input = "e\u{0301}x";
    var pos: usize = 0;
    try std.testing.expectEqualStrings("e", Tokenizer.nextQwenPretokenChunk(input, &pos, false));
    try std.testing.expectEqualStrings("\u{0301}x", Tokenizer.nextQwenPretokenChunk(input, &pos, false));
    try std.testing.expectEqual(input.len, pos);
}

test "llama3 pretokenizer matches the reference chunk boundaries" {
    const cases = [_]struct { input: []const u8, chunks: []const []const u8 }{
        // Fixtures the ASCII fallback split differently: a doubled space and a vulgar fraction.
        .{ .input = "  Hello", .chunks = &.{ " ", " Hello" } },
        .{ .input = "ied 4 \u{00BD} months", .chunks = &.{ "ied", " ", "4", " ", "\u{00BD}", " months" } },
        // Numbers come in runs of at most three code points of any number class.
        .{ .input = "3333333 1234567890", .chunks = &.{ "333", "333", "3", " ", "123", "456", "789", "0" } },
        .{ .input = "\u{0661}\u{0662}\u{0663}\u{0664}", .chunks = &.{ "\u{0661}\u{0662}\u{0663}", "\u{0664}" } },
        .{ .input = "x\u{00B2}\u{00B3}\u{00B9}y \u{216B} \u{00BD}12", .chunks = &.{ "x", "\u{00B2}\u{00B3}\u{00B9}", "y", " ", "\u{216B}", " ", "\u{00BD}12" } },
        .{ .input = "I'M don'T a1b", .chunks = &.{ "I", "'M", " don", "'T", " a", "1", "b" } },
        // Combining marks are symbols, as in qwen2.
        .{ .input = "e\u{0301}x", .chunks = &.{ "e", "\u{0301}x" } },
        .{ .input = "a  b\t\tc \n\n 7", .chunks = &.{ "a", " ", " b", "\t", "\tc", " \n\n", " ", "7" } },
    };
    for (cases) |case| {
        var pos: usize = 0;
        for (case.chunks) |want| {
            try std.testing.expectEqualStrings(want, Tokenizer.nextLlama3PretokenChunk(case.input, &pos));
        }
        try std.testing.expectEqual(case.input.len, pos);
    }
}

test "llama3 encodes a pretoken that is itself a vocabulary entry without merging" {
    // GPT-2 byte encoding: a space is "\u{0120}".
    const vocab = [_][]const u8{ "\u{0120}", "\u{0120}Hello", "H", "e", "l", "o", "123", "45", "1", "2", "3", "4", "5", "12" };
    var tok = Tokenizer{
        .vocab = &vocab,
        .token_to_id = std.StringHashMap(u32).init(std.testing.allocator),
        .merges = &.{.{ .first = "1", .second = "2", .rank = 0 }},
        .scores = null,
        .bos_id = null,
        .eos_id = 0,
        .prepend_bos = false,
        .pretokenizer = .llama3,
        .ignore_merges = true,
        .allocator = std.testing.allocator,
    };
    defer tok.token_to_id.deinit();
    for (vocab, 0..) |text, id| try tok.token_to_id.put(text, @intCast(id));

    const ids = try tok.encode("  Hello 12345");
    defer tok.freeEncoded(ids);
    try std.testing.expectEqualSlices(u32, &.{ 0, 1, 0, 6, 7 }, ids);
}

test "encodeWithSpecialTokens keeps a non-special < in the surrounding BPE text" {
    const vocab = [_][]const u8{ "<", "p", "<p", "<|special|>" };
    var tok = Tokenizer{
        .vocab = &vocab,
        .token_to_id = std.StringHashMap(u32).init(std.testing.allocator),
        .merges = &.{},
        .scores = null,
        .bos_id = null,
        .eos_id = 3,
        .prepend_bos = false,
        .allocator = std.testing.allocator,
    };
    defer tok.token_to_id.deinit();
    try tok.token_to_id.put("<", 0);
    try tok.token_to_id.put("p", 1);
    try tok.token_to_id.put("<p", 2);
    try tok.token_to_id.put("<|special|>", 3);

    // With no merges each byte is its own token; what matters is that the
    // text before and after the special token is encoded in one call each,
    // not split at the plain `<`.
    const tokens = try tok.encodeWithSpecialTokens("<p<|special|><p", std.testing.allocator);
    defer std.testing.allocator.free(tokens);
    try std.testing.expectEqualSlices(u32, &.{ 0, 1, 3, 0, 1 }, tokens);
}

test "special-marker scan skips ordinary markers for every pretokenizer" {
    const vocab = [_][]const u8{ "<", "?", ">", "<?>", "<think>", "x" };
    var mask = [_]bool{ false, false, false, false, true, false };
    var tok = Tokenizer{
        .vocab = &vocab,
        .token_to_id = std.StringHashMap(u32).init(std.testing.allocator),
        .merges = &.{},
        .scores = null,
        .bos_id = null,
        .eos_id = 4,
        .prepend_bos = false,
        .pretokenizer = .qwen35,
        .special_token_mask = &mask,
        .allocator = std.testing.allocator,
    };
    defer tok.token_to_id.deinit();
    for (vocab, 0..) |piece, i| try tok.token_to_id.put(piece, @intCast(i));

    inline for (std.meta.tags(Tokenizer.Pretokenizer)) |pretokenizer| {
        tok.pretokenizer = pretokenizer;
        const tokens = try tok.encodeWithSpecialTokens("<?>x<think>", std.testing.allocator);
        defer std.testing.allocator.free(tokens);
        // Ordinary `<?>` stays with the following text and goes through BPE;
        // `<think>` is user-defined and maps directly for every tokenizer.
        try std.testing.expectEqualSlices(u32, &.{ 0, 1, 2, 5, 4 }, tokens);
    }
}

test "initFromGGUF builds the reference end-of-generation set" {
    const allocator = std.testing.allocator;

    var gf = gguf.GGUFFile{
        .version = .v3,
        .tensor_count = 0,
        .metadata = .{},
        .tensors = .empty,
        .tensor_data_offset = 0,
        .allocator = allocator,
    };
    defer gf.deinit();

    const names = [_][]const u8{ "<|im_end|>", "<|endoftext|>", "a", "<|end|>", "<|return|>", "<|call|>", "</s>", "<|tool_response>" };
    const tokens = try allocator.alloc(gguf.MetadataValue, names.len);
    for (names, 0..) |name, i| tokens[i] = .{ .string = try allocator.dupe(u8, name) };
    try gf.metadata.put(allocator, try allocator.dupe(u8, "tokenizer.ggml.tokens"), .{ .array = tokens });
    try gf.metadata.put(allocator, try allocator.dupe(u8, "tokenizer.ggml.model"), .{ .string = try allocator.dupe(u8, "gemma4") });
    try gf.metadata.put(allocator, try allocator.dupe(u8, "general.architecture"), .{ .string = try allocator.dupe(u8, "gemma4") });
    try gf.metadata.put(allocator, try allocator.dupe(u8, "tokenizer.ggml.eos_token_id"), .{ .uint32 = 0 });
    const types = try allocator.alloc(gguf.MetadataValue, names.len);
    for (types, 0..) |*value, i| value.* = .{ .int32 = if (i == 6) 3 else 1 };
    try gf.metadata.put(allocator, try allocator.dupe(u8, "tokenizer.ggml.token_type"), .{ .array = types });

    var tok = try Tokenizer.initFromGGUF(&gf, allocator);
    defer tok.deinit();

    try std.testing.expect(tok.isEndOfGeneration(0)); // <|im_end|> (EOS)
    try std.testing.expect(tok.isEndOfGeneration(1)); // <|endoftext|>
    try std.testing.expect(!tok.isEndOfGeneration(2)); // ordinary token
    try std.testing.expect(!tok.isEndOfGeneration(3)); // <|end|> with <|return|> + <|call|>
    try std.testing.expect(tok.isEndOfGeneration(4)); // <|return|>
    try std.testing.expect(tok.isEndOfGeneration(5)); // <|call|>
    try std.testing.expect(!tok.isEndOfGeneration(6)); // </s> is ordinary here
    try std.testing.expect(tok.isEndOfGeneration(7)); // <|tool_response>
    try std.testing.expect(tok.acceptsSpecialMarker(0)); // declared EOS
    try std.testing.expect(tok.acceptsSpecialMarker(1)); // promoted end marker
    try std.testing.expect(!tok.acceptsSpecialMarker(2)); // ordinary vocabulary
    try std.testing.expect(tok.acceptsSpecialMarker(3)); // special but not EOG
    try std.testing.expect(!tok.acceptsSpecialMarker(6)); // CONTROL overridden to NORMAL
}
