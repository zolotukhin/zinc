//! @section API Server
//! MTP request policy and verified token publication.
//!
//! Resolves each request's override against immutable runtime capabilities and
//! bounds speculative output by token, context, cancellation, and stop limits.
//! The same publication driver runs with GPU execution or scripted CPU tests.
const std = @import("std");

pub const Capability = struct {
    supports_mtp: bool = false,
    default_enabled: bool = false,
    unavailable_reason: []const u8 = "MTP is unavailable in this runtime.",
};

pub const SubmitOptions = struct {
    enable_mtp: ?bool = null,
    /// Sampling settings; null, or a model that cannot sample, decodes greedily.
    sampling: ?Sampling = null,
};

/// A request's sampling settings (see compute/candidate_sampler.zig).
pub const Sampling = struct {
    temperature: f32,
    top_p: f32 = 1.0,
    top_k: u32 = 64,
    repetition_penalty: f32 = 1.0,
    seed: u64,
};

pub const Result = struct {
    /// Original request preference; null preserves the server default.
    requested: ?bool = null,
    /// Effective, latched preference for this request.
    enabled: bool = false,
    /// True only after at least one actual draft/verification cycle succeeds.
    used: bool = false,
    drafted: u64 = 0,
    /// Drafts accepted by the verifier (some may follow a stop token/budget).
    accepted: u64 = 0,
    cycles: u64 = 0,
    fallback_reason: ?[]const u8 = null,
};

pub fn resolveRequest(capability: Capability, requested: ?bool) !bool {
    if (requested == true and !capability.supports_mtp) return error.MtpUnavailable;
    return capability.supports_mtp and (requested orelse capability.default_enabled);
}

pub fn draftBudget(remaining_output: u32, position: u32, max_context: u32) u32 {
    return draftBudgetForLimit(3, remaining_output, position, max_context);
}

fn draftBudgetForLimit(limit: u32, remaining_output: u32, position: u32, max_context: u32) u32 {
    // Reserve a context position for the seed that was already published.
    return @min(limit, @min(remaining_output, (max_context -| position) -| 1));
}

pub const DecodeLimits = struct {
    max_tokens: u32,
    initial_position: u32,
    max_context: u32,
    eos: u32,
    eot: ?u32 = null,
    draft_limit: u32 = 3,

    /// Tokens the reply may have in this context.
    pub fn outputTokens(self: DecodeLimits) u32 {
        return @min(self.max_tokens, self.max_context -| self.initial_position);
    }

    /// How many drafts a cycle may take after `produced` tokens, the last one at `position`.
    pub fn draftBudget(self: DecodeLimits, produced: u32, position: u32) u32 {
        return draftBudgetForLimit(self.draft_limit, self.outputTokens() -| produced, position, self.max_context);
    }
};

fn stops(token: u32, limits: DecodeLimits) bool {
    return token == limits.eos or (limits.eot != null and token == limits.eot.?);
}

/// Publish only target-verified output. Context owns GPU execution and publishing,
/// but must not mark the request complete: the caller first snapshots `stats`
/// into its result channel, then signals completion/release.
///
/// Context methods: cycle(seed,pos,budget,eos)!Cycle; emit(token,is_decode)!void;
/// isCancelled() bool. The first seed is the prefill output; all later emitted
/// tokens count as decode output, even when a verified prefix hits a stop early.
pub fn runDecode(ctx: anytype, limits: DecodeLimits, seed: u32, stats: *Result) !void {
    if (limits.initial_position >= limits.max_context) return error.ContextTooSmall;
    if (limits.outputTokens() == 0 or ctx.isCancelled()) return;
    var at: Progress = .{ .next = seed, .position = limits.initial_position, .produced = 1 };
    try ctx.emit(seed, false);
    if (stops(seed, limits)) return;
    while (try decodeCycle(ctx, limits, &at, stats)) {}
}

/// Where a request stands between two cycles.
pub const Progress = struct {
    /// Its last emitted token, which no pass has decoded yet, and that token's position.
    next: u32,
    position: u32,
    /// Tokens emitted so far.
    produced: u32,
};

/// One cycle of runDecode, for a caller that has other work between cycles.
/// @returns Whether the request goes on: false once it is cancelled, emitted a
/// stop token or used up its tokens.
pub fn decodeCycle(ctx: anytype, limits: DecodeLimits, at: *Progress, stats: *Result) !bool {
    const max_tokens = limits.outputTokens();
    if (at.produced >= max_tokens or ctx.isCancelled()) return false;
    const budget = limits.draftBudget(at.produced, at.position);
    if (budget == 0) return false;
    const result = try ctx.cycle(at.next, at.position, budget, limits.eos);
    stats.used = true;
    stats.cycles += 1;
    stats.drafted += result.n_drafted;
    stats.accepted += result.n_accepted;
    at.position += 1 + result.n_accepted;

    var i: u32 = 0;
    while (i < result.n_accepted) : (i += 1) {
        if (ctx.isCancelled()) return false;
        const token = result.drafts[i];
        try ctx.emit(token, true);
        at.produced += 1;
        if (at.produced >= max_tokens or stops(token, limits)) return false;
    }
    if (ctx.isCancelled()) return false;
    at.next = result.next_token;
    try ctx.emit(at.next, true);
    at.produced += 1;
    return at.produced < max_tokens and !stops(at.next, limits);
}
