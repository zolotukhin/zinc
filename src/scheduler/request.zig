//! Request lifecycle management for concurrent inference serving.
//! @section Scheduler
//! Each incoming API request maps to a Request that tracks its state
//! through prefill, decode, and completion phases.
const std = @import("std");
const host_io = @import("host_io");

const log = std.log.scoped(.request);

/// Request processing state machine.
/// Valid transitions: pending → prefilling → decoding → completed,
/// with cancelled reachable from any active state and failed reachable from prefilling or decoding.
/// A reply that is put off goes from decoding back to prefilling.
pub const RequestState = enum {
    /// Queued, waiting for a prefill slot.
    pending,
    /// Prompt tokens are being processed.
    prefilling,
    /// Output tokens are being generated.
    decoding,
    /// Finished normally (EOS or max_tokens reached).
    completed,
    /// Client disconnected before completion.
    cancelled,
    /// Generation terminated due to a runtime error.
    failed,
};

/// Generation parameters from the API request.
pub const GenerationParams = struct {
    /// Max tokens to generate.
    max_tokens: u32 = 256,
    /// Sampling temperature.
    temperature: f32 = 1.0,
    /// Nucleus sampling threshold.
    top_p: f32 = 1.0,
    /// Top-k candidates.
    top_k: u32 = 50,
    /// Enable SSE streaming.
    stream: bool = true,
    /// Custom stop sequences.
    stop_sequences: []const []const u8 = &.{},
};

/// A single inference request with its lifecycle state.
pub const Request = struct {
    /// Unique identifier.
    id: u64,
    /// Current lifecycle state.
    state: RequestState,
    /// Tokenized prompt.
    prompt_tokens: []const u32,
    /// Generated token IDs.
    generated_tokens: std.ArrayList(u32),
    /// Once the reply has been put off, the prompt and what there was of it.
    so_far: []const u32 = &.{},
    /// Generation parameters.
    params: GenerationParams,
    // KV cache slot assignment (set by scheduler)
    /// KV cache slot, or null.
    slot_id: ?u32,
    // Timing
    /// Creation timestamp.
    created_at_ns: i128,
    /// First token timestamp.
    first_token_ns: ?i128,
    /// Allocator for owned resources.
    allocator: std.mem.Allocator,

    /// Create a new request in the pending state with the given prompt and parameters.
    /// @param allocator Allocator for the generated token buffer.
    /// @param id Unique request identifier.
    /// @param prompt_tokens Tokenized prompt (owned by the caller).
    /// @param params Generation parameters (max_tokens, temperature, etc.).
    /// @returns A Request ready to be submitted to the scheduler.
    pub fn init(allocator: std.mem.Allocator, id: u64, prompt_tokens: []const u32, params: GenerationParams) Request {
        return .{
            .id = id,
            .state = .pending,
            .prompt_tokens = prompt_tokens,
            .generated_tokens = .empty,
            .params = params,
            .slot_id = null,
            .created_at_ns = host_io.nanoTimestamp(),
            .first_token_ns = null,
            .allocator = allocator,
        };
    }

    /// Advance the request through the state machine.
    /// @param self Request to transition.
    /// @param new_state Target state (must be a valid successor of the current state).
    /// @returns error.InvalidTransition if the transition is not allowed by the state machine.
    pub fn transition(self: *Request, new_state: RequestState) !void {
        const valid = switch (self.state) {
            .pending => new_state == .prefilling or new_state == .cancelled,
            .prefilling => new_state == .decoding or new_state == .failed or new_state == .cancelled,
            .decoding => new_state == .completed or new_state == .failed or new_state == .cancelled or new_state == .prefilling,
            .completed, .cancelled, .failed => false,
        };
        if (!valid) return error.InvalidTransition;
        self.state = new_state;
    }

    /// What there is to read before the next token: the prompt, or with a
    /// reply that was put off all of that too.
    pub fn text(self: *const Request) []const u32 {
        return if (self.so_far.len > 0) self.so_far else self.prompt_tokens;
    }

    /// The reply goes on later, once `text` has been read.
    pub fn putOff(self: *Request) !void {
        const all = try std.mem.concat(self.allocator, u32, &.{ self.prompt_tokens, self.generated_tokens.items });
        errdefer self.allocator.free(all);
        try self.transition(.prefilling);
        self.allocator.free(self.so_far);
        self.so_far = all;
    }

    /// Append a generated token and record the first-token timestamp if unset.
    /// @param self Request to append to.
    /// @param token Generated token ID to add.
    pub fn appendToken(self: *Request, token: u32) !void {
        if (self.first_token_ns == null) {
            self.first_token_ns = host_io.nanoTimestamp();
        }
        try self.generated_tokens.append(self.allocator, token);
    }

    /// Check if generation should stop (max_tokens reached or EOS token emitted).
    /// @param self Request to check.
    /// @param eos_token_id End-of-sequence token ID.
    /// @returns True if generation should stop.
    pub fn shouldStop(self: *const Request, eos_token_id: u32) bool {
        if (self.generated_tokens.items.len >= self.params.max_tokens) return true;
        if (self.generated_tokens.items.len > 0) {
            const last = self.generated_tokens.items[self.generated_tokens.items.len - 1];
            if (last == eos_token_id) return true;
        }
        return false;
    }

    /// Release the token buffers owned by this request.
    /// @param self Request to tear down.
    pub fn deinit(self: *Request) void {
        self.generated_tokens.deinit(self.allocator);
        self.allocator.free(self.so_far);
    }
};

test "a reply that is put off goes on from all of its text" {
    var req = Request.init(std.testing.allocator, 1, &.{ 7, 8, 9 }, .{ .max_tokens = 5 });
    defer req.deinit();
    try req.transition(.prefilling);
    try std.testing.expectEqualSlices(u32, &.{ 7, 8, 9 }, req.text());
    for ([_][]const u32{ &.{ 7, 8, 9, 20, 21 }, &.{ 7, 8, 9, 20, 21, 22 } }, [_][]const u32{ &.{ 20, 21 }, &.{22} }) |all, new| {
        for (new) |token| try req.appendToken(token);
        try req.transition(.decoding);
        try req.putOff();
        try std.testing.expectEqual(RequestState.prefilling, req.state);
        try std.testing.expectEqualSlices(u32, all, req.text());
        try std.testing.expectEqual(@as(usize, 3), req.prompt_tokens.len);
    }
}

test "Request state transitions" {
    const allocator = std.testing.allocator;
    var req = Request.init(allocator, 1, &.{}, .{});
    defer req.deinit();

    try std.testing.expectEqual(RequestState.pending, req.state);
    try req.transition(.prefilling);
    try std.testing.expectEqual(RequestState.prefilling, req.state);
    try req.transition(.decoding);
    try std.testing.expectEqual(RequestState.decoding, req.state);
    try req.transition(.completed);
    try std.testing.expectEqual(RequestState.completed, req.state);
}

test "Request stops at max_tokens" {
    const allocator = std.testing.allocator;
    var req = Request.init(allocator, 1, &.{}, .{ .max_tokens = 3 });
    defer req.deinit();
    try req.appendToken(100);
    try req.appendToken(200);
    try std.testing.expect(!req.shouldStop(999));
    try req.appendToken(300);
    try std.testing.expect(req.shouldStop(999));
}

test "Request stops at EOS token" {
    const allocator = std.testing.allocator;
    var req = Request.init(allocator, 1, &.{}, .{ .max_tokens = 100 });
    defer req.deinit();
    try req.appendToken(10);
    try std.testing.expect(!req.shouldStop(42));
    try req.appendToken(42); // EOS
    try std.testing.expect(req.shouldStop(42));
}

test "Request appendToken records first token time" {
    const allocator = std.testing.allocator;
    var req = Request.init(allocator, 1, &.{}, .{});
    defer req.deinit();
    try std.testing.expect(req.first_token_ns == null);
    try req.appendToken(1);
    try std.testing.expect(req.first_token_ns != null);
    // Second append should not change first_token_ns
    const first = req.first_token_ns.?;
    try req.appendToken(2);
    try std.testing.expectEqual(first, req.first_token_ns.?);
}

test "Request invalid state transition fails" {
    const allocator = std.testing.allocator;
    var req = Request.init(allocator, 1, &.{}, .{});
    defer req.deinit();
    // pending → completed should fail (must go through prefilling/decoding)
    try std.testing.expectError(error.InvalidTransition, req.transition(.completed));
}

test "Request generation params defaults" {
    const params = GenerationParams{};
    try std.testing.expectEqual(@as(u32, 256), params.max_tokens);
    try std.testing.expectEqual(@as(f32, 1.0), params.temperature);
    try std.testing.expectEqual(@as(f32, 1.0), params.top_p);
    try std.testing.expect(params.stream);
}

// ── Full state-machine transition matrix ──────────────────────
//
// Only pending -> completed was covered before. The three terminal states
// (completed, cancelled, failed) reject every transition, including to
// themselves, and that had zero coverage.

fn expectValidTransition(state: RequestState, target: RequestState) !void {
    const allocator = std.testing.allocator;
    var req = Request.init(allocator, 1, &.{}, .{});
    defer req.deinit();
    req.state = state;
    try req.transition(target);
    try std.testing.expectEqual(target, req.state);
}

fn expectInvalidTransition(state: RequestState, target: RequestState) !void {
    const allocator = std.testing.allocator;
    var req = Request.init(allocator, 1, &.{}, .{});
    defer req.deinit();
    req.state = state;
    try std.testing.expectError(error.InvalidTransition, req.transition(target));
    try std.testing.expectEqual(state, req.state); // a rejected transition must not mutate state
}

test "Request transition: from pending, only prefilling and cancelled are valid" {
    try expectValidTransition(.pending, .prefilling);
    try expectValidTransition(.pending, .cancelled);
    try expectInvalidTransition(.pending, .decoding);
    try expectInvalidTransition(.pending, .completed);
    try expectInvalidTransition(.pending, .failed);
    try expectInvalidTransition(.pending, .pending);
}

test "Request transition: from prefilling, decoding/failed/cancelled are valid" {
    try expectValidTransition(.prefilling, .decoding);
    try expectValidTransition(.prefilling, .failed);
    try expectValidTransition(.prefilling, .cancelled);
    try expectInvalidTransition(.prefilling, .pending);
    try expectInvalidTransition(.prefilling, .completed);
    try expectInvalidTransition(.prefilling, .prefilling);
}

test "Request transition: from decoding, completed/failed/cancelled and back to prefilling are valid" {
    try expectValidTransition(.decoding, .completed);
    try expectValidTransition(.decoding, .failed);
    try expectValidTransition(.decoding, .cancelled);
    try expectInvalidTransition(.decoding, .pending);
    try expectValidTransition(.decoding, .prefilling);
    try expectInvalidTransition(.decoding, .decoding);
}

test "Request transition: completed is terminal, every transition is rejected" {
    inline for (std.enums.values(RequestState)) |f| {
        try expectInvalidTransition(.completed, f);
    }
}

test "Request transition: cancelled is terminal, every transition is rejected" {
    inline for (std.enums.values(RequestState)) |f| {
        try expectInvalidTransition(.cancelled, f);
    }
}

test "Request transition: failed is terminal, every transition is rejected" {
    inline for (std.enums.values(RequestState)) |f| {
        try expectInvalidTransition(.failed, f);
    }
}

test "Request shouldStop is immediately true when max_tokens is 0" {
    const allocator = std.testing.allocator;
    var req = Request.init(allocator, 1, &.{}, .{ .max_tokens = 0 });
    defer req.deinit();
    // No tokens generated yet, but the budget is already exhausted.
    try std.testing.expect(req.shouldStop(999));
}

test "Request shouldStop is false with zero tokens generated and a normal budget" {
    const allocator = std.testing.allocator;
    var req = Request.init(allocator, 1, &.{}, .{ .max_tokens = 10 });
    defer req.deinit();
    try std.testing.expect(!req.shouldStop(999));
}
