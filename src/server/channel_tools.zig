//! Replies and tool calls of models that address each message to a channel.
//! @section Tool Calling
//! Muse Glimmer 1.5 and Inkling 2 write their reasoning, their updates, the
//! answer and every function call as messages of their own. This file writes
//! tool definitions, calls and results as their chat templates do, and takes a
//! reply apart into those messages while it is generated.
const std = @import("std");
const tool_format = @import("tool_format.zig");

const ToolDefinition = tool_format.ToolDefinition;
const ToolCall = tool_format.ToolCall;
const Buffer = std.ArrayList(u8);
const whitespace = " \t\r\n";

/// Whose messages these are.
pub const Dialect = enum { glimmer, inkling };

// ============================================================
// Writing prompts
// ============================================================

/// Caller text as Glimmer's template writes it: control sequences are broken
/// up, so that they cannot be read as structure.
fn appendText(buf: *Buffer, a: std.mem.Allocator, text: []const u8) !void {
    var rest = text;
    while (std.mem.indexOfScalar(u8, rest, '<')) |at| {
        try buf.appendSlice(a, rest[0 .. at + 1]);
        for ([_][]const u8{ "<|", "<image>", "<video>" }) |mark| {
            if (std.mem.startsWith(u8, rest[at..], mark)) try buf.append(a, ' ');
        }
        rest = rest[at + 1 ..];
    }
    try buf.appendSlice(a, rest);
}

/// A function's name on one line; `attribute` also escapes it as XML.
fn appendName(buf: *Buffer, a: std.mem.Allocator, name: []const u8, attribute: bool) !void {
    var line: Buffer = .empty;
    defer line.deinit(a);
    try appendText(&line, a, name);
    for (line.items) |c| switch (c) {
        '\r', '\n' => try buf.append(a, ' '),
        '&' => try buf.appendSlice(a, if (attribute) "&amp;" else "&"),
        '"' => try buf.appendSlice(a, if (attribute) "&quot;" else "\""),
        '\'' => try buf.appendSlice(a, if (attribute) "&#39;" else "'"),
        '<' => try buf.appendSlice(a, if (attribute) "&lt;" else "<"),
        '>' => try buf.appendSlice(a, if (attribute) "&gt;" else ">"),
        else => try buf.append(a, c),
    };
}

/// JSON as Glimmer's template prints it, with its control sequences broken up.
fn appendJsonText(buf: *Buffer, a: std.mem.Allocator, value: std.json.Value) !void {
    var json: Buffer = .empty;
    defer json.deinit(a);
    try tool_format.appendTojson(value, &json, a);
    try appendText(buf, a, json.items);
}

/// JSON without spaces, as Inkling's template prints it; `sorted` orders the
/// keys of every object.
fn appendCompactJson(buf: *Buffer, a: std.mem.Allocator, value: std.json.Value, sorted: bool) !void {
    switch (value) {
        .array => |items| {
            try buf.append(a, '[');
            for (items.items, 0..) |item, i| {
                if (i > 0) try buf.append(a, ',');
                try appendCompactJson(buf, a, item, sorted);
            }
            try buf.append(a, ']');
        },
        .object => |object| {
            const keys = try orderedKeys(object, a, sorted);
            defer a.free(keys);
            try buf.append(a, '{');
            for (keys, 0..) |key, i| {
                if (i > 0) try buf.append(a, ',');
                try tool_format.appendTojson(.{ .string = key }, buf, a);
                try buf.append(a, ':');
                try appendCompactJson(buf, a, object.get(key).?, sorted);
            }
            try buf.append(a, '}');
        },
        else => try tool_format.appendTojson(value, buf, a),
    }
}

fn orderedKeys(object: std.json.ObjectMap, a: std.mem.Allocator, sorted: bool) ![][]const u8 {
    const keys = try a.dupe([]const u8, object.keys());
    if (sorted) std.mem.sort([]const u8, keys, {}, struct {
        fn before(_: void, x: []const u8, y: []const u8) bool {
            return std.mem.lessThan(u8, x, y);
        }
    }.before);
    return keys;
}

/// A tool's parameter schema; an empty object when it has none.
fn schemaOf(tool: ToolDefinition, arena: std.mem.Allocator) std.json.Value {
    const schema = std.json.parseFromSliceLeaky(std.json.Value, arena, tool.parameters_json, .{ .parse_numbers = false }) catch return .{ .object = .empty };
    return switch (schema) {
        .object => schema,
        .array => |items| if (items.items.len > 0) schema else .{ .object = .empty },
        else => .{ .object = .empty },
    };
}

/// The tools as the prompt introduces them: a part of Glimmer's system turn, a
/// message of its own ahead of the conversation for Inkling. No template has
/// words for `required`, a request that wants a call; a sentence says it.
pub fn appendDefinitions(dialect: Dialect, buf: *Buffer, a: std.mem.Allocator, tools: []const ToolDefinition, required: bool) !void {
    var arena_state = std.heap.ArenaAllocator.init(a);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    switch (dialect) {
        .glimmer => {
            try buf.appendSlice(a, glimmer_tools_intro);
            for (tools) |tool| {
                try buf.appendSlice(a, "\n{\"name\": ");
                try appendJsonText(buf, a, .{ .string = tool.name });
                try buf.appendSlice(a, ", \"description\": ");
                try appendJsonText(buf, a, .{ .string = tool.description });
                try buf.appendSlice(a, ", \"parameters\": ");
                const schema = schemaOf(tool, arena);
                if (schema != .object or schema.object.contains("additionalProperties")) {
                    try appendJsonText(buf, a, schema);
                } else if (schema.object.count() == 0) {
                    try buf.appendSlice(a, "{\"type\": \"object\", \"properties\": {}, \"additionalProperties\": false}");
                } else {
                    try appendJsonText(buf, a, schema);
                    buf.items.len -= 1;
                    try buf.appendSlice(a, ", \"additionalProperties\": false}");
                }
                try buf.append(a, '}');
            }
            try buf.appendSlice(a, glimmer_tools_outro);
            if (required) try buf.appendSlice(a, "\n\n" ++ call_required);
        },
        .inkling => {
            try buf.appendSlice(a, "<|message_system|>tool_declare<|content_xml|>[");
            for (tools, 0..) |tool, i| {
                try buf.appendSlice(a, if (i > 0) ",{\"description\":" else "{\"description\":");
                try tool_format.appendTojson(.{ .string = tool.description }, buf, a);
                try buf.appendSlice(a, ",\"name\":");
                try tool_format.appendTojson(.{ .string = tool.name }, buf, a);
                try buf.appendSlice(a, ",\"parameters\":");
                try appendCompactJson(buf, a, schemaOf(tool, arena), true);
                try buf.appendSlice(a, ",\"type\":\"function\"}");
            }
            try buf.appendSlice(a, "]<|end_message|>");
            if (required) try buf.appendSlice(a, "<|message_system|><|content_text|>" ++ call_required ++ "<|end_message|>");
        },
    }
}

const call_required = "Use one of the declared functions in your response.";

/// A call of an earlier turn; `arguments` is a JSON object, or empty for none.
pub const PastCall = struct { name: []const u8, arguments: []const u8 };

/// An earlier turn that called tools, whole, as the template writes it. `last`
/// is false when another assistant message follows.
pub fn appendCallTurn(dialect: Dialect, buf: *Buffer, a: std.mem.Allocator, reasoning: []const u8, text: []const u8, calls: []const PastCall, last: bool) !void {
    var arena_state = std.heap.ArenaAllocator.init(a);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    switch (dialect) {
        .glimmer => {
            if (reasoning.len > 0) {
                try buf.appendSlice(a, "<|start|>assistant to=self<|message|>");
                try appendText(buf, a, reasoning);
                try buf.appendSlice(a, "<|eom|>");
            }
            if (text.len > 0) {
                try buf.appendSlice(a, "<|start|>assistant to=commentary<|message|>");
                try appendText(buf, a, text);
                try buf.appendSlice(a, "<|eom|>");
            }
            for (calls, 1..) |call, n| {
                const arguments = try argumentsOf(call, arena);
                try buf.appendSlice(a, "<|start|>assistant to=");
                try appendName(buf, a, call.name, false);
                try buf.appendSlice(a, "<|message|><atem:function_calls>\n<atem:invoke name=\"");
                try appendName(buf, a, call.name, true);
                try buf.appendSlice(a, "\">\n");
                var it = arguments.iterator();
                while (it.next()) |entry| {
                    try buf.appendSlice(a, "<atem:parameter name=\"");
                    try appendName(buf, a, entry.key_ptr.*, true);
                    try buf.appendSlice(a, "\">");
                    switch (entry.value_ptr.*) {
                        .string => |value| try appendText(buf, a, value),
                        else => |value| try appendJsonText(buf, a, value),
                    }
                    try buf.appendSlice(a, "</atem:parameter>\n");
                }
                try buf.appendSlice(a, "</atem:invoke>\n</atem:function_calls>");
                try buf.appendSlice(a, if (n == calls.len and last) "<|eot|>" else "<|eom|>");
            }
        },
        .inkling => {
            if (reasoning.len > 0) try buf.print(a, "<|message_model|><|content_thinking|>{s}<|end_message|>", .{reasoning});
            if (text.len > 0) try buf.print(a, "<|message_model|><|content_text|>{s}<|end_message|>", .{text});
            for (calls) |call| {
                const arguments = try argumentsOf(call, arena);
                try buf.print(a, "<|message_model|>{s}<|content_invoke_tool_json|>{{\"name\":", .{call.name});
                try tool_format.appendTojson(.{ .string = call.name }, buf, a);
                try buf.appendSlice(a, ",\"args\":{");
                for (try orderedKeys(arguments, arena, true), 0..) |key, i| {
                    if (i > 0) try buf.append(a, ',');
                    try tool_format.appendTojson(.{ .string = key }, buf, a);
                    try buf.append(a, ':');
                    try appendCompactJson(buf, a, arguments.get(key).?, false);
                }
                try buf.appendSlice(a, "}}<|end_message|>");
            }
            try buf.appendSlice(a, "<|content_model_end_sampling|>");
        },
    }
}

fn argumentsOf(call: PastCall, arena: std.mem.Allocator) !std.json.ObjectMap {
    if (std.mem.trim(u8, call.arguments, whitespace).len == 0) return .empty;
    // Numbers stay as the client wrote them.
    const value = try std.json.parseFromSliceLeaky(std.json.Value, arena, call.arguments, .{ .parse_numbers = false });
    return switch (value) {
        .object => |object| object,
        .null => .empty,
        else => error.InvalidToolArguments,
    };
}

/// What the tool `name` returned.
pub fn appendResultTurn(dialect: Dialect, buf: *Buffer, a: std.mem.Allocator, name: []const u8, content: []const u8) !void {
    switch (dialect) {
        .glimmer => {
            try buf.appendSlice(a, "<|start|>tool ");
            try appendName(buf, a, name, false);
            try buf.appendSlice(a, "<|message|><tool_output name=\"");
            try appendName(buf, a, name, true);
            try buf.appendSlice(a, "\">\n");
            try appendText(buf, a, content);
            try buf.appendSlice(a, "\n</tool_output><|eot|>");
        },
        .inkling => try buf.print(a, "<|message_tool|>{s}<|content_text|>{s}<|end_message|>", .{ name, content }),
    }
}

const glimmer_tools_intro =
    \\In this environment you have access to a set of tools you can use to answer the user's question.
    \\
    \\You can invoke a function by writing a "<atem:function_calls>" block like the following:
    \\<atem:function_calls>
    \\<atem:invoke name="$FUNCTION_NAME">
    \\<atem:parameter name="$PARAMETER_NAME">$PARAMETER_VALUE</atem:parameter>
    \\...
    \\</atem:invoke>
    \\</atem:function_calls>
    \\
    \\String and scalar parameters should be specified as is, while lists and objects should use JSON format. Note that spaces for string values are not stripped. The output is not expected to be valid XML and is parsed with regular expressions.
    \\Here are the functions available in JSONSchema format:
    \\// Tool metadata
    \\{"name": "", "description": ""}
    \\// Function schemas
;

const glimmer_tools_outro =
    \\
    \\
    \\Here are examples of how to call functions in the tool set. To make parallel tool calls, emit each call as its own message (one tool call per message) in consecutive messages, as shown below:
    \\(If the tool namespace is not specified, invoke the function directly as `example_function_name_1` rather than `example_tool_name_1.example_function_name_1`)
    \\
    \\to=example_tool_name_1.example_function_name_1
    \\
    \\<atem:function_calls>
    \\<atem:invoke name="example_tool_name_1.example_function_name_1">
    \\<atem:parameter name="example_parameter_1">value_1</atem:parameter>
    \\</atem:invoke>
    \\</atem:function_calls>
    \\
    \\to=example_tool_name_2.example_function_name_2
    \\
    \\<atem:function_calls>
    \\<atem:invoke name="example_tool_name_2.example_function_name_2">
    \\<atem:parameter name="example_parameter_2">This is the value for the second parameter
    \\that can span
    \\"multiple" lines
    \\</atem:parameter>
    \\<atem:parameter name="example_parameter_3">value_3</atem:parameter>
    \\</atem:invoke>
    \\</atem:function_calls>
    \\
    \\Tool Use Constraints:
    \\You can only invoke one tool call in a single message. To invoke multiple tools in parallel, emit them across separate messages in the same assistant turn, one per message.
;

// ============================================================
// Reading replies
// ============================================================

/// A reply as far as it has come. Its structure is the model's control tokens;
/// the same characters inside a message, quoted from a file, are text.
pub const Written = struct {
    text: []const u8,
    /// Where each control token begins in `text`, in order.
    controls: []const usize,

    /// Whether a token's text is a control token's.
    pub fn isControl(token: []const u8) bool {
        return token.len > 4 and std.mem.startsWith(u8, token, "<|") and std.mem.endsWith(u8, token, "|>");
    }

    /// The first control token from `from` on that starts with one of `marks`.
    fn find(self: Written, from: usize, marks: []const []const u8) ?usize {
        for (self.controls) |at| {
            if (at < from) continue;
            if (at >= self.text.len) break;
            for (marks) |mark| if (std.mem.startsWith(u8, self.text[at..], mark)) return at;
        }
        return null;
    }

    /// Where the control token at `at` ends.
    fn after(self: Written, at: usize) usize {
        const close = std.mem.indexOfPos(u8, self.text, at, "|>") orelse return self.text.len;
        return close + 2;
    }
};

/// What a message of a reply is: reasoning, text for the user or a call.
pub const Kind = enum { reasoning, text, call };

/// A message of a reply as far as it has come; `next` is where the one after
/// it starts, null while the body goes on.
const Message = struct { kind: Kind, body: []const u8, next: ?usize };

/// The message at `from`, or null while its header is incomplete. Words
/// without a header, where a model leaves its protocol, are text.
fn readMessage(dialect: Dialect, reply: Written, from: usize) ?Message {
    const text = reply.text;
    const rest = std.mem.trimStart(u8, text[from..], whitespace);
    if (rest.len == 0) return null;
    const start = text.len - rest.len;
    // What opens a message, and what else ends the one before it.
    const opens: []const u8, const closes: []const []const u8 = switch (dialect) {
        .glimmer => .{ "<|start|>", &.{ "<|eom|>", "<|eot|>" } },
        .inkling => .{ "<|message_model|>", &.{"<|end_message|>"} },
    };
    var kind: Kind = .text;
    var body = start;
    // A Glimmer reply starts inside its first header, after the role.
    const inside = dialect == .glimmer and std.mem.startsWith(u8, "to=", rest[0..@min(rest.len, 3)]);
    if (inside or reply.find(start, &.{opens}) == start) switch (dialect) {
        .glimmer => {
            const mark = reply.find(start, &.{"<|message|>"}) orelse return null;
            const to = std.mem.lastIndexOf(u8, text[start..mark], "to=");
            const recipient = if (to) |at| std.mem.trim(u8, text[start + at + 3 .. mark], whitespace) else "";
            if (std.mem.eql(u8, recipient, "self")) {
                kind = .reasoning;
            } else if (recipient.len > 0 and !std.mem.eql(u8, recipient, "user") and !std.mem.eql(u8, recipient, "commentary")) {
                kind = .call;
            }
            body = reply.after(mark);
        },
        .inkling => {
            const mark = reply.find(start, &.{"<|content_"}) orelse return null;
            body = reply.after(mark);
            const channel = text[mark..body];
            if (std.mem.eql(u8, channel, "<|content_thinking|>")) kind = .reasoning;
            if (std.mem.eql(u8, channel, "<|content_invoke_tool_json|>")) kind = .call;
        },
    };
    const next = reply.find(body, &.{opens});
    const close = reply.find(body, closes) orelse return .{ .kind = kind, .body = text[body .. next orelse text.len], .next = next };
    if (next) |at| if (at < close) return .{ .kind = kind, .body = text[body..at], .next = at };
    return .{ .kind = kind, .body = text[body..close], .next = reply.after(close) };
}

/// Takes a reply apart while it is generated. Reasoning and text come out as
/// they are written; a call comes out whole.
pub const ReplyStream = struct {
    dialect: Dialect,
    /// Where the message being read starts, and how much of it is out.
    start: usize = 0,
    sent: usize = 0,
    begun: bool = false,
    seen: std.EnumSet(Kind) = .empty,

    /// `first` and `last` tell where a message begins and where it is complete;
    /// `again` that an earlier message of its kind came before it.
    pub const Piece = struct { kind: Kind, text: []const u8, first: bool, last: bool, again: bool };

    /// The next piece of `reply`, or null until there is more. With `final` the
    /// reply is complete.
    pub fn next(self: *ReplyStream, reply: Written, final: bool) ?Piece {
        const message = readMessage(self.dialect, reply, self.start) orelse return null;
        const complete = message.next != null or final;
        if (message.kind == .call and !complete) return null;
        const fresh = message.body[@min(self.sent, message.body.len)..];
        if (fresh.len == 0 and !complete) return null;
        const piece: Piece = .{ .kind = message.kind, .text = fresh, .first = !self.begun, .last = message.next != null, .again = !self.begun and self.seen.contains(message.kind) };
        if (message.body.len > 0) self.seen.insert(message.kind);
        self.begun = !complete;
        self.sent = if (complete) 0 else message.body.len;
        if (complete) self.start = message.next orelse reply.text.len;
        return piece;
    }
};

/// The calls of a call message, none when it is malformed or cut off (an
/// incomplete call is never repaired into one that can run) or when the request
/// offered no tools.
pub fn parseCalls(dialect: Dialect, body: []const u8, tools: []const ToolDefinition, a: std.mem.Allocator) ![]ToolCall {
    if (tools.len == 0) return &.{};
    var arena_state = std.heap.ArenaAllocator.init(a);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    var calls: std.ArrayList(ToolCall) = .empty;
    errdefer freeCalls(&calls, a);
    switch (dialect) {
        .glimmer => {
            const invoke = "<atem:invoke name=\"";
            var at: usize = 0;
            while (std.mem.indexOfPos(u8, body, at, invoke)) |open| {
                const name_start = open + invoke.len;
                const name_end = std.mem.indexOfPos(u8, body, name_start, "\">") orelse break;
                const name = declaredName(tools, try unescaped(body[name_start..name_end], arena));
                var end: usize = undefined;
                const arguments = (try glimmerArguments(body, name_end + 2, schemaNamed(tools, name, arena), arena, &end)) orelse break;
                try appendCall(&calls, a, name, arguments);
                at = end;
            }
        },
        .inkling => {
            const json = std.json.parseFromSliceLeaky(std.json.Value, arena, body, .{ .parse_numbers = false }) catch return calls.toOwnedSlice(a);
            if (json == .object) if (json.object.get("name")) |name| if (name == .string) {
                const arguments = json.object.get("args") orelse std.json.Value{ .object = .empty };
                if (arguments == .object) try appendCall(&calls, a, declaredName(tools, name.string), arguments);
            };
        },
    }
    return calls.toOwnedSlice(a);
}

fn appendCall(calls: *std.ArrayList(ToolCall), a: std.mem.Allocator, name: []const u8, arguments: std.json.Value) !void {
    const call = try tool_format.parsedCall(a, name, arguments) orelse return;
    errdefer freeCall(call, a);
    try calls.append(a, call);
}

fn freeCall(call: ToolCall, a: std.mem.Allocator) void {
    a.free(call.id);
    a.free(call.name);
    a.free(call.arguments_json);
}

fn freeCalls(calls: *std.ArrayList(ToolCall), a: std.mem.Allocator) void {
    for (calls.items) |call| freeCall(call, a);
    calls.deinit(a);
}

/// The parameters from `start` to the end of an invocation, null when it is
/// malformed; `end` is where the text goes on.
fn glimmerArguments(body: []const u8, start: usize, schema: std.json.Value, arena: std.mem.Allocator, end: *usize) !?std.json.Value {
    const parameter = "<atem:parameter name=\"";
    const close = "</atem:invoke>";
    var arguments: std.json.ObjectMap = .empty;
    var at = start;
    while (true) {
        while (at < body.len and std.ascii.isWhitespace(body[at])) : (at += 1) {}
        if (std.mem.startsWith(u8, body[at..], close)) {
            end.* = at + close.len;
            return .{ .object = arguments };
        }
        if (!std.mem.startsWith(u8, body[at..], parameter)) return null;
        const key_start = at + parameter.len;
        const key_end = std.mem.indexOfPos(u8, body, key_start, "\">") orelse return null;
        const key = try unescaped(body[key_start..key_end], arena);
        if (key.len == 0 or arguments.contains(key)) return null;
        const value_end = valueEnd(body, key_end + 2) orelse return null;
        try arguments.put(arena, key, tool_format.argumentValue(schema, key, body[key_end + 2 .. value_end], arena));
        at = value_end + "</atem:parameter>".len;
    }
}

/// The end of a parameter's value: the first closing tag that another
/// parameter or the end of the invocation follows, since a value can be source
/// code that contains the tag itself.
fn valueEnd(body: []const u8, start: usize) ?usize {
    const close = "</atem:parameter>";
    var from = start;
    while (std.mem.indexOfPos(u8, body, from, close)) |at| {
        const after = std.mem.trimStart(u8, body[at + close.len ..], whitespace);
        if (std.mem.startsWith(u8, after, "<atem:parameter name=\"") or std.mem.startsWith(u8, after, "</atem:invoke>")) return at;
        from = at + close.len;
    }
    return null;
}

fn unescaped(name: []const u8, arena: std.mem.Allocator) ![]const u8 {
    if (std.mem.indexOfScalar(u8, name, '&') == null) return name;
    var out = name;
    // The ampersand last, so that `&amp;lt;` becomes `&lt;`.
    for ([_][2][]const u8{ .{ "&quot;", "\"" }, .{ "&#39;", "'" }, .{ "&lt;", "<" }, .{ "&gt;", ">" }, .{ "&amp;", "&" } }) |pair| {
        out = try std.mem.replaceOwned(u8, arena, out, pair[0], pair[1]);
    }
    return out;
}

/// `name` as the request declares it: a model can put a namespace ahead of it.
fn declaredName(tools: []const ToolDefinition, name: []const u8) []const u8 {
    for (tools) |tool| if (std.mem.eql(u8, tool.name, name)) return name;
    const dot = std.mem.lastIndexOfScalar(u8, name, '.') orelse return name;
    for (tools) |tool| if (std.mem.eql(u8, tool.name, name[dot + 1 ..])) return tool.name;
    return name;
}

fn schemaNamed(tools: []const ToolDefinition, name: []const u8, arena: std.mem.Allocator) std.json.Value {
    for (tools) |tool| if (std.mem.eql(u8, tool.name, name)) return schemaOf(tool, arena);
    return .null;
}

/// Where a reply's reasoning goes: a field of its own, ahead of the text in
/// think tags, or nowhere.
pub const Reasoning = enum { field, tagged, hidden };

/// A complete reply. `reasoning` is empty unless it has a field of its own.
pub const Reply = struct { reasoning: []const u8, text: []const u8, calls: []const ToolCall };

/// Take a complete reply apart. Everything returned belongs to `arena`.
pub fn readReply(dialect: Dialect, reply: Written, reasoning: Reasoning, tools: []const ToolDefinition, arena: std.mem.Allocator) !Reply {
    var stream: ReplyStream = .{ .dialect = dialect };
    var thoughts: Buffer = .empty;
    var visible: Buffer = .empty;
    var calls: std.ArrayList(ToolCall) = .empty;
    while (stream.next(reply, true)) |piece| switch (piece.kind) {
        .reasoning => switch (reasoning) {
            .field => try appendPiece(&thoughts, arena, piece),
            .tagged => try visible.print(arena, "{s}{s}{s}", .{ if (piece.first) think_open else "", piece.text, if (piece.last) think_close else "" }),
            .hidden => {},
        },
        .text => try appendPiece(&visible, arena, piece),
        .call => {
            const parsed = try parseCalls(dialect, piece.text, tools, arena);
            // What is not a call stays visible.
            if (parsed.len == 0) try appendPiece(&visible, arena, piece) else try calls.appendSlice(arena, parsed);
        },
    };
    return .{ .reasoning = thoughts.items, .text = visible.items, .calls = calls.items };
}

/// Tags around reasoning that goes ahead of the text.
pub const think_open = "<think>\n";
pub const think_close = "\n</think>\n";
/// Between two messages of one kind.
pub const message_gap = "\n\n";

fn appendPiece(buf: *Buffer, a: std.mem.Allocator, piece: ReplyStream.Piece) !void {
    if (piece.again) try buf.appendSlice(a, message_gap);
    try buf.appendSlice(a, piece.text);
}

// ============================================================
// Tests
// ============================================================

const test_tools = [_]ToolDefinition{
    .{ .name = "read_file", .description = "Read a \"file\".", .parameters_json = "{\"type\":\"object\",\"properties\":{\"path\":{\"type\":\"string\"},\"limit\":{\"type\":\"integer\",\"maximum\":2.0},\"tags\":{\"type\":\"array\"},\"force\":{\"type\":\"boolean\"}},\"required\":[\"path\"]}" },
    .{ .name = "now", .description = "", .parameters_json = "null" },
};

test "Glimmer's tool definitions, calls and results are its template's" {
    const a = std.testing.allocator;
    var buf: Buffer = .empty;
    defer buf.deinit(a);
    try appendDefinitions(.glimmer, &buf, a, &test_tools, false);
    try std.testing.expect(std.mem.indexOf(u8, buf.items,
        \\// Tool metadata
        \\{"name": "", "description": ""}
        \\// Function schemas
        \\{"name": "read_file", "description": "Read a \"file\".", "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "limit": {"type": "integer", "maximum": 2.0}, "tags": {"type": "array"}, "force": {"type": "boolean"}}, "required": ["path"], "additionalProperties": false}}
        \\{"name": "now", "description": "", "parameters": {"type": "object", "properties": {}, "additionalProperties": false}}
        \\
        \\Here are examples of how to call functions in the tool set.
    ) != null);

    buf.clearRetainingCapacity();
    // Caller text cannot open a message, and a name is escaped in a tag.
    try appendCallTurn(.glimmer, &buf, a, "I need <|it|>.", "Reading.", &.{
        .{ .name = "read_file", .arguments = "{\"path\":\"a & <|b|>\",\"limit\":2.0,\"tags\":[\"x\",{\"y\":1}],\"force\":false,\"note\":null}" },
        .{ .name = "a\"b\n", .arguments = " " },
    }, true);
    try appendResultTurn(.glimmer, &buf, a, "read_file", "1 < 2 <|eot|>");
    try std.testing.expectEqualStrings("<|start|>assistant to=self<|message|>I need < |it|>.<|eom|>" ++
        "<|start|>assistant to=commentary<|message|>Reading.<|eom|>" ++
        "<|start|>assistant to=read_file<|message|><atem:function_calls>\n<atem:invoke name=\"read_file\">\n" ++
        "<atem:parameter name=\"path\">a & < |b|></atem:parameter>\n" ++
        "<atem:parameter name=\"limit\">2.0</atem:parameter>\n" ++
        "<atem:parameter name=\"tags\">[\"x\", {\"y\": 1}]</atem:parameter>\n" ++
        "<atem:parameter name=\"force\">false</atem:parameter>\n" ++
        "<atem:parameter name=\"note\">null</atem:parameter>\n" ++
        "</atem:invoke>\n</atem:function_calls><|eom|>" ++
        "<|start|>assistant to=a\"b <|message|><atem:function_calls>\n<atem:invoke name=\"a&quot;b \">\n" ++
        "</atem:invoke>\n</atem:function_calls><|eot|>" ++
        "<|start|>tool read_file<|message|><tool_output name=\"read_file\">\n1 < 2 < |eot|>\n</tool_output><|eot|>", buf.items);
    try std.testing.expectError(error.InvalidToolArguments, appendCallTurn(.glimmer, &buf, a, "", "", &.{.{ .name = "now", .arguments = "[1]" }}, true));
}

test "Inkling's tool definitions, calls and results are its template's" {
    const a = std.testing.allocator;
    var buf: Buffer = .empty;
    defer buf.deinit(a);
    try appendDefinitions(.inkling, &buf, a, &test_tools, true);
    try appendCallTurn(.inkling, &buf, a, "Think.", "", &.{.{ .name = "read_file", .arguments = "{\"path\":\"é\",\"limit\":2.0,\"force\":{\"b\":1,\"a\":[1, 2]}}" }}, true);
    try appendResultTurn(.inkling, &buf, a, "read_file", "");
    try std.testing.expectEqualStrings("<|message_system|>tool_declare<|content_xml|>[" ++
        "{\"description\":\"Read a \\\"file\\\".\",\"name\":\"read_file\",\"parameters\":{\"properties\":{\"force\":{\"type\":\"boolean\"},\"limit\":{\"maximum\":2.0,\"type\":\"integer\"},\"path\":{\"type\":\"string\"},\"tags\":{\"type\":\"array\"}},\"required\":[\"path\"],\"type\":\"object\"},\"type\":\"function\"}," ++
        "{\"description\":\"\",\"name\":\"now\",\"parameters\":{},\"type\":\"function\"}]<|end_message|>" ++
        "<|message_system|><|content_text|>Use one of the declared functions in your response.<|end_message|>" ++
        "<|message_model|><|content_thinking|>Think.<|end_message|>" ++
        "<|message_model|>read_file<|content_invoke_tool_json|>{\"name\":\"read_file\",\"args\":{\"force\":{\"b\":1,\"a\":[1,2]},\"limit\":2.0,\"path\":\"é\"}}<|end_message|>" ++
        "<|content_model_end_sampling|>" ++
        "<|message_tool|>read_file<|content_text|><|end_message|>", buf.items);
}

test "Glimmer's calls are typed by the schema and never repaired" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const calls = try parseCalls(.glimmer,
        \\<atem:function_calls>
        \\<atem:invoke name="files.read_file">
        \\<atem:parameter name="path"> 12
        \\// </atem:parameter> in a comment
        \\</atem:parameter>
        \\<atem:parameter name="limit">2.0</atem:parameter>
        \\<atem:parameter name="tags">["x"]</atem:parameter>
        \\<atem:parameter name="force">true</atem:parameter>
        \\</atem:invoke>
        \\<atem:invoke name="other&quot;">
        \\</atem:invoke>
        \\</atem:function_calls>
    , &test_tools, a);
    try std.testing.expectEqual(2, calls.len);
    try std.testing.expectEqualStrings("read_file", calls[0].name);
    try std.testing.expectEqualStrings("{\"path\":\" 12\\n// </atem:parameter> in a comment\\n\",\"limit\":2.0,\"tags\":[\"x\"],\"force\":true}", calls[0].arguments_json);
    try std.testing.expectEqualStrings("other\"", calls[1].name);
    try std.testing.expectEqualStrings("{}", calls[1].arguments_json);
    for ([_][]const u8{
        "<atem:invoke name=\"now\">\n",
        "<atem:invoke name=\"now\">\n<atem:parameter name=\"a\">1</atem:parameter>\n",
        "<atem:invoke name=\"now\">\n<atem:parameter name=\"a\">1</atem:invoke>",
        "<atem:invoke name=\"now\">\n<atem:parameter name=\"a\">1</atem:parameter><atem:parameter name=\"a\">2</atem:parameter></atem:invoke>",
        "<atem:invoke name=\"\"></atem:invoke>",
        "now()",
    }) |body| try std.testing.expectEqual(0, (try parseCalls(.glimmer, body, &test_tools, a)).len);
    // A request without tools gets no calls.
    try std.testing.expectEqual(0, (try parseCalls(.glimmer, "<atem:invoke name=\"now\"></atem:invoke>", &.{}, a)).len);
}

test "Inkling's calls are JSON objects" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const calls = try parseCalls(.inkling, "{\"name\":\"read_file\",\"args\":{\"path\":\"a\",\"limit\":2.0}}", &test_tools, a);
    try std.testing.expectEqual(1, calls.len);
    try std.testing.expectEqualStrings("read_file", calls[0].name);
    try std.testing.expectEqualStrings("{\"path\":\"a\",\"limit\":2.0}", calls[0].arguments_json);
    for ([_][]const u8{ "{\"name\":\"read_file\",\"args\":{\"path\":", "{\"args\":{}}", "{\"name\":\"now\",\"args\":[]}", "now" }) |body| {
        try std.testing.expectEqual(0, (try parseCalls(.inkling, body, &test_tools, a)).len);
    }
}

/// Every `<|name|>` of `text` as a control token; `[|name|]` stands for the
/// same characters written as ordinary text.
fn testReply(text: []const u8, a: std.mem.Allocator) !Written {
    var out: Buffer = .empty;
    var controls: std.ArrayList(usize) = .empty;
    for (text, 0..) |c, i| {
        if (std.mem.startsWith(u8, text[i..], "<|")) try controls.append(a, i);
        const quoted = (c == '[' and std.mem.startsWith(u8, text[i + 1 ..], "|")) or (c == ']' and i > 0 and text[i - 1] == '|');
        try out.append(a, if (!quoted) c else if (c == '[') '<' else '>');
    }
    return .{ .text = out.items, .controls = controls.items };
}

/// `text` streamed a byte at a time gives the pieces of `readReply`.
fn expectReply(dialect: Dialect, text: []const u8, want: Reply) !void {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const reply = try testReply(text, a);
    const whole = try readReply(dialect, reply, .field, &test_tools, a);
    try std.testing.expectEqualStrings(want.reasoning, whole.reasoning);
    try std.testing.expectEqualStrings(want.text, whole.text);
    try std.testing.expectEqual(want.calls.len, whole.calls.len);
    for (want.calls, whole.calls) |expected, call| {
        try std.testing.expectEqualStrings(expected.name, call.name);
        try std.testing.expectEqualStrings(expected.arguments_json, call.arguments_json);
    }
    var stream: ReplyStream = .{ .dialect = dialect };
    var reasoning: Buffer = .empty;
    var visible: Buffer = .empty;
    var calls: usize = 0;
    var end: usize = 0;
    while (true) {
        const final = end == reply.text.len;
        while (stream.next(.{ .text = reply.text[0..end], .controls = reply.controls }, final)) |piece| switch (piece.kind) {
            .reasoning => try appendPiece(&reasoning, a, piece),
            .text => try appendPiece(&visible, a, piece),
            .call => {
                const parsed = try parseCalls(dialect, piece.text, &test_tools, a);
                if (parsed.len == 0) try appendPiece(&visible, a, piece);
                calls += parsed.len;
            },
        };
        if (final) break;
        // A control token is one token, so a stream never sees half of one.
        end = if (std.mem.indexOfScalar(usize, reply.controls, end) != null) reply.after(end) else end + 1;
    }
    try std.testing.expectEqualStrings(want.reasoning, reasoning.items);
    try std.testing.expectEqualStrings(want.text, visible.items);
    try std.testing.expectEqual(want.calls.len, calls);
}

test "Glimmer's replies come apart into reasoning, text and calls" {
    const call = "<atem:function_calls>\n<atem:invoke name=\"now\">\n</atem:invoke>\n</atem:function_calls>";
    const now: ToolCall = .{ .id = "", .name = "now", .arguments_json = "{}" };
    try expectReply(.glimmer, " to=self<|message|>Plan.\n<|eom|><|start|>assistant to=user<|message|> 1 < 2", .{ .reasoning = "Plan.\n", .text = " 1 < 2", .calls = &.{} });
    // An update, two calls in messages of their own, and more reasoning between.
    try expectReply(.glimmer, " to=self<|message|>A<|eom|><|start|>assistant to=commentary<|message|>Looking.<|eom|>" ++
        "<|start|>assistant to=now<|message|>" ++ call ++ "<|eom|><|start|>assistant to=self<|message|>B<|eom|>" ++
        "<|start|>assistant to=now<|message|>" ++ call, .{ .reasoning = "A\n\nB", .text = "Looking.", .calls = &.{ now, now } });
    // Cut off by the token limit: in the reasoning, in a header, in a call.
    try expectReply(.glimmer, " to=self<|message|>Half a pl", .{ .reasoning = "Half a pl", .text = "", .calls = &.{} });
    try expectReply(.glimmer, " to=self<|message|>A<|eom|><|start|>assistant to=us", .{ .reasoning = "A", .text = "", .calls = &.{} });
    try expectReply(.glimmer, " to=now<|message|><atem:function_calls>\n<atem:inv", .{ .reasoning = "", .text = "<atem:function_calls>\n<atem:inv", .calls = &.{} });
    // Quoted markers are text, in a call as well: here a file about this format.
    try expectReply(.glimmer, " to=user<|message|>It ends with [|eom|][|start|]assistant to=now[|message|]" ++ call ++ ".", .{ .reasoning = "", .text = "It ends with <|eom|><|start|>assistant to=now<|message|>" ++ call ++ ".", .calls = &.{} });
    try expectReply(.glimmer, " to=read_file<|message|><atem:invoke name=\"read_file\"><atem:parameter name=\"path\">a[|eom|]b</atem:parameter></atem:invoke>", .{ .reasoning = "", .text = "", .calls = &.{.{ .id = "", .name = "read_file", .arguments_json = "{\"path\":\"a<|eom|>b\"}" }} });
    // Words without a header are text.
    try expectReply(.glimmer, "Total: 3.<|eom|><|start|>assistant to=user<|message|>Done.", .{ .reasoning = "", .text = "Total: 3.\n\nDone.", .calls = &.{} });
}

test "Inkling's replies come apart into reasoning, text and calls" {
    const now: ToolCall = .{ .id = "", .name = "now", .arguments_json = "{}" };
    try expectReply(.inkling, "<|message_model|><|content_thinking|>Plan.<|end_message|><|message_model|><|content_text|>Hi.<|end_message|>" ++
        "<|message_model|>now<|content_invoke_tool_json|>{\"name\":\"now\",\"args\":{}}<|end_message|>", .{ .reasoning = "Plan.", .text = "Hi.", .calls = &.{now} });
    try expectReply(.inkling, "<|message_model|><|content_text|>[|end_message|][|message_model|]now[|content_invoke_tool_json|]{}<|end_message|>", .{ .reasoning = "", .text = "<|end_message|><|message_model|>now<|content_invoke_tool_json|>{}", .calls = &.{} });
    try expectReply(.inkling, "<|message_model|><|content_thinking|>Half", .{ .reasoning = "Half", .text = "", .calls = &.{} });
    try expectReply(.inkling, "<|message_model|>no", .{ .reasoning = "", .text = "", .calls = &.{} });
}

test "reasoning can stay ahead of the text in tags, or out of the reply" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const text = try testReply(" to=self<|message|>Plan.<|eom|><|start|>assistant to=user<|message|>Done.", arena.allocator());
    const tagged = try readReply(.glimmer, text, .tagged, &.{}, arena.allocator());
    try std.testing.expectEqualStrings("<think>\nPlan.\n</think>\nDone.", tagged.text);
    try std.testing.expectEqualStrings("", tagged.reasoning);
    const hidden = try readReply(.glimmer, text, .hidden, &.{}, arena.allocator());
    try std.testing.expectEqualStrings("Done.", hidden.text);
    try std.testing.expectEqualStrings("", hidden.reasoning);
}
