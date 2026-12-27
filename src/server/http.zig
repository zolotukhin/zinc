//! Minimal HTTP/1.1 server for the OpenAI-compatible inference API.
//! @section API Server
//! Provides connection-level request parsing, JSON and SSE response helpers,
//! and a TCP listener that hands off accepted connections to the route dispatcher.
const std = @import("std");
const host_io = @import("host_io");

const log = std.log.scoped(.http);

/// Hard ceiling on a request body once it no longer fits the inline header
/// buffer. Generous for large multi-turn chat histories, long prompts on
/// the biggest supported context lengths and the hundreds of screenshots that a
/// million tokens can have, while still bounding worst-case per-connection
/// memory against a hostile Content-Length.
const max_overflow_body_bytes = 256 * 1024 * 1024;

/// How long the rest of a refused body is taken in.
const refused_body_ns = 30 * std.time.ns_per_s;

/// Active client connection with request/response capabilities.
/// Wraps a TCP stream and provides helpers for reading HTTP requests
/// and writing JSON, error, and SSE responses.
pub const Connection = struct {
    /// Underlying TCP stream to the client.
    stream: std.Io.net.Stream,
    /// Allocator used for per-connection allocations.
    allocator: std.mem.Allocator,
    /// Internal read buffer for request parsing (64 KiB). Holds headers plus
    /// the body for the common case; larger bodies spill into `overflow_body`.
    read_buf: [65536]u8 = undefined,
    /// Number of valid bytes currently in read_buf.
    read_len: usize = 0,
    /// Heap-allocated body buffer used only when Content-Length exceeds what
    /// remains of `read_buf`. Freed by `close`.
    overflow_body: ?[]u8 = null,

    /// Read and parse an HTTP/1.1 request from the connection.
    /// Reads headers until `\r\n\r\n`, extracts method/path/Content-Length,
    /// then reads the remaining body bytes.
    /// @param self Active connection to read from.
    /// @returns Parsed request with method, path, and body.
    pub fn readRequest(self: *Connection) !Request {
        // Read data until we find \r\n\r\n (end of headers)
        var total: usize = 0;
        var header_end: ?usize = null;
        while (total < self.read_buf.len) {
            const n = host_io.readSocket(self.stream, self.read_buf[total..]) catch |err| {
                if (total > 0) break;
                return err;
            };
            if (n == 0) break; // connection closed
            total += n;
            // Search for header terminator
            if (total >= 4) {
                const search_start = if (total > n + 3) total - n - 3 else 0;
                for (search_start..total - 3) |i| {
                    if (std.mem.eql(u8, self.read_buf[i .. i + 4], "\r\n\r\n")) {
                        header_end = i + 4;
                        break;
                    }
                }
                if (header_end != null) break;
            }
        }
        self.read_len = total;
        const hdr_end = header_end orelse return error.MalformedRequest;
        const header_str = self.read_buf[0..hdr_end];

        // Parse request line: METHOD PATH HTTP/1.1\r\n
        const first_line_end = std.mem.indexOf(u8, header_str, "\r\n") orelse return error.MalformedRequest;
        const request_line = header_str[0..first_line_end];

        // Split by spaces
        var method: Method = .UNKNOWN;
        var path: []const u8 = "/";
        var part: usize = 0;
        var start: usize = 0;
        for (request_line, 0..) |c, i| {
            if (c == ' ' or i == request_line.len - 1) {
                const end = if (c == ' ') i else i + 1;
                const token = request_line[start..end];
                if (part == 0) {
                    if (std.mem.eql(u8, token, "GET")) method = .GET else if (std.mem.eql(u8, token, "POST")) method = .POST else if (std.mem.eql(u8, token, "OPTIONS")) method = .OPTIONS;
                } else if (part == 1) {
                    path = token;
                }
                part += 1;
                start = i + 1;
            }
        }

        var content_length: usize = 0;
        // The client holds the body back until it hears that it may send it.
        var client_waits = false;
        var line_start: usize = first_line_end + 2;
        while (line_start < hdr_end) {
            const line_end = std.mem.indexOf(u8, header_str[line_start..], "\r\n") orelse break;
            const line = header_str[line_start .. line_start + line_end];
            if (headerValue(line, "content-length")) |value| {
                content_length = std.fmt.parseInt(usize, value, 10) catch 0;
            } else if (headerValue(line, "expect")) |value| {
                client_waits = std.ascii.eqlIgnoreCase(value, "100-continue");
            }
            line_start += line_end + 2;
        }

        // Read remaining body if needed
        const body_already = total - hdr_end;
        if (body_already < content_length) {
            if (content_length > max_overflow_body_bytes) {
                self.refuseBody(content_length, content_length - body_already, client_waits);
                return error.RequestTooLarge;
            }
            // curl waits a second for this before it sends a large body.
            if (client_waits) try host_io.writeSocketAll(self.stream, "HTTP/1.1 100 Continue\r\n\r\n");
            const remaining = content_length - body_already;
            const buf_remaining = self.read_buf.len - total;
            if (remaining > buf_remaining) {
                // Body doesn't fit what's left of the inline buffer: spill
                // the whole body into a heap allocation instead of failing
                // outright, bounded by max_overflow_body_bytes.
                const owned = try self.allocator.alloc(u8, content_length);
                errdefer self.allocator.free(owned);
                @memcpy(owned[0..body_already], self.read_buf[hdr_end..total]);
                var read_so_far: usize = body_already;
                while (read_so_far < content_length) {
                    const n = try host_io.readSocket(self.stream, owned[read_so_far..]);
                    if (n == 0) break;
                    read_so_far += n;
                }
                if (read_so_far < content_length) return error.MalformedRequest;
                self.overflow_body = owned;
                return Request{ .method = method, .path = path, .body = owned };
            }
            var read_so_far: usize = 0;
            while (read_so_far < remaining) {
                const n = try host_io.readSocket(self.stream, self.read_buf[total + read_so_far .. total + read_so_far + remaining - read_so_far]);
                if (n == 0) break;
                read_so_far += n;
            }
            self.read_len = total + read_so_far;
            // A closed connection before all declared body bytes arrived
            // would otherwise return a body slice padded with uninitialized
            // read_buf memory ([65536]u8 = undefined, never zeroed).
            if (read_so_far < remaining) return error.MalformedRequest;
        }

        const body = if (content_length > 0) self.read_buf[hdr_end .. hdr_end + content_length] else "";
        return Request{ .method = method, .path = path, .body = body };
    }

    /// Say that the body is too large, and take what the client is still sending:
    /// a connection closed before that is reset, and the client loses the answer.
    fn refuseBody(self: *Connection, length: usize, unread: usize, client_waits: bool) void {
        const mib = 1 << 20;
        var buf: [128]u8 = undefined;
        const message = std.fmt.bufPrint(&buf, "The request has {d} MiB; this server takes {d} MiB at the most.", .{ (length - 1) / mib + 1, max_overflow_body_bytes / mib }) catch return;
        self.sendError(413, "invalid_request_error", message) catch return;
        if (client_waits) return;
        const timer = host_io.Timer.start() catch return;
        var left = unread;
        while (left > 0 and timer.read() < refused_body_ns) {
            var ready = [_]std.posix.pollfd{.{ .fd = self.stream.socket.handle, .events = std.posix.POLL.IN, .revents = 0 }};
            if ((std.posix.poll(&ready, 1000) catch return) == 0) return;
            const n = host_io.readSocket(self.stream, &self.read_buf) catch return;
            if (n == 0) return;
            left -|= n;
        }
    }

    /// Send a JSON response with the given HTTP status code.
    /// @param self Active connection to write to.
    /// @param status HTTP status code (200, 400, 404, etc.).
    /// @param body JSON-encoded response body.
    pub fn sendJson(self: *Connection, status: u16, body: []const u8) !void {
        var buf: [512]u8 = undefined;
        const status_text = switch (status) {
            200 => "OK",
            202 => "Accepted",
            400 => "Bad Request",
            404 => "Not Found",
            409 => "Conflict",
            413 => "Content Too Large",
            429 => "Too Many Requests",
            500 => "Internal Server Error",
            503 => "Service Unavailable",
            else => "OK",
        };
        const header = std.fmt.bufPrint(&buf, "HTTP/1.1 {d} {s}\r\nContent-Type: application/json\r\nContent-Length: {d}\r\nAccess-Control-Allow-Origin: *\r\nConnection: close\r\n\r\n", .{ status, status_text, body.len }) catch return error.HeaderTooLarge;
        var parts = [_][]const u8{ header, body };
        try host_io.writeSocketVecAll(self.stream, &parts);
    }

    /// Send an OpenAI-format JSON error response.
    /// @param self Active connection to write to.
    /// @param status HTTP status code for the error.
    /// @param err_type OpenAI error type string (e.g. "invalid_request_error").
    /// @param message Human-readable error message.
    pub fn sendError(self: *Connection, status: u16, err_type: []const u8, message: []const u8) !void {
        var buf: [2048]u8 = undefined;
        const body = std.fmt.bufPrint(&buf, "{{\"error\":{{\"message\":\"{s}\",\"type\":\"{s}\",\"code\":{d}}}}}", .{ message, err_type, status }) catch return error.HeaderTooLarge;
        try self.sendJson(status, body);
    }

    /// Send SSE streaming response headers with chunked transfer encoding.
    /// After this call, use writeSseEvent to send individual events.
    /// @param self Active connection to write to.
    pub fn sendSseStart(self: *Connection) !void {
        // Token updates are smaller than a TCP segment. Waiting for a delayed
        // ACK before sending the next update adds latency visible to clients.
        const enabled: c_int = 1;
        if (std.c.setsockopt(self.stream.socket.handle, std.c.IPPROTO.TCP, std.c.TCP.NODELAY, &enabled, @sizeOf(c_int)) != 0) {
            log.warn("TCP_NODELAY unavailable for SSE connection", .{});
        }
        // The connection worker serves one request, then closes the socket.
        // Advertise that lifetime so clients do not pool a completed SSE socket.
        const header = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nAccess-Control-Allow-Origin: *\r\nConnection: close\r\nTransfer-Encoding: chunked\r\n\r\n";
        try host_io.writeSocketAll(self.stream, header);
    }

    /// Write a single SSE event as a chunked transfer-encoding frame.
    /// @param self Active connection to write to.
    /// @param data Event payload (typically JSON), sent as `data: {payload}\n\n`.
    pub fn writeSseEvent(self: *Connection, data: []const u8) !void {
        // Chunked format: {size_hex}\r\n{data}\r\n
        var size_buf: [16]u8 = undefined;
        // data: {json}\n\n = data.len + "data: ".len + "\n\n".len
        const event_prefix = "data: ";
        const event_suffix = "\n\n";
        const chunk_len = event_prefix.len + data.len + event_suffix.len;
        const size_str = std.fmt.bufPrint(&size_buf, "{x}\r\n", .{chunk_len}) catch unreachable;
        var parts = [_][]const u8{ size_str, event_prefix, data, event_suffix ++ "\r\n" };
        try host_io.writeSocketVecAll(self.stream, &parts);
    }

    /// Write a chunked SSE comment line (`: {text}\n\n`) to keep the connection alive.
    /// Useful when a client or intermediate proxy would time out on a quiet
    /// stream before the next model token is ready.
    /// @param self Active connection to write to.
    /// @param text Comment payload sent verbatim after the `: ` prefix.
    pub fn writeSseComment(self: *Connection, text: []const u8) !void {
        var size_buf: [16]u8 = undefined;
        const chunk_len = ": ".len + text.len + "\n\n".len;
        const size_str = std.fmt.bufPrint(&size_buf, "{x}\r\n", .{chunk_len}) catch unreachable;
        var parts = [_][]const u8{ size_str, ": ", text, "\n\n\r\n" };
        try host_io.writeSocketVecAll(self.stream, &parts);
    }

    /// Write the final SSE `[DONE]` event and send the chunked transfer terminator.
    /// @param self Active connection to write to.
    pub fn writeSseDone(self: *Connection) !void {
        try host_io.writeSocketAll(self.stream, "e\r\ndata: [DONE]\n\n\r\n0\r\n\r\n");
    }

    /// Check whether the remote connection is definitively dead, to let a
    /// streaming decode loop bail out before the next token instead of
    /// discovering the same thing on the next write.
    ///
    /// This only reports `true` on an unambiguous signal: a TCP reset,
    /// refusal, or an already-disconnected socket. A zero-byte peek (the
    /// peer's write side reached EOF) is deliberately treated as "not
    /// closed": HTTP/1.1 clients commonly half-close the upload side right
    /// after sending the request body while still reading the response, so
    /// that signal cannot distinguish "client hung up" from "compliant
    /// client, still receiving the SSE stream". Bailing out on it would
    /// truncate valid streams for such clients — worse than the wasted
    /// decode time this function is meant to save. Only a write failure
    /// (`catch return` at each write-path call site) proves that case.
    /// @param self Active connection to inspect.
    /// @returns `true` only for a hard reset/refused/disconnected socket.
    pub fn isPeerClosed(self: *Connection) bool {
        var probe: [1]u8 = undefined;
        const result = std.c.recv(self.stream.socket.handle, &probe, probe.len, std.c.MSG.PEEK | std.c.MSG.DONTWAIT);
        if (result >= 0) return false;
        return switch (std.posix.errno(result)) {
            .CONNRESET, .CONNREFUSED, .NOTCONN => true,
            // No data pending and graceful half-closes remain ambiguous.
            else => false,
        };
    }

    /// Close the underlying TCP stream and free any heap-allocated overflow
    /// body from `readRequest`.
    /// @param self Connection to close.
    pub fn close(self: *Connection) void {
        if (self.overflow_body) |body| self.allocator.free(body);
        self.stream.close(host_io.io);
    }
};

/// The value of a header line that has this name, in whatever case.
fn headerValue(line: []const u8, name: []const u8) ?[]const u8 {
    const colon = std.mem.indexOfScalar(u8, line, ':') orelse return null;
    if (!std.ascii.eqlIgnoreCase(line[0..colon], name)) return null;
    return std.mem.trim(u8, line[colon + 1 ..], " \t");
}

/// HTTP request method parsed from the request line.
/// `UNKNOWN` is the fallback for any method not explicitly handled by the server.
pub const Method = enum { GET, POST, OPTIONS, UNKNOWN };

/// Parsed HTTP request produced by `Connection.readRequest`.
/// @note `body` and `path` are slices into the owning `Connection`'s internal
/// read buffer, or (for a body too large for that buffer) a heap allocation
/// owned by the `Connection` and freed by its `close`. Either way the slice
/// is only valid until the next call on that connection.
pub const Request = struct {
    method: Method,
    path: []const u8,
    body: []const u8,
};

/// HTTP server that binds and listens on a TCP port.
/// Accepts connections and wraps them in Connection structs for request handling.
pub const Server = struct {
    /// Underlying TCP listener.
    listener: std.Io.net.Server,
    /// Allocator passed to accepted connections.
    allocator: std.mem.Allocator,

    /// Bind to all interfaces on the given port and start listening.
    /// @param allocator Allocator for connection resources.
    /// @param port TCP port to listen on.
    /// @returns A Server ready to accept connections.
    pub fn init(allocator: std.mem.Allocator, port: u16) !Server {
        const address: std.Io.net.IpAddress = .{ .ip4 = .unspecified(port) };
        const listener = try address.listen(host_io.io, .{ .reuse_address = true });
        return Server{ .listener = listener, .allocator = allocator };
    }

    /// Block until a client connects, then return a Connection for that client.
    /// @param self Active server to accept on.
    /// @returns A new Connection wrapping the accepted TCP stream.
    pub fn accept(self: *Server) !Connection {
        const stream = try self.listener.accept(host_io.io);
        return Connection{ .stream = stream, .allocator = self.allocator };
    }

    /// Stop listening and release the server socket.
    /// @param self Server to tear down.
    pub fn deinit(self: *Server) void {
        self.listener.deinit(host_io.io);
    }
};

/// POSIX `struct linger` layout (matches Linux and Darwin's BSD-socket ABI).
const Linger = extern struct {
    l_onoff: i32,
    l_linger: i32,
};

fn loopbackPair() !struct { server: std.Io.net.Stream, client: std.Io.net.Stream } {
    const address: std.Io.net.IpAddress = .{ .ip4 = .loopback(0) };
    var listener = try address.listen(host_io.io, .{ .reuse_address = true });
    defer listener.deinit(host_io.io);

    const client = try listener.socket.address.connect(host_io.io, .{ .mode = .stream });
    errdefer client.close(host_io.io);
    const accepted = try listener.accept(host_io.io);
    return .{ .server = accepted, .client = client };
}

test "SSE frames retain chunk lengths, Unicode payloads, comments and termination" {
    const pair = try loopbackPair();
    defer pair.server.close(host_io.io);
    defer pair.client.close(host_io.io);
    var conn = Connection{ .stream = pair.server, .allocator = std.testing.allocator };
    try conn.writeSseEvent("π");
    try conn.writeSseEvent("");
    try conn.writeSseComment("alive");
    try conn.writeSseDone();

    const expected = "a\r\ndata: π\n\n\r\n8\r\ndata: \n\n\r\n9\r\n: alive\n\n\r\ne\r\ndata: [DONE]\n\n\r\n0\r\n\r\n";
    var received: [expected.len]u8 = undefined;
    var offset: usize = 0;
    while (offset < received.len) {
        const n = try host_io.readSocket(pair.client, received[offset..]);
        if (n == 0) return error.UnexpectedEof;
        offset += n;
    }
    try std.testing.expectEqualStrings(expected, &received);
}

test "vectored JSON response completes a payload larger than the socket send buffer" {
    const pair = try loopbackPair();
    defer pair.server.close(host_io.io);
    defer pair.client.close(host_io.io);
    const send_buffer: c_int = 4096;
    if (std.c.setsockopt(pair.server.socket.handle, std.c.SOL.SOCKET, std.c.SO.SNDBUF, &send_buffer, @sizeOf(c_int)) != 0)
        return error.SetSockOptFailed;
    const body = try std.testing.allocator.alloc(u8, 512 * 1024);
    defer std.testing.allocator.free(body);
    for (body, 0..) |*byte, i| byte.* = @intCast(i % 251);
    const Task = struct {
        conn: Connection,
        body: []const u8,
        err: ?anyerror = null,

        fn run(self: *@This()) void {
            defer self.conn.stream.shutdown(host_io.io, .send) catch {};
            self.conn.sendJson(200, self.body) catch |err| {
                self.err = err;
            };
        }
    };
    var task = Task{ .conn = .{ .stream = pair.server, .allocator = std.testing.allocator }, .body = body };
    const thread = try std.Thread.spawn(.{}, Task.run, .{&task});
    defer thread.join();
    var response: std.ArrayList(u8) = .empty;
    defer response.deinit(std.testing.allocator);
    var buffer: [8192]u8 = undefined;
    var body_start: ?usize = null;
    while (body_start == null or response.items.len < body_start.? + body.len) {
        const n = try host_io.readSocket(pair.client, &buffer);
        if (n == 0) return error.UnexpectedEof;
        try response.appendSlice(std.testing.allocator, buffer[0..n]);
        if (body_start == null) {
            if (std.mem.indexOf(u8, response.items, "\r\n\r\n")) |end| body_start = end + 4;
        }
    }
    try std.testing.expectEqualStrings(body, response.items[body_start.?..]);
}

test "isPeerClosed returns false on a healthy idle connection" {
    const pair = try loopbackPair();
    defer pair.server.close(host_io.io);
    defer pair.client.close(host_io.io);

    var conn = Connection{ .stream = pair.server, .allocator = std.testing.allocator };
    try std.testing.expect(!conn.isPeerClosed());
}

test "isPeerClosed returns true after the peer sends a hard reset" {
    const pair = try loopbackPair();
    defer pair.server.close(host_io.io);

    // SO_LINGER{on, 0} makes close() send RST instead of the usual
    // graceful FIN, giving an unambiguous "connection reset" signal.
    const linger = Linger{ .l_onoff = 1, .l_linger = 0 };
    if (std.c.setsockopt(pair.client.socket.handle, std.c.SOL.SOCKET, std.c.SO.LINGER, &linger, @sizeOf(Linger)) != 0)
        return error.SetSockOptFailed;
    pair.client.close(host_io.io);

    var conn = Connection{ .stream = pair.server, .allocator = std.testing.allocator };
    // The RST can take a moment to arrive on the loopback interface.
    var closed = false;
    for (0..200) |_| {
        if (conn.isPeerClosed()) {
            closed = true;
            break;
        }
        host_io.sleep(1 * std.time.ns_per_ms);
    }
    try std.testing.expect(closed);
}

test "isPeerClosed returns false on a graceful half-close (ambiguous case)" {
    // A client that finishes sending its request and calls shutdown(SHUT_WR)
    // — or just closes gracefully — produces a read-side EOF that must NOT
    // be treated as "peer gone": it is indistinguishable from a compliant
    // client that is still reading the response. See the isPeerClosed doc
    // comment.
    //
    // Not timing-dependent: a graceful FIN makes the MSG_PEEK recv succeed
    // with 0 bytes rather than error, and isPeerClosed() returns false on
    // every success path regardless of byte count. So this holds whether
    // the FIN has arrived yet (WouldBlock, caught below and also false) or
    // not — both branches agree. The sleep only makes the "FIN definitely
    // arrived" case explicit; it isn't required for the assertion to hold.
    const pair = try loopbackPair();
    defer pair.server.close(host_io.io);
    pair.client.close(host_io.io);

    var conn = Connection{ .stream = pair.server, .allocator = std.testing.allocator };
    try std.testing.expect(!conn.isPeerClosed()); // before the FIN necessarily arrives
    host_io.sleep(20 * std.time.ns_per_ms);
    try std.testing.expect(!conn.isPeerClosed()); // after the FIN has definitely arrived
}

test "Connection struct has expected fields" {
    try std.testing.expect(@sizeOf(Connection) > 0);
    // read_buf is 64KB
    try std.testing.expect(@sizeOf(Connection) >= 65536);
}

fn sendRawRequest(client: std.Io.net.Stream, method: []const u8, path: []const u8, body: []const u8) !void {
    var header_buf: [256]u8 = undefined;
    const header = try std.fmt.bufPrint(
        &header_buf,
        "{s} {s} HTTP/1.1\r\nHost: localhost\r\nContent-Length: {d}\r\n\r\n",
        .{ method, path, body.len },
    );
    try host_io.writeSocketAll(client, header);
    try host_io.writeSocketAll(client, body);
}

test "readRequest parses method, path, and a small body" {
    const pair = try loopbackPair();
    defer pair.server.close(host_io.io);
    defer pair.client.close(host_io.io);

    try sendRawRequest(pair.client, "POST", "/v1/chat/completions", "{\"model\":\"x\"}");

    var conn = Connection{ .stream = pair.server, .allocator = std.testing.allocator };
    const req = try conn.readRequest();
    try std.testing.expectEqual(Method.POST, req.method);
    try std.testing.expectEqualStrings("/v1/chat/completions", req.path);
    try std.testing.expectEqualStrings("{\"model\":\"x\"}", req.body);
    try std.testing.expect(conn.overflow_body == null);
}

test "readRequest rejects a request with no header terminator" {
    const pair = try loopbackPair();
    defer pair.server.close(host_io.io);
    try host_io.writeSocketAll(pair.client, "GET /health HTTP/1.1\r\nHost: localhost\r\n");
    pair.client.close(host_io.io);

    var conn = Connection{ .stream = pair.server, .allocator = std.testing.allocator };
    try std.testing.expectError(error.MalformedRequest, conn.readRequest());
}

test "readRequest rejects a body that is truncated by an early close" {
    const pair = try loopbackPair();
    defer pair.server.close(host_io.io);

    var header_buf: [128]u8 = undefined;
    const header = try std.fmt.bufPrint(&header_buf, "POST /v1/chat/completions HTTP/1.1\r\nContent-Length: 100\r\n\r\n", .{});
    try host_io.writeSocketAll(pair.client, header);
    try host_io.writeSocketAll(pair.client, "short body, not 100 bytes");
    pair.client.close(host_io.io);

    var conn = Connection{ .stream = pair.server, .allocator = std.testing.allocator };
    try std.testing.expectError(error.MalformedRequest, conn.readRequest());
}

test "readRequest spills a body larger than the inline buffer onto the heap" {
    const pair = try loopbackPair();
    defer pair.client.close(host_io.io);

    // Larger than the 64 KiB inline read_buf so it must take the overflow path.
    const body_len = 65536 + 4096;
    const body = try std.testing.allocator.alloc(u8, body_len);
    defer std.testing.allocator.free(body);
    @memset(body, 'a');

    const writer_thread = try std.Thread.spawn(.{}, struct {
        fn run(client: std.Io.net.Stream, b: []const u8) void {
            sendRawRequest(client, "POST", "/v1/chat/completions", b) catch {};
        }
    }.run, .{ pair.client, body });
    defer writer_thread.join();

    var conn = Connection{ .stream = pair.server, .allocator = std.testing.allocator };
    const req = try conn.readRequest();
    try std.testing.expectEqual(@as(usize, body_len), req.body.len);
    try std.testing.expect(std.mem.allEqual(u8, req.body, 'a'));
    try std.testing.expect(conn.overflow_body != null);
    // Closes pair.server's fd and frees overflow_body; std.testing.allocator
    // catches a leak if the free doesn't happen.
    conn.close();
}

test "a body beyond the overflow cap gets a 413, also while the client is sending it" {
    for ([_][]const u8{ "", "Expect: 100-continue\r\n" }) |waits| {
        const pair = try loopbackPair();
        defer pair.client.close(host_io.io);
        const sender = try std.Thread.spawn(.{}, struct {
            fn run(client: std.Io.net.Stream, extra: []const u8) !void {
                var header_buf: [160]u8 = undefined;
                try host_io.writeSocketAll(client, try std.fmt.bufPrint(&header_buf, "POST /v1/chat/completions HTTP/1.1\r\n{s}Content-Length:{d}\r\n\r\n", .{ extra, max_overflow_body_bytes + 1 }));
                const part: [65536]u8 = @splat('a');
                if (extra.len == 0) for (0..64) |_| try host_io.writeSocketAll(client, &part);
            }
        }.run, .{ pair.client, waits });
        var conn = Connection{ .stream = pair.server, .allocator = std.testing.allocator };
        try std.testing.expectError(error.RequestTooLarge, conn.readRequest());
        conn.close();
        sender.join();
        var answer: [512]u8 = undefined;
        var len: usize = 0;
        while (len < answer.len) {
            const n = try host_io.readSocket(pair.client, answer[len..]);
            if (n == 0) break;
            len += n;
        }
        try std.testing.expect(std.mem.startsWith(u8, answer[0..len], "HTTP/1.1 413 Content Too Large\r\n"));
        try std.testing.expect(std.mem.indexOf(u8, answer[0..len], "The request has 257 MiB; this server takes 256 MiB at the most.") != null);
    }
}

test "a client that asks first hears that it may send its body" {
    const pair = try loopbackPair();
    defer pair.client.close(host_io.io);
    const client = try std.Thread.spawn(.{}, struct {
        fn run(stream: std.Io.net.Stream) !void {
            try host_io.writeSocketAll(stream, "POST /v1/chat/completions HTTP/1.1\r\nexpect: 100-Continue\r\nCONTENT-LENGTH: 70000\r\n\r\n");
            const go = "HTTP/1.1 100 Continue\r\n\r\n";
            var answer: [go.len]u8 = undefined;
            var len: usize = 0;
            while (len < go.len) len += try host_io.readSocket(stream, answer[len..]);
            if (!std.mem.eql(u8, go, &answer)) return error.WrongAnswer;
            const body: [70000]u8 = @splat('a');
            try host_io.writeSocketAll(stream, &body);
        }
    }.run, .{pair.client});
    var conn = Connection{ .stream = pair.server, .allocator = std.testing.allocator };
    defer conn.close();
    const req = try conn.readRequest();
    client.join();
    try std.testing.expectEqual(70000, req.body.len);
}
