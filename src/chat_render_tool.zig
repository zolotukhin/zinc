//! CPU-only chat-template check. Parses a GGUF's metadata, then renders an
//! OpenAI chat-completions request body the way the server does: request
//! parsing, request shaping, tool-history preparation and the chat template
//! (`parseChatRequest`, `shapeChatRequest`, `prepareChatForTokenizer`,
//! `allocChatPrompt`), followed by `encodePrompt`. Prints one JSON object,
//! `{"prompt": ..., "ids": [...]}`, on stderr. It loads no tensors and opens no
//! GPU device, so it can run beside a live server and be diffed against
//! llama-server's `/apply-template` and `/tokenize`.
//! Usage: zinc-chat-render [--force-disable-thinking] <model.gguf> <request.json>
//! Pass `--force-disable-thinking` for catalog models whose thinking is marked
//! unstable; the server applies that from the catalog.
//! @section Tokenization
const std = @import("std");
const host_io = @import("host_io");
const gguf = @import("model/gguf.zig");
const config = @import("model/config.zig");
const tokenizer_mod = @import("model/tokenizer.zig");
const routes = @import("server/routes.zig");

/// Entry point: `zinc-chat-render [--force-disable-thinking] <model.gguf> <request.json>`.
pub fn main(process_init: std.process.Init) !void {
    host_io.init(process_init);
    var gpa: std.heap.DebugAllocator(.{}) = .{};
    defer _ = gpa.deinit();
    const allocator = gpa.allocator();

    const args = try host_io.argsAlloc(allocator);
    defer host_io.argsFree(allocator, args);
    var force_disable_thinking = false;
    var positional: [2][]const u8 = undefined;
    var count: usize = 0;
    for (args[1..]) |arg| {
        if (std.mem.eql(u8, arg, "--force-disable-thinking")) {
            force_disable_thinking = true;
        } else if (count < positional.len) {
            positional[count] = arg;
            count += 1;
        } else {
            count += 1;
        }
    }
    if (count != positional.len) {
        std.debug.print("usage: zinc-chat-render [--force-disable-thinking] <model.gguf> <request.json>\n", .{});
        std.process.exit(2);
    }

    const file = try std.Io.Dir.cwd().openFile(host_io.io, positional[0], .{});
    defer file.close(host_io.io);
    const stat = try file.stat(host_io.io);
    const data = try std.posix.mmap(null, stat.size, .{ .READ = true }, .{ .TYPE = .PRIVATE }, file.handle, 0);
    defer std.posix.munmap(data);

    var gf = try gguf.parseWithOptions(data, allocator, .{ .log_summary = false });
    defer gf.deinit();
    var tokenizer = try tokenizer_mod.Tokenizer.initFromGGUF(&gf, allocator);
    defer tokenizer.deinit();
    const is_gemma = config.parseArchitecture(gf.getString("general.architecture") orelse "") == .gemma;

    const body = try std.Io.Dir.cwd().readFileAlloc(host_io.io, positional[1], allocator, .limited(64 * 1024 * 1024));
    defer allocator.free(body);
    var parsed = try routes.parseChatRequest(allocator, body);
    defer parsed.deinit();
    const skip_thinking_template = routes.shapeChatRequest(&parsed, &tokenizer, is_gemma, force_disable_thinking);
    try routes.prepareChatForTokenizer(&parsed, &tokenizer);
    const prompt = try routes.allocChatPrompt(allocator, &tokenizer, parsed.roles, parsed.contents, parsed.enable_thinking, skip_thinking_template, parsed.tools, parsed.tool_choice);
    defer allocator.free(prompt);
    const ids = try tokenizer.encodePrompt(prompt, allocator);
    defer allocator.free(ids);

    const out = try std.json.Stringify.valueAlloc(allocator, .{ .prompt = prompt, .ids = ids }, .{});
    defer allocator.free(out);
    std.debug.print("{s}\n", .{out});
}
