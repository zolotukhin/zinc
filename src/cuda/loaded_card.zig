//! What the programs on a GPU hold of its memory. device.zig measures it, and
//! gpu/native_memory_estimate.zig fits default contexts to it.
//! @section CUDA Runtime
const std = @import("std");

/// A card's memory once a model's weights are resident, or before they are.
pub const LoadedCard = struct {
    /// Device memory no program holds.
    unused: u64,
    /// Device memory held by others than compute programs: about 100 MiB on an
    /// RX 9070 XT with a text console, and a few hundred with a desktop.
    others: u64 = 0,

    /// Whether a desktop, not only a text console, shows on this card.
    pub fn hasDesktop(self: LoadedCard) bool {
        return self.others > 160 * 1024 * 1024;
    }
};

test "a text console is not a desktop" {
    const mib = 1024 * 1024;
    try std.testing.expect(!(LoadedCard{ .unused = 0, .others = 100 * mib }).hasDesktop());
    try std.testing.expect((LoadedCard{ .unused = 0, .others = 200 * mib }).hasDesktop());
}
