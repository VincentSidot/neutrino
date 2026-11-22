//! Quantisation profile: what one weights file contains, known at comptime.
//!
//! A profile is generated from a GGUF header by `zig build profile`, checked
//! into `src/models/profiles/` as ZON, and imported at comptime. The engine
//! derives formats, sizes and offsets from it; the loader refuses a file whose
//! header does not hash to `header_sha256`.

const std = @import("std");
const quant = @import("quant");

/// One tensor of the weights file.
pub const Tensor = struct {
    /// Name as stored in the file, e.g. `blk.7.attn_q.weight`.
    name: []const u8,
    format: quant.Format,
    /// Dimensions in file order (ggml order: innermost first).
    shape: []const u64,
    /// Byte offset of the data, relative to `Profile.data_offset`.
    offset: u64,
    /// Size of the data in bytes.
    bytes: u64,

    /// Number of elements.
    pub fn elems(self: Tensor) u64 {
        var count: u64 = 1;
        for (self.shape) |dim| count *= dim;
        return count;
    }
};

/// Contents of one weights file.
pub const Profile = struct {
    /// `general.architecture` of the file.
    arch: []const u8,
    /// Base name of the file the profile was generated from (informative).
    file: []const u8,
    /// Lower-case hex SHA-256 of the file bytes `[0, data_offset)`.
    header_sha256: []const u8,
    /// Absolute offset of the tensor data section in the file.
    data_offset: u64,
    tensors: []const Tensor,

    /// Looks a tensor up by name. Linear: meant for comptime and load time.
    pub fn find(self: Profile, name: []const u8) ?Tensor {
        for (self.tensors) |tensor| {
            if (std.mem.eql(u8, tensor.name, name)) return tensor;
        }
        return null;
    }
};

test "a profile imports from ZON at comptime" {
    const prof: Profile = comptime @import("testdata/toy.zon");
    try std.testing.expectEqualStrings("toy", prof.arch);
    try std.testing.expectEqual(@as(usize, 19), prof.tensors.len);
    const mat = prof.find("blk.0.w.weight").?;
    try std.testing.expectEqual(quant.Format.q8_0, mat.format);
    try std.testing.expectEqual(@as(u64, 64 * 64), mat.elems());
    try std.testing.expectEqual(mat.bytes, mat.format.bytesFor(mat.elems()));
    try std.testing.expect(prof.find("missing") == null);
}
