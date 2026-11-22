//! Weights files: parsing, binding to a model description, upload. Host only.

/// GGUF header parser and `verify`.
pub const gguf = @import("gguf.zig");
/// Profile to ZON text.
pub const profile_zon = @import("profile_zon.zig");

/// See `gguf.Header`.
pub const Header = gguf.Header;
/// See `gguf.verify`.
pub const verify = gguf.verify;

test {
    _ = gguf;
    _ = profile_zon;
    _ = @import("gguf_test.zig");
}
