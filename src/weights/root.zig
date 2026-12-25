//! Weights files: parsing, binding to a model description, upload. Host only.

/// GGUF header parser and `verify`.
pub const gguf = @import("gguf.zig");
/// Profile to ZON text.
pub const profile_zon = @import("profile_zon.zig");

/// Filling a weights arena from a file.
pub const arena = @import("arena.zig");
/// Host-resident Per-Layer N-Gram Embedding (PLE / Engram) table and hash.
pub const ple = @import("ple.zig");
/// Zero-dependency Safetensors header parser and byte-range reader.
pub const safetensors = @import("safetensors.zig");
/// Unified multi-shard / single-file Safetensors `mmap` loader, parallel quant pool, and VRAM guard (`#127`).
pub const safetensors_loader = @import("safetensors_loader.zig");
/// Generic host-only LoRA adapter abstraction (PEFT & GGUF, loadtime merge + runtime pack, `#153`).
pub const lora = @import("lora.zig");
/// Shared POSIX read-only `mmap` helpers and Linux `/proc/meminfo` reader (`#166`).
pub const mmap = @import("mmap.zig");

/// See `gguf.Header`.
pub const Header = gguf.Header;
/// See `gguf.verify`.
pub const verify = gguf.verify;
/// See `gguf.verifyCompatible`.
pub const verifyCompatible = gguf.verifyCompatible;

test {
    _ = gguf;
    _ = profile_zon;
    _ = arena;
    _ = ple;
    _ = safetensors;
    _ = safetensors_loader;
    _ = lora;
    _ = mmap;
    _ = @import("gguf_test.zig");
    _ = @import("qa_test.zig");
}
