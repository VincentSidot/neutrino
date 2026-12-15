//! Multimodal vision module: pure-Zig image decoding, Qwen3-VL / Qwen4
//! preprocessing, and ephemeral GPU ViT encoder (`mmproj-BF16.gguf`).

/// Pure-Zig PNG/JPEG/BMP/PPM decoding and Qwen-VL image preprocessing.
pub const image = @import("image.zig");
/// Ephemeral GPU ViT vision encoder (`mmproj-BF16.gguf`).
pub const encoder = @import("encoder.zig");

/// Decoded interleaved RGB8 image buffer.
pub const RgbImage = image.RgbImage;
/// Preprocessing constraints (patch/merge grid sizes and pixel limits).
pub const PreprocessOpts = image.PreprocessOpts;
/// Normalized patch tensor ready for the ViT encoder.
pub const PreprocessedImage = image.PreprocessedImage;
/// Ephemeral GPU ViT encoder instance (`0 MiB` VRAM at rest).
pub const VisionEncoder = encoder.VisionEncoder;
/// Weight & activation quantization mode for `VisionEncoder` (`int8_rht`, `int8`, `bf16`).
pub const QuantMode = encoder.QuantMode;
/// Encoded visual embeddings `[nx * ny, d_model]` and grid dimensions.
pub const EncodedImage = encoder.EncodedImage;
/// Optional callback to borrow temporary VRAM headroom from Elastic MoE during vision encode.
pub const VramBorrowHook = encoder.VramBorrowHook;

test {
    _ = image;
    _ = encoder;
    _ = @import("qa_test.zig");
}
