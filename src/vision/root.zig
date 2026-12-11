//! Multimodal vision module: pure-Zig image decoding, Qwen3-VL / Qwen4
//! preprocessing, and ephemeral GPU ViT encoder (`mmproj-BF16.gguf`).

pub const image = @import("image.zig");
pub const encoder = @import("encoder.zig");

pub const RgbImage = image.RgbImage;
pub const PreprocessOpts = image.PreprocessOpts;
pub const PreprocessedImage = image.PreprocessedImage;
pub const VisionEncoder = encoder.VisionEncoder;
pub const EncodedImage = encoder.EncodedImage;
pub const VramBorrowHook = encoder.VramBorrowHook;

test {
    _ = image;
}
