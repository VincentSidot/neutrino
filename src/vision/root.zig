//! Multimodal vision module: pure-Zig image decoding, Qwen3-VL / Qwen4
//! preprocessing, ephemeral GPU ViT encoder (`mmproj-BF16.gguf`), and GA102
//! hardware live vision streaming (NVDEC, OFA motion gating, GPU resize/norm).

/// Pure-Zig PNG/JPEG/BMP/PPM decoding and Qwen-VL image preprocessing.
pub const image = @import("image.zig");
/// Ephemeral GPU ViT vision encoder (`mmproj-BF16.gguf`).
pub const encoder = @import("encoder.zig");
/// Ephemeral double-buffered layer-streamed Pixtral Vision encoder for NemoChonk (`#128`).
pub const pixtral = @import("pixtral.zig");
/// Ephemeral layer-streamed pure-Zig Vision encoder for Muse-Glimmer-1.5-30B (`#154`).
pub const glimmer_vision = @import("glimmer_vision.zig");
/// Hardware NVDEC H.264/HEVC/MJPEG video decoder (`libnvcuvid.so.1`, dynamic).
pub const nvdec = @import("nvdec.zig");
/// Hardware Optical Flow Accelerator (`libnvidia-opticalflow.so.1`) and motion gating / ROI detector.
pub const ofa = @import("ofa.zig");
/// Live continuous vision stream combining NVDEC, OFA motion gating, GPU resize/norm, and `VisionEncoder`.
pub const stream = @import("stream.zig");

/// Optional progress callback for vision encoding (`#188`).
pub const VisionProgressHook = image.VisionProgressHook;
/// Decoded interleaved RGB8 image buffer.
pub const RgbImage = image.RgbImage;
/// Preprocessing constraints (patch/merge grid sizes and pixel limits).
pub const PreprocessOpts = image.PreprocessOpts;
/// Normalized patch tensor ready for the ViT encoder.
pub const PreprocessedImage = image.PreprocessedImage;
/// Ephemeral GPU ViT encoder instance (`0 MiB` VRAM at rest).
pub const VisionEncoder = encoder.VisionEncoder;
/// Ephemeral double-buffered Pixtral Vision encoder instance (`0 MiB` VRAM at rest, `#128`).
pub const PixtralEncoder = pixtral.PixtralEncoder;
/// Ephemeral layer-streamed Muse-Glimmer Vision encoder (`0 MiB` VRAM at rest, `#154`).
pub const GlimmerVisionEncoder = glimmer_vision.GlimmerVisionEncoder;
/// Weight & activation quantization mode for `VisionEncoder` (`int8_rht`, `int8`, `bf16`).
pub const QuantMode = encoder.QuantMode;
/// YUV -> RGB color matrix selector (`bt709_limited`, `bt601_limited`, `bt709_full`, `bt601_full`).
pub const ColorMatrix = encoder.ColorMatrix;
/// Encoded visual embeddings `[nx * ny, d_model]` and grid dimensions.
pub const EncodedImage = encoder.EncodedImage;
/// Optional callback to borrow temporary VRAM headroom from Elastic MoE during vision encode.
pub const VramBorrowHook = encoder.VramBorrowHook;

/// Hardware NVDEC dynamic library loader and capability probe.
pub const NvdecLib = nvdec.NvdecLib;
/// Hardware NVDEC streaming video decoder session (`0 MiB` VRAM at rest after `deinit`).
pub const NvdecSession = nvdec.NvdecSession;
/// Hardware OFA dynamic library loader and API version probe.
pub const OfaLib = ofa.OfaLib;
/// Hardware OFA optical flow session (`0 MiB` VRAM at rest after `deinit`).
pub const OfaSession = ofa.OfaSession;
/// Zero-allocation motion gating state machine (`.skip` / `.encode_roi` / `.encode_full`).
pub const MotionGate = ofa.MotionGate;
/// Action selected by `MotionGate` for a live frame.
pub const MotionAction = ofa.MotionAction;
/// Motion summary and aligned ROI decision for one evaluated frame.
pub const MotionAnalysis = ofa.MotionAnalysis;
/// Patch-grid-aligned Region of Interest crop rectangle.
pub const RoiBox = ofa.RoiBox;
/// High-level live continuous vision stream (`0 MiB` VRAM at rest).
pub const LiveVisionStream = stream.LiveVisionStream;
/// Configuration for `LiveVisionStream`.
pub const LiveStreamConfig = stream.LiveStreamConfig;
/// Per-frame output from `LiveVisionStream`.
pub const StreamFrameResult = stream.StreamFrameResult;

test {
    _ = image;
    _ = encoder;
    _ = pixtral;
    _ = glimmer_vision;
    _ = nvdec;
    _ = ofa;
    _ = stream;
    _ = @import("qa_test.zig");
}
