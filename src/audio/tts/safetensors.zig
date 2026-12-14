//! Re-export of `weights.safetensors` for audio TTS loaders (`#74`, `#83`).

const st = @import("weights").safetensors;

/// Tensor element type stored inside a Safetensors file.
pub const DType = st.DType;
/// Metadata and relative byte offsets for one tensor in a Safetensors archive.
pub const TensorInfo = st.TensorInfo;
/// Errors returned while parsing or reading a Safetensors file.
pub const Error = st.Error;
/// Parsed Safetensors archive index (keeps zero tensor bytes in RAM).
pub const SafetensorsFile = st.SafetensorsFile;
