//! Pure-Zig audio interfaces and shared PCM/WAV codecs (`#72`).
//!
//! Concrete NVPTX backends (`#73` Cohere Transcribe 2.0 Nano STT, `#74`
//! VoXtream3 full-stream TTS) plug into `SttBackend` and `TtsBackend` so the
//! serving layer (`src/serve/audio_http.zig`) and `VramArbiter` stay decoupled
//! from model implementations and compile-time feature flags.

const std = @import("std");
const Allocator = std.mem.Allocator;

/// Pure-Zig RIFF WAV PCM16/F32 codec and linear resampler.
pub const wav = @import("wav.zig");
/// Pure-Zig log-mel spectrogram frontend for Cohere Transcribe 2.0 Nano (`#73`).
pub const mel = @import("mel.zig");
/// Speech-to-Text checkpoint parsers, GPU runner, and utilities (`#73`).
pub const stt = struct {
    /// Cohere Transcribe 2.0 Nano GGUF v3 parser, tensor directory, and tokenizer.
    pub const cohere2_gguf = @import("stt/cohere2_gguf.zig");
    /// Pure-Zig CUDA Driver API runner for Cohere Transcribe 2.0 Nano.
    pub const cohere2 = @import("stt/cohere2.zig");
};
/// Text-to-Speech phonemizer, Safetensors loader, multi-stack GGUF validators, and VoXtream3 + Mimi GPU runner (`#74`).
pub const tts = struct {
    /// Zero-dependency Safetensors header parser and byte-range reader.
    pub const safetensors = @import("tts/safetensors.zig");
    /// Zero-link runtime `libespeak-ng.so.1` IPA phonemizer and VoXtream3 phoneme vocab.
    pub const phonemizer = @import("tts/phonemizer.zig");
    /// VoXtream3 4-GGUF stack validator (`temp_former`, `dep_former`, `mog_head`, `mimi_decoder_transformer`).
    pub const voxtream3_gguf = @import("tts/voxtream3_gguf.zig");
    /// Streaming Kyutai Mimi GPU decoder (`1920` samples / 80 ms @ 24 kHz per frame).
    pub const mimi = @import("tts/mimi.zig");
    /// Pure-Zig CUDA Driver API streaming VoXtream3 + Mimi TTS engine.
    pub const voxtream3 = @import("tts/voxtream3.zig");
};

/// Errors returned by pluggable STT and TTS engines.
pub const BackendError = error{
    NotEnabled,
    NotConfigured,
    InvalidAudio,
    InvalidInput,
    UnsupportedVoice,
    Aborted,
    BackendFailed,
    OutOfMemory,
};

/// Parameters for a single Speech-to-Text transcription request (`POST /v1/audio/transcriptions`).
pub const TranscriptionRequest = struct {
    /// Decoded mono floating-point PCM samples in `[-1.0, 1.0]`.
    pcm: []const f32,
    /// Sample rate of `pcm` in Hz (backends resample to their native rate as needed).
    sample_rate: u32,
    /// Optional ISO language code (`"auto"`, `"fr"`, `"en"`, ...); `null` means auto-detect.
    language: ?[]const u8 = null,
    /// Clean disfluencies (`true`) vs verbatim transcript (`false`).
    clean_mode: bool = true,
};

/// Completed Speech-to-Text transcription result.
pub const TranscriptionResult = struct {
    /// UTF-8 transcribed text owned by the caller's `gpa`.
    text: []u8,
    /// Detected or requested language code owned by `gpa` (empty if unknown).
    language: []u8,
    /// End-to-end transcription wall time in milliseconds.
    elapsed_ms: f64 = 0.0,

    /// Releases heap buffers allocated for this result.
    pub fn deinit(self: *TranscriptionResult, gpa: Allocator) void {
        gpa.free(self.text);
        gpa.free(self.language);
        self.* = undefined;
    }
};

/// Pluggable Speech-to-Text backend interface (`#73` Cohere Transcribe 2.0 Nano).
pub const SttBackend = struct {
    ctx: *anyopaque,
    model_name: []const u8,
    transcribeFn: *const fn (
        ctx: *anyopaque,
        gpa: Allocator,
        req: TranscriptionRequest,
    ) BackendError!TranscriptionResult,

    /// Transcribes `req` using the registered STT engine.
    pub fn transcribe(self: SttBackend, gpa: Allocator, req: TranscriptionRequest) BackendError!TranscriptionResult {
        return self.transcribeFn(self.ctx, gpa, req);
    }
};

/// Audio output wire format for `POST /v1/audio/speech`.
pub const OutputFormat = enum {
    /// Raw 24 kHz mono little-endian signed 16-bit PCM (lowest latency streaming).
    pcm,
    /// Complete RIFF WAV container (16-bit mono PCM).
    wav,
};

/// Parameters for a single Text-to-Speech request (`POST /v1/audio/speech`).
pub const SpeechRequest = struct {
    /// UTF-8 text to speak.
    input: []const u8,
    /// Voice identifier / cached speaker prompt key.
    voice: []const u8 = "default",
    /// Optional language hint (`"fr"`, `"en"`, ...).
    language: ?[]const u8 = null,
    /// Optional speaking-rate multiplier or target syllables/sec (`1.0` = default).
    speed: f32 = 1.0,
    /// Output container format (`pcm` for streaming, `wav` for buffered file).
    response_format: OutputFormat = .pcm,
};

/// Streaming PCM chunk callback invoked by `TtsBackend.synthesize`.
pub const PcmSink = struct {
    ctx: *anyopaque,
    /// Receives one mono float32 PCM frame (`[-1.0, 1.0]`) at `sample_rate`.
    /// Returning `error.Aborted` immediately cancels synthesis (barge-in).
    onChunk: *const fn (ctx: *anyopaque, samples: []const f32, sample_rate: u32) BackendError!void,
};

/// Pluggable Text-to-Speech backend interface (`#74` VoXtream3).
pub const TtsBackend = struct {
    ctx: *anyopaque,
    model_name: []const u8,
    sample_rate: u32,
    synthesizeFn: *const fn (
        ctx: *anyopaque,
        gpa: Allocator,
        req: SpeechRequest,
        sink: PcmSink,
        cancel_flag: *const std.atomic.Value(bool),
    ) BackendError!void,
    /// Optional pre-warm hook (`#79`) staging GPU weights and speaker prompt KV prefix caches.
    warmFn: ?*const fn (
        ctx: *anyopaque,
        gpa: Allocator,
        voice: []const u8,
        language: ?[]const u8,
    ) BackendError!void = null,

    /// Synthesizes `req`, pushing PCM chunks into `sink` until completion or `cancel_flag`.
    pub fn synthesize(
        self: TtsBackend,
        gpa: Allocator,
        req: SpeechRequest,
        sink: PcmSink,
        cancel_flag: *const std.atomic.Value(bool),
    ) BackendError!void {
        return self.synthesizeFn(self.ctx, gpa, req, sink, cancel_flag);
    }

    /// Pre-warms GPU residency and voice prompt caches (`no-op` if unsupported).
    pub fn warm(
        self: TtsBackend,
        gpa: Allocator,
        voice: []const u8,
        language: ?[]const u8,
    ) BackendError!void {
        if (self.warmFn) |f| return f(self.ctx, gpa, voice, language);
    }
};

test {
    _ = wav;
    _ = mel;
    _ = stt.cohere2_gguf;
    _ = stt.cohere2;
    _ = tts.safetensors;
    _ = tts.phonemizer;
    _ = tts.voxtream3_gguf;
    _ = tts.mimi;
    _ = tts.voxtream3;
}
