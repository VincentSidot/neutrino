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
    /// Configurable FR/EN tech pronunciation lexicon and spoken-form normalizer (`#104`).
    pub const lexicon = @import("tts/lexicon.zig");
    /// Zero-link runtime `libespeak-ng.so.1` IPA phonemizer and VoXtream3 phoneme vocab.
    pub const phonemizer = @import("tts/phonemizer.zig");
    /// VoXtream3 4-GGUF stack validator (`temp_former`, `dep_former`, `mog_head`, `mimi_decoder_transformer`).
    pub const voxtream3_gguf = @import("tts/voxtream3_gguf.zig");
    /// Streaming Kyutai Mimi GPU decoder (`1920` samples / 80 ms @ 24 kHz per frame).
    pub const mimi = @import("tts/mimi.zig");
    /// VoXtream3 weight packing, scratch layout, sampling & CUDA kernel launch helpers (`#90`).
    pub const voxtream3_ops = @import("tts/voxtream3_ops.zig");
    /// Pure-Zig CUDA Driver API streaming VoXtream3 + Mimi TTS engine.
    pub const voxtream3 = @import("tts/voxtream3.zig");
};
/// Audio decision model (`Qwen-Audio-3.1-Jev-Tiny`, `#87`): EOU, barge-in vs backchannel, FR mood/prosody.
pub const jev = struct {
    /// Exact Whisper 128-mel spectrogram frontend (`n_fft=400`, `hop=160`, embedded `mel_128.npy`).
    pub const whisper_mel = @import("jev/whisper_mel.zig");
    /// Self-contained GGUF v3 parser + embedded HF tokenizer/mel extractor (`0 MiB` VRAM).
    pub const gguf = @import("jev/gguf.zig");
    /// Native GPU `Qwen-Audio-3.1-Jev-Tiny` engine (`0 MiB` at rest, `~720 MiB` warm).
    pub const engine = @import("jev/engine.zig");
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

/// Audio decision task kind (`POST /v1/audio/decide`, `#87`).
pub const DecideTask = enum {
    choice,
    noul,
    score,
};

/// Built-in voice presets for `POST /v1/audio/decide` (`#87`).
pub const DecidePreset = enum {
    mood,
    eou,
    barge_in,
};

/// Request payload for `DecideBackend.decide`.
pub const DecideHttpRequest = struct {
    pcm: []const f32,
    sample_rate: u32 = 16_000,
    preset: ?DecidePreset = null,
    task: DecideTask = .noul,
    question_id: []const u8 = "q1",
    question: []const u8 = "",
    criteria_json: []const u8 = "",
    labels: []const []const u8 = &.{},
};

/// Result returned by `DecideBackend.decide`.
pub const DecideHttpResult = struct {
    choice: []u8,
    coarse: []u8,
    probability: f32 = 0.0,
    noul_logit: f32 = 0.0,
    score: f32 = 0.0,
    probabilities: []f32 = &.{},
    elapsed_ms: f64 = 0.0,

    /// Release owned heap slices.
    pub fn deinit(self: *DecideHttpResult, gpa: Allocator) void {
        gpa.free(self.choice);
        gpa.free(self.coarse);
        if (self.probabilities.len > 0) gpa.free(self.probabilities);
        self.* = undefined;
    }
};

/// Compact vocal mood / prosody classification result (for optional `mood=true` on `/v1/audio/transcriptions`).
pub const MoodResult = struct {
    label: []u8,
    coarse: []u8,
    confidence: f32 = 0.0,
    elapsed_ms: f64 = 0.0,

    /// Release owned strings.
    pub fn deinit(self: *MoodResult, gpa: Allocator) void {
        gpa.free(self.label);
        gpa.free(self.coarse);
        self.* = undefined;
    }
};

/// Pluggable audio decision backend (`#87` Qwen-Audio-3.1-Jev-Tiny).
pub const DecideBackend = struct {
    ctx: *anyopaque,
    model_name: []const u8,
    decideFn: *const fn (ctx: *anyopaque, gpa: Allocator, req: DecideHttpRequest) BackendError!DecideHttpResult,
    moodFn: *const fn (ctx: *anyopaque, gpa: Allocator, pcm: []const f32, sample_rate: u32) BackendError!MoodResult,

    /// Run an audio decision (`preset` or custom `choice`/`noul`/`score`).
    pub fn decide(self: DecideBackend, gpa: Allocator, req: DecideHttpRequest) BackendError!DecideHttpResult {
        return self.decideFn(self.ctx, gpa, req);
    }

    /// Run the built-in 7-class / 4-class FR vocal mood classifier.
    pub fn mood(self: DecideBackend, gpa: Allocator, pcm: []const f32, sample_rate: u32) BackendError!MoodResult {
        return self.moodFn(self.ctx, gpa, pcm, sample_rate);
    }
};

/// Audio output wire format for `POST /v1/audio/speech`.
pub const OutputFormat = enum {
    /// Raw 24 kHz mono little-endian signed 16-bit PCM (lowest latency streaming).
    pcm,
    /// Complete RIFF WAV container (16-bit mono PCM).
    wav,
};

/// Expressive vocal style preset for VoXtream3 TTS (`#105`).
pub const VoiceStyle = enum(u8) {
    neutral,
    warm,
    excited,
    calm,
    serious,

    /// Prosodic modulation defaults applied for this style.
    pub const Params = struct {
        speaking_rate: ?f32,
        temperature: f32,
        cfg_gamma: f32,
    };

    /// Parses a case-insensitive style name (`neutral`, `warm`, `excited`, `calm`, `serious`).
    pub fn parse(raw: []const u8) ?VoiceStyle {
        if (std.ascii.eqlIgnoreCase(raw, "neutral")) return .neutral;
        if (std.ascii.eqlIgnoreCase(raw, "warm")) return .warm;
        if (std.ascii.eqlIgnoreCase(raw, "excited")) return .excited;
        if (std.ascii.eqlIgnoreCase(raw, "calm")) return .calm;
        if (std.ascii.eqlIgnoreCase(raw, "serious")) return .serious;
        return null;
    }

    /// Canonical lowercase style name (also used as `<voice>_<style>.vxp` suffix).
    pub fn asStr(self: VoiceStyle) []const u8 {
        return @tagName(self);
    }

    /// Returns gentle prosodic parameters (`speaking_rate`, `temperature`, `cfg_gamma`)
    /// tuned to avoid choppy duration locking when sharing a single `.vxp` prompt.
    pub fn params(self: VoiceStyle) Params {
        return switch (self) {
            .neutral => .{ .speaking_rate = null, .temperature = 0.70, .cfg_gamma = 2.0 },
            .warm => .{ .speaking_rate = null, .temperature = 0.72, .cfg_gamma = 2.0 },
            .excited => .{ .speaking_rate = 4.2, .temperature = 0.74, .cfg_gamma = 1.95 },
            .calm => .{ .speaking_rate = 3.7, .temperature = 0.68, .cfg_gamma = 2.0 },
            .serious => .{ .speaking_rate = null, .temperature = 0.68, .cfg_gamma = 2.0 },
        };
    }
};

/// Parameters for a single Text-to-Speech request (`POST /v1/audio/speech`).
pub const SpeechRequest = struct {
    /// UTF-8 text to speak.
    input: []const u8,
    /// Voice identifier / cached speaker prompt key (supports `"voice:style"` syntax, `#105`).
    voice: []const u8 = "default",
    /// Optional explicit expressive style (`"neutral"`, `"warm"`, `"excited"`, `"calm"`, `"serious"`, `#105`).
    style: ?[]const u8 = null,
    /// Optional language hint (`"fr"`, `"en"`, ...).
    language: ?[]const u8 = null,
    /// Optional OpenAI speaking-rate multiplier (`1.0` = default, mapped into `2.0..6.0`).
    speed: f32 = 1.0,
    /// Optional direct VoXtream3 speaking-rate guidance (`2.0..6.0`, `4.0` = 1.0x, overrides `speed`/`style`).
    speaking_rate: ?f32 = null,
    /// Optional sampling temperature override (`null` = style or engine default `0.7`).
    temperature: ?f32 = null,
    /// Optional phoneme-shift duration temperature override (`null` = engine default `0.55`).
    shift_temperature: ?f32 = null,
    /// Optional nucleus top-p override (`null` = engine default `0.82`).
    top_p: ?f32 = null,
    /// Optional classifier-free guidance weight override (`null` = style or engine default `2.0`).
    cfg_gamma: ?f32 = null,
    /// Optional MoG acoustic CFG weight override (`null` = engine default `2.0`).
    mog_cfg_gamma: ?f32 = null,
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

/// Streaming PCM chunk callback carrying exact spoken source-byte alignment (`#80`).
pub const AlignedPcmSink = struct {
    ctx: *anyopaque,
    /// Receives one mono float32 PCM frame plus the exclusive UTF-8 byte offset
    /// (`spoken_src_end`) reached in the caller's original text stream.
    onChunk: *const fn (ctx: *anyopaque, samples: []const f32, sample_rate: u32, spoken_src_end: u32) BackendError!void,
};

/// One incremental text delta fed into a word-in / frame-out TTS session (`#80`).
pub const TextChunk = struct {
    text: []u8,
    src_end: u32,
};

/// Thread-safe incremental text feed for continuous word-in TTS streaming (`#80`).
pub const TextStreamFeed = struct {
    gpa: Allocator,
    io: std.Io,
    mu: std.Io.Mutex = .init,
    cond: std.Io.Condition = .init,
    chunks: std.ArrayList(TextChunk) = .empty,
    finished: bool = false,
    aborted: bool = false,

    /// Releases any undrained queued text chunks.
    pub fn deinit(self: *TextStreamFeed) void {
        self.mu.lockUncancelable(self.io);
        for (self.chunks.items) |c| self.gpa.free(c.text);
        self.chunks.deinit(self.gpa);
        self.mu.unlock(self.io);
    }

    /// Appends one UTF-8 text delta with its source-text end byte offset and wakes consumer.
    pub fn push(self: *TextStreamFeed, text: []const u8, src_end: u32) Allocator.Error!void {
        if (text.len == 0) return;
        const dup = try self.gpa.dupe(u8, text);
        self.mu.lockUncancelable(self.io);
        if (self.aborted or self.finished) {
            self.mu.unlock(self.io);
            self.gpa.free(dup);
            return;
        }
        self.chunks.append(self.gpa, .{ .text = dup, .src_end = src_end }) catch |err| {
            self.mu.unlock(self.io);
            self.gpa.free(dup);
            return err;
        };
        self.cond.signal(self.io);
        self.mu.unlock(self.io);
    }

    /// Marks end-of-text (LLM finished speaking) so TTS glides cleanly to EOS.
    pub fn finish(self: *TextStreamFeed) void {
        self.mu.lockUncancelable(self.io);
        self.finished = true;
        self.cond.broadcast(self.io);
        self.mu.unlock(self.io);
    }

    /// Immediately aborts the stream (barge-in / socket disconnect).
    pub fn abort(self: *TextStreamFeed) void {
        self.mu.lockUncancelable(self.io);
        self.aborted = true;
        self.cond.broadcast(self.io);
        self.mu.unlock(self.io);
    }

    /// Snapshot returned by `drain`.
    pub const DrainStatus = struct {
        finished: bool,
        aborted: bool,
    };

    /// Moves all queued chunks into `out`. When `wait_if_empty` is true, blocks until
    /// at least one chunk arrives or `finished`/`aborted` is set.
    pub fn drain(
        self: *TextStreamFeed,
        gpa: Allocator,
        out: *std.ArrayList(TextChunk),
        wait_if_empty: bool,
    ) Allocator.Error!DrainStatus {
        self.mu.lockUncancelable(self.io);
        defer self.mu.unlock(self.io);

        if (wait_if_empty) {
            while (self.chunks.items.len == 0 and !self.finished and !self.aborted) {
                self.cond.waitUncancelable(self.io, &self.mu);
            }
        }
        if (self.chunks.items.len > 0) {
            try out.appendSlice(gpa, self.chunks.items);
            self.chunks.clearRetainingCapacity();
        }
        return .{ .finished = self.finished, .aborted = self.aborted };
    }
};

/// Request options for incremental word-in / frame-out streaming TTS (`#80`, `#109`).
pub const StreamSpeechOptions = struct {
    voice: []const u8 = "default",
    language: ?[]const u8 = null,
    speed: f32 = 1.0,
    speaking_rate: ?f32 = null,
    temperature: ?f32 = null,
    shift_temperature: ?f32 = null,
    top_p: ?f32 = null,
    cfg_gamma: ?f32 = null,
    mog_cfg_gamma: ?f32 = null,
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
    /// Optional word-in / frame-out continuous streaming hook (`#80`).
    synthesizeStreamFn: ?*const fn (
        ctx: *anyopaque,
        gpa: Allocator,
        opts: StreamSpeechOptions,
        feed: *TextStreamFeed,
        sink: AlignedPcmSink,
        cancel_flag: *const std.atomic.Value(bool),
    ) BackendError!void = null,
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

    /// Synthesizes an incremental word stream (`#80`) with frame-level source alignment.
    pub fn synthesizeStream(
        self: TtsBackend,
        gpa: Allocator,
        opts: StreamSpeechOptions,
        feed: *TextStreamFeed,
        sink: AlignedPcmSink,
        cancel_flag: *const std.atomic.Value(bool),
    ) BackendError!void {
        const f = self.synthesizeStreamFn orelse return error.NotEnabled;
        return f(self.ctx, gpa, opts, feed, sink, cancel_flag);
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

/// Rounds `v` up to a power-of-two alignment boundary `a`.
pub fn alignUp(v: u64, a: u64) u64 {
    return std.mem.alignForward(u64, v, a);
}

/// Reads exactly `dst.len` bytes from an open file starting at `start_off`.
pub fn readOpenFileRangeExact(io: std.Io, file: *std.Io.File, dst: []u8, start_off: u64) error{ReadFailed}!void {
    var done: usize = 0;
    while (done < dst.len) {
        const n = file.readPositionalAll(io, dst[done..], start_off + done) catch return error.ReadFailed;
        if (n == 0) return error.ReadFailed;
        done += n;
    }
}

/// Opens `path` read-only and reads exactly `dst.len` bytes starting at `start_off`.
pub fn readFileRangeExact(io: std.Io, path: []const u8, dst: []u8, start_off: u64) error{ReadFailed}!void {
    var file = std.Io.Dir.cwd().openFile(io, path, .{ .mode = .read_only }) catch return error.ReadFailed;
    defer file.close(io);
    try readOpenFileRangeExact(io, &file, dst, start_off);
}

test {
    _ = wav;
    _ = mel;
    _ = stt.cohere2_gguf;
    _ = stt.cohere2;
    _ = tts.safetensors;
    _ = tts.lexicon;
    _ = tts.phonemizer;
    _ = tts.voxtream3_gguf;
    _ = tts.mimi;
    _ = tts.voxtream3_ops;
    _ = tts.voxtream3;
    _ = jev.whisper_mel;
    _ = jev.gguf;
    _ = jev.engine;
    _ = @import("qa_test.zig");
}
