//! OpenAI-compatible `/v1/audio/*` HTTP handlers (`#72`).
//!
//! Kept in a dedicated module so `src/serve/http.zig` stays lean (+3 lines of
//! dispatch) and non-audio builds incur zero audio kernel compilation or bloat.
//!
//! Supported routes:
//! - `POST /v1/audio/transcriptions`: accepts `multipart/form-data` (OpenAI SDK
//!   standard) or raw `audio/wav` bodies and delegates to `audio.SttBackend`.
//! - `POST /v1/audio/speech`: accepts OpenAI JSON `{input, voice, response_format,
//!   speed, language}` and streams PCM16 (`response_format="pcm"`) or returns a
//!   RIFF WAV (`response_format="wav"`) from `audio.TtsBackend`.

const std = @import("std");
const log = std.log.scoped(.http);
const builtin = @import("builtin");
const audio = @import("audio");
const openai = @import("openai.zig");
const transport = @import("http_transport.zig");
const Allocator = std.mem.Allocator;

const findHeaderValue = transport.findRequestHeader;
const readBodyLimited = transport.readBodyLimited;
const respondJsonError = transport.respondJsonError;
const json_headers = transport.json_headers;

/// Maximum accepted audio upload size (32 MiB — ~17 min of 16 kHz PCM16 WAV).
pub const max_audio_body_bytes: usize = 32 << 20;

/// Runtime audio service handles passed into `dispatch`.
pub const AudioContext = struct {
    /// Whether `-Denable-stt=true` compiled the STT backend into this binary.
    stt_compiled: bool = false,
    /// Whether `-Denable-tts=true` compiled the TTS backend into this binary.
    tts_compiled: bool = false,
    /// Registered runtime STT backend (`null` if `--stt-model` was not passed).
    stt: ?audio.SttBackend = null,
    /// Registered runtime TTS backend (`null` if `--tts-model` was not passed).
    tts: ?audio.TtsBackend = null,
    /// Registered runtime audio decision backend (`null` if `--jev-model` was not passed, `#87`).
    decide: ?audio.DecideBackend = null,
};

const wav_headers = [_]std.http.Header{
    .{ .name = "content-type", .value = "audio/wav" },
};

const pcm_headers = [_]std.http.Header{
    .{ .name = "content-type", .value = "audio/pcm" },
};

/// Dispatches `/v1/audio/*` requests cleanly without bloating `src/serve/http.zig`.
pub fn dispatch(
    gpa: Allocator,
    io: std.Io,
    ctx: AudioContext,
    req: *std.http.Server.Request,
    method: std.http.Method,
    path: []const u8,
    query: []const u8,
    stream_fd: std.posix.fd_t,
) (std.http.Server.Request.ExpectContinueError || Allocator.Error || std.Io.Reader.LimitedAllocError)!void {
    if (method == .POST and std.mem.eql(u8, path, "/v1/audio/transcriptions")) {
        try handleTranscriptions(gpa, ctx, req, query);
        return;
    }
    if (method == .POST and std.mem.eql(u8, path, "/v1/audio/decide")) {
        try handleDecide(gpa, ctx, req, query);
        return;
    }
    if (method == .POST and std.mem.eql(u8, path, "/v1/audio/speech")) {
        try handleSpeech(gpa, ctx, req);
        return;
    }
    if (method == .POST and std.mem.eql(u8, path, "/v1/audio/speech/stream")) {
        try handleSpeechStream(gpa, io, ctx, req, query, stream_fd);
        return;
    }
    if (method == .POST and std.mem.eql(u8, path, "/v1/audio/warm")) {
        try handleWarm(gpa, ctx, req);
        return;
    }
    try respondJsonError(gpa, req, .not_found, "unknown audio endpoint");
}

fn handleTranscriptions(
    gpa: Allocator,
    ctx: AudioContext,
    req: *std.http.Server.Request,
    query: []const u8,
) (std.http.Server.Request.ExpectContinueError || Allocator.Error || std.Io.Reader.LimitedAllocError)!void {
    if (!ctx.stt_compiled) {
        try respondJsonError(gpa, req, .not_implemented, "STT backend not compiled into this binary (rebuild with -Denable-stt=true or -Dprofile=voice-1m)");
        return;
    }
    const stt = ctx.stt orelse {
        try respondJsonError(gpa, req, .not_implemented, "no STT model loaded (start neutrino-serve with --stt-model <path>)");
        return;
    };

    // Copy `content-type` BEFORE `readBodyLimited`: large (>32 KiB) audio uploads
    // refill and overwrite `req`'s internal HTTP header receive buffer in place.
    const content_type = try gpa.dupe(u8, findHeaderValue(req, "content-type") orelse "");
    defer gpa.free(content_type);
    const body = (try readBodyLimited(gpa, req, max_audio_body_bytes)) orelse {
        try respondJsonError(gpa, req, .payload_too_large, "audio upload exceeds 32 MiB limit");
        return;
    };
    defer gpa.free(body);

    var parsed = parseTranscriptionBody(body, content_type) catch {
        try respondJsonError(gpa, req, .bad_request, "expected audio/wav body or multipart/form-data with 'file' part");
        return;
    };

    var mono = audio.wav.decodeWav(gpa, parsed.wav_bytes) catch {
        try respondJsonError(gpa, req, .bad_request, "invalid or unsupported WAV payload (expected PCM16 or IEEE float32 RIFF WAV)");
        return;
    };
    defer mono.deinit(gpa);

    var result = stt.transcribe(gpa, .{
        .pcm = mono.samples,
        .sample_rate = mono.sample_rate,
        .language = parsed.language,
        .clean_mode = parsed.clean_mode,
    }) catch |err| {
        const msg = switch (err) {
            error.InvalidAudio => "audio could not be decoded by STT backend",
            error.OutOfMemory => "out of memory during transcription",
            else => "STT transcription failed",
        };
        try respondJsonError(gpa, req, .internal_server_error, msg);
        return;
    };
    defer result.deinit(gpa);

    var mood_res: ?audio.MoodResult = null;
    defer if (mood_res) |*m| m.deinit(gpa);
    const want_mood = parsed.mood or queryBool(query, "mood");
    if (want_mood) {
        if (ctx.decide) |decide| {
            mood_res = decide.mood(gpa, mono.samples, mono.sample_rate) catch |err| blk: {
                log.warn("audio mood classification failed: {t}", .{err});
                break :blk null;
            };
        }
    }

    var out: std.ArrayList(u8) = .empty;
    defer out.deinit(gpa);
    log.info("stt elapsed={d:.1}ms lang={s} text_bytes={d}", .{ result.elapsed_ms, result.language, result.text.len });
    try formatTranscriptionJson(gpa, &out, result.text, result.language, result.elapsed_ms, mood_res);
    try req.respond(out.items, .{ .status = .ok, .extra_headers = &json_headers });
    _ = &parsed;
}

fn handleDecide(
    gpa: Allocator,
    ctx: AudioContext,
    req: *std.http.Server.Request,
    query: []const u8,
) (std.http.Server.Request.ExpectContinueError || Allocator.Error || std.Io.Reader.LimitedAllocError)!void {
    const decide = ctx.decide orelse {
        try respondJsonError(gpa, req, .not_implemented, "no audio decision model loaded (start neutrino-serve with --jev-model <path>)");
        return;
    };

    const body = (try readBodyLimited(gpa, req, max_audio_body_bytes)) orelse {
        try respondJsonError(gpa, req, .payload_too_large, "audio decide payload exceeds 32 MiB limit");
        return;
    };
    defer gpa.free(body);

    const is_raw_wav = body.len >= 4 and std.mem.eql(u8, body[0..4], "RIFF");
    if (is_raw_wav) {
        const preset = if (queryParam(query, "preset")) |ps|
            parseDecidePreset(ps) orelse {
                try respondJsonError(gpa, req, .bad_request, "unknown preset (expected mood, eou, or barge_in)");
                return;
            }
        else
            audio.DecidePreset.eou;

        var mono = audio.wav.decodeWav(gpa, body) catch {
            try respondJsonError(gpa, req, .bad_request, "invalid or unsupported WAV payload (expected PCM16 or IEEE float32 RIFF WAV)");
            return;
        };
        defer mono.deinit(gpa);

        var res = decide.decide(gpa, .{
            .pcm = mono.samples,
            .sample_rate = mono.sample_rate,
            .preset = preset,
        }) catch |err| {
            const msg = switch (err) {
                error.InvalidAudio => "audio could not be decoded by decision backend",
                error.OutOfMemory => "out of memory during audio decision",
                else => "audio decision failed",
            };
            try respondJsonError(gpa, req, .internal_server_error, msg);
            return;
        };
        defer res.deinit(gpa);

        var out: std.ArrayList(u8) = .empty;
        defer out.deinit(gpa);
        try formatDecideJson(gpa, &out, decide.model_name, preset, res);
        try req.respond(out.items, .{ .status = .ok, .extra_headers = &json_headers });
        return;
    }

    const parsed_json = std.json.parseFromSlice(std.json.Value, gpa, body, .{}) catch {
        try respondJsonError(gpa, req, .bad_request, "expected raw audio/wav body or JSON object");
        return;
    };
    defer parsed_json.deinit();

    var jreq = parseDecideJsonRequest(gpa, parsed_json.value) catch {
        try respondJsonError(gpa, req, .bad_request, "invalid decide JSON request (requires audio_b64 and preset or task+question+criteria)");
        return;
    };
    defer jreq.deinit(gpa);

    var mono = audio.wav.decodeWav(gpa, jreq.wav_bytes) catch {
        try respondJsonError(gpa, req, .bad_request, "invalid or unsupported WAV inside audio_b64");
        return;
    };
    defer mono.deinit(gpa);

    var res = decide.decide(gpa, .{
        .pcm = mono.samples,
        .sample_rate = mono.sample_rate,
        .preset = jreq.preset,
        .task = jreq.task,
        .question_id = jreq.question_id,
        .question = jreq.question,
        .criteria_json = jreq.criteria_json,
        .labels = jreq.labels.items,
    }) catch |err| {
        const msg = switch (err) {
            error.InvalidAudio => "audio could not be decoded by decision backend",
            error.OutOfMemory => "out of memory during audio decision",
            else => "audio decision failed",
        };
        try respondJsonError(gpa, req, .internal_server_error, msg);
        return;
    };
    defer res.deinit(gpa);

    var out: std.ArrayList(u8) = .empty;
    defer out.deinit(gpa);
    try formatDecideJson(gpa, &out, decide.model_name, jreq.preset, res);
    try req.respond(out.items, .{ .status = .ok, .extra_headers = &json_headers });
}

fn handleSpeech(
    gpa: Allocator,
    ctx: AudioContext,
    req: *std.http.Server.Request,
) (std.http.Server.Request.ExpectContinueError || Allocator.Error || std.Io.Reader.LimitedAllocError)!void {
    if (!ctx.tts_compiled) {
        try respondJsonError(gpa, req, .not_implemented, "TTS backend not compiled into this binary (rebuild with -Denable-tts=true or -Dprofile=voice-1m)");
        return;
    }
    const tts = ctx.tts orelse {
        try respondJsonError(gpa, req, .not_implemented, "no TTS model loaded (start neutrino-serve with --tts-model <path>)");
        return;
    };

    const body = (try readBodyLimited(gpa, req, 1 << 20)) orelse {
        try respondJsonError(gpa, req, .payload_too_large, "speech request JSON exceeds 1 MiB limit");
        return;
    };
    defer gpa.free(body);

    const parsed_json = std.json.parseFromSlice(std.json.Value, gpa, body, .{}) catch {
        try respondJsonError(gpa, req, .bad_request, "invalid JSON body");
        return;
    };
    defer parsed_json.deinit();

    const speech_req = parseSpeechRequest(parsed_json.value) catch {
        try respondJsonError(gpa, req, .bad_request, "invalid speech request (requires non-empty 'input' string)");
        return;
    };

    var cancel_flag: std.atomic.Value(bool) = .init(false);

    if (speech_req.response_format == .pcm) {
        var stream_buf: [8192]u8 = undefined;
        var bw = try req.respondStreaming(&stream_buf, .{
            .respond_options = .{
                .status = .ok,
                .extra_headers = &pcm_headers,
            },
        });
        const StreamSinkCtx = struct {
            gpa: Allocator,
            bw: *std.http.BodyWriter,
            cancel: *std.atomic.Value(bool),
            enc: Pcm16WireEncoder = .{},
            scratch: std.ArrayList(u8) = .empty,

            fn onChunk(raw_ctx: *anyopaque, samples: []const f32, _: u32) audio.BackendError!void {
                const self: *@This() = @ptrCast(@alignCast(raw_ctx));
                self.scratch.clearRetainingCapacity();
                self.scratch.ensureTotalCapacity(self.gpa, samples.len * 2) catch return error.OutOfMemory;
                self.enc.encodeIntoAssumeCapacity(samples, &self.scratch);
                self.bw.writer.writeAll(self.scratch.items) catch {
                    self.cancel.store(true, .release);
                    return error.Aborted;
                };
                // Zig 0.17 `BodyWriter.flush()` only flushes `http_protocol_output`, not
                // `bw.writer`'s 8 KiB buffer; drain `bw.writer` first for 80 ms frame streaming.
                self.bw.writer.flush() catch {
                    self.cancel.store(true, .release);
                    return error.Aborted;
                };
                self.bw.flush() catch {
                    self.cancel.store(true, .release);
                    return error.Aborted;
                };
            }
        };
        var sctx: StreamSinkCtx = .{ .gpa = gpa, .bw = &bw, .cancel = &cancel_flag };
        defer sctx.scratch.deinit(gpa);

        tts.synthesize(gpa, speech_req, .{ .ctx = &sctx, .onChunk = StreamSinkCtx.onChunk }, &cancel_flag) catch |err| {
            if (err == error.Aborted) {
                req.head.keep_alive = false;
                return;
            }
            req.head.keep_alive = false;
            return;
        };
        var tail_bytes: [Pcm16WireEncoder.fade_out_samples * 2]u8 = undefined;
        const tail = sctx.enc.encodeTailRamp(&tail_bytes);
        if (tail.len > 0) {
            bw.writer.writeAll(tail) catch {
                req.head.keep_alive = false;
                return;
            };
            bw.writer.flush() catch {
                req.head.keep_alive = false;
                return;
            };
        }
        bw.end() catch {
            req.head.keep_alive = false;
            return;
        };
    } else {
        const CollectSinkCtx = struct {
            gpa: Allocator,
            samples: std.ArrayList(f32) = .empty,
            sample_rate: u32,

            fn onChunk(raw_ctx: *anyopaque, chunk: []const f32, sr: u32) audio.BackendError!void {
                const self: *@This() = @ptrCast(@alignCast(raw_ctx));
                self.sample_rate = sr;
                self.samples.appendSlice(self.gpa, chunk) catch return error.OutOfMemory;
            }
        };
        var cctx: CollectSinkCtx = .{ .gpa = gpa, .sample_rate = tts.sample_rate };
        defer cctx.samples.deinit(gpa);

        tts.synthesize(gpa, speech_req, .{ .ctx = &cctx, .onChunk = CollectSinkCtx.onChunk }, &cancel_flag) catch |err| {
            const msg = switch (err) {
                error.UnsupportedVoice => "unknown voice identifier",
                error.OutOfMemory => "out of memory during speech synthesis",
                else => "TTS synthesis failed",
            };
            try respondJsonError(gpa, req, .internal_server_error, msg);
            return;
        };

        const wav_bytes = try audio.wav.encodePcm16Wav(gpa, cctx.samples.items, cctx.sample_rate);
        defer gpa.free(wav_bytes);
        try req.respond(wav_bytes, .{ .status = .ok, .extra_headers = &wav_headers });
    }
}

fn handleWarm(
    gpa: Allocator,
    ctx: AudioContext,
    req: *std.http.Server.Request,
) (std.http.Server.Request.ExpectContinueError || Allocator.Error || std.Io.Reader.LimitedAllocError)!void {
    const body = (try readBodyLimited(gpa, req, 64 << 10)) orelse {
        try respondJsonError(gpa, req, .payload_too_large, "warm request body too large");
        return;
    };
    defer gpa.free(body);

    var voice: []const u8 = "default";
    var language: ?[]const u8 = null;
    var parsed_opt: ?std.json.Parsed(std.json.Value) = null;
    defer if (parsed_opt) |p| p.deinit();
    if (std.mem.trim(u8, body, " \t\r\n").len > 0) {
        if (std.json.parseFromSlice(std.json.Value, gpa, body, .{})) |p| {
            parsed_opt = p;
            if (p.value == .object) {
                if (p.value.object.get("voice")) |v| {
                    if (v == .string and v.string.len > 0) voice = v.string;
                }
                if (p.value.object.get("language")) |v| {
                    if (v == .string and v.string.len > 0) language = v.string;
                }
            }
        } else |err| {
            log.warn("audio warm invalid JSON body ignored: {t}", .{err});
        }
    }

    if (ctx.tts) |tts| {
        tts.warm(gpa, voice, language) catch |err| {
            const msg = switch (err) {
                error.UnsupportedVoice => "unknown voice identifier",
                error.OutOfMemory => "out of memory during TTS warm",
                else => "TTS warm failed",
            };
            try respondJsonError(gpa, req, .internal_server_error, msg);
            return;
        };
    }
    try req.respond("{\"ok\":true}\n", .{ .status = .ok, .extra_headers = &json_headers });
}

/// Full-duplex binary word-in / PCM-out TTS stream upgraded from HTTP/1.1 (`#80`).
///
/// Protocol after `101 Switching Protocols`:
/// - Client -> Server: `[u8 tag][u32 le len][u32 le src_end][payload]`
///   - `0x01` TEXT: append cleaned UTF-8 word delta ending at `src_end`
///   - `0x02` FINISH: end of text stream (flush remaining audio to EOS)
/// - Server -> Client: `[u8 tag][u32 le len][u32 le spoken_src_end][payload]`
///   - `0x10` PCM: `s16le` 24 kHz mono PCM frame + exact spoken `src_end`
///   - `0x11` DONE: end of audio stream
///   - `0x12` ERR: UTF-8 error message
fn handleSpeechStream(
    gpa: Allocator,
    io: std.Io,
    ctx: AudioContext,
    req: *std.http.Server.Request,
    query: []const u8,
    stream_fd: std.posix.fd_t,
) (std.http.Server.Request.ExpectContinueError || Allocator.Error || std.Io.Reader.LimitedAllocError)!void {
    if (!ctx.tts_compiled) {
        try respondJsonError(gpa, req, .not_implemented, "TTS backend not compiled into this binary");
        return;
    }
    const tts = ctx.tts orelse {
        try respondJsonError(gpa, req, .not_implemented, "no TTS model loaded");
        return;
    };
    if (tts.synthesizeStreamFn == null) {
        try respondJsonError(gpa, req, .not_implemented, "TTS backend does not support word streaming");
        return;
    }

    const voice_raw = queryParam(query, "voice") orelse "default";
    const style_q = queryParam(query, "style");
    var voice_style_buf: [128]u8 = undefined;
    const voice: []const u8 = if (style_q) |sq| blk: {
        if (audio.VoiceStyle.parse(sq) == null) {
            try respondJsonError(gpa, req, .bad_request, "unknown style (expected neutral, warm, excited, calm, or serious)");
            return;
        }
        break :blk std.mem.print(&voice_style_buf, "{s}:{s}", .{ voice_raw, sq }) catch voice_raw;
    } else voice_raw;
    const lang = queryParam(query, "lang") orelse queryParam(query, "language");
    const speaking_rate_opt: ?f32 = if (queryParam(query, "speaking_rate")) |sr_str| blk: {
        const sr = std.fmt.parseFloat(f32, sr_str) catch {
            try respondJsonError(gpa, req, .bad_request, "invalid speaking_rate (expected float in 2.0..6.0)");
            return;
        };
        if (sr < 2.0 or sr > 6.0) {
            try respondJsonError(gpa, req, .bad_request, "speaking_rate out of range (expected 2.0..6.0)");
            return;
        }
        break :blk sr;
    } else null;
    const speed: f32 = if (queryParam(query, "speed")) |sp|
        std.math.clamp(std.fmt.parseFloat(f32, sp) catch 1.0, 0.25, 4.0)
    else
        1.0;
    const temperature_opt = parseOptionalQueryFloat(query, "temperature", 0.0, 2.0) catch {
        try respondJsonError(gpa, req, .bad_request, "invalid temperature (expected float in 0.0..2.0)");
        return;
    };
    const shift_temp_opt = parseOptionalQueryFloat(query, "shift_temperature", 0.0, 2.0) catch {
        try respondJsonError(gpa, req, .bad_request, "invalid shift_temperature (expected float in 0.0..2.0)");
        return;
    };
    const top_p_opt = parseOptionalQueryFloat(query, "top_p", 0.01, 1.0) catch {
        try respondJsonError(gpa, req, .bad_request, "invalid top_p (expected float in 0.01..1.0)");
        return;
    };
    const cfg_gamma_opt = parseOptionalQueryFloat(query, "cfg_gamma", 0.5, 6.0) catch {
        try respondJsonError(gpa, req, .bad_request, "invalid cfg_gamma (expected float in 0.5..6.0)");
        return;
    };
    const mog_cfg_gamma_opt = parseOptionalQueryFloat(query, "mog_cfg_gamma", 0.5, 6.0) catch {
        try respondJsonError(gpa, req, .bad_request, "invalid mog_cfg_gamma (expected float in 0.5..6.0)");
        return;
    };
    const stream_opts: audio.StreamSpeechOptions = .{
        .voice = voice,
        .language = lang,
        .speed = speed,
        .speaking_rate = speaking_rate_opt,
        .temperature = temperature_opt,
        .shift_temperature = shift_temp_opt,
        .top_p = top_p_opt,
        .cfg_gamma = cfg_gamma_opt,
        .mog_cfg_gamma = mog_cfg_gamma_opt,
    };

    req.head.keep_alive = false;
    const resp_101 = "HTTP/1.1 101 Switching Protocols\r\nUpgrade: neutrino-tts-stream\r\nConnection: Upgrade\r\n\r\n";
    if (!writeAllFd(stream_fd, resp_101)) return;

    var feed: audio.TextStreamFeed = .{ .gpa = gpa, .io = io };
    defer feed.deinit();
    var cancel_flag: std.atomic.Value(bool) = .init(false);

    const ReaderCtx = struct {
        gpa: Allocator,
        fd: std.posix.fd_t,
        feed: *audio.TextStreamFeed,
        cancel: *std.atomic.Value(bool),

        fn run(rctx: *@This()) void {
            var hdr: [9]u8 = undefined;
            while (!rctx.cancel.load(.acquire)) {
                if (!readExactFd(rctx.fd, &hdr)) {
                    rctx.cancel.store(true, .release);
                    rctx.feed.abort();
                    return;
                }
                const tag = hdr[0];
                const len = std.mem.readInt(u32, hdr[1..5], .little);
                const src_end = std.mem.readInt(u32, hdr[5..9], .little);
                if (tag == 0x02) {
                    rctx.feed.finish();
                    return;
                }
                if (tag != 0x01 or len > (1 << 20)) {
                    rctx.cancel.store(true, .release);
                    rctx.feed.abort();
                    return;
                }
                if (len == 0) continue;
                const buf = rctx.gpa.alloc(u8, len) catch {
                    rctx.cancel.store(true, .release);
                    rctx.feed.abort();
                    return;
                };
                defer rctx.gpa.free(buf);
                if (!readExactFd(rctx.fd, buf)) {
                    rctx.cancel.store(true, .release);
                    rctx.feed.abort();
                    return;
                }
                rctx.feed.push(buf, src_end) catch {
                    rctx.cancel.store(true, .release);
                    rctx.feed.abort();
                    return;
                };
            }
        }
    };

    var rctx: ReaderCtx = .{
        .gpa = gpa,
        .fd = stream_fd,
        .feed = &feed,
        .cancel = &cancel_flag,
    };
    const reader_thread = std.Thread.spawn(.{}, ReaderCtx.run, .{&rctx}) catch {
        var ehdr: [9]u8 = undefined;
        ehdr[0] = 0x12;
        std.mem.writeInt(u32, ehdr[1..5], 0, .little);
        std.mem.writeInt(u32, ehdr[5..9], 0, .little);
        _ = writeAllFd(stream_fd, &ehdr);
        return;
    };
    defer {
        cancel_flag.store(true, .release);
        feed.abort();
        if (comptime builtin.os.tag == .linux) {
            _ = std.os.linux.shutdown(stream_fd, std.posix.SHUT.RD);
        }
        reader_thread.join();
    }

    const AlignedSinkCtx = struct {
        gpa: Allocator,
        fd: std.posix.fd_t,
        cancel: *std.atomic.Value(bool),
        last_spoken: u32 = 0,
        enc: Pcm16WireEncoder = .{},
        scratch: std.ArrayList(u8) = .empty,

        fn onChunk(raw_ctx: *anyopaque, samples: []const f32, _: u32, spoken_src_end: u32) audio.BackendError!void {
            const self: *@This() = @ptrCast(@alignCast(raw_ctx));
            self.last_spoken = spoken_src_end;
            const pcm_bytes: usize = samples.len * 2;
            self.scratch.clearRetainingCapacity();
            self.scratch.ensureTotalCapacity(self.gpa, 9 + pcm_bytes) catch return error.OutOfMemory;
            var hdr: [9]u8 = undefined;
            hdr[0] = 0x10;
            std.mem.writeInt(u32, hdr[1..5], @intCast(pcm_bytes), .little);
            std.mem.writeInt(u32, hdr[5..9], spoken_src_end, .little);
            self.scratch.appendSliceAssumeCapacity(&hdr);
            self.enc.encodeIntoAssumeCapacity(samples, &self.scratch);
            if (!writeAllFd(self.fd, self.scratch.items)) {
                self.cancel.store(true, .release);
                return error.Aborted;
            }
        }
    };

    var sctx: AlignedSinkCtx = .{ .gpa = gpa, .fd = stream_fd, .cancel = &cancel_flag };
    defer sctx.scratch.deinit(gpa);

    tts.synthesizeStream(
        gpa,
        stream_opts,
        &feed,
        .{ .ctx = &sctx, .onChunk = AlignedSinkCtx.onChunk },
        &cancel_flag,
    ) catch |err| {
        if (err != error.Aborted) {
            var ehdr: [9]u8 = undefined;
            ehdr[0] = 0x12;
            std.mem.writeInt(u32, ehdr[1..5], 0, .little);
            std.mem.writeInt(u32, ehdr[5..9], sctx.last_spoken, .little);
            _ = writeAllFd(stream_fd, &ehdr);
        }
        return;
    };

    var tail_bytes: [Pcm16WireEncoder.fade_out_samples * 2]u8 = undefined;
    const tail = sctx.enc.encodeTailRamp(&tail_bytes);
    if (tail.len > 0) {
        var thdr: [9]u8 = undefined;
        thdr[0] = 0x10;
        std.mem.writeInt(u32, thdr[1..5], @intCast(tail.len), .little);
        std.mem.writeInt(u32, thdr[5..9], sctx.last_spoken, .little);
        if (writeAllFd(stream_fd, &thdr)) {
            _ = writeAllFd(stream_fd, tail);
        }
    }

    var done_hdr: [9]u8 = undefined;
    done_hdr[0] = 0x11;
    std.mem.writeInt(u32, done_hdr[1..5], 0, .little);
    std.mem.writeInt(u32, done_hdr[5..9], sctx.last_spoken, .little);
    _ = writeAllFd(stream_fd, &done_hdr);
}

/// Click-free float32 -> s16le PCM wire encoder (`#109`):
/// applies a 5 ms linear fade-in (`120` samples @ 24 kHz), soft-knee limiter
/// above `0.92` (`tanh` shoulder avoiding harsh digital clipping), and an optional
/// zero-latency 5 ms trailing ramp-to-zero on clean end-of-stream.
pub const Pcm16WireEncoder = struct {
    /// Leading linear fade-in ramp length (`5 ms` @ `24 kHz`).
    pub const fade_in_samples: usize = 120;
    /// Trailing linear fade-out ramp length (`5 ms` @ `24 kHz`).
    pub const fade_out_samples: usize = 120;
    /// Soft-knee amplitude threshold above which `tanh` saturation engages.
    pub const soft_knee: f32 = 0.92;

    samples_emitted: usize = 0,
    last_sample: f32 = 0.0,

    /// Soft-limits `x` smoothly into `(-1.0, 1.0)` above `soft_knee`.
    pub fn softLimit(x: f32) f32 {
        const ax = @abs(x);
        if (ax <= soft_knee) return x;
        const head: f32 = 1.0 - soft_knee;
        const excess = (ax - soft_knee) / head;
        const shaped = soft_knee + head * std.math.tanh(excess);
        return if (x < 0.0) -shaped else shaped;
    }

    /// Encodes `samples` into `dst` (caller must have ensured `2 * samples.len` capacity).
    pub fn encodeIntoAssumeCapacity(self: *Pcm16WireEncoder, samples: []const f32, dst: *std.ArrayList(u8)) void {
        for (samples) |raw| {
            var v = softLimit(raw);
            if (self.samples_emitted < fade_in_samples) {
                const gain = @as(f32, @floatFromInt(self.samples_emitted)) / @as(f32, @floatFromInt(fade_in_samples));
                v *= gain;
            }
            self.samples_emitted += 1;
            self.last_sample = v;
            const scaled: i32 = @intFromFloat(@round(std.math.clamp(v, -1.0, 1.0) * 32767.0));
            const pcm: i16 = @intCast(std.math.clamp(scaled, -32768, 32767));
            var le: [2]u8 = undefined;
            std.mem.writeInt(i16, &le, pcm, .little);
            dst.appendSliceAssumeCapacity(&le);
        }
    }

    /// Encodes a 5 ms ramp down to zero if the stream ended on a non-silent sample.
    pub fn encodeTailRamp(self: *const Pcm16WireEncoder, out: *[fade_out_samples * 2]u8) []const u8 {
        if (self.samples_emitted == 0 or @abs(self.last_sample) < 0.002) return &.{};
        for (0..fade_out_samples) |i| {
            const frac = 1.0 - @as(f32, @floatFromInt(i + 1)) / @as(f32, @floatFromInt(fade_out_samples));
            const v = self.last_sample * frac;
            const scaled: i32 = @intFromFloat(@round(std.math.clamp(v, -1.0, 1.0) * 32767.0));
            const pcm: i16 = @intCast(std.math.clamp(scaled, -32768, 32767));
            std.mem.writeInt(i16, out[i * 2 ..][0..2], pcm, .little);
        }
        return out[0..];
    }
};

fn parseOptionalQueryFloat(query: []const u8, key: []const u8, min_v: f32, max_v: f32) error{InvalidQueryFloat}!?f32 {
    const raw = queryParam(query, key) orelse return null;
    const val = std.fmt.parseFloat(f32, raw) catch return error.InvalidQueryFloat;
    if (val < min_v or val > max_v) return error.InvalidQueryFloat;
    return val;
}

fn queryParam(query: []const u8, key: []const u8) ?[]const u8 {
    if (query.len == 0) return null;
    var it = std.mem.splitScalar(u8, query, '&');
    while (it.next()) |pair| {
        const eq = std.mem.findScalar(u8, pair, '=') orelse continue;
        if (std.mem.eql(u8, pair[0..eq], key)) return pair[eq + 1 ..];
    }
    return null;
}

fn queryBool(query: []const u8, key: []const u8) bool {
    const val = queryParam(query, key) orelse return false;
    return std.mem.eql(u8, val, "true") or std.mem.eql(u8, val, "1");
}

/// Parses a `preset` identifier (`"mood"`, `"eou"`, `"barge_in"`).
pub fn parseDecidePreset(s: []const u8) ?audio.DecidePreset {
    if (std.mem.eql(u8, s, "mood")) return .mood;
    if (std.mem.eql(u8, s, "eou")) return .eou;
    if (std.mem.eql(u8, s, "barge_in")) return .barge_in;
    return null;
}

const ParsedDecideJson = struct {
    wav_bytes: []u8,
    preset: ?audio.DecidePreset = null,
    task: audio.DecideTask = .noul,
    question_id: []const u8 = "q1",
    question: []const u8 = "",
    criteria_json: []u8,
    labels: std.ArrayList([]const u8) = .empty,

    fn deinit(self: *ParsedDecideJson, gpa: Allocator) void {
        gpa.free(self.wav_bytes);
        gpa.free(self.criteria_json);
        self.labels.deinit(gpa);
        self.* = undefined;
    }
};

fn parseDecideJsonRequest(gpa: Allocator, root: std.json.Value) error{ InvalidDecideRequest, OutOfMemory }!ParsedDecideJson {
    if (root != .object) return error.InvalidDecideRequest;
    const obj = root.object;

    const b64_val = obj.get("audio_b64") orelse return error.InvalidDecideRequest;
    if (b64_val != .string or b64_val.string.len == 0) return error.InvalidDecideRequest;
    var b64_raw = b64_val.string;
    if (std.mem.find(u8, b64_raw, ",")) |comma| {
        if (std.mem.startsWith(u8, b64_raw, "data:")) b64_raw = b64_raw[comma + 1 ..];
    }
    const decoded_len = std.base64.standard.Decoder.calcSizeForSlice(b64_raw) catch return error.InvalidDecideRequest;
    const wav_bytes = try gpa.alloc(u8, decoded_len);
    errdefer gpa.free(wav_bytes);
    std.base64.standard.Decoder.decode(wav_bytes, b64_raw) catch return error.InvalidDecideRequest;

    if (obj.get("preset")) |pv| {
        if (pv != .string) return error.InvalidDecideRequest;
        const preset = parseDecidePreset(pv.string) orelse return error.InvalidDecideRequest;
        return .{
            .wav_bytes = wav_bytes,
            .preset = preset,
            .criteria_json = try gpa.dupe(u8, ""),
        };
    }

    const task_val = obj.get("task") orelse return error.InvalidDecideRequest;
    if (task_val != .string) return error.InvalidDecideRequest;
    const task: audio.DecideTask = if (std.mem.eql(u8, task_val.string, "choice"))
        .choice
    else if (std.mem.eql(u8, task_val.string, "noul"))
        .noul
    else if (std.mem.eql(u8, task_val.string, "score"))
        .score
    else
        return error.InvalidDecideRequest;

    const q_val = obj.get("question") orelse return error.InvalidDecideRequest;
    if (q_val != .string or q_val.string.len == 0) return error.InvalidDecideRequest;
    const qid: []const u8 = if (obj.get("question_id")) |v|
        (if (v == .string and v.string.len > 0) v.string else "q1")
    else
        "q1";

    var labels: std.ArrayList([]const u8) = .empty;
    errdefer labels.deinit(gpa);
    var crit_buf: std.ArrayList(u8) = .empty;
    errdefer crit_buf.deinit(gpa);

    if (obj.get("criteria")) |cv| {
        switch (cv) {
            .object => |co| {
                try crit_buf.append(gpa, '{');
                var it = co.iterator();
                var idx: usize = 0;
                while (it.next()) |entry| : (idx += 1) {
                    if (entry.value_ptr.* != .string) return error.InvalidDecideRequest;
                    if (idx > 0) try crit_buf.append(gpa, ',');
                    try openai.appendJsonString(gpa, &crit_buf, entry.key_ptr.*);
                    try crit_buf.append(gpa, ':');
                    try openai.appendJsonString(gpa, &crit_buf, entry.value_ptr.string);
                    if (task != .noul) try labels.append(gpa, entry.key_ptr.*);
                }
                try crit_buf.append(gpa, '}');
            },
            .string => |cs| {
                if (task != .noul) return error.InvalidDecideRequest;
                try crit_buf.appendSlice(gpa, cs);
            },
            else => return error.InvalidDecideRequest,
        }
    } else if (task == .noul) {
        try crit_buf.appendSlice(gpa, "{\"true\":\"The proposition in the question is true.\",\"false\":\"The proposition in the question is false.\"}");
    } else {
        return error.InvalidDecideRequest;
    }

    if (task == .choice and (labels.items.len < 2 or labels.items.len > 64)) return error.InvalidDecideRequest;
    if (task == .score and (labels.items.len < 2 or labels.items.len > 10)) return error.InvalidDecideRequest;

    return .{
        .wav_bytes = wav_bytes,
        .preset = null,
        .task = task,
        .question_id = qid,
        .question = q_val.string,
        .criteria_json = try crit_buf.toOwnedSlice(gpa),
        .labels = labels,
    };
}

/// Formats a `/v1/audio/decide` JSON response.
pub fn formatDecideJson(
    gpa: Allocator,
    out: *std.ArrayList(u8),
    model_name: []const u8,
    preset: ?audio.DecidePreset,
    res: audio.DecideHttpResult,
) Allocator.Error!void {
    try out.appendSlice(gpa, "{\"model\":");
    try openai.appendJsonString(gpa, out, model_name);
    if (preset) |p| {
        try out.print(gpa, ",\"preset\":\"{s}\"", .{@tagName(p)});
    }
    if (res.choice.len > 0) {
        try out.appendSlice(gpa, ",\"choice\":");
        try openai.appendJsonString(gpa, out, res.choice);
    }
    if (res.coarse.len > 0) {
        try out.appendSlice(gpa, ",\"coarse\":");
        try openai.appendJsonString(gpa, out, res.coarse);
    }
    try out.print(gpa, ",\"probability\":{d:.6},\"noul_logit\":{d:.6},\"score\":{d:.6}", .{
        res.probability,
        res.noul_logit,
        res.score,
    });
    if (res.probabilities.len > 0) {
        try out.appendSlice(gpa, ",\"probabilities\":[");
        for (res.probabilities, 0..) |p, i| {
            if (i > 0) try out.append(gpa, ',');
            try out.print(gpa, "{d:.6}", .{p});
        }
        try out.append(gpa, ']');
    }
    try out.print(gpa, ",\"elapsed_ms\":{d:.2}}}\n", .{res.elapsed_ms});
}

fn readExactFd(fd: std.posix.fd_t, dst: []u8) bool {
    if (comptime builtin.os.tag != .linux) return false;
    var off: usize = 0;
    while (off < dst.len) {
        const rc = std.os.linux.read(fd, dst[off..].ptr, dst.len - off);
        const err = std.os.linux.errno(rc);
        if (err == .INTR) continue;
        if (err != .SUCCESS or rc == 0) return false;
        off += rc;
    }
    return true;
}

fn writeAllFd(fd: std.posix.fd_t, src: []const u8) bool {
    if (comptime builtin.os.tag != .linux) return false;
    var off: usize = 0;
    while (off < src.len) {
        const rc = std.os.linux.write(fd, src[off..].ptr, src.len - off);
        const err = std.os.linux.errno(rc);
        if (err == .INTR) continue;
        if (err != .SUCCESS or rc == 0) return false;
        off += rc;
    }
    return true;
}

/// Extracted fields from an OpenAI `/v1/audio/transcriptions` body.
pub const ParsedTranscription = struct {
    wav_bytes: []const u8,
    language: ?[]const u8 = null,
    clean_mode: bool = true,
    mood: bool = false,
};

/// Parses either a raw WAV payload or a `multipart/form-data` upload containing
/// a `file` part plus optional `language` and `mode` (`clean` / `verbatim`) parts.
pub fn parseTranscriptionBody(body: []const u8, content_type: []const u8) error{InvalidMultipart}!ParsedTranscription {
    if (body.len >= 4 and std.mem.eql(u8, body[0..4], "RIFF")) {
        return .{ .wav_bytes = body };
    }
    const boundary = extractBoundary(content_type) orelse return error.InvalidMultipart;

    var res: ParsedTranscription = .{ .wav_bytes = &.{} };
    var found_file = false;
    var pos: usize = 0;

    while (pos < body.len) {
        const dash_idx = findBoundary(body, pos, boundary) orelse break;
        pos = dash_idx + 2 + boundary.len;
        if (pos + 2 <= body.len and std.mem.eql(u8, body[pos .. pos + 2], "--")) break;
        if (pos + 2 <= body.len and std.mem.eql(u8, body[pos .. pos + 2], "\r\n")) {
            pos += 2;
        } else if (pos < body.len and body[pos] == '\n') {
            pos += 1;
        }

        const hdr_end = std.mem.find(u8, body[pos..], "\r\n\r\n") orelse break;
        const headers_slice = body[pos .. pos + hdr_end];
        const data_start = pos + hdr_end + 4;
        const next_b = findBoundary(body, data_start, boundary) orelse body.len;
        var data_end = next_b;
        if (data_end >= data_start + 2 and std.mem.eql(u8, body[data_end - 2 .. data_end], "\r\n")) {
            data_end -= 2;
        } else if (data_end > data_start and body[data_end - 1] == '\n') {
            data_end -= 1;
        }
        const part_data = body[data_start..data_end];
        pos = next_b;

        if (headerHasFieldName(headers_slice, "file")) {
            res.wav_bytes = part_data;
            found_file = true;
        } else if (headerHasFieldName(headers_slice, "language")) {
            const trimmed = std.mem.trim(u8, part_data, " \t\r\n");
            if (trimmed.len > 0) res.language = trimmed;
        } else if (headerHasFieldName(headers_slice, "mode")) {
            const trimmed = std.mem.trim(u8, part_data, " \t\r\n");
            if (std.mem.eql(u8, trimmed, "verbatim")) res.clean_mode = false;
        } else if (headerHasFieldName(headers_slice, "mood")) {
            const trimmed = std.mem.trim(u8, part_data, " \t\r\n");
            if (std.mem.eql(u8, trimmed, "true") or std.mem.eql(u8, trimmed, "1")) res.mood = true;
        }
    }

    if (!found_file or res.wav_bytes.len == 0) return error.InvalidMultipart;
    return res;
}

/// Parses an OpenAI `POST /v1/audio/speech` JSON payload into `audio.SpeechRequest`.
pub fn parseSpeechRequest(root: std.json.Value) error{InvalidSpeechRequest}!audio.SpeechRequest {
    if (root != .object) return error.InvalidSpeechRequest;
    const obj = root.object;
    const input_val = obj.get("input") orelse return error.InvalidSpeechRequest;
    if (input_val != .string or std.mem.trim(u8, input_val.string, " \t\r\n").len == 0) {
        return error.InvalidSpeechRequest;
    }

    var req: audio.SpeechRequest = .{ .input = input_val.string };
    if (obj.get("voice")) |v| {
        if (v == .string and v.string.len > 0) req.voice = v.string;
    }
    if (obj.get("style")) |v| {
        if (v != .string) return error.InvalidSpeechRequest;
        if (v.string.len > 0) {
            if (audio.VoiceStyle.parse(v.string) == null) return error.InvalidSpeechRequest;
            req.style = v.string;
        }
    }
    if (obj.get("language")) |v| {
        if (v == .string and v.string.len > 0) req.language = v.string;
    }
    if (obj.get("speed")) |v| {
        const sp: f32 = switch (v) {
            .float => @floatCast(v.float),
            .integer => @floatFromInt(v.integer),
            else => return error.InvalidSpeechRequest,
        };
        if (sp <= 0.0 or sp > 4.0) return error.InvalidSpeechRequest;
        req.speed = sp;
    }
    if (obj.get("speaking_rate")) |v| {
        const sr: f32 = switch (v) {
            .float => @floatCast(v.float),
            .integer => @floatFromInt(v.integer),
            else => return error.InvalidSpeechRequest,
        };
        if (sr < 2.0 or sr > 6.0) return error.InvalidSpeechRequest;
        req.speaking_rate = sr;
    }
    if (obj.get("temperature")) |v| {
        const t: f32 = switch (v) {
            .float => @floatCast(v.float),
            .integer => @floatFromInt(v.integer),
            else => return error.InvalidSpeechRequest,
        };
        if (t < 0.0 or t > 2.0) return error.InvalidSpeechRequest;
        req.temperature = t;
    }
    if (obj.get("shift_temperature")) |v| {
        const st: f32 = switch (v) {
            .float => @floatCast(v.float),
            .integer => @floatFromInt(v.integer),
            else => return error.InvalidSpeechRequest,
        };
        if (st < 0.0 or st > 2.0) return error.InvalidSpeechRequest;
        req.shift_temperature = st;
    }
    if (obj.get("top_p")) |v| {
        const tp: f32 = switch (v) {
            .float => @floatCast(v.float),
            .integer => @floatFromInt(v.integer),
            else => return error.InvalidSpeechRequest,
        };
        if (tp <= 0.0 or tp > 1.0) return error.InvalidSpeechRequest;
        req.top_p = tp;
    }
    if (obj.get("cfg_gamma")) |v| {
        const cg: f32 = switch (v) {
            .float => @floatCast(v.float),
            .integer => @floatFromInt(v.integer),
            else => return error.InvalidSpeechRequest,
        };
        if (cg < 0.5 or cg > 6.0) return error.InvalidSpeechRequest;
        req.cfg_gamma = cg;
    }
    if (obj.get("mog_cfg_gamma")) |v| {
        const mcg: f32 = switch (v) {
            .float => @floatCast(v.float),
            .integer => @floatFromInt(v.integer),
            else => return error.InvalidSpeechRequest,
        };
        if (mcg < 0.5 or mcg > 6.0) return error.InvalidSpeechRequest;
        req.mog_cfg_gamma = mcg;
    }
    if (obj.get("response_format")) |v| {
        if (v != .string) return error.InvalidSpeechRequest;
        if (std.mem.eql(u8, v.string, "pcm")) {
            req.response_format = .pcm;
        } else if (std.mem.eql(u8, v.string, "wav")) {
            req.response_format = .wav;
        } else {
            return error.InvalidSpeechRequest;
        }
    }
    return req;
}

/// Formats an OpenAI-compatible transcription JSON response (with optional Jev mood tag).
pub fn formatTranscriptionJson(
    gpa: Allocator,
    out: *std.ArrayList(u8),
    text: []const u8,
    language: []const u8,
    elapsed_ms: f64,
    mood: ?audio.MoodResult,
) Allocator.Error!void {
    try out.appendSlice(gpa, "{\"text\":");
    try openai.appendJsonString(gpa, out, text);
    if (language.len > 0) {
        try out.appendSlice(gpa, ",\"language\":");
        try openai.appendJsonString(gpa, out, language);
    }
    if (mood) |m| {
        try out.appendSlice(gpa, ",\"mood\":{\"label\":");
        try openai.appendJsonString(gpa, out, m.label);
        try out.appendSlice(gpa, ",\"coarse\":");
        try openai.appendJsonString(gpa, out, m.coarse);
        try out.print(gpa, ",\"confidence\":{d:.4},\"elapsed_ms\":{d:.2}}}", .{ m.confidence, m.elapsed_ms });
    }
    try out.print(gpa, ",\"elapsed_ms\":{d:.2}}}\n", .{elapsed_ms});
}

fn extractBoundary(content_type: []const u8) ?[]const u8 {
    const key = "boundary=";
    const idx = std.mem.find(u8, content_type, key) orelse return null;
    var rest = content_type[idx + key.len ..];
    if (std.mem.findScalar(u8, rest, ';')) |semi| rest = rest[0..semi];
    rest = std.mem.trim(u8, rest, " \t\"");
    return if (rest.len > 0) rest else null;
}

fn findBoundary(buf: []const u8, from: usize, boundary: []const u8) ?usize {
    var i = from;
    while (i + 2 + boundary.len <= buf.len) {
        if (buf[i] == '-' and buf[i + 1] == '-' and std.mem.eql(u8, buf[i + 2 .. i + 2 + boundary.len], boundary)) {
            return i;
        }
        i += 1;
    }
    return null;
}

fn headerHasFieldName(headers: []const u8, field: []const u8) bool {
    var needle_buf: [64]u8 = undefined;
    const needle = std.mem.print(&needle_buf, "name=\"{s}\"", .{field}) catch return false;
    return std.mem.find(u8, headers, needle) != null;
}

test "parseTranscriptionBody extracts multipart file, language, and verbatim mode" {
    const body =
        "--BOUND123\r\n" ++
        "Content-Disposition: form-data; name=\"language\"\r\n\r\n" ++
        "fr\r\n" ++
        "--BOUND123\r\n" ++
        "Content-Disposition: form-data; name=\"mode\"\r\n\r\n" ++
        "verbatim\r\n" ++
        "--BOUND123\r\n" ++
        "Content-Disposition: form-data; name=\"file\"; filename=\"clip.wav\"\r\n" ++
        "Content-Type: audio/wav\r\n\r\n" ++
        "RIFFdummywavpayload\r\n" ++
        "--BOUND123--\r\n";

    const parsed = try parseTranscriptionBody(body, "multipart/form-data; boundary=BOUND123");
    try std.testing.expectEqualStrings("RIFFdummywavpayload", parsed.wav_bytes);
    try std.testing.expectEqualStrings("fr", parsed.language.?);
    try std.testing.expect(!parsed.clean_mode);
}

test "parseSpeechRequest validates OpenAI fields and defaults" {
    const gpa = std.testing.allocator;
    var p = try std.json.parseFromSlice(
        std.json.Value,
        gpa,
        "{\"model\":\"voxtream3\",\"input\":\"Bonjour !\",\"voice\":\"amy\",\"response_format\":\"wav\",\"speed\":1.25,\"language\":\"fr\",\"temperature\":0.65,\"top_p\":0.8,\"cfg_gamma\":1.8,\"mog_cfg_gamma\":1.9}",
        .{},
    );
    defer p.deinit();
    const req = try parseSpeechRequest(p.value);
    try std.testing.expectEqualStrings("Bonjour !", req.input);
    try std.testing.expectEqualStrings("amy", req.voice);
    try std.testing.expectEqual(audio.OutputFormat.wav, req.response_format);
    try std.testing.expectApproxEqAbs(@as(f32, 1.25), req.speed, 1e-6);
    try std.testing.expectEqualStrings("fr", req.language.?);
    try std.testing.expectApproxEqAbs(@as(f32, 0.65), req.temperature.?, 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 0.8), req.top_p.?, 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 1.8), req.cfg_gamma.?, 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 1.9), req.mog_cfg_gamma.?, 1e-6);

    var bad = try std.json.parseFromSlice(std.json.Value, gpa, "{\"input\":\"   \"}", .{});
    defer bad.deinit();
    try std.testing.expectError(error.InvalidSpeechRequest, parseSpeechRequest(bad.value));

    var styled = try std.json.parseFromSlice(
        std.json.Value,
        gpa,
        "{\"input\":\"Salut\",\"voice\":\"larafale\",\"style\":\"warm\",\"speaking_rate\":3.9}",
        .{},
    );
    defer styled.deinit();
    const sreq = try parseSpeechRequest(styled.value);
    try std.testing.expectEqualStrings("warm", sreq.style.?);
    try std.testing.expectApproxEqAbs(@as(f32, 3.9), sreq.speaking_rate.?, 1e-6);

    var bad_style = try std.json.parseFromSlice(std.json.Value, gpa, "{\"input\":\"Hi\",\"style\":\"angry\"}", .{});
    defer bad_style.deinit();
    try std.testing.expectError(error.InvalidSpeechRequest, parseSpeechRequest(bad_style.value));

    var bad_rate = try std.json.parseFromSlice(std.json.Value, gpa, "{\"input\":\"Hi\",\"speaking_rate\":9.5}", .{});
    defer bad_rate.deinit();
    try std.testing.expectError(error.InvalidSpeechRequest, parseSpeechRequest(bad_rate.value));
}

test "formatTranscriptionJson emits valid escaped JSON with optional mood" {
    const gpa = std.testing.allocator;
    var out: std.ArrayList(u8) = .empty;
    defer out.deinit(gpa);
    try formatTranscriptionJson(gpa, &out, "Bonjour \"Neutrino\" !", "fr", 182.4, .{
        .label = @constCast("neutral"),
        .coarse = @constCast("neutral"),
        .confidence = 0.9941,
        .elapsed_ms = 14.2,
    });
    var parsed = try std.json.parseFromSlice(std.json.Value, gpa, out.items, .{});
    defer parsed.deinit();
    try std.testing.expectEqualStrings("Bonjour \"Neutrino\" !", parsed.value.object.get("text").?.string);
    try std.testing.expectEqualStrings("fr", parsed.value.object.get("language").?.string);
    const mood_obj = parsed.value.object.get("mood").?.object;
    try std.testing.expectEqualStrings("neutral", mood_obj.get("label").?.string);
    try std.testing.expectEqualStrings("neutral", mood_obj.get("coarse").?.string);
}

test "parseDecideJsonRequest and formatDecideJson handle presets and custom choice" {
    const gpa = std.testing.allocator;
    var p = try std.json.parseFromSlice(
        std.json.Value,
        gpa,
        "{\"audio_b64\":\"UklGRg==\",\"task\":\"choice\",\"question_id\":\"emo\",\"question\":\"Mood?\",\"criteria\":{\"joy\":\"joy\",\"neutral\":\"neutral\"}}",
        .{},
    );
    defer p.deinit();
    var req = try parseDecideJsonRequest(gpa, p.value);
    defer req.deinit(gpa);
    try std.testing.expectEqualStrings("RIFF", req.wav_bytes);
    try std.testing.expectEqual(audio.DecideTask.choice, req.task);
    try std.testing.expectEqual(@as(usize, 2), req.labels.items.len);
    try std.testing.expectEqualStrings("joy", req.labels.items[0]);
    try std.testing.expectEqualStrings("{\"joy\":\"joy\",\"neutral\":\"neutral\"}", req.criteria_json);

    var out: std.ArrayList(u8) = .empty;
    defer out.deinit(gpa);
    const probs = [_]f32{ 0.1, 0.9 };
    try formatDecideJson(gpa, &out, "qwen-audio-3.1-jev-tiny", .mood, .{
        .choice = @constCast("neutral"),
        .coarse = @constCast("neutral"),
        .probability = 0.9,
        .probabilities = @constCast(&probs),
        .elapsed_ms = 12.5,
    });
    var parsed = try std.json.parseFromSlice(std.json.Value, gpa, out.items, .{});
    defer parsed.deinit();
    try std.testing.expectEqualStrings("mood", parsed.value.object.get("preset").?.string);
    try std.testing.expectEqualStrings("neutral", parsed.value.object.get("choice").?.string);
}

test "Pcm16WireEncoder applies 5ms fade-in, soft knee limiter, and click-free tail ramp" {
    const gpa = std.testing.allocator;
    var enc: Pcm16WireEncoder = .{};
    var buf: std.ArrayList(u8) = .empty;
    defer buf.deinit(gpa);

    var in_pcm: [240]f32 = @splat(0.5);
    in_pcm[200] = 1.0; // above soft knee (0.92): 0.92 + 0.08 * tanh(1.0) ~= 0.9809 -> ~32142
    in_pcm[201] = 1.4; // further above knee: stays <= 32767 and >= s200
    try buf.ensureTotalCapacity(gpa, in_pcm.len * 2);
    enc.encodeIntoAssumeCapacity(&in_pcm, &buf);

    // Sample 0 starts at 0 (fade-in), sample 120 reaches full 0.5 amplitude.
    const s0 = std.mem.readInt(i16, buf.items[0..2], .little);
    const s120 = std.mem.readInt(i16, buf.items[240..242], .little);
    const s200 = std.mem.readInt(i16, buf.items[400..402], .little);
    const s201 = std.mem.readInt(i16, buf.items[402..404], .little);
    try std.testing.expectEqual(@as(i16, 0), s0);
    try std.testing.expect(s120 >= 16_300 and s120 <= 16_450);
    try std.testing.expect(s200 > 31_000 and s200 < 32_500);
    try std.testing.expect(s201 >= s200 and s201 <= 32_767);

    // Tail ramp decays cleanly to 0 when ending on non-zero amplitude.
    var tail_buf: [Pcm16WireEncoder.fade_out_samples * 2]u8 = undefined;
    const tail = enc.encodeTailRamp(&tail_buf);
    try std.testing.expectEqual(tail_buf.len, tail.len);
    const tail_end = std.mem.readInt(i16, tail[tail.len - 2 ..][0..2], .little);
    try std.testing.expectEqual(@as(i16, 0), tail_end);
}
