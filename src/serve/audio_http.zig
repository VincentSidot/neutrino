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
const builtin = @import("builtin");
const audio = @import("audio");
const openai = @import("openai.zig");
const Allocator = std.mem.Allocator;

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
};

const json_headers = [_]std.http.Header{
    .{ .name = "content-type", .value = "application/json" },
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
        try handleTranscriptions(gpa, ctx, req);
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

    var out: std.ArrayList(u8) = .empty;
    defer out.deinit(gpa);
    std.debug.print("[stt] elapsed={d:.1}ms lang={s} text_bytes={d}\n", .{ result.elapsed_ms, result.language, result.text.len });
    try formatTranscriptionJson(gpa, &out, result.text, result.language, result.elapsed_ms);
    try req.respond(out.items, .{ .status = .ok, .extra_headers = &json_headers });
    _ = &parsed;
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
            scratch: std.ArrayList(u8) = .empty,

            fn onChunk(raw_ctx: *anyopaque, samples: []const f32, _: u32) audio.BackendError!void {
                const self: *@This() = @ptrCast(@alignCast(raw_ctx));
                self.scratch.clearRetainingCapacity();
                self.scratch.ensureTotalCapacity(self.gpa, samples.len * 2) catch return error.OutOfMemory;
                for (samples) |s| {
                    const clamped = std.math.clamp(s, -1.0, 1.0);
                    const scaled: i32 = @intFromFloat(@round(clamped * 32767.0));
                    const pcm: i16 = @intCast(std.math.clamp(scaled, -32768, 32767));
                    var le: [2]u8 = undefined;
                    std.mem.writeInt(i16, &le, pcm, .little);
                    self.scratch.appendSliceAssumeCapacity(&le);
                }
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
            std.log.warn("audio warm invalid JSON body ignored: {t}", .{err});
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

    const voice = queryParam(query, "voice") orelse "default";
    const lang = queryParam(query, "lang") orelse queryParam(query, "language");
    const speed: f32 = if (queryParam(query, "speed")) |sp|
        std.math.clamp(std.fmt.parseFloat(f32, sp) catch 1.0, 0.25, 4.0)
    else
        1.0;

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
            for (samples) |s| {
                const clamped = std.math.clamp(s, -1.0, 1.0);
                const scaled: i32 = @intFromFloat(@round(clamped * 32767.0));
                const pcm: i16 = @intCast(std.math.clamp(scaled, -32768, 32767));
                var le: [2]u8 = undefined;
                std.mem.writeInt(i16, &le, pcm, .little);
                self.scratch.appendSliceAssumeCapacity(&le);
            }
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
        voice,
        lang,
        speed,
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

    var done_hdr: [9]u8 = undefined;
    done_hdr[0] = 0x11;
    std.mem.writeInt(u32, done_hdr[1..5], 0, .little);
    std.mem.writeInt(u32, done_hdr[5..9], sctx.last_spoken, .little);
    _ = writeAllFd(stream_fd, &done_hdr);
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
    if (obj.get("temperature")) |v| {
        const t: f32 = switch (v) {
            .float => @floatCast(v.float),
            .integer => @floatFromInt(v.integer),
            else => return error.InvalidSpeechRequest,
        };
        if (t < 0.0 or t > 2.0) return error.InvalidSpeechRequest;
        req.temperature = t;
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

/// Formats an OpenAI-compatible transcription JSON response.
pub fn formatTranscriptionJson(
    gpa: Allocator,
    out: *std.ArrayList(u8),
    text: []const u8,
    language: []const u8,
    elapsed_ms: f64,
) Allocator.Error!void {
    try out.appendSlice(gpa, "{\"text\":");
    try openai.appendJsonString(gpa, out, text);
    if (language.len > 0) {
        try out.appendSlice(gpa, ",\"language\":");
        try openai.appendJsonString(gpa, out, language);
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

fn findHeaderValue(req: *std.http.Server.Request, name: []const u8) ?[]const u8 {
    var it = req.iterateHeaders();
    while (it.next()) |h| {
        if (std.ascii.eqlIgnoreCase(h.name, name)) return h.value;
    }
    return null;
}

fn readBodyLimited(
    gpa: Allocator,
    req: *std.http.Server.Request,
    max_bytes: usize,
) (std.http.Server.Request.ExpectContinueError || Allocator.Error || std.Io.Reader.LimitedAllocError)!?[]u8 {
    var transfer_buf: [4096]u8 = undefined;
    const reader = try req.readerExpectContinue(&transfer_buf);
    return reader.allocRemaining(gpa, .limited(max_bytes)) catch |err| switch (err) {
        error.StreamTooLong => return null,
        else => return err,
    };
}

fn respondJsonError(
    gpa: Allocator,
    req: *std.http.Server.Request,
    status: std.http.Status,
    message: []const u8,
) (Allocator.Error || std.http.Server.Request.ExpectContinueError)!void {
    var out: std.ArrayList(u8) = .empty;
    defer out.deinit(gpa);
    try out.appendSlice(gpa, "{\"error\":{\"message\":");
    try openai.appendJsonString(gpa, &out, message);
    try out.appendSlice(gpa, ",\"type\":\"invalid_request_error\"}}\n");
    try req.respond(out.items, .{ .status = status, .extra_headers = &json_headers });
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
}

test "formatTranscriptionJson emits valid escaped JSON" {
    const gpa = std.testing.allocator;
    var out: std.ArrayList(u8) = .empty;
    defer out.deinit(gpa);
    try formatTranscriptionJson(gpa, &out, "Bonjour \"Neutrino\" !", "fr", 182.4);
    var parsed = try std.json.parseFromSlice(std.json.Value, gpa, out.items, .{});
    defer parsed.deinit();
    try std.testing.expectEqualStrings("Bonjour \"Neutrino\" !", parsed.value.object.get("text").?.string);
    try std.testing.expectEqualStrings("fr", parsed.value.object.get("language").?.string);
}
