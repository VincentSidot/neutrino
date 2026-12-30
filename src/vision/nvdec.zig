//! Hardware NVDEC video decoding via dynamic `libnvcuvid.so.1` bindings (`#82`).
//!
//! Decodes incoming H.264, HEVC, MJPEG, VP9, or AV1 live video streams directly
//! onto GA102's dedicated fixed-function NVDEC silicon into GPU-resident NV12
//! surfaces with **0% SM/Tensor-Core contention** and zero PCIe raw-frame upload.
//!
//! Loaded dynamically via `std.DynLib` with zero hard link-time dependency, and
//! guarantees **0 MiB VRAM at rest** once `deinit()` is called.

const std = @import("std");
const log = std.log.scoped(.vision_nvdec);
const cuda = @import("cuda");

const Allocator = std.mem.Allocator;
const DevicePtr = cuda.DevicePtr;
const ResourceHook = cuda.transfer.ResourceHook;

/// Maximum number of decoded pictures queued between parser delivery and `mapNextFrame`.
pub const max_display_queue: usize = 16;

/// Errors returned by NVDEC library probing, session creation, parsing, and mapping.
pub const Error = error{
    OutOfMemory,
    LibraryNotFound,
    SymbolMissing,
    InvalidConfig,
    VramLimitExceeded,
    DecoderNotReady,
    SequenceCallbackFailed,
    DecodeCallbackFailed,
    DisplayQueueOverflow,
} || cuda.Error;

/// `cudaVideoCodec` enum from `cuviddec.h`.
pub const VideoCodec = enum(c_int) {
    mpeg1 = 0,
    mpeg2 = 1,
    mpeg4 = 2,
    vc1 = 3,
    h264 = 4,
    jpeg = 5,
    h264_svc = 6,
    h264_mvc = 7,
    hevc = 8,
    vp8 = 9,
    vp9 = 10,
    av1 = 11,
};

/// `cudaVideoChromaFormat` enum from `cuviddec.h`.
pub const VideoChromaFormat = enum(c_int) {
    monochrome = 0,
    yuv420 = 1,
    yuv422 = 2,
    yuv444 = 3,
};

/// `cudaVideoSurfaceFormat` enum from `cuviddec.h`.
pub const VideoSurfaceFormat = enum(c_int) {
    nv12 = 0,
    p016 = 1,
    yuv444 = 2,
    yuv444_16bit = 3,
    nv16 = 4,
    p216 = 5,
};

/// `cudaVideoDeinterlaceMode` enum from `cuviddec.h`.
pub const VideoDeinterlaceMode = enum(c_int) {
    weave = 0,
    bob = 1,
    adaptive = 2,
};

/// `cudaVideoCreateFlags` bit values from `cuviddec.h`.
pub const create_flag_default: c_ulong = 0x00;
/// Prefer dedicated NVDEC video engine silicon (`cudaVideoCreate_PreferCUVID`).
pub const create_flag_prefer_cuvid: c_ulong = 0x04;

/// `CUvideopacketflags` bits for `SourceDataPacket.flags`.
pub const pkt_end_of_stream: c_ulong = 0x01;
/// Presentation timestamp in `SourceDataPacket.timestamp` is valid.
pub const pkt_timestamp: c_ulong = 0x02;
/// Signal a bitstream discontinuity.
pub const pkt_discontinuity: c_ulong = 0x04;
/// Packet contains exactly one complete frame or field.
pub const pkt_end_of_picture: c_ulong = 0x08;

/// Opaque `CUvideoparser` handle.
pub const VideoParser = *opaque {};
/// Opaque `CUvideodecoder` handle.
pub const VideoDecoder = *opaque {};
/// Opaque `CUvideoctxlock` handle.
pub const CtxLock = *opaque {};
/// Opaque `CUVIDPICPARAMS` pointer forwarded directly from parser to `cuvidDecodePicture`.
pub const PicParams = opaque {};

/// 16-bit display/target rectangle used inside `DecodeCreateInfo`.
pub const Rect16 = extern struct {
    left: i16 = 0,
    top: i16 = 0,
    right: i16 = 0,
    bottom: i16 = 0,
};

/// 32-bit display rectangle used inside `VideoFormat`.
pub const Rect32 = extern struct {
    left: c_int = 0,
    top: c_int = 0,
    right: c_int = 0,
    bottom: c_int = 0,
};

/// Rational frame rate reported in `VideoFormat`.
pub const FrameRate = extern struct {
    numerator: c_uint = 0,
    denominator: c_uint = 0,
};

/// Display aspect ratio reported in `VideoFormat`.
pub const AspectRatio = extern struct {
    x: c_int = 0,
    y: c_int = 0,
};

/// H.264/HEVC VUI color signal metadata inside `VideoFormat`.
pub const VideoSignalDescription = extern struct {
    /// Bit 0..2: `video_format`, bit 3: `video_full_range_flag`, bit 4..7: reserved.
    flags_byte: u8 = 0,
    color_primaries: u8 = 0,
    transfer_characteristics: u8 = 0,
    matrix_coefficients: u8 = 0,

    /// True if VUI signals full-range (`[0, 255]`) luma/chroma rather than limited (`[16, 235]`).
    pub fn isFullRange(self: VideoSignalDescription) bool {
        return ((self.flags_byte >> 3) & 1) != 0;
    }

    /// True if VUI signals BT.709 matrix (`matrix_coefficients == 1`) or unspecified HD defaults.
    pub fn isBt709(self: VideoSignalDescription) bool {
        return self.matrix_coefficients == 1 or self.matrix_coefficients == 2 or self.matrix_coefficients == 0;
    }
};

/// `CUVIDDECODECAPS` structure (`dynlink_cuviddec.h:249-273`, 88 bytes).
pub const DecoderCaps = extern struct {
    codec_type: VideoCodec,
    chroma_format: VideoChromaFormat = .yuv420,
    bit_depth_minus_8: c_uint = 0,
    reserved1: [3]c_uint = .{ 0, 0, 0 },
    is_supported: u8 = 0,
    num_nvdecs: u8 = 0,
    output_format_mask: u16 = 0,
    max_width: c_uint = 0,
    max_height: c_uint = 0,
    max_mb_count: c_uint = 0,
    min_width: u16 = 0,
    min_height: u16 = 0,
    is_histogram_supported: u8 = 0,
    counter_bit_depth: u8 = 0,
    max_histogram_bins: u16 = 0,
    is_decode_stats_supported: u8 = 0,
    reserved4: [3]u8 = .{ 0, 0, 0 },
    reserved3: [9]c_uint = @splat(0),

    /// True when the requested codec/chroma/bit-depth is supported on NVDEC hardware.
    pub fn supported(self: DecoderCaps) bool {
        return self.is_supported != 0;
    }
};

/// `CUVIDDECODECREATEINFO` structure (`dynlink_cuviddec.h:279-329`, 176 bytes on LP64).
pub const DecodeCreateInfo = extern struct {
    width: c_ulong,
    height: c_ulong,
    num_decode_surfaces: c_ulong,
    codec_type: VideoCodec,
    chroma_format: VideoChromaFormat,
    creation_flags: c_ulong = create_flag_prefer_cuvid,
    bit_depth_minus_8: c_ulong = 0,
    intra_decode_only: c_ulong = 0,
    max_width: c_ulong = 0,
    max_height: c_ulong = 0,
    reserved1: c_ulong = 0,
    display_area: Rect16 = .{},
    output_format: VideoSurfaceFormat = .nv12,
    deinterlace_mode: VideoDeinterlaceMode = .weave,
    target_width: c_ulong = 0,
    target_height: c_ulong = 0,
    num_output_surfaces: c_ulong = 2,
    vid_lock: ?CtxLock = null,
    target_rect: Rect16 = .{},
    enable_histogram: c_ulong = 0,
    enable_decode_features: c_ulong = 0,
    reserved2: [3]c_ulong = .{ 0, 0, 0 },
};

/// `CUVIDEOFORMAT` structure (`dynlink_nvcuvid.h:187-249`, 64 bytes).
pub const VideoFormat = extern struct {
    codec: VideoCodec = .h264,
    frame_rate: FrameRate = .{},
    progressive_sequence: u8 = 1,
    bit_depth_luma_minus_8: u8 = 0,
    bit_depth_chroma_minus_8: u8 = 0,
    min_num_decode_surfaces: u8 = 0,
    coded_width: c_uint = 0,
    coded_height: c_uint = 0,
    display_area: Rect32 = .{},
    chroma_format: VideoChromaFormat = .yuv420,
    bitrate: c_uint = 0,
    display_aspect_ratio: AspectRatio = .{},
    video_signal_description: VideoSignalDescription = .{},
    seqhdr_data_length: c_uint = 0,

    /// Visible frame width in pixels (falls back to `coded_width` if display rect is empty).
    pub fn displayWidth(self: VideoFormat) u32 {
        const span = self.display_area.right - self.display_area.left;
        if (span > 0) return @intCast(span);
        return self.coded_width;
    }

    /// Visible frame height in pixels (falls back to `coded_height` if display rect is empty).
    pub fn displayHeight(self: VideoFormat) u32 {
        const span = self.display_area.bottom - self.display_area.top;
        if (span > 0) return @intCast(span);
        return self.coded_height;
    }
};

/// `CUVIDSOURCEDATAPACKET` structure (`dynlink_nvcuvid.h:349-356`, 32 bytes on LP64).
pub const SourceDataPacket = extern struct {
    flags: c_ulong = 0,
    payload_size: c_ulong = 0,
    payload: ?[*]const u8 = null,
    timestamp: i64 = 0,
};

/// `CUVIDPARSERDISPINFO` structure (`dynlink_nvcuvid.h:459-467`, 24 bytes).
pub const ParserDispInfo = extern struct {
    picture_index: c_int = 0,
    progressive_frame: c_int = 1,
    top_field_first: c_int = 0,
    repeat_first_field: c_int = 0,
    timestamp: i64 = 0,
};

/// Parser sequence-change callback signature (`PFNVIDSEQUENCECALLBACK`).
pub const SequenceCallbackFn = *const fn (?*anyopaque, *VideoFormat) callconv(.c) c_int;
/// Parser decode-picture callback signature (`PFNVIDDECODECALLBACK`).
pub const DecodeCallbackFn = *const fn (?*anyopaque, *PicParams) callconv(.c) c_int;
/// Parser display-picture callback signature (`PFNVIDDISPLAYCALLBACK`).
pub const DisplayCallbackFn = *const fn (?*anyopaque, *ParserDispInfo) callconv(.c) c_int;

/// `CUVIDPARSERPARAMS` structure (`dynlink_nvcuvid.h:495-519`, 136 bytes on LP64).
pub const ParserParams = extern struct {
    codec_type: VideoCodec,
    max_num_decode_surfaces: c_uint,
    clock_rate: c_uint = 0,
    error_threshold: c_uint = 100,
    max_display_delay: c_uint = 0,
    flags_bits: c_uint = 0,
    reserved1: [4]c_uint = .{ 0, 0, 0, 0 },
    user_data: ?*anyopaque = null,
    pfnSequenceCallback: ?SequenceCallbackFn = null,
    pfnDecodePicture: ?DecodeCallbackFn = null,
    pfnDisplayPicture: ?DisplayCallbackFn = null,
    pfn_get_operating_point: ?*const anyopaque = null,
    pfn_get_sei_msg: ?*const anyopaque = null,
    reserved2: [5]?*anyopaque = .{ null, null, null, null, null },
    ext_video_info: ?*anyopaque = null,
};

/// `CUVIDPROCPARAMS` structure (`dynlink_cuviddec.h:1111-1130`, 264 bytes on LP64).
pub const ProcParams = extern struct {
    progressive_frame: c_int = 1,
    second_field: c_int = 0,
    top_field_first: c_int = 0,
    unpaired_field: c_int = 0,
    reserved_flags: c_uint = 0,
    reserved_zero: c_uint = 0,
    raw_input_dptr: u64 = 0,
    raw_input_pitch: c_uint = 0,
    raw_input_format: c_uint = 0,
    raw_output_dptr: u64 = 0,
    raw_output_pitch: c_uint = 0,
    reserved1: c_uint = 0,
    output_stream: ?cuda.driver.Stream = null,
    reserved: [46]c_uint = @splat(0),
    histogram_dptr: ?*u64 = null,
    proc_ext: ?*anyopaque = null,
};

const GetDecoderCapsFn = *const fn (*DecoderCaps) callconv(.c) cuda.Result;
const CreateVideoParserFn = *const fn (*?VideoParser, *ParserParams) callconv(.c) cuda.Result;
const ParseVideoDataFn = *const fn (VideoParser, *SourceDataPacket) callconv(.c) cuda.Result;
const DestroyVideoParserFn = *const fn (VideoParser) callconv(.c) cuda.Result;
const CreateDecoderFn = *const fn (*?VideoDecoder, *DecodeCreateInfo) callconv(.c) cuda.Result;
const DestroyDecoderFn = *const fn (VideoDecoder) callconv(.c) cuda.Result;
const DecodePictureFn = *const fn (VideoDecoder, *PicParams) callconv(.c) cuda.Result;
const MapVideoFrame64Fn = *const fn (VideoDecoder, c_int, *u64, *c_uint, *ProcParams) callconv(.c) cuda.Result;
const UnmapVideoFrame64Fn = *const fn (VideoDecoder, u64) callconv(.c) cuda.Result;
const CtxLockCreateFn = *const fn (*?CtxLock, cuda.driver.Context) callconv(.c) cuda.Result;
const CtxLockDestroyFn = *const fn (CtxLock) callconv(.c) cuda.Result;

/// Result of a non-fatal runtime probe of `libnvcuvid.so.1`.
pub const ProbeResult = struct {
    available: bool,
    has_ctx_lock: bool,
};

/// Dynamically loaded `libnvcuvid.so.1` symbol table.
pub const NvdecLib = struct {
    lib: std.DynLib,
    getDecoderCaps: GetDecoderCapsFn,
    createVideoParser: CreateVideoParserFn,
    parseVideoData: ParseVideoDataFn,
    destroyVideoParser: DestroyVideoParserFn,
    createDecoder: CreateDecoderFn,
    destroyDecoder: DestroyDecoderFn,
    decodePicture: DecodePictureFn,
    mapVideoFrame64: MapVideoFrame64Fn,
    unmapVideoFrame64: UnmapVideoFrame64Fn,
    ctxLockCreate: ?CtxLockCreateFn,
    ctxLockDestroy: ?CtxLockDestroyFn,

    /// Non-fatally checks whether `libnvcuvid.so.1` is present and resolves all core NVDEC symbols.
    pub fn probe() ProbeResult {
        var loaded = load() catch return .{ .available = false, .has_ctx_lock = false };
        defer loaded.close();
        return .{
            .available = true,
            .has_ctx_lock = loaded.ctxLockCreate != null and loaded.ctxLockDestroy != null,
        };
    }

    /// Dynamically loads `libnvcuvid.so.1` (fallback `libnvcuvid.so`).
    pub fn load() Error!NvdecLib {
        var lib = std.DynLib.open("libnvcuvid.so.1") catch
            (std.DynLib.open("libnvcuvid.so") catch return error.LibraryNotFound);
        errdefer lib.close();

        return .{
            .lib = lib,
            .getDecoderCaps = lib.lookup(GetDecoderCapsFn, "cuvidGetDecoderCaps") orelse return error.SymbolMissing,
            .createVideoParser = lib.lookup(CreateVideoParserFn, "cuvidCreateVideoParser") orelse return error.SymbolMissing,
            .parseVideoData = lib.lookup(ParseVideoDataFn, "cuvidParseVideoData") orelse return error.SymbolMissing,
            .destroyVideoParser = lib.lookup(DestroyVideoParserFn, "cuvidDestroyVideoParser") orelse return error.SymbolMissing,
            .createDecoder = lib.lookup(CreateDecoderFn, "cuvidCreateDecoder") orelse return error.SymbolMissing,
            .destroyDecoder = lib.lookup(DestroyDecoderFn, "cuvidDestroyDecoder") orelse return error.SymbolMissing,
            .decodePicture = lib.lookup(DecodePictureFn, "cuvidDecodePicture") orelse return error.SymbolMissing,
            .mapVideoFrame64 = lib.lookup(MapVideoFrame64Fn, "cuvidMapVideoFrame64") orelse return error.SymbolMissing,
            .unmapVideoFrame64 = lib.lookup(UnmapVideoFrame64Fn, "cuvidUnmapVideoFrame64") orelse return error.SymbolMissing,
            .ctxLockCreate = lib.lookup(CtxLockCreateFn, "cuvidCtxLockCreate"),
            .ctxLockDestroy = lib.lookup(CtxLockDestroyFn, "cuvidCtxLockDestroy"),
        };
    }

    /// Queries hardware decode capabilities for `(codec, chroma, bit_depth_minus_8)`.
    /// Requires an active CUDA context on the calling thread.
    pub fn queryCaps(
        self: *const NvdecLib,
        codec: VideoCodec,
        chroma: VideoChromaFormat,
        bit_depth_minus_8: u32,
    ) Error!DecoderCaps {
        var caps: DecoderCaps = .{
            .codec_type = codec,
            .chroma_format = chroma,
            .bit_depth_minus_8 = bit_depth_minus_8,
        };
        try cuda.check(self.getDecoderCaps(&caps));
        return caps;
    }

    /// Closes the shared library handle.
    pub fn close(self: *NvdecLib) void {
        self.lib.close();
        self.* = undefined;
    }
};

/// Configuration for a hardware `NvdecSession`.
pub const NvdecConfig = struct {
    /// Bitstream codec (`.h264`, `.hevc`, `.jpeg`, `.vp9`, `.av1`).
    codec: VideoCodec = .h264,
    /// Maximum DPB decode surfaces cycled by the parser.
    max_decode_surfaces: u32 = 8,
    /// Display queue latency (`0` for lowest-latency live desktop/camera feeds).
    max_display_delay: u32 = 0,
    /// Output surface format (default `.nv12` pitched linear for zero-copy OFA + kernel input).
    output_format: VideoSurfaceFormat = .nv12,
    /// Number of simultaneously mappable output surfaces.
    num_output_surfaces: u32 = 2,
    /// Card-wide VRAM safety ceiling (`22 GiB` default).
    vram_ceiling_bytes: u64 = cuda.transfer.default_vram_ceiling_bytes,
};

/// Zero-copy GPU-mapped NV12 frame returned by `NvdecSession.mapNextFrame`.
/// Caller MUST invoke `unmap()` when finished so NVDEC can recycle the surface.
pub const MappedFrame = struct {
    session: *NvdecSession,
    /// Device pointer to the Y luma plane (`UV` plane starts at `y_dev + coded_height * pitch`).
    y_dev: DevicePtr,
    /// Device pointer to the interleaved UV chroma plane.
    uv_dev: DevicePtr,
    /// Row pitch in bytes for both Y and UV planes.
    pitch: u32,
    /// Visible frame width in pixels.
    width: u32,
    /// Visible frame height in pixels.
    height: u32,
    /// Surface height in rows separating the Y and UV planes.
    surface_height: u32,
    /// Decoder DPB picture index.
    picture_index: i32,
    /// Presentation timestamp from bitstream packet.
    timestamp: i64,
    /// True when VUI signals BT.709 color primaries/matrix.
    bt709: bool,
    /// True when VUI signals full-range `[0, 255]` levels.
    full_range: bool,

    /// Unmaps the NVDEC surface back to the hardware decoder pool.
    pub fn unmap(self: *MappedFrame) void {
        if (self.session.state.decoder) |dec| {
            const res = self.session.lib.unmapVideoFrame64(dec, self.y_dev);
            if (res != .success) {
                log.warn("cuvidUnmapVideoFrame64 failed: {t}", .{res});
            }
        }
        self.* = undefined;
    }
};

/// Pinned heap state passed as `pUserData` to NVDEC parser C callbacks so
/// moving `NvdecSession` by value never invalidates callback pointers.
const CallbackState = struct {
    lib: *const NvdecLib,
    cfg: NvdecConfig,
    ctx_lock: ?CtxLock = null,
    decoder: ?VideoDecoder = null,
    format: VideoFormat = .{},
    has_format: bool = false,
    borrow_hook: ?ResourceHook = null,
    borrowed: bool = false,
    last_error: ?Error = null,

    // Fixed-capacity ring buffer for decoded display frames (zero per-frame heap allocations).
    queue: [max_display_queue]ParserDispInfo = undefined,
    q_head: usize = 0,
    q_len: usize = 0,

    fn pushDisp(self: *CallbackState, info: ParserDispInfo) bool {
        if (self.q_len >= max_display_queue) {
            self.last_error = error.DisplayQueueOverflow;
            return false;
        }
        const tail = (self.q_head + self.q_len) % max_display_queue;
        self.queue[tail] = info;
        self.q_len += 1;
        return true;
    }

    fn popDisp(self: *CallbackState) ?ParserDispInfo {
        if (self.q_len == 0) return null;
        const item = self.queue[self.q_head];
        self.q_head = (self.q_head + 1) % max_display_queue;
        self.q_len -= 1;
        return item;
    }
};

/// Hardware NVDEC streaming decoder session holding a parser, optional context
/// lock, and lazily-initialized decoder. Calling `deinit()` tears down 100% of
/// NVDEC surfaces so VRAM returns to **0 MiB** at rest.
pub const NvdecSession = struct {
    lib: NvdecLib,
    parser: VideoParser,
    state: *CallbackState,

    /// Safety headroom margin reserved above `need_vram` when borrowing VRAM (`#208`).
    pub const vram_safety_margin_bytes: u64 = 64 * 1024 * 1024;

    /// Ensures enough card VRAM for `need_vram`, asking `borrow` for `need_vram + vram_safety_margin_bytes` (`#208`).
    pub fn acquireVramRoomWithProbe(
        ceiling_bytes: u64,
        need_vram: u64,
        borrow: ?ResourceHook,
        probe: cuda.transfer.CardVramProbe,
    ) cuda.transfer.CeilingError!bool {
        return cuda.transfer.ensureVramRoomWithProbe(ceiling_bytes, need_vram, vram_safety_margin_bytes, borrow, probe);
    }

    /// Creates an NVDEC parser session bound to `cuda_ctx`. The underlying
    /// hardware decoder surfaces are created lazily upon receiving the first
    /// SPS/sequence header (respecting `cfg.vram_ceiling_bytes`).
    pub fn init(
        gpa: Allocator,
        cuda_ctx: cuda.Context,
        cfg: NvdecConfig,
        borrow: ?ResourceHook,
    ) Error!NvdecSession {
        if (cfg.max_decode_surfaces == 0 or cfg.num_output_surfaces == 0) return error.InvalidConfig;

        var lib = try NvdecLib.load();
        errdefer lib.close();

        var ctx_lock: ?CtxLock = null;
        if (lib.ctxLockCreate) |lockCreate| {
            try cuda.check(lockCreate(&ctx_lock, cuda_ctx.handle));
        }
        errdefer if (ctx_lock) |lck| {
            if (lib.ctxLockDestroy) |lockDestroy| {
                _ = lockDestroy(lck);
            }
        };

        const state = try gpa.create(CallbackState);
        errdefer gpa.destroy(state);
        state.* = .{
            .lib = undefined, // bound to session.lib below before parser calls
            .cfg = cfg,
            .ctx_lock = ctx_lock,
            .borrow_hook = borrow,
        };

        var session: NvdecSession = .{
            .lib = lib,
            .parser = undefined,
            .state = state,
        };
        // Note: callbacks only fire inside `feedPacket`/`flush`, where we refresh `state.lib = &self.lib`.
        var parser_params: ParserParams = .{
            .codec_type = cfg.codec,
            .max_num_decode_surfaces = cfg.max_decode_surfaces,
            .max_display_delay = cfg.max_display_delay,
            .user_data = state,
            .pfnSequenceCallback = &onSequenceCallback,
            .pfnDecodePicture = &onDecodePicture,
            .pfnDisplayPicture = &onDisplayPicture,
        };
        var raw_parser: ?VideoParser = null;
        try cuda.check(session.lib.createVideoParser(&raw_parser, &parser_params));
        session.parser = raw_parser orelse return error.Unknown;
        return session;
    }

    /// Destroys the hardware decoder, parser, context lock, and host callback
    /// state, releasing **100%** of NVDEC VRAM (`0 MiB` at rest).
    pub fn deinit(self: *NvdecSession, gpa: Allocator) void {
        if (self.state.decoder) |dec| {
            const res = self.lib.destroyDecoder(dec);
            if (res != .success) log.warn("cuvidDestroyDecoder failed: {t}", .{res});
            self.state.decoder = null;
        }
        const pres = self.lib.destroyVideoParser(self.parser);
        if (pres != .success) log.warn("cuvidDestroyVideoParser failed: {t}", .{pres});
        if (self.state.ctx_lock) |lck| {
            if (self.lib.ctxLockDestroy) |lockDestroy| {
                const lres = lockDestroy(lck);
                if (lres != .success) log.warn("cuvidCtxLockDestroy failed: {t}", .{lres});
            }
        }
        if (self.state.borrowed) {
            if (self.state.borrow_hook) |hook| hook.release(false);
        }
        gpa.destroy(self.state);
        self.lib.close();
        self.* = undefined;
    }

    /// Feeds an encoded bitstream chunk (Annex-B H.264/HEVC NAL units, MJPEG frame, etc.)
    /// into the NVDEC parser. Returns the number of decoded frames ready for `mapNextFrame`.
    pub fn feedPacket(
        self: *NvdecSession,
        payload: []const u8,
        timestamp: i64,
        end_of_picture: bool,
    ) Error!usize {
        self.state.lib = &self.lib;
        self.state.last_error = null;
        var flags: c_ulong = pkt_timestamp;
        if (end_of_picture) flags |= pkt_end_of_picture;
        var pkt: SourceDataPacket = .{
            .flags = flags,
            .payload_size = payload.len,
            .payload = if (payload.len > 0) payload.ptr else null,
            .timestamp = timestamp,
        };
        try cuda.check(self.lib.parseVideoData(self.parser, &pkt));
        if (self.state.last_error) |err| return err;
        return self.state.q_len;
    }

    /// Signals end-of-stream (`CUVID_PKT_ENDOFSTREAM`) to drain buffered frames.
    pub fn flush(self: *NvdecSession) Error!usize {
        self.state.lib = &self.lib;
        self.state.last_error = null;
        var pkt: SourceDataPacket = .{
            .flags = pkt_end_of_stream,
            .payload_size = 0,
            .payload = null,
            .timestamp = 0,
        };
        try cuda.check(self.lib.parseVideoData(self.parser, &pkt));
        if (self.state.last_error) |err| return err;
        return self.state.q_len;
    }

    /// Number of decoded frames currently waiting in the display queue.
    pub fn pendingFrames(self: *const NvdecSession) usize {
        return self.state.q_len;
    }

    /// Maps the next decoded frame as a zero-copy GPU-resident NV12 surface.
    /// Returns `null` if no decoded frame is currently queued.
    pub fn mapNextFrame(self: *NvdecSession, stream: ?cuda.Stream) Error!?MappedFrame {
        const disp = self.state.popDisp() orelse return null;
        const dec = self.state.decoder orelse return error.DecoderNotReady;

        var proc: ProcParams = .{
            .progressive_frame = disp.progressive_frame,
            .second_field = 0,
            .top_field_first = disp.top_field_first,
            .unpaired_field = if (disp.repeat_first_field < 0) 1 else 0,
            .output_stream = cuda.Stream.raw(stream),
        };
        var dptr: u64 = 0;
        var pitch: c_uint = 0;
        try cuda.check(self.lib.mapVideoFrame64(dec, disp.picture_index, &dptr, &pitch, &proc));

        const fmt = self.state.format;
        const width = fmt.displayWidth();
        const height = fmt.displayHeight();
        const surface_h: u32 = if (height > 0) (height + 1) & ~@as(u32, 1) else fmt.coded_height;
        const uv_dev: DevicePtr = dptr + @as(u64, pitch) * surface_h;
        return .{
            .session = self,
            .y_dev = dptr,
            .uv_dev = uv_dev,
            .pitch = pitch,
            .width = width,
            .height = height,
            .surface_height = surface_h,
            .picture_index = disp.picture_index,
            .timestamp = disp.timestamp,
            .bt709 = fmt.video_signal_description.isBt709(),
            .full_range = fmt.video_signal_description.isFullRange(),
        };
    }

    fn estimateDecoderVramBytes(fmt: VideoFormat, num_surfaces: u32) u64 {
        const w: u64 = @max(@as(u64, fmt.coded_width), fmt.displayWidth());
        const h: u64 = @max(@as(u64, fmt.coded_height), fmt.displayHeight());
        const surface_bytes = (w * h * 3) / 2;
        const overhead: u64 = 16 * 1024 * 1024;
        return surface_bytes * (@as(u64, num_surfaces) + 2) + overhead;
    }
};

fn onSequenceCallback(user_data: ?*anyopaque, fmt: *VideoFormat) callconv(.c) c_int {
    const raw = user_data orelse return 0;
    const st: *CallbackState = @ptrCast(@alignCast(raw));

    const n_surf: u32 = @max(@as(u32, fmt.min_num_decode_surfaces), st.cfg.max_decode_surfaces);
    const need_vram = NvdecSession.estimateDecoderVramBytes(fmt.*, n_surf);

    if (st.decoder) |old_dec| {
        _ = st.lib.destroyDecoder(old_dec);
        st.decoder = null;
    }

    const borrowed = NvdecSession.acquireVramRoomWithProbe(
        st.cfg.vram_ceiling_bytes,
        need_vram,
        st.borrow_hook,
        cuda.transfer.live_vram_probe,
    ) catch |err| {
        st.last_error = err;
        return 0;
    };
    if (borrowed) st.borrowed = true;

    const disp_w = fmt.displayWidth();
    const disp_h = fmt.displayHeight();
    const target_w: c_ulong = (disp_w + 1) & ~@as(u32, 1);
    const target_h: c_ulong = (disp_h + 1) & ~@as(u32, 1);

    var create_info: DecodeCreateInfo = .{
        .width = fmt.coded_width,
        .height = fmt.coded_height,
        .num_decode_surfaces = n_surf,
        .codec_type = fmt.codec,
        .chroma_format = fmt.chroma_format,
        .creation_flags = create_flag_prefer_cuvid,
        .bit_depth_minus_8 = fmt.bit_depth_luma_minus_8,
        .max_width = fmt.coded_width,
        .max_height = fmt.coded_height,
        .display_area = .{
            .left = @intCast(fmt.display_area.left),
            .top = @intCast(fmt.display_area.top),
            .right = @intCast(fmt.display_area.right),
            .bottom = @intCast(fmt.display_area.bottom),
        },
        .output_format = st.cfg.output_format,
        .deinterlace_mode = .weave,
        .target_width = target_w,
        .target_height = target_h,
        .num_output_surfaces = st.cfg.num_output_surfaces,
        .vid_lock = st.ctx_lock,
    };

    var raw_dec: ?VideoDecoder = null;
    const res = st.lib.createDecoder(&raw_dec, &create_info);
    if (res != .success or raw_dec == null) {
        st.last_error = error.SequenceCallbackFailed;
        return 0;
    }

    st.decoder = raw_dec;
    st.format = fmt.*;
    st.has_format = true;
    return @intCast(n_surf);
}

fn onDecodePicture(user_data: ?*anyopaque, pic: *PicParams) callconv(.c) c_int {
    const raw = user_data orelse return 0;
    const st: *CallbackState = @ptrCast(@alignCast(raw));
    const dec = st.decoder orelse {
        st.last_error = error.DecoderNotReady;
        return 0;
    };
    const res = st.lib.decodePicture(dec, pic);
    if (res != .success) {
        st.last_error = error.DecodeCallbackFailed;
        return 0;
    }
    return 1;
}

fn onDisplayPicture(user_data: ?*anyopaque, disp: *ParserDispInfo) callconv(.c) c_int {
    const raw = user_data orelse return 0;
    const st: *CallbackState = @ptrCast(@alignCast(raw));
    return if (st.pushDisp(disp.*)) 1 else 0;
}

// ============================================================================
// CPU Unit Tests (zero GPU calls)
// ============================================================================

test "NVDEC ABI struct sizes and offsets match dynlink_cuviddec.h and dynlink_nvcuvid.h" {
    try std.testing.expectEqual(@as(usize, 88), @sizeOf(DecoderCaps));
    try std.testing.expectEqual(@as(usize, 176), @sizeOf(DecodeCreateInfo));
    try std.testing.expectEqual(@as(usize, 64), @sizeOf(VideoFormat));
    try std.testing.expectEqual(@as(usize, 32), @sizeOf(SourceDataPacket));
    try std.testing.expectEqual(@as(usize, 24), @sizeOf(ParserDispInfo));
    try std.testing.expectEqual(@as(usize, 136), @sizeOf(ParserParams));
    try std.testing.expectEqual(@as(usize, 264), @sizeOf(ProcParams));

    try std.testing.expectEqual(@as(usize, 24), @offsetOf(DecodeCreateInfo, "codec_type"));
    try std.testing.expectEqual(@as(usize, 80), @offsetOf(DecodeCreateInfo, "display_area"));
    try std.testing.expectEqual(@as(usize, 88), @offsetOf(DecodeCreateInfo, "output_format"));
    try std.testing.expectEqual(@as(usize, 120), @offsetOf(DecodeCreateInfo, "vid_lock"));

    try std.testing.expectEqual(@as(usize, 40), @offsetOf(ParserParams, "user_data"));
    try std.testing.expectEqual(@as(usize, 48), @offsetOf(ParserParams, "pfnSequenceCallback"));
    try std.testing.expectEqual(@as(usize, 56), @offsetOf(ParserParams, "pfnDecodePicture"));
    try std.testing.expectEqual(@as(usize, 64), @offsetOf(ParserParams, "pfnDisplayPicture"));

    try std.testing.expectEqual(@as(usize, 56), @offsetOf(ProcParams, "output_stream"));
    try std.testing.expectEqual(@as(usize, 248), @offsetOf(ProcParams, "histogram_dptr"));
    try std.testing.expectEqual(@as(usize, 256), @offsetOf(ProcParams, "proc_ext"));
}

test "VideoFormat VUI helpers and CallbackState ring buffer" {
    const fmt: VideoFormat = .{
        .coded_width = 1920,
        .coded_height = 1088,
        .display_area = .{ .left = 0, .top = 0, .right = 1920, .bottom = 1080 },
        .video_signal_description = .{
            .flags_byte = 0x08, // video_full_range_flag = 1
            .matrix_coefficients = 1, // BT.709
        },
    };
    try std.testing.expectEqual(@as(u32, 1920), fmt.displayWidth());
    try std.testing.expectEqual(@as(u32, 1080), fmt.displayHeight());
    try std.testing.expect(fmt.video_signal_description.isFullRange());
    try std.testing.expect(fmt.video_signal_description.isBt709());

    var dummy_lib: NvdecLib = undefined;
    var st: CallbackState = .{
        .lib = &dummy_lib,
        .cfg = .{},
    };
    for (0..max_display_queue) |i| {
        try std.testing.expect(st.pushDisp(.{ .picture_index = @intCast(i), .timestamp = @intCast(i * 100) }));
    }
    try std.testing.expect(!st.pushDisp(.{ .picture_index = 99 }));
    try std.testing.expectEqual(@as(?Error, error.DisplayQueueOverflow), st.last_error);

    for (0..max_display_queue) |i| {
        const item = st.popDisp() orelse return error.TestUnexpectedResult;
        try std.testing.expectEqual(@as(c_int, @intCast(i)), item.picture_index);
    }
    try std.testing.expectEqual(@as(?ParserDispInfo, null), st.popDisp());
}

test "NvdecLib.probe is non-fatal in CPU-only environments" {
    const p = NvdecLib.probe();
    if (!p.available) {
        try std.testing.expect(!p.has_ctx_lock);
    }
}
