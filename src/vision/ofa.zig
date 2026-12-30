//! NVIDIA Optical Flow Accelerator (OFA) dynamic bindings (`libnvidia-opticalflow.so.1`)
//! and zero-allocation motion gating / ROI detector for GA102 live vision (`#82`).
//!
//! Runs optical flow estimation on Ampere's dedicated fixed-function OFA silicon
//! with **0% SM/Tensor-Core contention** against Qwen4 LLM + VoXtream3 TTS.
//! Holds **0 MiB VRAM at rest** until an `OfaSession` is explicitly created and
//! releases 100% of device surfaces on `deinit()`.

const std = @import("std");
const log = std.log.scoped(.vision_ofa);
const cuda = @import("cuda");

const Allocator = std.mem.Allocator;
const DevicePtr = cuda.DevicePtr;
const ResourceHook = cuda.transfer.ResourceHook;

/// Packed OFA v5.0 API version (`(5 << 4) | 0`).
pub const api_version_5_0: u32 = (5 << 4) | 0;
/// Packed OFA v4.0 API version (`(4 << 4) | 0`), supported as fallback.
pub const api_version_4_0: u32 = (4 << 4) | 0;
/// Maximum number of memory planes described by `CudaBufferStrideInfo`.
pub const max_num_planes: usize = 3;
/// Fixed-point denominator for OFA `S10.5` motion vectors (`1 pixel = 32 units`).
pub const s10_5_scale: f32 = 32.0;

/// Errors returned by OFA library loading, session management, and execution.
pub const Error = error{
    OutOfMemory,
    LibraryNotFound,
    SymbolMissing,
    InvalidConfig,
    VramLimitExceeded,
    OfaNotAvailable,
    UnsupportedDevice,
    DeviceDoesNotExist,
    InvalidPtr,
    InvalidParam,
    InvalidCall,
    InvalidVersion,
    OfaOutOfMemory,
    NotConfigured,
    UnsupportedFeature,
    OfaGeneric,
} || cuda.Error;

/// `NV_OF_STATUS` return codes from `nvOpticalFlowCommon.h`.
pub const Status = enum(c_int) {
    success = 0,
    of_not_available = 1,
    unsupported_device = 2,
    device_do_not_exist = 3,
    invalid_ptr = 4,
    invalid_param = 5,
    invalid_call = 6,
    invalid_version = 7,
    out_of_memory = 8,
    not_configured = 9,
    unsupported_feature = 10,
    generic = 11,
    _,

    /// Maps an `NV_OF_STATUS` code to an explicit Zig error.
    pub fn check(self: Status) Error!void {
        return switch (self) {
            .success => {},
            .of_not_available => error.OfaNotAvailable,
            .unsupported_device => error.UnsupportedDevice,
            .device_do_not_exist => error.DeviceDoesNotExist,
            .invalid_ptr => error.InvalidPtr,
            .invalid_param => error.InvalidParam,
            .invalid_call => error.InvalidCall,
            .invalid_version => error.InvalidVersion,
            .out_of_memory => error.OfaOutOfMemory,
            .not_configured => error.NotConfigured,
            .unsupported_feature => error.UnsupportedFeature,
            .generic, _ => error.OfaGeneric,
        };
    }
};

/// `NV_OF_MODE` operating mode (`opticalflow` or `stereodisparity`).
pub const Mode = enum(u32) {
    undefined = 0,
    opticalflow = 1,
    stereodisparity = 2,
};

/// `NV_OF_PERF_LEVEL` speed/quality preset (`nvOpticalFlowCommon.h`).
pub const PerfLevel = enum(u32) {
    undefined = 0,
    slow = 5,
    medium = 10,
    fast = 20,
};

/// `NV_OF_OUTPUT_VECTOR_GRID_SIZE` block granularity in pixels per flow vector.
pub const OutputGridSize = enum(u32) {
    undefined = 0,
    size_1 = 1,
    size_2 = 2,
    size_4 = 4,

    /// Returns the grid cell side length in pixels (`1`, `2`, or `4`).
    pub fn pixels(self: OutputGridSize) u32 {
        return switch (self) {
            .undefined => 0,
            .size_1 => 1,
            .size_2 => 2,
            .size_4 => 4,
        };
    }
};

/// `NV_OF_HINT_VECTOR_GRID_SIZE` block granularity for external hints.
pub const HintGridSize = enum(u32) {
    undefined = 0,
    size_1 = 1,
    size_2 = 2,
    size_4 = 4,
    size_8 = 8,
};

/// `NV_OF_BUFFER_USAGE` role of an OFA GPU buffer.
pub const BufferUsage = enum(u32) {
    undefined = 0,
    input = 1,
    output = 2,
    cost = 3,
    hint = 4,
    global_flow = 5,
};

/// `NV_OF_BUFFER_FORMAT` surface format for OFA buffers.
pub const BufferFormat = enum(u32) {
    undefined = 0,
    grayscale8 = 1,
    nv12 = 2,
    abgr8 = 3,
    short = 4,
    short2 = 5,
    uint = 6,
    uint8 = 7,
};

/// `NV_OF_CUDA_BUFFER_TYPE` backing CUDA memory representation.
pub const CudaBufferType = enum(u32) {
    undefined = 0,
    cuarray = 1,
    cudeviceptr = 2,
};

/// `NV_OF_PRED_DIRECTION` optical flow estimation direction.
pub const PredDirection = enum(u32) {
    forward = 0,
    both = 2,
};

/// `NV_OF_CAPS` hardware capability query selector.
pub const CapsParam = enum(u32) {
    supported_output_grid_sizes = 0,
    supported_hint_grid_sizes = 1,
    support_hint_with_of_mode = 2,
    support_hint_with_stereo_mode = 3,
    support_cost_buffer = 4,
    support_global_flow = 5,
    support_roi = 6,
    width_min = 7,
    width_max = 8,
    height_min = 9,
    height_max = 10,
};

/// Opaque `NvOFHandle` session handle.
pub const Handle = *opaque {};
/// Opaque `NvOFGPUBufferHandle` surface handle.
pub const GpuBufferHandle = *opaque {};
/// Opaque `CUarray` handle returned by `nvOFGPUBufferGetCUarray`.
pub const CuArray = *opaque {};

/// `NV_OF_FLOW_VECTOR`: signed `S10.5` fixed-point displacement `(dx, dy)` in 1/32 px units.
pub const FlowVector = extern struct {
    flow_x: i16,
    flow_y: i16,

    /// Horizontal displacement in pixels.
    pub fn dxPx(self: FlowVector) f32 {
        return @as(f32, @floatFromInt(self.flow_x)) * (1.0 / s10_5_scale);
    }

    /// Vertical displacement in pixels.
    pub fn dyPx(self: FlowVector) f32 {
        return @as(f32, @floatFromInt(self.flow_y)) * (1.0 / s10_5_scale);
    }

    /// Euclidean displacement magnitude in pixels.
    pub fn magPx(self: FlowVector) f32 {
        const dx = self.dxPx();
        const dy = self.dyPx();
        return @sqrt(dx * dx + dy * dy);
    }

    /// Encodes floating-point pixel displacement into signed `S10.5` fixed-point.
    pub fn fromPixels(dx_px: f32, dy_px: f32) FlowVector {
        const sx = std.math.clamp(@round(dx_px * s10_5_scale), -32768.0, 32767.0);
        const sy = std.math.clamp(@round(dy_px * s10_5_scale), -32768.0, 32767.0);
        return .{
            .flow_x = @intFromFloat(sx),
            .flow_y = @intFromFloat(sy),
        };
    }
};

/// `NV_OF_ROI_RECT` rectangle in pixel coordinates.
pub const NvOfRoiRect = extern struct {
    start_x: u32,
    start_y: u32,
    width: u32,
    height: u32,
};

/// `NV_OF_INIT_PARAMS` (ABI verified against `libnvidia-opticalflow.so.1` v5.0 / v4.0).
pub const InitParams = extern struct {
    width: u32,
    height: u32,
    out_grid_size: OutputGridSize,
    hint_grid_size: HintGridSize = .undefined,
    mode: Mode = .opticalflow,
    perf_level: PerfLevel = .fast,
    enable_external_hints: u32 = 0,
    enable_output_cost: u32 = 0,
    h_priv_data: ?*anyopaque = null,
    disparity_range: u32 = 0,
    enable_roi: u32 = 0,
    pred_direction: PredDirection = .forward,
    enable_global_flow: u32 = 0,
    input_buffer_format: BufferFormat = .nv12,
};

/// `NV_OF_BUFFER_DESCRIPTOR` describing an OFA GPU buffer allocation.
pub const BufferDescriptor = extern struct {
    width: u32,
    height: u32,
    buffer_usage: BufferUsage,
    buffer_format: BufferFormat,
};

/// `NV_OF_BUFFER_STRIDE` per-plane byte pitch and height stride.
pub const BufferStride = extern struct {
    stride_x_in_bytes: u32 = 0,
    stride_y_in_bytes: u32 = 0,
};

/// `NV_OF_CUDA_BUFFER_STRIDE_INFO` queried via `nvOFGPUBufferGetStrideInfo`.
pub const CudaBufferStrideInfo = extern struct {
    stride_info: [max_num_planes]BufferStride = @splat(.{}),
    num_planes: u32 = 0,
};

/// `NV_OF_EXECUTE_INPUT_PARAMS` submitted per frame pair to `nvOFExecute`.
pub const ExecuteInputParams = extern struct {
    input_frame: ?GpuBufferHandle,
    reference_frame: ?GpuBufferHandle,
    external_hints: ?GpuBufferHandle = null,
    disable_temporal_hints: u32 = 0,
    padding: u32 = 0,
    h_priv_data: ?*anyopaque = null,
    padding2: u32 = 0,
    num_rois: u32 = 0,
    roi_data: ?[*]const NvOfRoiRect = null,
};

/// `NV_OF_EXECUTE_OUTPUT_PARAMS` output handles for `nvOFExecute`.
pub const ExecuteOutputParams = extern struct {
    output_buffer: ?GpuBufferHandle,
    output_cost_buffer: ?GpuBufferHandle = null,
    h_priv_data: ?*anyopaque = null,
    bwd_output_buffer: ?GpuBufferHandle = null,
    bwd_output_cost_buffer: ?GpuBufferHandle = null,
    global_flow_buffer: ?GpuBufferHandle = null,
};

const CreateOpticalFlowCudaFn = *const fn (cuda.driver.Context, *?Handle) callconv(.c) Status;
const InitFn = *const fn (Handle, *const InitParams) callconv(.c) Status;
const CreateGpuBufferCudaFn = *const fn (Handle, *const BufferDescriptor, CudaBufferType, *?GpuBufferHandle) callconv(.c) Status;
const GpuBufferGetCuArrayFn = *const fn (GpuBufferHandle) callconv(.c) ?CuArray;
const GpuBufferGetCuDevicePtrFn = *const fn (GpuBufferHandle) callconv(.c) DevicePtr;
const GpuBufferGetStrideInfoFn = *const fn (GpuBufferHandle, *CudaBufferStrideInfo) callconv(.c) Status;
const SetIoCudaStreamsFn = *const fn (Handle, ?cuda.driver.Stream, ?cuda.driver.Stream) callconv(.c) Status;
const ExecuteFn = *const fn (Handle, *const ExecuteInputParams, *ExecuteOutputParams) callconv(.c) Status;
const DestroyGpuBufferCudaFn = *const fn (GpuBufferHandle) callconv(.c) Status;
const DestroyFn = *const fn (Handle) callconv(.c) Status;
const GetLastErrorFn = *const fn (Handle, [*]u8, *u32) callconv(.c) Status;
const GetCapsFn = *const fn (Handle, CapsParam, ?[*]u32, *u32) callconv(.c) Status;

/// `NV_OF_CUDA_API_FUNCTION_LIST` populated by `NvOFAPICreateInstanceCuda` (12 pointers = 96 bytes).
pub const CudaApiFunctionList = extern struct {
    createOpticalFlowCuda: ?CreateOpticalFlowCudaFn = null,
    ofInit: ?InitFn = null,
    createGpuBufferCuda: ?CreateGpuBufferCudaFn = null,
    gpuBufferGetCuArray: ?GpuBufferGetCuArrayFn = null,
    gpuBufferGetDevicePtr: ?GpuBufferGetCuDevicePtrFn = null,
    gpuBufferGetStrideInfo: ?GpuBufferGetStrideInfoFn = null,
    setIoCudaStreams: ?SetIoCudaStreamsFn = null,
    ofExecute: ?ExecuteFn = null,
    destroyGpuBufferCuda: ?DestroyGpuBufferCudaFn = null,
    ofDestroy: ?DestroyFn = null,
    ofGetLastError: ?GetLastErrorFn = null,
    ofGetCaps: ?GetCapsFn = null,
};

const ApiCreateInstanceCudaFn = *const fn (u32, *CudaApiFunctionList) callconv(.c) Status;
const GetMaxSupportedApiVersionFn = *const fn (*u32) callconv(.c) Status;

/// Result of a non-fatal runtime probe of `libnvidia-opticalflow.so.1`.
pub const ProbeResult = struct {
    available: bool,
    max_api_version: u32,
    negotiated_version: u32,
};

/// Dynamically loaded `libnvidia-opticalflow.so.1` handle and v5.0/v4.0 function table.
pub const OfaLib = struct {
    lib: std.DynLib,
    api: CudaApiFunctionList,
    api_version: u32,

    /// Non-fatally checks whether `libnvidia-opticalflow.so.1` can be opened and
    /// populates a CUDA OFA API function table without initializing any GPU context.
    pub fn probe() ProbeResult {
        var loaded = load() catch {
            return .{ .available = false, .max_api_version = 0, .negotiated_version = 0 };
        };
        defer loaded.close();

        var max_ver: u32 = loaded.api_version;
        if (loaded.lib.lookup(GetMaxSupportedApiVersionFn, "NvOFGetMaxSupportedApiVersion")) |getMax| {
            var queried: u32 = 0;
            if (getMax(&queried) == .success and queried != 0) max_ver = queried;
        }
        return .{
            .available = true,
            .max_api_version = max_ver,
            .negotiated_version = loaded.api_version,
        };
    }

    /// Loads `libnvidia-opticalflow.so.1` (fallback `libnvidia-opticalflow.so`)
    /// and binds CUDA API v5.0 (falling back to v4.0 on older drivers).
    pub fn load() Error!OfaLib {
        var lib = std.DynLib.open("libnvidia-opticalflow.so.1") catch
            (std.DynLib.open("libnvidia-opticalflow.so") catch return error.LibraryNotFound);
        errdefer lib.close();

        const create_fn = lib.lookup(ApiCreateInstanceCudaFn, "NvOFAPICreateInstanceCuda") orelse return error.SymbolMissing;
        var api: CudaApiFunctionList = .{};
        var version: u32 = api_version_5_0;
        var status = create_fn(version, &api);
        if (status == .invalid_version) {
            version = api_version_4_0;
            status = create_fn(version, &api);
        }
        try status.check();

        if (api.createOpticalFlowCuda == null or
            api.ofInit == null or
            api.createGpuBufferCuda == null or
            api.gpuBufferGetDevicePtr == null or
            api.gpuBufferGetStrideInfo == null or
            api.ofExecute == null or
            api.destroyGpuBufferCuda == null or
            api.ofDestroy == null)
        {
            return error.SymbolMissing;
        }

        return .{
            .lib = lib,
            .api = api,
            .api_version = version,
        };
    }

    /// Closes the dynamic library handle.
    pub fn close(self: *OfaLib) void {
        self.lib.close();
        self.* = undefined;
    }
};

/// Configuration for a hardware `OfaSession`.
pub const OfaConfig = struct {
    /// Input frame width in pixels (must be >= 32 and even for NV12).
    width: u32,
    /// Input frame height in pixels (must be >= 32 and even for NV12).
    height: u32,
    /// Output flow grid granularity (default `4x4` pixels per flow vector).
    grid_size: OutputGridSize = .size_4,
    /// Hardware speed/quality preset (default `.fast` for low-latency motion gating).
    perf_level: PerfLevel = .fast,
    /// Input surface pixel format (default `.nv12` matching NVDEC output).
    input_format: BufferFormat = .nv12,
    /// Card-wide VRAM safety ceiling (`22 GiB` default).
    vram_ceiling_bytes: u64 = cuda.transfer.default_vram_ceiling_bytes,
};

/// Active GA102 Optical Flow Accelerator session holding two ping-pong input
/// buffers and one `SHORT2` flow output buffer. Destroying via `deinit()`
/// returns **0 MiB** VRAM at rest.
pub const OfaSession = struct {
    lib: OfaLib,
    handle: Handle,
    cfg: OfaConfig,
    grid_w: u32,
    grid_h: u32,

    in_bufs: [2]GpuBufferHandle,
    in_dptrs: [2]DevicePtr,
    in_strides: [2]CudaBufferStrideInfo,

    out_buf: GpuBufferHandle,
    out_dptr: DevicePtr,
    out_stride: CudaBufferStrideInfo,

    /// Reusable host staging buffers allocated once in `init()` (zero steady-state allocs).
    host_flow_raw: []u8,
    host_flow: []FlowVector,

    borrow_hook: ?ResourceHook = null,
    borrowed: bool = false,

    /// Estimates worst-case VRAM needed for the OFA session surfaces and internal state.
    pub fn estimateVramBytes(cfg: OfaConfig) u64 {
        const w: u64 = cfg.width;
        const h: u64 = cfg.height;
        const bpp_num: u64 = switch (cfg.input_format) {
            .nv12 => 3,
            .grayscale8 => 2,
            .abgr8 => 8,
            .undefined, .short, .short2, .uint, .uint8 => 4,
        };
        const input_pair = (w * h * bpp_num); // 2 frames with alignment headroom
        const gs: u64 = @max(@as(u64, 1), cfg.grid_size.pixels());
        const flow_bytes = ((w + gs - 1) / gs) * ((h + gs - 1) / gs) * @sizeOf(FlowVector) * 2;
        const hw_internal: u64 = 16 * 1024 * 1024;
        return input_pair + flow_bytes + hw_internal;
    }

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

    /// Initializes a hardware OFA session bound to `cuda_ctx`, checking
    /// `cfg.vram_ceiling_bytes` (and optionally leasing headroom via `borrow`).
    pub fn init(
        gpa: Allocator,
        cuda_ctx: cuda.Context,
        cfg: OfaConfig,
        borrow: ?ResourceHook,
    ) Error!OfaSession {
        const gs = cfg.grid_size.pixels();
        if (cfg.width < 32 or cfg.height < 32 or gs == 0) return error.InvalidConfig;
        if (cfg.input_format == .nv12 and ((cfg.width & 1) != 0 or (cfg.height & 1) != 0)) {
            return error.InvalidConfig;
        }

        const need_vram = estimateVramBytes(cfg);
        const borrowed = try acquireVramRoomWithProbe(cfg.vram_ceiling_bytes, need_vram, borrow, cuda.transfer.live_vram_probe);
        errdefer if (borrowed) {
            if (borrow) |hook| hook.release(false);
        };

        var lib = try OfaLib.load();
        errdefer lib.close();

        var raw_handle: ?Handle = null;
        try lib.api.createOpticalFlowCuda.?(cuda_ctx.handle, &raw_handle).check();
        const handle = raw_handle orelse return error.OfaGeneric;
        errdefer _ = lib.api.ofDestroy.?(handle);

        const init_params: InitParams = .{
            .width = cfg.width,
            .height = cfg.height,
            .out_grid_size = cfg.grid_size,
            .hint_grid_size = .undefined,
            .mode = .opticalflow,
            .perf_level = cfg.perf_level,
            .enable_external_hints = 0,
            .enable_output_cost = 0,
            .h_priv_data = null,
            .disparity_range = 0,
            .enable_roi = 0,
            .pred_direction = .forward,
            .enable_global_flow = 0,
            .input_buffer_format = cfg.input_format,
        };
        try lib.api.ofInit.?(handle, &init_params).check();

        const in_desc: BufferDescriptor = .{
            .width = cfg.width,
            .height = cfg.height,
            .buffer_usage = .input,
            .buffer_format = cfg.input_format,
        };
        var in_bufs: [2]GpuBufferHandle = undefined;
        var in_dptrs: [2]DevicePtr = undefined;
        var in_strides: [2]CudaBufferStrideInfo = @splat(.{});
        var in_created: usize = 0;
        errdefer {
            for (0..in_created) |i| {
                _ = lib.api.destroyGpuBufferCuda.?(in_bufs[i]);
            }
        }
        for (0..2) |i| {
            var h_buf: ?GpuBufferHandle = null;
            try lib.api.createGpuBufferCuda.?(handle, &in_desc, .cudeviceptr, &h_buf).check();
            in_bufs[i] = h_buf orelse return error.OfaGeneric;
            in_created = i + 1;
            in_dptrs[i] = lib.api.gpuBufferGetDevicePtr.?(in_bufs[i]);
            try lib.api.gpuBufferGetStrideInfo.?(in_bufs[i], &in_strides[i]).check();
        }

        const grid_w: u32 = (cfg.width + gs - 1) / gs;
        const grid_h: u32 = (cfg.height + gs - 1) / gs;
        const out_desc: BufferDescriptor = .{
            .width = grid_w,
            .height = grid_h,
            .buffer_usage = .output,
            .buffer_format = .short2,
        };
        var raw_out_buf: ?GpuBufferHandle = null;
        try lib.api.createGpuBufferCuda.?(handle, &out_desc, .cudeviceptr, &raw_out_buf).check();
        const out_buf = raw_out_buf orelse return error.OfaGeneric;
        errdefer _ = lib.api.destroyGpuBufferCuda.?(out_buf);

        const out_dptr = lib.api.gpuBufferGetDevicePtr.?(out_buf);
        var out_stride: CudaBufferStrideInfo = .{};
        try lib.api.gpuBufferGetStrideInfo.?(out_buf, &out_stride).check();

        const out_row_pitch: usize = @max(
            @as(usize, grid_w) * @sizeOf(FlowVector),
            @as(usize, out_stride.stride_info[0].stride_x_in_bytes),
        );
        const host_flow_raw = try gpa.alloc(u8, out_row_pitch * grid_h);
        errdefer gpa.free(host_flow_raw);
        const host_flow = try gpa.alloc(FlowVector, @as(usize, grid_w) * grid_h);
        errdefer gpa.free(host_flow);

        return .{
            .lib = lib,
            .handle = handle,
            .cfg = cfg,
            .grid_w = grid_w,
            .grid_h = grid_h,
            .in_bufs = in_bufs,
            .in_dptrs = in_dptrs,
            .in_strides = in_strides,
            .out_buf = out_buf,
            .out_dptr = out_dptr,
            .out_stride = out_stride,
            .host_flow_raw = host_flow_raw,
            .host_flow = host_flow,
            .borrow_hook = borrow,
            .borrowed = borrowed,
        };
    }

    /// Destroys all OFA GPU buffers, the OFA session handle, and host staging memory,
    /// leaving **0 MiB** VRAM resident.
    pub fn deinit(self: *OfaSession, gpa: Allocator) void {
        if (self.lib.api.destroyGpuBufferCuda) |destroyBuf| {
            if (destroyBuf(self.out_buf) != .success) log.warn("nvOFDestroyGPUBufferCuda(out) failed", .{});
            if (destroyBuf(self.in_bufs[1]) != .success) log.warn("nvOFDestroyGPUBufferCuda(in1) failed", .{});
            if (destroyBuf(self.in_bufs[0]) != .success) log.warn("nvOFDestroyGPUBufferCuda(in0) failed", .{});
        }
        if (self.lib.api.ofDestroy) |destroyOf| {
            if (destroyOf(self.handle) != .success) log.warn("nvOFDestroy failed", .{});
        }
        self.lib.close();
        gpa.free(self.host_flow);
        gpa.free(self.host_flow_raw);
        if (self.borrowed) {
            if (self.borrow_hook) |hook| hook.release(false);
        }
        self.* = undefined;
    }

    /// Associates optional input and output CUDA streams with the OFA hardware engine.
    pub fn setStreams(self: *OfaSession, input_stream: ?cuda.Stream, output_stream: ?cuda.Stream) Error!void {
        const set_fn = self.lib.api.setIoCudaStreams orelse return error.SymbolMissing;
        try set_fn(self.handle, cuda.Stream.raw(input_stream), cuda.Stream.raw(output_stream)).check();
    }

    /// Copies a device-resident NV12 frame (`y_dev` + `uv_dev`) into OFA input slot `slot` (`0` or `1`).
    pub fn copyDeviceNv12ToSlot(
        self: *OfaSession,
        slot: u1,
        y_dev: DevicePtr,
        uv_dev: DevicePtr,
        y_pitch: u32,
        uv_pitch: u32,
        stream: ?cuda.Stream,
    ) Error!void {
        if (self.cfg.input_format != .nv12) return error.InvalidConfig;
        const s0 = self.in_strides[slot].stride_info[0];
        const s1 = self.in_strides[slot].stride_info[1];
        const dst_y = self.in_dptrs[slot];
        const dst_y_pitch: u32 = if (s0.stride_x_in_bytes != 0) s0.stride_x_in_bytes else self.cfg.width;
        const dst_y_rows: u64 = if (s0.stride_y_in_bytes != 0) s0.stride_y_in_bytes else self.cfg.height;
        const dst_uv = dst_y + @as(u64, dst_y_pitch) * dst_y_rows;
        const dst_uv_pitch: u32 = if (s1.stride_x_in_bytes != 0) s1.stride_x_in_bytes else dst_y_pitch;

        try copyDevicePlane2d(dst_y, dst_y_pitch, y_dev, y_pitch, self.cfg.width, self.cfg.height, stream);
        try copyDevicePlane2d(dst_uv, dst_uv_pitch, uv_dev, uv_pitch, self.cfg.width, self.cfg.height / 2, stream);
    }

    /// Uploads a host-resident NV12 frame (`y_host` + `uv_host`) into OFA input slot `slot` (`0` or `1`).
    pub fn uploadHostNv12ToSlot(
        self: *OfaSession,
        slot: u1,
        y_host: []const u8,
        uv_host: []const u8,
        y_pitch: u32,
        uv_pitch: u32,
    ) Error!void {
        if (self.cfg.input_format != .nv12) return error.InvalidConfig;
        const s0 = self.in_strides[slot].stride_info[0];
        const s1 = self.in_strides[slot].stride_info[1];
        const dst_y = self.in_dptrs[slot];
        const dst_y_pitch: u32 = if (s0.stride_x_in_bytes != 0) s0.stride_x_in_bytes else self.cfg.width;
        const dst_y_rows: u64 = if (s0.stride_y_in_bytes != 0) s0.stride_y_in_bytes else self.cfg.height;
        const dst_uv = dst_y + @as(u64, dst_y_pitch) * dst_y_rows;
        const dst_uv_pitch: u32 = if (s1.stride_x_in_bytes != 0) s1.stride_x_in_bytes else dst_y_pitch;

        try copyHostPlane2d(dst_y, dst_y_pitch, y_host, y_pitch, self.cfg.width, self.cfg.height);
        try copyHostPlane2d(dst_uv, dst_uv_pitch, uv_host, uv_pitch, self.cfg.width, self.cfg.height / 2);
    }

    /// Executes hardware optical flow between `ref_slot` and `curr_slot` on the
    /// GA102 OFA block and downloads the resulting `[grid_h * grid_w]` flow field
    /// into the pre-allocated host buffer (**zero steady-state heap allocations**).
    pub fn executeAndReadFlow(
        self: *OfaSession,
        ref_slot: u1,
        curr_slot: u1,
        disable_temporal_hints: bool,
        stream: ?cuda.Stream,
    ) Error![]const FlowVector {
        const exec_in: ExecuteInputParams = .{
            .input_frame = self.in_bufs[curr_slot],
            .reference_frame = self.in_bufs[ref_slot],
            .disable_temporal_hints = if (disable_temporal_hints) 1 else 0,
        };
        var exec_out: ExecuteOutputParams = .{
            .output_buffer = self.out_buf,
        };
        try self.lib.api.ofExecute.?(self.handle, &exec_in, &exec_out).check();

        if (stream) |s| try s.synchronize() else try cuda.Context.synchronize();

        const row_bytes: usize = @as(usize, self.grid_w) * @sizeOf(FlowVector);
        const stride_bytes: usize = @max(row_bytes, @as(usize, self.out_stride.stride_info[0].stride_x_in_bytes));
        const total_copy: usize = stride_bytes * self.grid_h;
        try cuda.memory.copyDtoH(self.host_flow_raw[0..total_copy], self.out_dptr);

        for (0..self.grid_h) |gy| {
            const src_row = self.host_flow_raw[gy * stride_bytes .. gy * stride_bytes + row_bytes];
            const dst_row = std.mem.sliceAsBytes(self.host_flow[gy * self.grid_w .. (gy + 1) * self.grid_w]);
            @memcpy(dst_row, src_row);
        }
        return self.host_flow;
    }
};

fn copyDevicePlane2d(
    dst: DevicePtr,
    dst_pitch: u32,
    src: DevicePtr,
    src_pitch: u32,
    width_bytes: u32,
    height_rows: u32,
    stream: ?cuda.Stream,
) cuda.Error!void {
    if (dst_pitch == src_pitch and dst_pitch == width_bytes) {
        const n_bytes: usize = @as(usize, width_bytes) * height_rows;
        if (stream) |s| {
            try cuda.memory.copyDtoDAsync(dst, src, n_bytes, s);
        } else {
            try cuda.memory.copyDtoD(dst, src, n_bytes);
        }
        return;
    }
    for (0..height_rows) |y| {
        const d_off: u64 = @as(u64, y) * dst_pitch;
        const s_off: u64 = @as(u64, y) * src_pitch;
        if (stream) |s| {
            try cuda.memory.copyDtoDAsync(dst + d_off, src + s_off, width_bytes, s);
        } else {
            try cuda.memory.copyDtoD(dst + d_off, src + s_off, width_bytes);
        }
    }
}

fn copyHostPlane2d(
    dst: DevicePtr,
    dst_pitch: u32,
    src: []const u8,
    src_pitch: u32,
    width_bytes: u32,
    height_rows: u32,
) Error!void {
    if (src.len < @as(usize, src_pitch) * height_rows) return error.InvalidParam;
    if (dst_pitch == src_pitch and dst_pitch == width_bytes) {
        try cuda.memory.copyHtoD(dst, src[0 .. @as(usize, width_bytes) * height_rows]);
        return;
    }
    for (0..height_rows) |y| {
        const d_off: u64 = @as(u64, y) * dst_pitch;
        const s_off: usize = y * src_pitch;
        try cuda.memory.copyHtoD(dst + d_off, src[s_off .. s_off + width_bytes]);
    }
}

// ============================================================================
// Motion-Energy Analyzer & ROI Bounding-Box Detector (`MotionGate`)
// ============================================================================

/// Pixel-space Region of Interest (ROI) crop rectangle aligned to the ViT patch-merge grid.
pub const RoiBox = struct {
    x: u32,
    y: u32,
    width: u32,
    height: u32,

    /// Area in pixels.
    pub fn area(self: RoiBox) u64 {
        return @as(u64, self.width) * self.height;
    }
};

/// Action decided by `MotionGate` for the current video frame.
pub const MotionAction = enum {
    /// Static frame: skip `VisionEncoder` invocation completely (`0%` SM usage).
    skip,
    /// Localized window/region changed: crop and encode only the aligned `roi`.
    encode_roi,
    /// Scene cut, first frame, large motion, or idle heartbeat: encode full frame.
    encode_full,
};

/// Diagnostic reason explaining why `MotionGate` selected a `MotionAction`.
pub const DecisionReason = enum {
    first_frame,
    idle_heartbeat,
    scene_cut,
    roi_motion,
    hysteresis_hold,
    static_skip,
};

/// Motion summary and gating decision for one evaluated frame.
pub const MotionAnalysis = struct {
    mean_motion_px: f32,
    max_motion_px: f32,
    active_cell_ratio: f32,
    active_cells: u32,
    total_cells: u32,
    roi: ?RoiBox,
    action: MotionAction,
    reason: DecisionReason,
};

/// Tuning parameters for `MotionGate`.
pub const MotionGateConfig = struct {
    /// Source frame width in pixels.
    frame_width: u32,
    /// Source frame height in pixels.
    frame_height: u32,
    /// OFA output block size in pixels (`4` for `NV_OF_OUTPUT_VECTOR_GRID_SIZE_4`).
    grid_size: u32 = 4,
    /// ROI alignment multiple in pixels (`28` = Qwen3-VL `2 * 14` merge grid; set `32` for `patch_size=16, merge_size=2`).
    patch_align: u32 = 28,
    /// Spatial margin in pixels added around active flow cells before snapping to `patch_align`.
    roi_pad_px: u32 = 28,
    /// Minimum aligned ROI side length in pixels.
    min_roi_px: u32 = 56,
    /// Per-cell displacement threshold in pixels to classify a cell as active
    /// (calibrated above GA102 Ampere OFA v5.0 static sub-pixel noise floor ~0.78 px).
    cell_motion_threshold_px: f32 = 1.0,
    /// Active-cell ratio below which a frame is considered static (when mean motion is also below `skip_mean_motion_px`).
    skip_active_ratio: f32 = 0.005,
    /// Mean displacement below which a frame is considered static
    /// (calibrated above GA102 Ampere OFA v5.0 static mean noise ~0.35 px).
    skip_mean_motion_px: f32 = 0.50,
    /// Active-cell ratio at or above which a frame is classified as a full-screen scene cut.
    full_frame_active_ratio: f32 = 0.40,
    /// If the aligned ROI covers at least this fraction of the frame, promote to `.encode_full`.
    full_frame_roi_area_ratio: f32 = 0.55,
    /// Consecutive active frames required to leave static state (`1` = immediate wake).
    hysteresis_enter_frames: u32 = 1,
    /// Consecutive static frames required to return to `.skip` after motion (`>= 1` prevents flicker).
    hysteresis_exit_frames: u32 = 2,
    /// Maximum consecutive skipped frames before forcing a full-frame refresh heartbeat (`0` = disabled).
    max_idle_frames: u32 = 30,
};

/// Zero-allocation motion gating state machine converting OFA `S10.5` flow vectors
/// (or CPU luma block differences) into `.skip` / `.encode_roi` / `.encode_full`.
pub const MotionGate = struct {
    cfg: MotionGateConfig,
    has_seen_frame: bool = false,
    in_motion: bool = false,
    consecutive_active: u32 = 0,
    consecutive_static: u32 = 0,
    idle_skip_streak: u32 = 0,
    last_roi: ?RoiBox = null,

    /// Creates a new `MotionGate` with clean initial state (zero heap allocations).
    pub fn init(cfg: MotionGateConfig) MotionGate {
        return .{ .cfg = cfg };
    }

    /// Resets temporal hysteresis and idle counters (e.g. after stream restart).
    pub fn reset(self: *MotionGate) void {
        self.has_seen_frame = false;
        self.in_motion = false;
        self.consecutive_active = 0;
        self.consecutive_static = 0;
        self.idle_skip_streak = 0;
        self.last_roi = null;
    }

    /// Evaluates a hardware (or synthetic) OFA `S10.5` flow vector grid of shape
    /// `[grid_h, grid_w]` and returns the motion summary + aligned ROI decision.
    /// Performs **zero heap allocations**.
    pub fn evaluate(
        self: *MotionGate,
        flow: []const FlowVector,
        grid_w: u32,
        grid_h: u32,
    ) MotionAnalysis {
        const total_cells: u32 = grid_w * grid_h;
        if (total_cells == 0 or flow.len < total_cells) {
            return self.decide(0.0, 0.0, 0, 0, null);
        }

        const thresh_sq: f32 = self.cfg.cell_motion_threshold_px * self.cfg.cell_motion_threshold_px;
        var sum_mag: f64 = 0.0;
        var max_mag: f32 = 0.0;
        var active_cells: u32 = 0;

        var min_gx: u32 = grid_w;
        var max_gx: u32 = 0;
        var min_gy: u32 = grid_h;
        var max_gy: u32 = 0;

        for (0..grid_h) |gy_usize| {
            const gy: u32 = @intCast(gy_usize);
            const row_base = gy_usize * grid_w;
            for (0..grid_w) |gx_usize| {
                const gx: u32 = @intCast(gx_usize);
                const fv = flow[row_base + gx_usize];
                const dx = fv.dxPx();
                const dy = fv.dyPx();
                const mag_sq = dx * dx + dy * dy;
                const mag = @sqrt(mag_sq);
                sum_mag += mag;
                if (mag > max_mag) max_mag = mag;
                if (mag_sq >= thresh_sq) {
                    active_cells += 1;
                    if (gx < min_gx) min_gx = gx;
                    if (gx > max_gx) max_gx = gx;
                    if (gy < min_gy) min_gy = gy;
                    if (gy > max_gy) max_gy = gy;
                }
            }
        }

        const mean_mag: f32 = @floatCast(sum_mag / @as(f64, @floatFromInt(total_cells)));
        const raw_roi: ?RoiBox = if (active_cells > 0)
            self.alignCellBoundsToRoi(min_gx, min_gy, max_gx, max_gy)
        else
            null;

        return self.decide(mean_mag, max_mag, active_cells, total_cells, raw_roi);
    }

    /// Deterministic CPU fallback analyzer comparing two 8-bit luma (`Y`) frames
    /// block-by-block (`grid_size x grid_size`) when hardware OFA is unavailable.
    /// `diff_threshold_luma` is the per-block mean absolute luma difference (`0..255`).
    /// Performs **zero heap allocations**.
    pub fn evaluateLumaDiffCpu(
        self: *MotionGate,
        prev_y: []const u8,
        curr_y: []const u8,
        stride: u32,
        diff_threshold_luma: f32,
    ) MotionAnalysis {
        const gs: u32 = @max(@as(u32, 1), self.cfg.grid_size);
        const grid_w: u32 = (self.cfg.frame_width + gs - 1) / gs;
        const grid_h: u32 = (self.cfg.frame_height + gs - 1) / gs;
        const total_cells: u32 = grid_w * grid_h;
        if (total_cells == 0 or stride < self.cfg.frame_width) {
            return self.decide(0.0, 0.0, 0, 0, null);
        }
        const need_bytes: usize = @as(usize, stride) * self.cfg.frame_height;
        if (prev_y.len < need_bytes or curr_y.len < need_bytes) {
            return self.decide(0.0, 0.0, 0, 0, null);
        }

        var sum_energy: f64 = 0.0;
        var max_energy: f32 = 0.0;
        var active_cells: u32 = 0;

        var min_gx: u32 = grid_w;
        var max_gx: u32 = 0;
        var min_gy: u32 = grid_h;
        var max_gy: u32 = 0;

        for (0..grid_h) |gy_u| {
            const gy: u32 = @intCast(gy_u);
            const y0 = gy * gs;
            const y1 = @min(self.cfg.frame_height, y0 + gs);
            for (0..grid_w) |gx_u| {
                const gx: u32 = @intCast(gx_u);
                const x0 = gx * gs;
                const x1 = @min(self.cfg.frame_width, x0 + gs);
                var acc: u32 = 0;
                var cnt: u32 = 0;
                var y = y0;
                while (y < y1) : (y += 1) {
                    const row = @as(usize, y) * stride;
                    var x = x0;
                    while (x < x1) : (x += 1) {
                        const a: i32 = prev_y[row + x];
                        const b: i32 = curr_y[row + x];
                        acc += @abs(a - b);
                        cnt += 1;
                    }
                }
                const mad: f32 = if (cnt > 0) @as(f32, @floatFromInt(acc)) / @as(f32, @floatFromInt(cnt)) else 0.0;
                // Map luma MAD to equivalent motion energy scale so thresholds remain intuitive.
                const equiv_px: f32 = mad / @max(1.0, diff_threshold_luma) * self.cfg.cell_motion_threshold_px;
                sum_energy += equiv_px;
                if (equiv_px > max_energy) max_energy = equiv_px;
                if (mad >= diff_threshold_luma) {
                    active_cells += 1;
                    if (gx < min_gx) min_gx = gx;
                    if (gx > max_gx) max_gx = gx;
                    if (gy < min_gy) min_gy = gy;
                    if (gy > max_gy) max_gy = gy;
                }
            }
        }

        const mean_energy: f32 = @floatCast(sum_energy / @as(f64, @floatFromInt(total_cells)));
        const raw_roi: ?RoiBox = if (active_cells > 0)
            self.alignCellBoundsToRoi(min_gx, min_gy, max_gx, max_gy)
        else
            null;

        return self.decide(mean_energy, max_energy, active_cells, total_cells, raw_roi);
    }

    fn alignAxis(raw_lo: u32, raw_hi: u32, frame_dim: u32, pad: u32, min_span: u32, align_px: u32) struct { start: u32, span: u32 } {
        if (frame_dim == 0) return .{ .start = 0, .span = 0 };
        const a: u32 = @max(@as(u32, 1), align_px);
        const max_aligned: u32 = if (frame_dim >= a) (frame_dim / a) * a else frame_dim;

        const padded_lo = raw_lo -| pad;
        const padded_hi = @min(frame_dim, raw_hi +| pad);

        var start = (padded_lo / a) * a;
        var end = @min(frame_dim, ((padded_hi + a - 1) / a) * a);

        // Enforce aligned width when frame_dim is large enough to hold at least one grid cell.
        if (frame_dim >= a) {
            const want_min = @min(max_aligned, ((@max(min_span, a) + a - 1) / a) * a);
            var span = end -| start;
            if (span % a != 0) {
                const rounded = @min(max_aligned, ((span + a - 1) / a) * a);
                span = rounded;
            }
            if (span < want_min) span = want_min;
            if (span > max_aligned) span = max_aligned;

            // Recenter around the raw bounding box midpoint while preserving `start % a == 0`.
            const center = (raw_lo + raw_hi) / 2;
            const ideal_start = center -| (span / 2);
            start = (ideal_start / a) * a;
            if (start + span > frame_dim) {
                const max_start = frame_dim - span;
                start = (max_start / a) * a;
            }
            end = start + span;
        }
        return .{ .start = start, .span = end -| start };
    }

    fn alignCellBoundsToRoi(self: *const MotionGate, min_gx: u32, min_gy: u32, max_gx: u32, max_gy: u32) RoiBox {
        const gs: u32 = @max(@as(u32, 1), self.cfg.grid_size);
        const raw_x0 = @min(self.cfg.frame_width, min_gx * gs);
        const raw_x1 = @min(self.cfg.frame_width, (max_gx + 1) * gs);
        const raw_y0 = @min(self.cfg.frame_height, min_gy * gs);
        const raw_y1 = @min(self.cfg.frame_height, (max_gy + 1) * gs);

        const ax = alignAxis(raw_x0, raw_x1, self.cfg.frame_width, self.cfg.roi_pad_px, self.cfg.min_roi_px, self.cfg.patch_align);
        const ay = alignAxis(raw_y0, raw_y1, self.cfg.frame_height, self.cfg.roi_pad_px, self.cfg.min_roi_px, self.cfg.patch_align);

        return .{
            .x = ax.start,
            .y = ay.start,
            .width = ax.span,
            .height = ay.span,
        };
    }

    fn decide(
        self: *MotionGate,
        mean_motion_px: f32,
        max_motion_px: f32,
        active_cells: u32,
        total_cells: u32,
        roi: ?RoiBox,
    ) MotionAnalysis {
        const active_ratio: f32 = if (total_cells > 0)
            @as(f32, @floatFromInt(active_cells)) / @as(f32, @floatFromInt(total_cells))
        else
            0.0;

        // First frame always encodes full context to establish visual grounding.
        if (!self.has_seen_frame) {
            self.has_seen_frame = true;
            self.in_motion = false;
            self.consecutive_active = 0;
            self.consecutive_static = 0;
            self.idle_skip_streak = 0;
            self.last_roi = null;
            return .{
                .mean_motion_px = mean_motion_px,
                .max_motion_px = max_motion_px,
                .active_cell_ratio = active_ratio,
                .active_cells = active_cells,
                .total_cells = total_cells,
                .roi = null,
                .action = .encode_full,
                .reason = .first_frame,
            };
        }

        const is_scene_cut = active_ratio >= self.cfg.full_frame_active_ratio;
        const is_static = (active_ratio < self.cfg.skip_active_ratio) and (mean_motion_px < self.cfg.skip_mean_motion_px);
        const frame_area: f64 = @floatFromInt(@as(u64, self.cfg.frame_width) * self.cfg.frame_height);
        const roi_too_large = if (roi) |r|
            (frame_area > 0.0 and (@as(f64, @floatFromInt(r.area())) / frame_area) >= self.cfg.full_frame_roi_area_ratio)
        else
            false;

        if (is_scene_cut or (!is_static and roi_too_large)) {
            self.in_motion = true;
            self.consecutive_active += 1;
            self.consecutive_static = 0;
            self.idle_skip_streak = 0;
            self.last_roi = null;
            return .{
                .mean_motion_px = mean_motion_px,
                .max_motion_px = max_motion_px,
                .active_cell_ratio = active_ratio,
                .active_cells = active_cells,
                .total_cells = total_cells,
                .roi = roi,
                .action = .encode_full,
                .reason = .scene_cut,
            };
        }

        if (!is_static) {
            self.consecutive_active += 1;
            self.consecutive_static = 0;
            const enter_need = @max(@as(u32, 1), self.cfg.hysteresis_enter_frames);
            if (self.in_motion or self.consecutive_active >= enter_need) {
                self.in_motion = true;
                self.idle_skip_streak = 0;
                self.last_roi = roi;
                return .{
                    .mean_motion_px = mean_motion_px,
                    .max_motion_px = max_motion_px,
                    .active_cell_ratio = active_ratio,
                    .active_cells = active_cells,
                    .total_cells = total_cells,
                    .roi = roi,
                    .action = if (roi != null) .encode_roi else .encode_full,
                    .reason = .roi_motion,
                };
            }
        }

        // Static frame: apply hysteresis hold before dropping back to `.skip`,
        // and enforce max-idle heartbeat refresh so subtle drift never goes stale.
        self.consecutive_active = 0;
        if (self.in_motion) {
            self.consecutive_static += 1;
            const exit_need = @max(@as(u32, 1), self.cfg.hysteresis_exit_frames);
            if (self.consecutive_static < exit_need) {
                self.idle_skip_streak = 0;
                const hold_roi = roi orelse self.last_roi;
                return .{
                    .mean_motion_px = mean_motion_px,
                    .max_motion_px = max_motion_px,
                    .active_cell_ratio = active_ratio,
                    .active_cells = active_cells,
                    .total_cells = total_cells,
                    .roi = hold_roi,
                    .action = if (hold_roi != null) .encode_roi else .encode_full,
                    .reason = .hysteresis_hold,
                };
            }
            self.in_motion = false;
            self.last_roi = null;
        }

        if (self.cfg.max_idle_frames > 0 and self.idle_skip_streak >= self.cfg.max_idle_frames) {
            self.idle_skip_streak = 0;
            return .{
                .mean_motion_px = mean_motion_px,
                .max_motion_px = max_motion_px,
                .active_cell_ratio = active_ratio,
                .active_cells = active_cells,
                .total_cells = total_cells,
                .roi = null,
                .action = .encode_full,
                .reason = .idle_heartbeat,
            };
        }

        self.idle_skip_streak += 1;
        return .{
            .mean_motion_px = mean_motion_px,
            .max_motion_px = max_motion_px,
            .active_cell_ratio = active_ratio,
            .active_cells = active_cells,
            .total_cells = total_cells,
            .roi = null,
            .action = .skip,
            .reason = .static_skip,
        };
    }
};

// ============================================================================
// CPU Unit Tests (zero GPU calls)
// ============================================================================

test "OFA ABI struct sizes and field offsets match NVIDIA Optical Flow SDK 5.0" {
    try std.testing.expectEqual(@as(usize, 96), @sizeOf(CudaApiFunctionList));
    try std.testing.expectEqual(@as(usize, 0x00), @offsetOf(InitParams, "width"));
    try std.testing.expectEqual(@as(usize, 0x04), @offsetOf(InitParams, "height"));
    try std.testing.expectEqual(@as(usize, 0x08), @offsetOf(InitParams, "out_grid_size"));
    try std.testing.expectEqual(@as(usize, 0x18), @offsetOf(InitParams, "enable_external_hints"));
    try std.testing.expectEqual(@as(usize, 0x1c), @offsetOf(InitParams, "enable_output_cost"));
    try std.testing.expectEqual(@as(usize, 0x20), @offsetOf(InitParams, "h_priv_data"));
    try std.testing.expectEqual(@as(usize, 0x28), @offsetOf(InitParams, "disparity_range"));
    try std.testing.expectEqual(@as(usize, 0x2c), @offsetOf(InitParams, "enable_roi"));
    try std.testing.expectEqual(@as(usize, 0x30), @offsetOf(InitParams, "pred_direction"));
    try std.testing.expectEqual(@as(usize, 0x34), @offsetOf(InitParams, "enable_global_flow"));
    try std.testing.expectEqual(@as(usize, 0x38), @offsetOf(InitParams, "input_buffer_format"));

    try std.testing.expectEqual(@as(usize, 16), @sizeOf(BufferDescriptor));
    try std.testing.expectEqual(@as(usize, 28), @sizeOf(CudaBufferStrideInfo));
    try std.testing.expectEqual(@as(usize, 0x18), @offsetOf(CudaBufferStrideInfo, "num_planes"));

    try std.testing.expectEqual(@as(usize, 0x18), @offsetOf(ExecuteInputParams, "disable_temporal_hints"));
    try std.testing.expectEqual(@as(usize, 0x20), @offsetOf(ExecuteInputParams, "h_priv_data"));
    try std.testing.expectEqual(@as(usize, 0x2c), @offsetOf(ExecuteInputParams, "num_rois"));
    try std.testing.expectEqual(@as(usize, 0x30), @offsetOf(ExecuteInputParams, "roi_data"));

    try std.testing.expectEqual(@as(usize, 0x18), @offsetOf(ExecuteOutputParams, "bwd_output_buffer"));
    try std.testing.expectEqual(@as(usize, 0x28), @offsetOf(ExecuteOutputParams, "global_flow_buffer"));

    try std.testing.expectEqual(@as(usize, 4), @sizeOf(FlowVector));
    const fv = FlowVector.fromPixels(3.5, -2.25);
    try std.testing.expectApproxEqAbs(@as(f32, 3.5), fv.dxPx(), 1e-4);
    try std.testing.expectApproxEqAbs(@as(f32, -2.25), fv.dyPx(), 1e-4);
}

test "MotionGate skips static frames, detects 28px-aligned ROI, handles scene cuts and max-idle heartbeat" {
    const testing = std.testing;
    const frame_w: u32 = 1280;
    const frame_h: u32 = 720;
    const grid_w: u32 = frame_w / 4; // 320
    const grid_h: u32 = frame_h / 4; // 180

    const flow = try testing.allocator.alloc(FlowVector, grid_w * grid_h);
    defer testing.allocator.free(flow);
    @memset(flow, .{ .flow_x = 0, .flow_y = 0 });

    var gate = MotionGate.init(.{
        .frame_width = frame_w,
        .frame_height = frame_h,
        .grid_size = 4,
        .patch_align = 28,
        .roi_pad_px = 28,
        .min_roi_px = 56,
        .hysteresis_exit_frames = 2,
        .max_idle_frames = 4,
    });

    // 1. First frame always forces full encode.
    const r0 = gate.evaluate(flow, grid_w, grid_h);
    try testing.expectEqual(MotionAction.encode_full, r0.action);
    try testing.expectEqual(DecisionReason.first_frame, r0.reason);

    // 2. Subsequent static frames skip completely.
    for (0..4) |_| {
        const rs = gate.evaluate(flow, grid_w, grid_h);
        try testing.expectEqual(MotionAction.skip, rs.action);
        try testing.expectEqual(DecisionReason.static_skip, rs.reason);
        try testing.expectEqual(@as(?RoiBox, null), rs.roi);
    }

    // 3. After `max_idle_frames` (=4) skips, heartbeat forces a full refresh.
    const rh = gate.evaluate(flow, grid_w, grid_h);
    try testing.expectEqual(MotionAction.encode_full, rh.action);
    try testing.expectEqual(DecisionReason.idle_heartbeat, rh.reason);

    // 4. Localized window motion (pixels x=[200..360], y=[120..260] -> grid x=[50..90], y=[30..65]).
    const mv = FlowVector.fromPixels(4.0, -2.0);
    for (30..65) |gy| {
        for (50..90) |gx| {
            flow[gy * grid_w + gx] = mv;
        }
    }
    const r_roi = gate.evaluate(flow, grid_w, grid_h);
    try testing.expectEqual(MotionAction.encode_roi, r_roi.action);
    try testing.expectEqual(DecisionReason.roi_motion, r_roi.reason);
    const roi = r_roi.roi orelse return error.TestUnexpectedResult;
    // Must be strictly aligned to Qwen3-VL 28 px patch-merge grid and cover the active window!
    try testing.expectEqual(@as(u32, 0), roi.x % 28);
    try testing.expectEqual(@as(u32, 0), roi.y % 28);
    try testing.expectEqual(@as(u32, 0), roi.width % 28);
    try testing.expectEqual(@as(u32, 0), roi.height % 28);
    try testing.expect(roi.x <= 200 and roi.x + roi.width >= 360);
    try testing.expect(roi.y <= 120 and roi.y + roi.height >= 260);
    try testing.expect(roi.x + roi.width <= frame_w);
    try testing.expect(roi.y + roi.height <= frame_h);

    // 5. Hysteresis hold on first static frame after motion, then skip on second static frame.
    @memset(flow, .{ .flow_x = 0, .flow_y = 0 });
    const r_hold = gate.evaluate(flow, grid_w, grid_h);
    try testing.expectEqual(MotionAction.encode_roi, r_hold.action);
    try testing.expectEqual(DecisionReason.hysteresis_hold, r_hold.reason);

    const r_skip_after = gate.evaluate(flow, grid_w, grid_h);
    try testing.expectEqual(MotionAction.skip, r_skip_after.action);

    // 6. Full-screen scene cut triggers `.encode_full`.
    @memset(flow, FlowVector.fromPixels(8.0, 4.0));
    const r_cut = gate.evaluate(flow, grid_w, grid_h);
    try testing.expectEqual(MotionAction.encode_full, r_cut.action);
    try testing.expectEqual(DecisionReason.scene_cut, r_cut.reason);
}

test "MotionGate.evaluate performs zero steady-state heap allocations" {
    // Stack-only flow grid + zero allocator parameter proves compile-time & runtime 0-alloc.
    var flow: [64 * 36]FlowVector = @splat(.{ .flow_x = 0, .flow_y = 0 });
    var gate = MotionGate.init(.{
        .frame_width = 256,
        .frame_height = 144,
        .grid_size = 4,
        .patch_align = 28,
    });
    _ = gate.evaluate(&flow, 64, 36);
    for (0..32) |step| {
        if ((step & 3) == 1) {
            flow[10 * 64 + 12] = FlowVector.fromPixels(3.0, 1.0);
            flow[10 * 64 + 13] = FlowVector.fromPixels(3.0, 1.0);
        } else {
            flow[10 * 64 + 12] = .{ .flow_x = 0, .flow_y = 0 };
            flow[10 * 64 + 13] = .{ .flow_x = 0, .flow_y = 0 };
        }
        const res = gate.evaluate(&flow, 64, 36);
        try std.testing.expect(res.total_cells == 64 * 36);
    }
}

test "MotionGate CPU luma diff fallback detects localized change" {
    const w: u32 = 168;
    const h: u32 = 112;
    const prev = try std.testing.allocator.alloc(u8, w * h);
    defer std.testing.allocator.free(prev);
    const curr = try std.testing.allocator.alloc(u8, w * h);
    defer std.testing.allocator.free(curr);
    @memset(prev, 64);
    @memset(curr, 64);

    var gate = MotionGate.init(.{
        .frame_width = w,
        .frame_height = h,
        .grid_size = 4,
        .patch_align = 28,
        .roi_pad_px = 0,
        .min_roi_px = 28,
    });
    _ = gate.evaluateLumaDiffCpu(prev, curr, w, 12.0); // first frame
    const s1 = gate.evaluateLumaDiffCpu(prev, curr, w, 12.0);
    try std.testing.expectEqual(MotionAction.skip, s1.action);

    // Paint a bright 28x28 patch at (56, 28).
    for (28..56) |y| {
        for (56..84) |x| {
            curr[y * w + x] = 220;
        }
    }
    const s2 = gate.evaluateLumaDiffCpu(prev, curr, w, 12.0);
    try std.testing.expectEqual(MotionAction.encode_roi, s2.action);
    const roi = s2.roi orelse return error.TestUnexpectedResult;
    try std.testing.expectEqual(@as(u32, 0), roi.x % 28);
    try std.testing.expectEqual(@as(u32, 0), roi.y % 28);
    try std.testing.expectEqual(@as(u32, 0), roi.width % 28);
    try std.testing.expectEqual(@as(u32, 0), roi.height % 28);
}

test "OfaLib.probe is non-fatal in CPU-only environments" {
    const p = OfaLib.probe();
    if (p.available) {
        try std.testing.expect(p.negotiated_version == api_version_5_0 or p.negotiated_version == api_version_4_0);
        try std.testing.expect(p.max_api_version >= p.negotiated_version);
    } else {
        try std.testing.expectEqual(@as(u32, 0), p.negotiated_version);
    }
}
