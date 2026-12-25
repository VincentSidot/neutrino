//! Raw CUDA Driver API: hand-written `extern` declarations for the subset
//! neutrino uses, opaque handles, enums, and `CUresult` -> `Error`.
//!
//! Written from `/opt/cuda/include/cuda.h` (toolkit 13.4, CUDA_VERSION 13040)
//! without `@cImport`, so the build needs no toolkit headers. Many entry points
//! are `#define`d to versioned symbols in the header; the versioned name is
//! bound here (e.g. `cuMemAlloc` -> `cuMemAlloc_v2`) and each one was checked
//! with `nm -D /usr/lib/libcuda.so.1` (driver 620.70.06). The per-thread
//! default-stream variants (`_ptds`/`_ptsz`) are not used: the header selects
//! them only under `CUDA_API_PER_THREAD_DEFAULT_STREAM`.

const std = @import("std");

const log = std.log.scoped(.cuda);

// ---- Handles -----------------------------------------------------------------

/// `CUdevice`: a device handle (an `int` in cuda.h, obtained from
/// `cuDeviceGet`; distinct from the ordinal).
pub const Device = enum(c_int) { _ };
/// `CUdeviceptr`: a device virtual address (64-bit on every supported host).
pub const DevicePtr = u64;
/// `CUcontext`.
pub const Context = *opaque {};
/// `CUmodule`.
pub const Module = *opaque {};
/// `CUfunction`.
pub const Function = *opaque {};
/// `CUstream`. `null` is the legacy default stream.
pub const Stream = *opaque {};
/// `CUevent`.
pub const Event = *opaque {};
/// `CUgraph`.
pub const Graph = *opaque {};
/// `CUgraphNode`.
pub const GraphNode = *opaque {};
/// `CUgraphExec`.
pub const GraphExec = *opaque {};

// ---- Enums and flags -----------------------------------------------------------

/// `CUresult`, every code of cuda.h 13.4. Non-exhaustive: a newer driver may
/// return codes this file does not know.
pub const Result = enum(c_int) {
    success = 0,
    invalid_value = 1,
    out_of_memory = 2,
    not_initialized = 3,
    deinitialized = 4,
    profiler_disabled = 5,
    profiler_not_initialized = 6,
    profiler_already_started = 7,
    profiler_already_stopped = 8,
    stub_library = 34,
    call_requires_newer_driver = 36,
    device_unavailable = 46,
    multicast_resource_full = 47,
    no_device = 100,
    invalid_device = 101,
    device_not_licensed = 102,
    invalid_image = 200,
    invalid_context = 201,
    context_already_current = 202,
    map_failed = 205,
    unmap_failed = 206,
    array_is_mapped = 207,
    already_mapped = 208,
    no_binary_for_gpu = 209,
    already_acquired = 210,
    not_mapped = 211,
    not_mapped_as_array = 212,
    not_mapped_as_pointer = 213,
    ecc_uncorrectable = 214,
    unsupported_limit = 215,
    context_already_in_use = 216,
    peer_access_unsupported = 217,
    invalid_ptx = 218,
    invalid_graphics_context = 219,
    nvlink_uncorrectable = 220,
    jit_compiler_not_found = 221,
    unsupported_ptx_version = 222,
    jit_compilation_disabled = 223,
    unsupported_exec_affinity = 224,
    unsupported_devside_sync = 225,
    contained = 226,
    insufficient_loader_version = 227,
    invalid_source = 300,
    file_not_found = 301,
    shared_object_symbol_not_found = 302,
    shared_object_init_failed = 303,
    operating_system = 304,
    invalid_handle = 400,
    illegal_state = 401,
    lossy_query = 402,
    not_found = 500,
    not_ready = 600,
    illegal_address = 700,
    launch_out_of_resources = 701,
    launch_timeout = 702,
    launch_incompatible_texturing = 703,
    peer_access_already_enabled = 704,
    peer_access_not_enabled = 705,
    primary_context_active = 708,
    context_is_destroyed = 709,
    assert = 710,
    too_many_peers = 711,
    host_memory_already_registered = 712,
    host_memory_not_registered = 713,
    hardware_stack_error = 714,
    illegal_instruction = 715,
    misaligned_address = 716,
    invalid_address_space = 717,
    invalid_pc = 718,
    launch_failed = 719,
    cooperative_launch_too_large = 720,
    tensor_memory_leak = 721,
    not_permitted = 800,
    not_supported = 801,
    system_not_ready = 802,
    system_driver_mismatch = 803,
    compat_not_supported_on_device = 804,
    mps_connection_failed = 805,
    mps_rpc_failure = 806,
    mps_server_not_ready = 807,
    mps_max_clients_reached = 808,
    mps_max_connections_reached = 809,
    mps_client_terminated = 810,
    cdp_not_supported = 811,
    cdp_version_mismatch = 812,
    stream_capture_unsupported = 900,
    stream_capture_invalidated = 901,
    stream_capture_merge = 902,
    stream_capture_unmatched = 903,
    stream_capture_unjoined = 904,
    stream_capture_isolation = 905,
    stream_capture_implicit = 906,
    captured_event = 907,
    stream_capture_wrong_thread = 908,
    timeout = 909,
    graph_exec_update_failure = 910,
    external_device = 911,
    invalid_cluster_size = 912,
    function_not_loaded = 913,
    invalid_resource_type = 914,
    invalid_resource_configuration = 915,
    key_rotation = 916,
    stream_detached = 917,
    graph_recapture_failure = 918,
    fabric_not_ready = 919,
    unknown = 999,
    _,
};

/// `CUdevice_attribute`: only the attributes neutrino reads are named.
pub const DeviceAttribute = enum(c_int) {
    max_threads_per_block = 1,
    max_shared_memory_per_block = 8,
    warp_size = 10,
    clock_rate = 13,
    multiprocessor_count = 16,
    can_map_host_memory = 19,
    memory_clock_rate = 36,
    global_memory_bus_width = 37,
    l2_cache_size = 38,
    max_threads_per_multiprocessor = 39,
    unified_addressing = 41,
    compute_capability_major = 75,
    compute_capability_minor = 76,
    /// `CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_MULTIPROCESSOR`.
    max_shared_memory_per_sm = 81,
    /// `CU_DEVICE_ATTRIBUTE_MAX_REGISTERS_PER_MULTIPROCESSOR`.
    max_registers_per_sm = 82,
    cooperative_launch = 95,
    /// `CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN`.
    max_shared_memory_optin = 97,
    _,
};

/// `CUjit_option`: the options passed to `cuModuleLoadDataEx`.
pub const JitOption = enum(c_int) {
    max_registers = 0,
    threads_per_block = 1,
    /// Out: wall-clock time of the compile and link, as an f32 in ms,
    /// written over the option value.
    wall_time = 2,
    info_log_buffer = 3,
    /// In: buffer size in bytes. Out: bytes written (unsigned int).
    info_log_buffer_size_bytes = 4,
    error_log_buffer = 5,
    /// In: buffer size in bytes. Out: bytes written (unsigned int).
    error_log_buffer_size_bytes = 6,
    optimization_level = 7,
    target_from_cucontext = 8,
    target = 9,
    fallback_strategy = 10,
    generate_debug_info = 11,
    log_verbose = 12,
    generate_line_info = 13,
    cache_mode = 14,
    _,
};

/// `CUstreamCaptureMode`.
pub const StreamCaptureMode = enum(c_int) {
    global = 0,
    thread_local = 1,
    relaxed = 2,
};

/// Scheduling policy bits of `CUctx_flags` (`CU_CTX_SCHED_*`).
pub const SchedulePolicy = enum(u3) {
    auto = 0,
    spin = 1,
    yield = 2,
    blocking_sync = 4,
};

/// `CUctx_flags` as passed to `cuCtxCreate`.
pub const ContextFlags = packed struct(c_uint) {
    sched: SchedulePolicy = .auto,
    /// `CU_CTX_MAP_HOST` (0x08). Deprecated since CUDA 11: mapping is always on.
    map_host: bool = false,
    /// `CU_CTX_LMEM_RESIZE_TO_MAX` (0x10).
    lmem_resize_to_max: bool = false,
    reserved: u27 = 0,
};

/// `CU_MEMHOSTALLOC_*` flags of `cuMemHostAlloc`.
pub const HostAllocFlags = packed struct(c_uint) {
    /// 0x01: pinned for every context, not only the current one.
    portable: bool = false,
    /// 0x02: mapped into the device address space (`cuMemHostGetDevicePointer`).
    devicemap: bool = false,
    /// 0x04: write-combined; fast host writes and PCIe reads, slow host reads.
    writecombined: bool = false,
    reserved: u29 = 0,
};

/// `CU_MEMHOSTREGISTER_*` flags of `cuMemHostRegister` (`#138`).
pub const HostRegisterFlags = packed struct(c_uint) {
    /// 0x01: pinned for every context, not only the current one.
    portable: bool = false,
    /// 0x02: mapped into the device address space.
    devicemap: bool = false,
    /// 0x04: memory is I/O memory.
    io_memory: bool = false,
    /// 0x08: memory is read-only (`MAP_SHARED` `PROT_READ` file mappings).
    read_only: bool = false,
    reserved: u28 = 0,
};

/// `CUstream_flags` of `cuStreamCreate`.
pub const StreamFlags = packed struct(c_uint) {
    /// 0x1: no implicit synchronisation with the legacy default stream.
    non_blocking: bool = false,
    reserved: u31 = 0,
};

/// `CUevent_flags` of `cuEventCreate`.
pub const EventFlags = packed struct(c_uint) {
    /// 0x1: synchronise by blocking the host thread instead of spinning.
    blocking_sync: bool = false,
    /// 0x2: no timing data; cheaper record/wait.
    disable_timing: bool = false,
    /// 0x4: usable across processes; requires `disable_timing`.
    interprocess: bool = false,
    reserved: u29 = 0,
};

/// `CUgraphInstantiate_flags` of `cuGraphInstantiateWithFlags`.
pub const GraphInstantiateFlags = packed struct(c_ulonglong) {
    /// 0x1
    auto_free_on_launch: bool = false,
    /// 0x2
    upload: bool = false,
    /// 0x4
    device_launch: bool = false,
    /// 0x8
    use_node_priority: bool = false,
    reserved: u60 = 0,
};

// ---- Entry points --------------------------------------------------------------
// Argument names follow cuda.h. Every function returns `CUresult`.

/// `cuInit`.
pub extern "cuda" fn cuInit(flags: c_uint) callconv(.c) Result;
/// `cuDriverGetVersion`.
pub extern "cuda" fn cuDriverGetVersion(driver_version: *c_int) callconv(.c) Result;
/// `cuGetErrorName`. Does not need `cuInit`.
pub extern "cuda" fn cuGetErrorName(result: Result, str: *?[*:0]const u8) callconv(.c) Result;
/// `cuGetErrorString`. Does not need `cuInit`.
pub extern "cuda" fn cuGetErrorString(result: Result, str: *?[*:0]const u8) callconv(.c) Result;

/// `cuDeviceGetCount`.
pub extern "cuda" fn cuDeviceGetCount(count: *c_int) callconv(.c) Result;
/// `cuDeviceGet`.
pub extern "cuda" fn cuDeviceGet(device: *Device, ordinal: c_int) callconv(.c) Result;
/// `cuDeviceGetName`.
pub extern "cuda" fn cuDeviceGetName(name: [*]u8, len: c_int, dev: Device) callconv(.c) Result;
/// `cuDeviceTotalMem` (header: `cuDeviceTotalMem_v2`).
pub extern "cuda" fn cuDeviceTotalMem_v2(bytes: *usize, dev: Device) callconv(.c) Result;
/// `cuDeviceGetAttribute`.
pub extern "cuda" fn cuDeviceGetAttribute(pi: *c_int, attrib: DeviceAttribute, dev: Device) callconv(.c) Result;

/// `cuCtxCreate` (header: `cuCtxCreate_v4`). `ctx_create_params` may be null
/// for a regular context.
pub extern "cuda" fn cuCtxCreate_v4(pctx: *?Context, ctx_create_params: ?*anyopaque, flags: ContextFlags, dev: Device) callconv(.c) Result;
/// `cuCtxDestroy` (header: `cuCtxDestroy_v2`).
pub extern "cuda" fn cuCtxDestroy_v2(ctx: Context) callconv(.c) Result;
/// `cuCtxSetCurrent`. `null` unbinds the calling thread.
pub extern "cuda" fn cuCtxSetCurrent(ctx: ?Context) callconv(.c) Result;
/// `cuCtxGetCurrent`. Returns `null` when no context is bound to the calling thread.
pub extern "cuda" fn cuCtxGetCurrent(pctx: *?Context) callconv(.c) Result;
/// `cuCtxSynchronize`.
pub extern "cuda" fn cuCtxSynchronize() callconv(.c) Result;
/// `cuCtxGetStreamPriorityRange`: lower numerical values mean higher priority.
pub extern "cuda" fn cuCtxGetStreamPriorityRange(least_priority: *c_int, greatest_priority: *c_int) callconv(.c) Result;
/// `cuMemGetInfo` (header: `cuMemGetInfo_v2`).
pub extern "cuda" fn cuMemGetInfo_v2(free: *usize, total: *usize) callconv(.c) Result;

/// `cuModuleLoadDataEx`. `image` is NUL-terminated PTX text or a cubin/fatbin.
pub extern "cuda" fn cuModuleLoadDataEx(
    module: *?Module,
    image: *const anyopaque,
    num_options: c_uint,
    options: ?[*]const JitOption,
    option_values: ?[*]?*anyopaque,
) callconv(.c) Result;
/// `cuModuleUnload`.
pub extern "cuda" fn cuModuleUnload(hmod: Module) callconv(.c) Result;
/// `cuModuleGetFunction`.
pub extern "cuda" fn cuModuleGetFunction(hfunc: *?Function, hmod: Module, name: [*:0]const u8) callconv(.c) Result;
/// `cuFuncSetAttribute` (`CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES = 8`).
pub extern "cuda" fn cuFuncSetAttribute(hfunc: Function, attrib: c_int, value: c_int) callconv(.c) Result;

/// `cuMemAlloc` (header: `cuMemAlloc_v2`).
pub extern "cuda" fn cuMemAlloc_v2(dptr: *DevicePtr, bytesize: usize) callconv(.c) Result;
/// `cuMemFree` (header: `cuMemFree_v2`).
pub extern "cuda" fn cuMemFree_v2(dptr: DevicePtr) callconv(.c) Result;
/// `cuMemsetD8` (header: `cuMemsetD8_v2`).
pub extern "cuda" fn cuMemsetD8_v2(dst_device: DevicePtr, uc: u8, count: usize) callconv(.c) Result;
/// `cuMemsetD32` (header: `cuMemsetD32_v2`).
pub extern "cuda" fn cuMemsetD32_v2(dst_device: DevicePtr, ui: c_uint, count: usize) callconv(.c) Result;
/// `cuMemsetD8Async`.
pub extern "cuda" fn cuMemsetD8Async(dst_device: DevicePtr, uc: u8, count: usize, stream: ?Stream) callconv(.c) Result;
/// `cuMemsetD32Async`.
pub extern "cuda" fn cuMemsetD32Async(dst_device: DevicePtr, ui: c_uint, count: usize, stream: ?Stream) callconv(.c) Result;

/// `cuMemAllocHost` (header: `cuMemAllocHost_v2`): page-locked host memory.
pub extern "cuda" fn cuMemAllocHost_v2(pp: *?*anyopaque, bytesize: usize) callconv(.c) Result;
/// `cuMemFreeHost`: frees memory from `cuMemAllocHost` or `cuMemHostAlloc`.
pub extern "cuda" fn cuMemFreeHost(ptr: *anyopaque) callconv(.c) Result;
/// `cuMemHostAlloc`.
pub extern "cuda" fn cuMemHostAlloc(pp: *?*anyopaque, bytesize: usize, flags: HostAllocFlags) callconv(.c) Result;
/// `cuMemHostGetDevicePointer` (header: `cuMemHostGetDevicePointer_v2`).
/// `flags` must be 0.
pub extern "cuda" fn cuMemHostGetDevicePointer_v2(pdptr: *DevicePtr, ptr: *anyopaque, flags: c_uint) callconv(.c) Result;
/// `cuMemHostRegister` (header: `cuMemHostRegister_v2`): page-locks an existing host range (`#138`).
pub extern "cuda" fn cuMemHostRegister_v2(ptr: *anyopaque, bytesize: usize, flags: HostRegisterFlags) callconv(.c) Result;
/// `cuMemHostUnregister`: unpins a range registered with `cuMemHostRegister_v2` (`#138`).
pub extern "cuda" fn cuMemHostUnregister(ptr: *anyopaque) callconv(.c) Result;

/// `cuMemcpyHtoD` (header: `cuMemcpyHtoD_v2`).
pub extern "cuda" fn cuMemcpyHtoD_v2(dst_device: DevicePtr, src_host: *const anyopaque, byte_count: usize) callconv(.c) Result;
/// `cuMemcpyDtoH` (header: `cuMemcpyDtoH_v2`).
pub extern "cuda" fn cuMemcpyDtoH_v2(dst_host: *anyopaque, src_device: DevicePtr, byte_count: usize) callconv(.c) Result;
/// `cuMemcpyHtoDAsync` (header: `cuMemcpyHtoDAsync_v2`).
pub extern "cuda" fn cuMemcpyHtoDAsync_v2(dst_device: DevicePtr, src_host: *const anyopaque, byte_count: usize, stream: ?Stream) callconv(.c) Result;
/// `cuMemcpyDtoHAsync` (header: `cuMemcpyDtoHAsync_v2`).
pub extern "cuda" fn cuMemcpyDtoHAsync_v2(dst_host: *anyopaque, src_device: DevicePtr, byte_count: usize, stream: ?Stream) callconv(.c) Result;
/// `cuMemcpyDtoD` (header: `cuMemcpyDtoD_v2`).
pub extern "cuda" fn cuMemcpyDtoD_v2(dst_device: DevicePtr, src_device: DevicePtr, byte_count: usize) callconv(.c) Result;
/// `cuMemcpyDtoDAsync` (header: `cuMemcpyDtoDAsync_v2`).
pub extern "cuda" fn cuMemcpyDtoDAsync_v2(dst_device: DevicePtr, src_device: DevicePtr, byte_count: usize, stream: ?Stream) callconv(.c) Result;

/// `cuStreamCreate`.
pub extern "cuda" fn cuStreamCreate(phstream: *?Stream, flags: StreamFlags) callconv(.c) Result;
/// `cuStreamCreateWithPriority`: lower `priority` means higher scheduling priority.
pub extern "cuda" fn cuStreamCreateWithPriority(phstream: *?Stream, flags: StreamFlags, priority: c_int) callconv(.c) Result;
/// `cuStreamDestroy` (header: `cuStreamDestroy_v2`).
pub extern "cuda" fn cuStreamDestroy_v2(stream: Stream) callconv(.c) Result;
/// `cuStreamSynchronize`.
pub extern "cuda" fn cuStreamSynchronize(stream: ?Stream) callconv(.c) Result;
/// `cuStreamQuery`: `success` when idle, `not_ready` while work is pending.
pub extern "cuda" fn cuStreamQuery(stream: ?Stream) callconv(.c) Result;
/// `cuStreamWaitEvent`: makes all future work submitted to `stream` wait for `event` on the GPU.
pub extern "cuda" fn cuStreamWaitEvent(stream: ?Stream, event: Event, flags: c_uint) callconv(.c) Result;

/// `cuLaunchKernel`. `kernel_params[i]` points at the value of parameter `i`;
/// the driver copies the values before returning.
pub extern "cuda" fn cuLaunchKernel(
    func: Function,
    grid_dim_x: c_uint,
    grid_dim_y: c_uint,
    grid_dim_z: c_uint,
    block_dim_x: c_uint,
    block_dim_y: c_uint,
    block_dim_z: c_uint,
    shared_mem_bytes: c_uint,
    stream: ?Stream,
    kernel_params: ?[*]const ?*anyopaque,
    extra: ?[*]const ?*anyopaque,
) callconv(.c) Result;

/// `cuEventCreate`.
pub extern "cuda" fn cuEventCreate(phevent: *?Event, flags: EventFlags) callconv(.c) Result;
/// `cuEventRecord`.
pub extern "cuda" fn cuEventRecord(event: Event, stream: ?Stream) callconv(.c) Result;
/// `cuEventSynchronize`.
pub extern "cuda" fn cuEventSynchronize(event: Event) callconv(.c) Result;
/// `cuEventQuery`: `success` when reached, `not_ready` otherwise.
pub extern "cuda" fn cuEventQuery(event: Event) callconv(.c) Result;
/// `cuEventElapsedTime` (header: `cuEventElapsedTime_v2`), in ms.
pub extern "cuda" fn cuEventElapsedTime_v2(milliseconds: *f32, start: Event, end: Event) callconv(.c) Result;
/// `cuEventDestroy` (header: `cuEventDestroy_v2`).
pub extern "cuda" fn cuEventDestroy_v2(event: Event) callconv(.c) Result;

/// `cuStreamBeginCapture` (header: `cuStreamBeginCapture_v2`).
pub extern "cuda" fn cuStreamBeginCapture_v2(stream: Stream, mode: StreamCaptureMode) callconv(.c) Result;
/// `cuStreamEndCapture`.
pub extern "cuda" fn cuStreamEndCapture(stream: Stream, phgraph: *?Graph) callconv(.c) Result;
/// `cuGraphInstantiate` (header: `cuGraphInstantiateWithFlags`).
pub extern "cuda" fn cuGraphInstantiateWithFlags(phgraph_exec: *?GraphExec, graph: Graph, flags: GraphInstantiateFlags) callconv(.c) Result;
/// `cuGraphLaunch`.
pub extern "cuda" fn cuGraphLaunch(graph_exec: GraphExec, stream: ?Stream) callconv(.c) Result;
/// `cuGraphGetNodes`: with `nodes == null`, writes the node count only.
pub extern "cuda" fn cuGraphGetNodes(graph: Graph, nodes: ?[*]?GraphNode, num_nodes: *usize) callconv(.c) Result;
/// `cuGraphDestroy`.
pub extern "cuda" fn cuGraphDestroy(graph: Graph) callconv(.c) Result;
/// `cuGraphExecDestroy`.
pub extern "cuda" fn cuGraphExecDestroy(graph_exec: GraphExec) callconv(.c) Result;

// ---- Errors ----------------------------------------------------------------------

/// Errors of the driver API. Codes worth handling differently get their own
/// error; every other non-success code maps to `CudaOther`, which `check`
/// logs with its numeric value and driver name (the raw `extern` functions
/// above return the `Result` itself when a caller needs the exact code).
pub const Error = error{
    InvalidValue,
    OutOfMemory,
    NotInitialized,
    Deinitialized,
    StubLibrary,
    CallRequiresNewerDriver,
    NoDevice,
    InvalidDevice,
    InvalidImage,
    InvalidContext,
    NoBinaryForGpu,
    InvalidPtx,
    JitCompilerNotFound,
    UnsupportedPtxVersion,
    JitCompilationDisabled,
    InvalidSource,
    InvalidHandle,
    IllegalState,
    NotFound,
    NotReady,
    IllegalAddress,
    LaunchOutOfResources,
    LaunchTimeout,
    LaunchFailed,
    ContextIsDestroyed,
    DeviceAssert,
    HardwareStackError,
    IllegalInstruction,
    MisalignedAddress,
    InvalidAddressSpace,
    InvalidPc,
    CooperativeLaunchTooLarge,
    NotPermitted,
    NotSupported,
    StreamCaptureUnsupported,
    StreamCaptureInvalidated,
    StreamCaptureMerge,
    StreamCaptureUnmatched,
    StreamCaptureUnjoined,
    StreamCaptureIsolation,
    StreamCaptureImplicit,
    CapturedEvent,
    StreamCaptureWrongThread,
    GraphExecUpdateFailure,
    Unknown,
    /// Any other code; see `check`.
    CudaOther,
};

const ErrorPair = struct { result: Result, err: Error };

/// The distinguished codes. Order is irrelevant; each side appears once.
const error_pairs = [_]ErrorPair{
    .{ .result = .invalid_value, .err = error.InvalidValue },
    .{ .result = .out_of_memory, .err = error.OutOfMemory },
    .{ .result = .not_initialized, .err = error.NotInitialized },
    .{ .result = .deinitialized, .err = error.Deinitialized },
    .{ .result = .stub_library, .err = error.StubLibrary },
    .{ .result = .call_requires_newer_driver, .err = error.CallRequiresNewerDriver },
    .{ .result = .no_device, .err = error.NoDevice },
    .{ .result = .invalid_device, .err = error.InvalidDevice },
    .{ .result = .invalid_image, .err = error.InvalidImage },
    .{ .result = .invalid_context, .err = error.InvalidContext },
    .{ .result = .no_binary_for_gpu, .err = error.NoBinaryForGpu },
    .{ .result = .invalid_ptx, .err = error.InvalidPtx },
    .{ .result = .jit_compiler_not_found, .err = error.JitCompilerNotFound },
    .{ .result = .unsupported_ptx_version, .err = error.UnsupportedPtxVersion },
    .{ .result = .jit_compilation_disabled, .err = error.JitCompilationDisabled },
    .{ .result = .invalid_source, .err = error.InvalidSource },
    .{ .result = .invalid_handle, .err = error.InvalidHandle },
    .{ .result = .illegal_state, .err = error.IllegalState },
    .{ .result = .not_found, .err = error.NotFound },
    .{ .result = .not_ready, .err = error.NotReady },
    .{ .result = .illegal_address, .err = error.IllegalAddress },
    .{ .result = .launch_out_of_resources, .err = error.LaunchOutOfResources },
    .{ .result = .launch_timeout, .err = error.LaunchTimeout },
    .{ .result = .launch_failed, .err = error.LaunchFailed },
    .{ .result = .context_is_destroyed, .err = error.ContextIsDestroyed },
    .{ .result = .assert, .err = error.DeviceAssert },
    .{ .result = .hardware_stack_error, .err = error.HardwareStackError },
    .{ .result = .illegal_instruction, .err = error.IllegalInstruction },
    .{ .result = .misaligned_address, .err = error.MisalignedAddress },
    .{ .result = .invalid_address_space, .err = error.InvalidAddressSpace },
    .{ .result = .invalid_pc, .err = error.InvalidPc },
    .{ .result = .cooperative_launch_too_large, .err = error.CooperativeLaunchTooLarge },
    .{ .result = .not_permitted, .err = error.NotPermitted },
    .{ .result = .not_supported, .err = error.NotSupported },
    .{ .result = .stream_capture_unsupported, .err = error.StreamCaptureUnsupported },
    .{ .result = .stream_capture_invalidated, .err = error.StreamCaptureInvalidated },
    .{ .result = .stream_capture_merge, .err = error.StreamCaptureMerge },
    .{ .result = .stream_capture_unmatched, .err = error.StreamCaptureUnmatched },
    .{ .result = .stream_capture_unjoined, .err = error.StreamCaptureUnjoined },
    .{ .result = .stream_capture_isolation, .err = error.StreamCaptureIsolation },
    .{ .result = .stream_capture_implicit, .err = error.StreamCaptureImplicit },
    .{ .result = .captured_event, .err = error.CapturedEvent },
    .{ .result = .stream_capture_wrong_thread, .err = error.StreamCaptureWrongThread },
    .{ .result = .graph_exec_update_failure, .err = error.GraphExecUpdateFailure },
    .{ .result = .unknown, .err = error.Unknown },
};

/// Maps a non-success code to its error. Pure: no driver call, no logging.
/// `success` maps to `CudaOther` too; callers test for it first (`check`).
pub fn errorFromResult(result: Result) Error {
    inline for (error_pairs) |pair| {
        if (result == pair.result) return pair.err;
    }
    return error.CudaOther;
}

/// Inverse of `errorFromResult`; `null` for `CudaOther`, whose code is lost.
pub fn resultFromError(err: Error) ?Result {
    inline for (error_pairs) |pair| {
        if (err == pair.err) return pair.result;
    }
    return null;
}

/// Returns the underlying `cuda.Error` when `err` represents an unrecoverable,
/// sticky CUDA context fault (such as `CUDA_ERROR_ILLEGAL_ADDRESS` / `700`)
/// after which all subsequent allocations, frees, and launches in the same
/// process fail until exit (`#168`), or `null` otherwise.
pub fn toPoisonError(err: anyerror) ?Error {
    return switch (err) {
        error.IllegalAddress => error.IllegalAddress,
        error.IllegalInstruction => error.IllegalInstruction,
        error.HardwareStackError => error.HardwareStackError,
        error.MisalignedAddress => error.MisalignedAddress,
        error.InvalidAddressSpace => error.InvalidAddressSpace,
        error.InvalidPc => error.InvalidPc,
        error.LaunchFailed => error.LaunchFailed,
        error.DeviceAssert => error.DeviceAssert,
        error.ContextIsDestroyed => error.ContextIsDestroyed,
        else => null,
    };
}

/// Returns `true` when `err` permanently poisons the active CUDA context (`#168`).
pub fn isContextPoisonError(err: anyerror) bool {
    return toPoisonError(err) != null;
}

/// Turns a `CUresult` into `Error!void`. A code without its own error is
/// logged (warn, scope `cuda`) with its number and driver name before being
/// returned as `CudaOther`, so the exact code is never silently lost.
pub fn check(result: Result) Error!void {
    if (result == .success) return;
    const err = errorFromResult(result);
    if (err == error.CudaOther) {
        var name: ?[*:0]const u8 = null;
        const name_text: []const u8 = if (cuGetErrorName(result, &name) == .success and name != null)
            std.mem.span(name.?)
        else
            "unrecognised";
        log.warn("CUDA driver returned {d} ({s})", .{ @backingInt(result), name_text });
    }
    return err;
}

test "every distinguished code maps to its own error and back" {
    inline for (error_pairs) |pair| {
        try std.testing.expectEqual(pair.err, errorFromResult(pair.result));
        try std.testing.expectEqual(pair.result, resultFromError(pair.err).?);
    }
    // One pair per error, except the catch-all.
    try std.testing.expectEqual(@typeInfo(Error).error_set.error_names.?.len - 1, error_pairs.len);
}

test "unlisted codes fall into CudaOther" {
    try std.testing.expectEqual(error.CudaOther, errorFromResult(.profiler_disabled));
    try std.testing.expectEqual(error.CudaOther, errorFromResult(.ecc_uncorrectable));
    try std.testing.expectEqual(error.CudaOther, errorFromResult(@fromBackingInt(@intCast(123456))));
    try std.testing.expectEqual(@as(?Result, null), resultFromError(error.CudaOther));
}

test "check passes success and maps distinguished codes" {
    try check(.success);
    try std.testing.expectError(error.InvalidPtx, check(.invalid_ptx));
    try std.testing.expectError(error.IllegalAddress, check(.illegal_address));
    try std.testing.expectError(error.NotReady, check(.not_ready));
}

test "isContextPoisonError classifies sticky CUDA device faults (#168)" {
    try std.testing.expect(isContextPoisonError(error.IllegalAddress));
    try std.testing.expect(isContextPoisonError(error.IllegalInstruction));
    try std.testing.expect(isContextPoisonError(error.LaunchFailed));
    try std.testing.expect(isContextPoisonError(error.DeviceAssert));
    try std.testing.expectEqual(@as(?Error, error.IllegalAddress), toPoisonError(error.IllegalAddress));
    try std.testing.expect(!isContextPoisonError(error.OutOfMemory));
    try std.testing.expect(!isContextPoisonError(error.InvalidValue));
    try std.testing.expectEqual(@as(?Error, null), toPoisonError(error.OutOfMemory));
}

test "result codes match cuda.h" {
    try std.testing.expectEqual(218, @backingInt(Result.invalid_ptx));
    try std.testing.expectEqual(700, @backingInt(Result.illegal_address));
    try std.testing.expectEqual(909, @backingInt(Result.timeout));
    try std.testing.expectEqual(999, @backingInt(Result.unknown));
}

test "flag structs have the cuda.h bit values" {
    const bits = struct {
        fn of(value: anytype) u64 {
            return @as(@Int(.unsigned, @bitSizeOf(@TypeOf(value))), @bitCast(value));
        }
    };
    try std.testing.expectEqual(0x04, bits.of(ContextFlags{ .sched = .blocking_sync }));
    try std.testing.expectEqual(0x02, bits.of(ContextFlags{ .sched = .yield }));
    try std.testing.expectEqual(0x10, bits.of(ContextFlags{ .lmem_resize_to_max = true }));
    try std.testing.expectEqual(0x02, bits.of(HostAllocFlags{ .devicemap = true }));
    try std.testing.expectEqual(0x04, bits.of(HostAllocFlags{ .writecombined = true }));
    try std.testing.expectEqual(0x01, bits.of(StreamFlags{ .non_blocking = true }));
    try std.testing.expectEqual(0x02, bits.of(EventFlags{ .disable_timing = true }));
    try std.testing.expectEqual(0x02, bits.of(GraphInstantiateFlags{ .upload = true }));
    try std.testing.expectEqual(@sizeOf(c_uint), @sizeOf(ContextFlags));
    try std.testing.expectEqual(8, @sizeOf(GraphInstantiateFlags));
}
