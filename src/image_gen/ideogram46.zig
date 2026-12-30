//! Ephemeral pure-Zig GPU `Ideogram 4.6` 34-layer Single-Stream DiT (`#83` Lot 5b).
//!
//! Architecture (`comfy/ldm/ideogram4/model.py`):
//! - **Single-stream packed sequence** `[text_tokens, ref_tokens, img_tokens]`.
//! - **34 Transformer blocks**: `18 heads × 256 head_dim = 4608`, SwiGLU `12288`,
//!   `adaln_dim = 512`, `norm_eps = 1e-5`, Q/K `RMSNorm(256)` + 3D interleaved MRoPE
//!   (`theta = 5_000_000`, `mrope_section = (24, 20, 20)`).
//! - **All block linears are `int8_convrot` (`groupsize = 256`)** -> 142 TOPS `IMMA.16832`
//!   + pure INT8 Tensor Core FlashAttention `d_head = 256` (`flashAttnInt8Imma256`).
//! - **0 MiB VRAM at rest**: `llm_cond_proj` (`490 MiB`) runs once before loading the
//!   34-layer backbone and is immediately freed, keeping denoising peak VRAM `~9.0 GiB`.

const std = @import("std");
const log = std.log.scoped(.image_gen);
const cuda = @import("cuda");
const weights = @import("weights");
const root = @import("root.zig");
const lora_mod = @import("lora.zig");
const taylorseer = @import("taylorseer.zig");
const dicache = @import("dicache.zig");
const flow = @import("qwen_image21.zig");
const events = @import("events.zig");
const region_mod = @import("region.zig");

const Allocator = std.mem.Allocator;
const DevicePtr = cuda.DevicePtr;
const SafetensorsFile = weights.safetensors.SafetensorsFile;
const KernelFns = root.KernelFns;
const LinearI8Offsets = root.LinearI8Offsets;
const alignUp = root.alignUp;

/// Hard card-wide VRAM ceiling (`22 GiB`) matching `AGENTS.md`.
pub const default_vram_ceiling_bytes: u64 = cuda.transfer.default_vram_ceiling_bytes;

/// Number of Transformer layers in `Ideogram 4.6`.
pub const num_layers: u32 = 34;
/// Model hidden width (`18 heads × 256`).
pub const emb_dim: u32 = 4608;
/// Number of attention heads.
pub const num_heads: u32 = 18;
/// Attention head dimension.
pub const head_dim: u32 = 256;
/// SwiGLU FFN intermediate width.
pub const intermediate_size: u32 = 12288;
/// AdaLN conditioning dimension.
pub const adaln_dim: u32 = 512;
/// Latent channels (`2x2` patches × `32` Flux.2 VAE channels).
pub const in_channels: u32 = 128;
/// Reference latent channels (`4x4` patches × `32` Flux.2 VAE channels).
pub const ref_in_channels: u32 = 512;
/// Concatenated 13-layer `Qwen3-VL 8B` conditioning width (`4096 × 13`).
pub const llm_features_dim: u32 = 53248;
/// RoPE base frequency.
pub const rope_theta: f64 = 5_000_000.0;
/// Image grid position offset avoiding text/ref collision.
pub const image_position_offset: u32 = 65536;
/// Trailing assistant prompt tokens dropped when reference latents are supplied.
pub const assistant_prompt_tokens: u32 = 3;
/// RMSNorm epsilon inside Ideogram 4.6 blocks.
pub const block_norm_eps: f32 = 1e-5;

/// Per-channel latent scale (`flux2 -> ideogram = flux2 * scale + shift`, `comfy/latent_formats.py:Ideogram46`).
pub const latent_scale: [128]f32 = .{
    1.0997508,  1.0879266,  1.0847897,  1.0787898,  1.0409388,  1.0377033,  1.0472225,  1.0432754,
    0.99835718, 1.0045767,  0.99656679, 1.0007486,  0.98026808, 0.96844267, 0.96630165, 0.95786013,
    1.0550235,  1.0492188,  1.0486571,  1.0472407,  1.0270466,  1.009937,   1.0367877,  1.019348,
    1.1056394,  1.1004371,  1.1049393,  1.0999753,  1.081318,   1.081477,   1.0825678,  1.0799729,
    0.97559607, 0.97834218, 0.98870259, 0.9904078,  1.1537695,  1.1352384,  1.1456165,  1.1485253,
    1.122196,   1.1210519,  1.1239154,  1.1280181,  1.1047489,  1.0984595,  1.1084591,  1.104556,
    1.0763669,  1.0714101,  1.0719786,  1.0670734,  1.1507925,  1.1533179,  1.1513295,  1.1529035,
    1.0252348,  1.021846,   1.0239482,  1.0230915,  0.97807492, 0.98259656, 0.97734866, 0.9770959,
    1.0835666,  1.0822635,  1.0819719,  1.0816311,  1.0888263,  1.0826917,  1.0861879,  1.0855199,
    1.0928028,  1.0865344,  1.0921121,  1.0917141,  1.0035196,  0.99953866, 1.0064265,  1.0049836,
    1.0825116,  1.0762028,  1.0824502,  1.0755976,  1.0889732,  1.0940681,  1.0951063,  1.0896253,
    1.0891044,  1.0902681,  1.0881051,  1.089138,   1.1103998,  1.1063806,  1.1098268,  1.1069829,
    1.0523278,  1.0400512,  1.0566604,  1.0425203,  1.1457594,  1.1407889,  1.1401787,  1.1402621,
    1.0420462,  1.0378742,  1.0586632,  1.0498628,  1.0459853,  1.0473909,  1.0437312,  1.0449666,
    0.97833349, 0.98377942, 0.97795346, 0.97828927, 1.0354514,  1.0283534,  1.0330073,  1.0278732,
    1.0664949,  1.0651445,  1.0693036,  1.0663133,  1.0517942,  1.0504279,  1.0431164,  1.0401514,
};

/// Per-channel latent shift (`flux2 -> ideogram = flux2 * scale + shift`, `comfy/latent_formats.py:Ideogram46`).
pub const latent_shift: [128]f32 = .{
    -0.053351695,  -0.059552484, -0.057423481,  -0.060648232,  -0.046543153,  -0.049497806,   -0.037066585,  -0.036752428,
    -0.17101665,   -0.16785292,  -0.17228185,   -0.16708816,   -0.15741125,   -0.1555729,     -0.15066089,   -0.14913243,
    0.082497359,   0.089308536,  0.077610366,   0.080634617,   0.10447923,    0.11294711,     0.080680553,   0.091880745,
    -0.026689291,  -0.026830258, -0.030837626,  -0.028528073,  0.065895903,   0.066805032,    0.059788671,   0.060079861,
    0.075806277,   0.075101855,  0.081409349,   0.083540813,   0.10769732,    0.101431,       0.11835852,    0.11781283,
    -0.010074688,  -0.01605848,  -0.0045449824, -0.0073686456, -0.017110593,  -0.013883664,   -0.01333995,   -0.012520937,
    -0.06087967,   -0.062934176, -0.058534095,  -0.061045847,  0.051044211,   0.049115312,    0.046481986,   0.049958938,
    -0.17744182,   -0.18066527,  -0.17395891,   -0.1791737,    0.10463463,    0.1099917,      0.09726692,    0.096549375,
    -0.24653694,   -0.24722817,  -0.23661023,   -0.24279735,   -0.0034748322, -0.00060156072, -0.0017669601, 0.0057117311,
    0.048732481,   0.046371067,  0.055231514,   0.049718989,   0.038282741,   0.038031581,    0.033510955,   0.037498385,
    0.085083714,   0.0814165,    0.084093512,   0.082934199,   -0.015988886,  -0.017991053,   -0.011538958,  -0.013104155,
    0.14944306,    0.14553683,   0.15419636,    0.15207424,    -0.13986795,   -0.13735646,    -0.15575202,   -0.15023613,
    0.059424614,   0.070419997,  0.055270466,   0.066260378,   -0.082859313,  -0.08483998,    -0.090503809,  -0.092090036,
    -0.0048727634, 0.0028873363, -0.027038762,  -0.015874432,  -0.15406139,   -0.15027591,    -0.15512416,   -0.14999216,
    0.067705546,   0.063620461,  0.073422595,   0.071244098,   0.098291568,   0.097612492,    0.10337166,    0.10057332,
    0.17491868,    0.17682759,   0.17716946,    0.17831903,    0.028496772,   0.027506596,    0.017347699,   0.01660836,
};

/// Errors returned by `Ideogram46Dit`.
pub const Error = error{
    InvalidDitShape,
    VramLimitExceeded,
    Cancelled,
    OutOfMemory,
} || cuda.Error || weights.safetensors.Error || lora_mod.Error;

/// Reference image latent passed to `Ideogram46Dit` for editing (already `process_in`-normalized!).
pub const RefLatent = struct {
    /// NCHW `[128, h_lat, w_lat]` f32 normalized in Ideogram 4.6 latent space.
    data: []const f32,
    h_lat: u32,
    w_lat: u32,
};

/// Euler sampling options matching `Ideogram4Scheduler` (`steps=12, mu=1.25, std=2.25, alpha=0.25`).
pub const SampleOptions = struct {
    steps: u32 = 12,
    mu: f64 = 1.25,
    std_dev: f64 = 2.25,
    alpha: f64 = 0.25,
    /// Flow-matching img2img denoise strength in `[0.05, 1.0]` (`1.0` = full T2I/edit from pure noise, `#112`).
    denoise: f32 = 1.0,
    /// Optional TaylorSeer DiT output forecasting (`#95`; `.disabled` by default -> bit-exact).
    taylorseer: taylorseer.Config = .disabled,
    /// Optional DiCache online shallow-probe adaptive caching (`#96`; `.disabled` by default -> bit-exact).
    /// Takes precedence over `taylorseer` when both are enabled.
    dicache: dicache.Config = .disabled,
    /// Optional per-step host observer (`null` = zero-cost bit-exact path, `#170`).
    observer: ?events.StepObserver = null,
    /// Optional cooperative cancellation flag checked between steps (`#170`).
    cancel_flag: ?*const std.atomic.Value(bool) = null,
    /// Optional latent-space edit region (`#172`): cells outside are re-blended with `base_latent` each step.
    region: ?region_mod.LatentBox = null,
    /// Optional out-param receiving the actual number of Euler steps executed (`#187`).
    out_active_steps: ?*u32 = null,
    /// Optional runtime DiT LoRA / LoKr adapters (`0..4`, `#186`).
    loras: []const lora_mod.Spec = &.{},
};

/// Convert Flux.2 VAE latent (`[128, h_lat, w_lat]`) -> Ideogram 4.6 DiT latent space in-place.
pub fn processLatentIn(z_nchw: []f32, h_lat: u32, w_lat: u32) void {
    const n_pix: usize = @as(usize, h_lat) * w_lat;
    for (0..128) |c| {
        const s = latent_scale[c];
        const b = latent_shift[c];
        const plane = z_nchw[c * n_pix ..][0..n_pix];
        for (plane) |*v| v.* = v.* * s + b;
    }
}

/// Convert Ideogram 4.6 DiT latent (`[128, h_lat, w_lat]`) -> Flux.2 VAE latent space in-place.
pub fn processLatentOut(z_nchw: []f32, h_lat: u32, w_lat: u32) void {
    const n_pix: usize = @as(usize, h_lat) * w_lat;
    for (0..128) |c| {
        const inv_s = 1.0 / latent_scale[c];
        const b = latent_shift[c];
        const plane = z_nchw[c * n_pix ..][0..n_pix];
        for (plane) |*v| v.* = (v.* - b) * inv_s;
    }
}

/// Exact `Ideogram4Scheduler` descending sigmas (`len = steps + 1`, ending in `0.0`).
pub fn computeSigmas(gpa: Allocator, steps: u32, width: u32, height: u32, mu: f64, std_dev: f64, alpha: f64) Allocator.Error![]f32 {
    const sigmas = try gpa.alloc(f32, steps + 1);
    const area_ratio: f64 = (@as(f64, @floatFromInt(width)) * @as(f64, @floatFromInt(height))) / (512.0 * 512.0);
    const mean: f64 = mu + alpha * @log(area_ratio);
    const t_min: f64 = 1.0 / (1.0 + @exp(0.5 * 18.0));
    const t_max: f64 = 1.0 / (1.0 + @exp(0.5 * -15.0));

    for (0..steps + 1) |idx| {
        const rev_idx = steps - idx;
        const u: f64 = @as(f64, @floatFromInt(rev_idx)) / @as(f64, @floatFromInt(steps));
        const t_raw: f64 = if (rev_idx == 0)
            1.0
        else if (rev_idx == steps)
            0.0
        else
            1.0 - sigmoidF64(mean + std_dev * ndtriF64(u));
        const t_clamped = std.math.clamp(t_raw, t_min, t_max);
        sigmas[idx] = @floatCast(1.0 - t_clamped);
    }
    sigmas[steps] = 0.0;
    return sigmas;
}

const LayerOffsets = struct {
    adaln_mod: LinearI8Offsets,
    adaln_bias: u64,
    attn_norm1: u64,
    qkv: LinearI8Offsets,
    norm_q: u64,
    norm_k: u64,
    o: LinearI8Offsets,
    attn_norm2: u64,
    ffn_norm1: u64,
    w1: LinearI8Offsets,
    w3: LinearI8Offsets,
    w2: LinearI8Offsets,
    ffn_norm2: u64,
};

const BackboneLayout = struct {
    input_proj_w: u64,
    ref_proj_w: u64,
    t_mlp_in_w: u64,
    t_mlp_out_w: u64,
    adaln_proj_w: u64,
    final_adaln_w: u64,
    final_linear_w: u64,
    layers: [num_layers]LayerOffsets,
    ops: []cuda.transfer.FileSpan,
    total_bytes: u64,
};

/// Ephemeral `Ideogram 4.6` DiT descriptor (`0 MiB` VRAM at rest).
pub const Ideogram46Dit = struct {
    sf: SafetensorsFile,
    layout: BackboneLayout,
    bias_text: [emb_dim]f32,
    bias_ref: [emb_dim]f32,
    bias_img: [emb_dim]f32,
    bias_t_in: [emb_dim]f32,
    bias_t_out: [emb_dim]f32,
    bias_adaln_proj: [adaln_dim]f32,
    bias_final_adaln: [emb_dim]f32,
    bias_final_linear: [in_channels]f32,
    vram_ceiling_bytes: u64 = default_vram_ceiling_bytes,

    /// Parse `ideogram_4.6_int8_convrot.safetensors` header and tiny biases (`0 MiB` VRAM).
    pub fn open(gpa: Allocator, io: std.Io, path: []const u8) Error!Ideogram46Dit {
        var sf = try SafetensorsFile.open(gpa, io, path);
        errdefer sf.deinit();

        const layout = try buildBackboneLayout(gpa, &sf);
        errdefer gpa.free(layout.ops);

        // Read tiny biases & indicator embeddings once on CPU (< 100 KiB total).
        const llm_b = try sf.readTensorF32(gpa, io, "llm_cond_proj.bias");
        defer gpa.free(llm_b);
        const ref_b = try sf.readTensorF32(gpa, io, "ref_latent_proj.bias");
        defer gpa.free(ref_b);
        const img_b = try sf.readTensorF32(gpa, io, "input_proj.bias");
        defer gpa.free(img_b);
        const img_ind = try sf.readTensorF32(gpa, io, "embed_image_indicator.weight");
        defer gpa.free(img_ind);
        const ref_ind = try sf.readTensorF32(gpa, io, "reference_latent_indicator.weight");
        defer gpa.free(ref_ind);
        const t_in_b = try sf.readTensorF32(gpa, io, "t_embedding.mlp_in.bias");
        defer gpa.free(t_in_b);
        const t_out_b = try sf.readTensorF32(gpa, io, "t_embedding.mlp_out.bias");
        defer gpa.free(t_out_b);
        const adaln_b = try sf.readTensorF32(gpa, io, "adaln_proj.bias");
        defer gpa.free(adaln_b);
        const fin_adaln_b = try sf.readTensorF32(gpa, io, "final_layer.adaln_modulation.bias");
        defer gpa.free(fin_adaln_b);
        const fin_lin_b = try sf.readTensorF32(gpa, io, "final_layer.linear.bias");
        defer gpa.free(fin_lin_b);

        if (llm_b.len != emb_dim or img_ind.len != 2 * emb_dim or ref_ind.len != 2 * emb_dim) {
            return error.InvalidDitShape;
        }

        var bias_text: [emb_dim]f32 = undefined;
        var bias_ref: [emb_dim]f32 = undefined;
        var bias_img: [emb_dim]f32 = undefined;
        for (0..emb_dim) |c| {
            // Text: is_image=0, is_ref=0; Ref: is_image=0, is_ref=1; Img: is_image=1, is_ref=0.
            bias_text[c] = llm_b[c] + img_ind[c] + ref_ind[c];
            bias_ref[c] = ref_b[c] + img_ind[c] + ref_ind[emb_dim + c];
            bias_img[c] = img_b[c] + img_ind[emb_dim + c] + ref_ind[c];
        }

        var bias_t_in: [emb_dim]f32 = undefined;
        var bias_t_out: [emb_dim]f32 = undefined;
        var bias_adaln_proj: [adaln_dim]f32 = undefined;
        var bias_final_adaln: [emb_dim]f32 = undefined;
        var bias_final_linear: [in_channels]f32 = undefined;
        @memcpy(&bias_t_in, t_in_b[0..emb_dim]);
        @memcpy(&bias_t_out, t_out_b[0..emb_dim]);
        @memcpy(&bias_adaln_proj, adaln_b[0..adaln_dim]);
        @memcpy(&bias_final_adaln, fin_adaln_b[0..emb_dim]);
        @memcpy(&bias_final_linear, fin_lin_b[0..in_channels]);

        return .{
            .sf = sf,
            .layout = layout,
            .bias_text = bias_text,
            .bias_ref = bias_ref,
            .bias_img = bias_img,
            .bias_t_in = bias_t_in,
            .bias_t_out = bias_t_out,
            .bias_adaln_proj = bias_adaln_proj,
            .bias_final_adaln = bias_final_adaln,
            .bias_final_linear = bias_final_linear,
        };
    }

    /// Release Safetensors header & upload table.
    pub fn deinit(self: *Ideogram46Dit, gpa: Allocator) void {
        gpa.free(self.layout.ops);
        self.sf.deinit();
        self.* = undefined;
    }

    /// Project 13-layer `Qwen3-VL` features (`[n_tokens, 53248]`) -> `[l_text, 4608]` ephemerally.
    pub fn projectTextCond(self: *const Ideogram46Dit, gpa: Allocator, io: std.Io, fns: *const KernelFns, llm_features: []const f32, n_tokens: u32, drop_assistant: bool, stream: ?cuda.Stream) Error![]f32 {
        return self.projectTextCondWithProgress(gpa, io, fns, llm_features, n_tokens, drop_assistant, stream, null, null);
    }

    fn projectTextCondWithProgress(self: *const Ideogram46Dit, gpa: Allocator, io: std.Io, fns: *const KernelFns, llm_features: []const f32, n_tokens: u32, drop_assistant: bool, stream: ?cuda.Stream, on_bytes: ?cuda.transfer.ByteProgressHook, cancel_flag: ?*const std.atomic.Value(bool)) Error![]f32 {
        const l_text: u32 = if (drop_assistant and n_tokens > assistant_prompt_tokens) n_tokens - assistant_prompt_tokens else n_tokens;
        if (l_text == 0 or llm_features.len < @as(usize, l_text) * llm_features_dim) return error.InvalidDitShape;
        const norm_ti = try self.sf.get("llm_cond_norm.weight");
        const proj_ti = try self.sf.get("llm_cond_proj.weight");
        const off_norm: u64 = 0;
        const off_proj: u64 = alignUp(off_norm + norm_ti.byte_len, 256);
        const off_bias: u64 = alignUp(off_proj + proj_ti.byte_len, 256);
        const off_in: u64 = alignUp(off_bias + emb_dim * @sizeOf(f32), 256);
        const off_out: u64 = alignUp(off_in + @as(u64, l_text) * llm_features_dim * @sizeOf(f32), 256);
        const total_vram: u64 = alignUp(off_out + @as(u64, l_text) * emb_dim * @sizeOf(f32), 256);
        try cuda.transfer.checkVramCeiling(self.vram_ceiling_bytes, total_vram);

        const arena = try cuda.memory.alloc(total_vram);
        defer cuda.memory.free(arena) catch |err| log.warn("ideogram46 text_proj arena free failed: {t}", .{err});

        const ops = [_]cuda.transfer.FileSpan{
            .{ .file_off = self.sf.data_offset + norm_ti.offset, .dev_off = off_norm, .n_bytes = norm_ti.byte_len },
            .{ .file_off = self.sf.data_offset + proj_ti.offset, .dev_off = off_proj, .n_bytes = proj_ti.byte_len },
        };
        cuda.transfer.uploadFileSpansWithProgressCancel(io, self.sf.path, &ops, arena, cuda.transfer.default_stage_bytes, on_bytes, cancel_flag) catch |err| return switch (err) {
            error.Cancelled => error.Cancelled,
            error.OpenFailed, error.ReadFailed => error.ReadFailed,
            else => |e| e,
        };
        try cuda.memory.copyHtoD(arena + off_bias, std.mem.sliceAsBytes(&self.bias_text));
        try cuda.memory.copyHtoD(arena + off_in, std.mem.sliceAsBytes(llm_features[0 .. @as(usize, l_text) * llm_features_dim]));

        // In-place RMSNorm(53248, 1e-6) -> BF16 GEMM (53248 -> 4608) -> add bias_text!
        try cuda.launch(fns.dit_rms_norm_f32, .{
            .grid = .{ .x = l_text },
            .block = .{ .x = 256 },
            .stream = stream,
        }, .{ arena + off_in, arena + off_norm, arena + off_in, llm_features_dim, @as(f32, 1e-6) });

        try fns.launchBf16Gemm(arena + off_in, arena + off_proj, arena + off_out, l_text, emb_dim, llm_features_dim, 0, stream);
        try fns.launchAddBiasF32(arena + off_out, arena + off_bias, l_text, emb_dim, stream);

        if (stream) |s| try s.synchronize() else try cuda.Context.synchronize();

        const out = try gpa.alloc(f32, @as(usize, l_text) * emb_dim);
        errdefer gpa.free(out);
        try cuda.memory.copyDtoH(std.mem.sliceAsBytes(out), arena + off_out);
        return out;
    }

    /// Ephemerally run one denoising forward pass with optional LoRA / LoKr adapters (`#186`).
    pub fn forwardStepOnceWithLoras(
        self: *const Ideogram46Dit,
        gpa: Allocator,
        io: std.Io,
        fns: *const KernelFns,
        x_nchw: []const f32,
        h_lat: u32,
        w_lat: u32,
        sigma: f32,
        llm_features: []const f32,
        n_tokens: u32,
        refs: []const RefLatent,
        loras: []const lora_mod.Spec,
        stream: ?cuda.Stream,
    ) Error![]f32 {
        return try runSingleStep(self, gpa, io, fns, x_nchw, h_lat, w_lat, sigma, llm_features, n_tokens, refs, loras, stream);
    }

    /// Ephemerally run one denoising forward pass (for 1-step parity validation).
    pub fn forwardStepOnce(
        self: *const Ideogram46Dit,
        gpa: Allocator,
        io: std.Io,
        fns: *const KernelFns,
        x_nchw: []const f32,
        h_lat: u32,
        w_lat: u32,
        sigma: f32,
        llm_features: []const f32,
        n_tokens: u32,
        refs: []const RefLatent,
        stream: ?cuda.Stream,
    ) Error![]f32 {
        return try runSingleStep(self, gpa, io, fns, x_nchw, h_lat, w_lat, sigma, llm_features, n_tokens, refs, &.{}, stream);
    }

    /// Ephemerally run full `Ideogram4Scheduler` Euler sampling (`0 MiB` VRAM on return).
    pub fn sample(
        self: *const Ideogram46Dit,
        gpa: Allocator,
        io: std.Io,
        fns: *const KernelFns,
        noise_nchw: []const f32,
        h_lat: u32,
        w_lat: u32,
        llm_features: []const f32,
        n_tokens: u32,
        refs: []const RefLatent,
        opts: SampleOptions,
        stream: ?cuda.Stream,
    ) Error![]f32 {
        const noises = [_][]const f32{noise_nchw};
        const batch = try self.sampleBatch(gpa, io, fns, &noises, null, h_lat, w_lat, llm_features, n_tokens, refs, opts, stream);
        defer gpa.free(batch);
        return batch[0];
    }

    /// Ephemerally run multi-seed `Ideogram4Scheduler` Euler sampling in ONE backbone load + ONE `RunState` (`#112`).
    /// When `base_latent != null` and `opts.denoise < 1.0`, starts from
    /// `x_t = sigma_start * noise + (1 - sigma_start) * base_latent` on the truncated sigma schedule.
    pub fn sampleBatch(
        self: *const Ideogram46Dit,
        gpa: Allocator,
        io: std.Io,
        fns: *const KernelFns,
        init_noises: []const []const f32,
        base_latent: ?[]const f32,
        h_lat: u32,
        w_lat: u32,
        llm_features: []const f32,
        n_tokens: u32,
        refs: []const RefLatent,
        opts: SampleOptions,
        stream: ?cuda.Stream,
    ) Error![][]f32 {
        if (init_noises.len == 0) return error.InvalidDitShape;
        const n_lat: usize = @as(usize, h_lat) * w_lat * in_channels;
        for (init_noises) |noise| {
            if (noise.len != n_lat) return error.InvalidDitShape;
        }
        if (base_latent) |z_base| {
            if (z_base.len != n_lat) return error.InvalidDitShape;
        }

        // 1. Project 13-layer LLM text features once & free 490 MiB `llm_cond_proj` before loading 34L backbone!
        const proj_bytes: u64 = (try self.sf.get("llm_cond_norm.weight")).byte_len + (try self.sf.get("llm_cond_proj.weight")).byte_len;
        var wprog = events.ByteWeightsProgress.init(opts.observer, proj_bytes + self.layout.total_bytes);
        wprog.emitStart();
        const text_emb = try self.projectTextCondWithProgress(gpa, io, fns, llm_features, n_tokens, refs.len > 0, stream, wprog.asHook(), opts.cancel_flag);
        defer gpa.free(text_emb);
        wprog.offset_bytes = proj_bytes;
        const l_text: u32 = @intCast(text_emb.len / emb_dim);

        const full_sigmas = try computeSigmas(gpa, opts.steps, w_lat * 16, h_lat * 16, opts.mu, opts.std_dev, opts.alpha);
        defer gpa.free(full_sigmas);
        const use_img2img = base_latent != null and opts.denoise < 1.0;
        const sigmas = if (use_img2img) flow.truncateSigmasForDenoise(full_sigmas, opts.denoise) else full_sigmas;
        const active_steps: u32 = @intCast(sigmas.len - 1);
        if (opts.out_active_steps) |out_s| out_s.* = active_steps;

        var sess = try self.loadSessionWithLorasAndProgress(gpa, io, fns, opts.loras, wprog.asHook(), opts.cancel_flag);
        defer sess.deinit();
        wprog.emitDone();

        // Prepare reusable per-batch buffers on GPU (ref tokens, MRoPE table, scratch arena) ONCE.
        var run = try RunState.init(gpa, self, &sess, h_lat, w_lat, text_emb, l_text, refs, stream);
        defer run.deinit();

        const img_tokens = try gpa.alloc(f32, n_lat);
        defer gpa.free(img_tokens);
        const out_tokens = try gpa.alloc(f32, n_lat);
        defer gpa.free(out_tokens);
        const v_obs: []f32 = if (opts.observer != null) try gpa.alloc(f32, n_lat) else &.{};
        defer if (v_obs.len > 0) gpa.free(v_obs);
        // Disable TaylorSeer/DiCache on region-limited edits (#172) and short schedules (<10 steps, #187).
        const eff_dicache = if (opts.region != null) dicache.Config.disabled else opts.dicache.effectiveForSteps(active_steps);
        const ts_cfg = if (eff_dicache.enabled or opts.region != null) taylorseer.Config.disabled else opts.taylorseer.effectiveForSteps(active_steps);

        const results = try gpa.alloc([]f32, init_noises.len);
        var completed: usize = 0;
        errdefer {
            for (results[0..completed]) |r| gpa.free(r);
            gpa.free(results);
        }

        for (init_noises, 0..) |noise_nchw, seed_idx| {
            try events.checkCancel(opts.cancel_flag);
            const x = try gpa.alloc(f32, n_lat);
            errdefer gpa.free(x);
            if (use_img2img) {
                flow.blendFlowMatchLatent(x, noise_nchw, base_latent.?, sigmas[0]);
            } else {
                @memcpy(x, noise_nchw);
            }

            var fc = try taylorseer.Forecaster.init(gpa, out_tokens.len, ts_cfg);
            defer fc.deinit(gpa);
            var dc = try dicache.Controller.init(gpa, out_tokens.len, eff_dicache);
            defer dc.deinit(gpa);

            for (0..active_steps) |step| {
                try events.checkCancel(opts.cancel_flag);
                const step_u32: u32 = @intCast(step);
                const sigma = sigmas[step];
                const sigma_next = sigmas[step + 1];
                const dt = sigma_next - sigma;
                const u = fc.coordFor(step_u32, sigma);
                var is_cached = false;

                if (fc.shouldComputeFull(step_u32, active_steps)) {
                    imgToTokens(x, h_lat, w_lat, img_tokens);
                    const skipped = try run.forwardStep(self, &sess, img_tokens, sigma, out_tokens, &dc, step_u32, active_steps, stream);
                    is_cached = skipped;
                    if (!skipped) {
                        dc.recordFullOutput(out_tokens);
                        fc.recordFull(u, out_tokens);
                    }
                } else {
                    fc.forecast(u, out_tokens);
                    is_cached = true;
                }
                // Model output is `-tokens_to_img(out_tokens)`; Euler update: x += v * dt.
                if (opts.observer) |obs| {
                    applyNegTokensEulerWithVel(out_tokens, h_lat, w_lat, dt, x, v_obs);
                    if (opts.region) |lbox| {
                        if (base_latent) |bl| {
                            region_mod.blendOutsideRegion(x, bl, noise_nchw, sigma_next, h_lat, w_lat, in_channels, .nchw, lbox);
                        }
                    }
                    obs.emitStep(.{
                        .image = @intCast(seed_idx),
                        .images = @intCast(init_noises.len),
                        .step = step_u32 + 1,
                        .steps = active_steps,
                        .sigma_next = sigma_next,
                        .x = x,
                        .v = v_obs,
                        .h_lat = h_lat,
                        .w_lat = w_lat,
                        .cached = is_cached,
                    });
                } else {
                    applyNegTokensEuler(out_tokens, h_lat, w_lat, dt, x);
                    if (opts.region) |lbox| {
                        if (base_latent) |bl| {
                            region_mod.blendOutsideRegion(x, bl, noise_nchw, sigma_next, h_lat, w_lat, in_channels, .nchw, lbox);
                        }
                    }
                }
                try events.checkCancel(opts.cancel_flag);
            }
            if (dc.isActive()) {
                log.info("Ideogram46 DiCache: {d}/{d} full steps ({d} skipped, last_rel_l1={d:.4})", .{
                    dc.full_steps,
                    active_steps,
                    dc.skipped_steps,
                    dc.last_rel_l1,
                });
            }
            results[seed_idx] = x;
            completed = seed_idx + 1;
        }
        return results;
    }

    /// Estimate total ephemeral VRAM required by `sampleBatch` (34L backbone + `RunState` scratch + `AttnScratch`, `#178`).
    pub fn estimateSessionVramBytes(
        self: *const Ideogram46Dit,
        h_lat: u32,
        w_lat: u32,
        l_text: u32,
        refs: []const RefLatent,
    ) u64 {
        return self.estimateSessionVramBytesWithAdapters(h_lat, w_lat, l_text, refs, .{});
    }

    /// Estimate total ephemeral VRAM including LoRA / LoKr weights and scratch (`#186`).
    pub fn estimateSessionVramBytesWithAdapters(
        self: *const Ideogram46Dit,
        h_lat: u32,
        w_lat: u32,
        l_text: u32,
        refs: []const RefLatent,
        adapter_est: lora_mod.VramEstimate,
    ) u64 {
        var l_ref: u32 = 0;
        for (refs) |r| {
            const rh: u32 = (r.h_lat + 1) / 2;
            const rw: u32 = (r.w_lat + 1) / 2;
            l_ref += rh * rw;
        }
        const l_cond: u32 = l_text + l_ref;
        const l_img: u32 = h_lat * w_lat;
        const l_total: u32 = l_cond + l_img;
        const attn_sc = KernelFns.AttnScratch.initForDim(l_total, l_total, num_heads, head_dim);

        var scratch: u64 = 0;
        scratch = alignUp(scratch + @as(u64, l_cond) * emb_dim * @sizeOf(f32), 256);
        scratch = alignUp(scratch + @as(u64, l_total) * 7 * emb_dim * @sizeOf(f32), 256);
        scratch = alignUp(scratch + @as(u64, l_total) * 2 * intermediate_size * @sizeOf(f32), 256);
        scratch = alignUp(scratch + @as(u64, l_total) * intermediate_size, 256);
        scratch = alignUp(scratch + @as(u64, l_total) * 257 * @sizeOf(f32), 256);
        scratch = alignUp(scratch + @as(u64, l_img) * 2 * in_channels * @sizeOf(f32), 256);
        scratch = alignUp(scratch + adapter_est.hScratchBytes(l_total), 256);
        scratch = alignUp(scratch + adapter_est.tScratchBytes(l_total), 256);
        scratch = alignUp(scratch + 16 * 1024 * 1024, 256);
        return alignUp(self.layout.total_bytes, 256) + alignUp(adapter_est.weight_bytes, 256) + scratch + attn_sc.total_bytes;
    }

    /// Stream the 34-layer `int8_convrot` backbone (`~8.44 GiB`) into ephemeral VRAM.
    pub fn loadSession(self: *const Ideogram46Dit, io: std.Io, fns: *const KernelFns) Error!Session {
        return self.loadSessionWithProgress(io, fns, null, null);
    }

    fn loadSessionWithProgress(self: *const Ideogram46Dit, io: std.Io, fns: *const KernelFns, on_bytes: ?cuda.transfer.ByteProgressHook, cancel_flag: ?*const std.atomic.Value(bool)) Error!Session {
        const w_bytes = alignUp(self.layout.total_bytes, 256);
        try cuda.transfer.checkVramCeiling(self.vram_ceiling_bytes, w_bytes + 700 * 1024 * 1024);
        const w_dev = try cuda.memory.alloc(w_bytes);
        errdefer cuda.memory.free(w_dev) catch |err| log.warn("ideogram46 w_dev free failed: {t}", .{err});
        cuda.transfer.uploadFileSpansWithProgressCancel(io, self.sf.path, self.layout.ops, w_dev, cuda.transfer.default_stage_bytes, on_bytes, cancel_flag) catch |err| return switch (err) {
            error.Cancelled => error.Cancelled,
            error.OpenFailed, error.ReadFailed => error.ReadFailed,
            else => |e| e,
        };
        return .{ .fns = fns, .layout = self.layout, .w_dev = w_dev };
    }

    /// Stream the 34-layer backbone plus up to `lora.max_loras` canonically sorted LoRA / LoKr adapters (`#186`).
    pub fn loadSessionWithLoras(self: *const Ideogram46Dit, gpa: Allocator, io: std.Io, fns: *const KernelFns, lora_specs: []const lora_mod.Spec) Error!Session {
        return self.loadSessionWithLorasAndProgress(gpa, io, fns, lora_specs, null, null);
    }

    fn loadSessionWithLorasAndProgress(self: *const Ideogram46Dit, gpa: Allocator, io: std.Io, fns: *const KernelFns, lora_specs: []const lora_mod.Spec, on_bytes: ?cuda.transfer.ByteProgressHook, cancel_flag: ?*const std.atomic.Value(bool)) Error!Session {
        var sess = try self.loadSessionWithProgress(io, fns, on_bytes, cancel_flag);
        errdefer sess.deinit();
        var sorted_buf: [lora_mod.max_loras]lora_mod.Spec = undefined;
        const active = try lora_mod.canonicalizeSpecs(lora_specs, &sorted_buf);
        for (active) |spec| {
            try events.checkCancel(cancel_flag);
            sess.loras[sess.loras_len] = try lora_mod.DeviceLora.loadFor(gpa, io, .ideogram46, spec.path, spec.strength, self.vram_ceiling_bytes);
            sess.loras_len += 1;
        }
        return sess;
    }
};

/// Active ephemeral GPU weight session for `Ideogram46Dit` (`defer sess.deinit()` frees 100% of VRAM).
pub const Session = struct {
    fns: *const KernelFns,
    layout: BackboneLayout,
    w_dev: DevicePtr,
    loras: [lora_mod.max_loras]lora_mod.DeviceLora = undefined,
    loras_len: usize = 0,

    /// Free all backbone and ephemeral adapter GPU VRAM.
    pub fn deinit(self: *Session) void {
        for (self.loras[0..self.loras_len]) |*l| l.deinit();
        cuda.memory.free(self.w_dev) catch |err| log.warn("ideogram46 session free failed: {t}", .{err});
        self.* = undefined;
    }

    fn adapterEst(self: *const Session) lora_mod.VramEstimate {
        return lora_mod.estimateLoadedScratch(self.loras[0..self.loras_len]);
    }

    fn hasLokrOn(self: *const Session, layer_idx: usize, proj: lora_mod.IdeogramProj) bool {
        for (self.loras[0..self.loras_len]) |*dl| {
            if (dl.hasLokrOn(layer_idx, @backingInt(proj))) return true;
        }
        return false;
    }

    fn applyAdapter(
        self: *const Session,
        layer_idx: usize,
        proj: lora_mod.IdeogramProj,
        xq: DevicePtr,
        xs: DevicePtr,
        x_f32: DevicePtr,
        h_scratch: DevicePtr,
        t_scratch: DevicePtr,
        out: DevicePtr,
        n_rows: u32,
        m_cols: u32,
        k_dim: u32,
        stream: ?cuda.Stream,
    ) cuda.Error!void {
        for (self.loras[0..self.loras_len]) |*dl| {
            try dl.applyProj(self.fns, layer_idx, @backingInt(proj), xq, xs, x_f32, h_scratch, t_scratch, 0, 0, out, n_rows, m_cols, k_dim, 0, 0, stream);
        }
    }
};

const RunState = struct {
    arena: DevicePtr,
    h_lat: u32,
    w_lat: u32,
    l_text: u32,
    l_ref: u32,
    l_img: u32,
    l_total: u32,
    attn_sc: KernelFns.AttnScratch,
    // Offsets into `arena`:
    off_cond_emb: u64, // [l_cond, emb_dim] pre-projected [text_emb, ref_emb]
    off_h: u64, // [l_total, emb_dim]
    off_qkv: u64, // [l_total, 3 * emb_dim]
    off_q: u64, // [l_total, emb_dim] (reused scratch for attn_out / ff_out)
    off_k: u64, // [l_total, emb_dim]
    off_ao: u64, // [l_total, emb_dim]
    off_ff1: u64, // [l_total, intermediate_size]
    off_ff3: u64, // [l_total, intermediate_size]
    off_xq: u64, // [l_total, intermediate_size] i8
    off_xs: u64, // [l_total] f32
    off_rope: u64, // [l_total, 128, 2] f32
    off_img_in: u64, // [l_img, in_channels] f32
    off_img_out: u64, // [l_img, in_channels] f32
    off_t_sin: u64, // [emb_dim] f32
    off_t_tmp: u64, // [emb_dim] f32
    off_adaln_in: u64, // [adaln_dim] f32
    off_adaln_silu: u64, // [adaln_dim] f32
    off_mod4: u64, // [4 * emb_dim] f32
    off_fin_scale: u64, // [emb_dim] f32
    off_biases: u64, // packed small f32 bias vectors
    off_attn_sc: u64,
    off_lora_h: u64, // LoRA / factorized LoKr intermediate H (0 bytes when unused)
    off_lokr_t: u64, // LoKr intermediate T (0 bytes when unused)

    // Offsets within `off_biases`:
    b_img_off: u64,
    b_ref_off: u64,
    b_t_in_off: u64,
    b_t_out_off: u64,
    b_adaln_off: u64,
    b_fin_adaln_off: u64,
    b_fin_lin_off: u64,

    fn init(
        gpa: Allocator,
        dit: *const Ideogram46Dit,
        sess: *const Session,
        h_lat: u32,
        w_lat: u32,
        text_emb: []const f32,
        l_text: u32,
        refs: []const RefLatent,
        stream: ?cuda.Stream,
    ) Error!RunState {
        // Pack optional reference latents into 4x4 tokens (`[l_ref, 512]`) and build 3D MRoPE positions.
        var ref_toks: std.ArrayList(f32) = .empty;
        defer ref_toks.deinit(gpa);
        var pos_ids: std.ArrayList([3]u32) = .empty;
        defer pos_ids.deinit(gpa);

        for (0..l_text) |t| {
            const tu: u32 = @intCast(t);
            try pos_ids.append(gpa, .{ tu, tu, tu });
        }

        var l_ref: u32 = 0;
        var start_pos: u32 = l_text;
        for (refs) |r| {
            const rh: u32 = (r.h_lat + 1) / 2;
            const rw: u32 = (r.w_lat + 1) / 2;
            const n_rtok: usize = @as(usize, rh) * rw;
            const base_len = ref_toks.items.len;
            try ref_toks.resize(gpa, base_len + n_rtok * ref_in_channels);
            refToTokens(r, rh, rw, ref_toks.items[base_len..]);
            for (0..rh) |ri| {
                for (0..rw) |rj| {
                    try pos_ids.append(gpa, .{ start_pos, start_pos + @as(u32, @intCast(ri)), start_pos + @as(u32, @intCast(rj)) });
                }
            }
            l_ref += @intCast(n_rtok);
            start_pos += @max(rh, rw) + 1;
        }

        const l_img: u32 = h_lat * w_lat;
        for (0..h_lat) |hi| {
            for (0..w_lat) |wi| {
                try pos_ids.append(gpa, .{
                    image_position_offset,
                    image_position_offset + @as(u32, @intCast(hi)),
                    image_position_offset + @as(u32, @intCast(wi)),
                });
            }
        }

        const l_cond: u32 = l_text + l_ref;
        const l_total: u32 = l_cond + l_img;

        const rope_cs = try buildInterleavedMropeTable(gpa, pos_ids.items);
        defer gpa.free(rope_cs);

        const attn_sc = KernelFns.AttnScratch.initForDim(l_total, l_total, num_heads, head_dim);

        var cur: u64 = 0;
        const off_cond_emb = cur;
        cur = alignUp(cur + @as(u64, l_cond) * emb_dim * @sizeOf(f32), 256);
        const off_h = cur;
        cur = alignUp(cur + @as(u64, l_total) * emb_dim * @sizeOf(f32), 256);
        const off_qkv = cur;
        cur = alignUp(cur + @as(u64, l_total) * 3 * emb_dim * @sizeOf(f32), 256);
        const off_q = cur;
        cur = alignUp(cur + @as(u64, l_total) * emb_dim * @sizeOf(f32), 256);
        const off_k = cur;
        cur = alignUp(cur + @as(u64, l_total) * emb_dim * @sizeOf(f32), 256);
        const off_ao = cur;
        cur = alignUp(cur + @as(u64, l_total) * emb_dim * @sizeOf(f32), 256);
        const off_ff1 = cur;
        cur = alignUp(cur + @as(u64, l_total) * intermediate_size * @sizeOf(f32), 256);
        const off_ff3 = cur;
        cur = alignUp(cur + @as(u64, l_total) * intermediate_size * @sizeOf(f32), 256);
        const off_xq = cur;
        cur = alignUp(cur + @as(u64, l_total) * intermediate_size, 256);
        const off_xs = cur;
        cur = alignUp(cur + @as(u64, l_total) * @sizeOf(f32), 256);
        const off_rope = cur;
        cur = alignUp(cur + @as(u64, l_total) * 256 * @sizeOf(f32), 256);
        const off_img_in = cur;
        cur = alignUp(cur + @as(u64, l_img) * in_channels * @sizeOf(f32), 256);
        const off_img_out = cur;
        cur = alignUp(cur + @as(u64, l_img) * in_channels * @sizeOf(f32), 256);
        const off_t_sin = cur;
        cur = alignUp(cur + emb_dim * @sizeOf(f32), 256);
        const off_t_tmp = cur;
        cur = alignUp(cur + emb_dim * @sizeOf(f32), 256);
        const off_adaln_in = cur;
        cur = alignUp(cur + adaln_dim * @sizeOf(f32), 256);
        const off_adaln_silu = cur;
        cur = alignUp(cur + adaln_dim * @sizeOf(f32), 256);
        const off_mod4 = cur;
        cur = alignUp(cur + 4 * emb_dim * @sizeOf(f32), 256);
        const off_fin_scale = cur;
        cur = alignUp(cur + emb_dim * @sizeOf(f32), 256);

        const off_biases = cur;
        var bcur: u64 = 0;
        const b_img_off = bcur;
        bcur = alignUp(bcur + emb_dim * @sizeOf(f32), 256);
        const b_ref_off = bcur;
        bcur = alignUp(bcur + emb_dim * @sizeOf(f32), 256);
        const b_t_in_off = bcur;
        bcur = alignUp(bcur + emb_dim * @sizeOf(f32), 256);
        const b_t_out_off = bcur;
        bcur = alignUp(bcur + emb_dim * @sizeOf(f32), 256);
        const b_adaln_off = bcur;
        bcur = alignUp(bcur + adaln_dim * @sizeOf(f32), 256);
        const b_fin_adaln_off = bcur;
        bcur = alignUp(bcur + emb_dim * @sizeOf(f32), 256);
        const b_fin_lin_off = bcur;
        bcur = alignUp(bcur + in_channels * @sizeOf(f32), 256);
        cur = alignUp(cur + bcur, 256);

        const off_attn_sc = cur;
        cur = alignUp(cur + attn_sc.total_bytes, 256);
        const adapter_est = sess.adapterEst();
        const off_lora_h = cur;
        cur = alignUp(cur + adapter_est.hScratchBytes(l_total), 256);
        const off_lokr_t = cur;
        cur = alignUp(cur + adapter_est.tScratchBytes(l_total), 256);

        // Optional temp ref_in buffer (aliased with `off_ff1` which is huge!)
        try cuda.transfer.checkVramCeiling(dit.vram_ceiling_bytes, cur);
        const arena = try cuda.memory.alloc(cur);
        errdefer cuda.memory.free(arena) catch |err| log.warn("ideogram46 run arena free failed: {t}", .{err});

        // Upload static biases, MRoPE table, and pre-projected `text_emb`.
        try cuda.memory.copyHtoD(arena + off_biases + b_img_off, std.mem.sliceAsBytes(&dit.bias_img));
        try cuda.memory.copyHtoD(arena + off_biases + b_ref_off, std.mem.sliceAsBytes(&dit.bias_ref));
        try cuda.memory.copyHtoD(arena + off_biases + b_t_in_off, std.mem.sliceAsBytes(&dit.bias_t_in));
        try cuda.memory.copyHtoD(arena + off_biases + b_t_out_off, std.mem.sliceAsBytes(&dit.bias_t_out));
        try cuda.memory.copyHtoD(arena + off_biases + b_adaln_off, std.mem.sliceAsBytes(&dit.bias_adaln_proj));
        try cuda.memory.copyHtoD(arena + off_biases + b_fin_adaln_off, std.mem.sliceAsBytes(&dit.bias_final_adaln));
        try cuda.memory.copyHtoD(arena + off_biases + b_fin_lin_off, std.mem.sliceAsBytes(&dit.bias_final_linear));
        try cuda.memory.copyHtoD(arena + off_rope, std.mem.sliceAsBytes(rope_cs));
        try cuda.memory.copyHtoD(arena + off_cond_emb, std.mem.sliceAsBytes(text_emb));

        // Project `ref_toks [l_ref, 512]` -> `off_cond_emb + l_text * emb_dim` once!
        if (l_ref > 0) {
            const ref_in_dev = arena + off_ff1; // safe temporary scratch before step loop
            const ref_out_dev = arena + off_cond_emb + @as(u64, l_text) * emb_dim * @sizeOf(f32);
            try cuda.memory.copyHtoD(ref_in_dev, std.mem.sliceAsBytes(ref_toks.items));
            try sess.fns.launchBf16Gemm(ref_in_dev, sess.w_dev + sess.layout.ref_proj_w, ref_out_dev, l_ref, emb_dim, ref_in_channels, 0, stream);
            try sess.fns.launchAddBiasF32(ref_out_dev, arena + off_biases + b_ref_off, l_ref, emb_dim, stream);
        }

        return .{
            .arena = arena,
            .h_lat = h_lat,
            .w_lat = w_lat,
            .l_text = l_text,
            .l_ref = l_ref,
            .l_img = l_img,
            .l_total = l_total,
            .attn_sc = attn_sc,
            .off_cond_emb = off_cond_emb,
            .off_h = off_h,
            .off_qkv = off_qkv,
            .off_q = off_q,
            .off_k = off_k,
            .off_ao = off_ao,
            .off_ff1 = off_ff1,
            .off_ff3 = off_ff3,
            .off_xq = off_xq,
            .off_xs = off_xs,
            .off_rope = off_rope,
            .off_img_in = off_img_in,
            .off_img_out = off_img_out,
            .off_t_sin = off_t_sin,
            .off_t_tmp = off_t_tmp,
            .off_adaln_in = off_adaln_in,
            .off_adaln_silu = off_adaln_silu,
            .off_mod4 = off_mod4,
            .off_fin_scale = off_fin_scale,
            .off_biases = off_biases,
            .off_attn_sc = off_attn_sc,
            .off_lora_h = off_lora_h,
            .off_lokr_t = off_lokr_t,
            .b_img_off = b_img_off,
            .b_ref_off = b_ref_off,
            .b_t_in_off = b_t_in_off,
            .b_t_out_off = b_t_out_off,
            .b_adaln_off = b_adaln_off,
            .b_fin_adaln_off = b_fin_adaln_off,
            .b_fin_lin_off = b_fin_lin_off,
        };
    }

    fn deinit(self: *RunState) void {
        cuda.memory.free(self.arena) catch |err| log.warn("ideogram46 run free failed: {t}", .{err});
        self.* = undefined;
    }

    fn forwardStep(
        self: *const RunState,
        dit: *const Ideogram46Dit,
        sess: *const Session,
        img_tokens: []const f32,
        sigma: f32,
        out_tokens: []f32,
        dc: ?*dicache.Controller,
        step: u32,
        total_steps: u32,
        stream: ?cuda.Stream,
    ) Error!bool {
        _ = dit;
        const fns = sess.fns;
        const w_dev = sess.w_dev;
        const a = self.arena;
        const l_cond: u32 = self.l_text + self.l_ref;
        const l_total: u32 = self.l_total;

        // 1. Sinusoidal timestep embedding for `t = 1.0 - sigma` (scaled by 1e4).
        var t_sin: [emb_dim]f32 = undefined;
        fillSinusoidalEmbedding(1.0 - sigma, &t_sin);
        try cuda.memory.copyHtoD(a + self.off_t_sin, std.mem.sliceAsBytes(&t_sin));

        // t_cond = mlp_out(SiLU(mlp_in(t_sin) + b_t_in)) + b_t_out
        try fns.launchBf16Gemm(a + self.off_t_sin, w_dev + sess.layout.t_mlp_in_w, a + self.off_t_tmp, 1, emb_dim, emb_dim, 0, stream);
        try fns.launchAddBiasF32(a + self.off_t_tmp, a + self.off_biases + self.b_t_in_off, 1, emb_dim, stream);
        // Apply SiLU on CPU (4608 floats = 5 us) and also compute SiLU(adaln_in) cleanly!
        // Even cleaner: copy 4608 floats? No, let's check: `t_mlp_in` + `bias` -> SiLU -> `t_mlp_out` + `bias` -> `adaln_proj` + `bias` -> SiLU!
        // We can do SiLU on CPU for `[4608]` & `[512]` (20 KiB total, < 0.05 ms!) OR sync once:
        if (stream) |s| try s.synchronize() else try cuda.Context.synchronize();
        var t_buf: [emb_dim]f32 = undefined;
        try cuda.memory.copyDtoH(std.mem.sliceAsBytes(&t_buf), a + self.off_t_tmp);
        for (&t_buf) |*v| v.* = siluF32(v.*);
        try cuda.memory.copyHtoD(a + self.off_t_tmp, std.mem.sliceAsBytes(&t_buf));

        try fns.launchBf16Gemm(a + self.off_t_tmp, w_dev + sess.layout.t_mlp_out_w, a + self.off_t_sin, 1, emb_dim, emb_dim, 0, stream);
        try fns.launchAddBiasF32(a + self.off_t_sin, a + self.off_biases + self.b_t_out_off, 1, emb_dim, stream);

        // adaln_input = SiLU(adaln_proj(t_cond) + b_adaln)
        try fns.launchBf16Gemm(a + self.off_t_sin, w_dev + sess.layout.adaln_proj_w, a + self.off_adaln_in, 1, adaln_dim, emb_dim, 0, stream);
        try fns.launchAddBiasF32(a + self.off_adaln_in, a + self.off_biases + self.b_adaln_off, 1, adaln_dim, stream);

        if (stream) |s| try s.synchronize() else try cuda.Context.synchronize();
        var adaln_cpu: [adaln_dim]f32 = undefined;
        try cuda.memory.copyDtoH(std.mem.sliceAsBytes(&adaln_cpu), a + self.off_adaln_in);
        var adaln_silu_cpu: [adaln_dim]f32 = undefined;
        for (0..adaln_dim) |i| {
            const v = siluF32(adaln_cpu[i]);
            adaln_cpu[i] = v;
            // FinalLayer calls `F.silu(c)` a second time on `adaln_input`!
            adaln_silu_cpu[i] = siluF32(v);
        }
        try cuda.memory.copyHtoD(a + self.off_adaln_in, std.mem.sliceAsBytes(&adaln_cpu));
        try cuda.memory.copyHtoD(a + self.off_adaln_silu, std.mem.sliceAsBytes(&adaln_silu_cpu));

        // Pre-rotate `adaln_in` (`[1, 512]`) into `(xq, xs)`? Wait: `xq` is overwritten inside layers,
        // so we quantize `adaln_in` inside each layer via `convrot256QuantI8` (`1 row × 512` = 1 microsecond!).

        // 2. Pack `h = [cond_emb, input_proj(img_tokens) + bias_img]`
        const h_dev = a + self.off_h;
        const cond_bytes: usize = @as(usize, l_cond) * emb_dim * @sizeOf(f32);
        try cuda.memory.copyDtoDAsync(h_dev, a + self.off_cond_emb, cond_bytes, stream);

        try cuda.memory.copyHtoD(a + self.off_img_in, std.mem.sliceAsBytes(img_tokens));
        const h_img_dev = h_dev + cond_bytes;
        try fns.launchBf16Gemm(a + self.off_img_in, w_dev + sess.layout.input_proj_w, h_img_dev, self.l_img, emb_dim, in_channels, 0, stream);
        try fns.launchAddBiasF32(h_img_dev, a + self.off_biases + self.b_img_off, self.l_img, emb_dim, stream);

        // 3. Run 34 Single-Stream Transformer Blocks (with optional `#96` DiCache shallow-probe exit)!
        const attn_scale: f32 = 1.0 / @sqrt(@as(f32, head_dim));
        const probe_idx: u32 = if (dc) |c| c.cfg.probeLayerIndex(num_layers) else num_layers;
        for (sess.layout.layers, 0..) |ly, li| {
            // 3a. AdaLN-4 modulation (`1 × 512 -> 1 × 18432`)
            try fns.launchConvrotLinear(
                a + self.off_adaln_in,
                a + self.off_xq,
                a + self.off_xs,
                w_dev + ly.adaln_mod.w_q,
                w_dev + ly.adaln_mod.w_s,
                0,
                0,
                0,
                a + self.off_mod4,
                1,
                4 * emb_dim,
                adaln_dim,
                0,
                0,
                stream,
            );
            if (sess.loras_len > 0) {
                try sess.applyAdapter(li, .adaln_mod, a + self.off_xq, a + self.off_xs, a + self.off_adaln_in, a + self.off_lora_h, a + self.off_lokr_t, a + self.off_mod4, 1, 4 * emb_dim, adaln_dim, stream);
            }
            try cuda.launch(fns.dit_adaln_split4, .{
                .grid = .{ .x = (emb_dim + 255) / 256 },
                .block = .{ .x = 256 },
                .stream = stream,
            }, .{ a + self.off_mod4, w_dev + ly.adaln_bias, emb_dim });

            const scale_msa = a + self.off_mod4;
            const gate_msa = a + self.off_mod4 + emb_dim * @sizeOf(f32);
            const scale_mlp = a + self.off_mod4 + 2 * emb_dim * @sizeOf(f32);
            const gate_mlp = a + self.off_mod4 + 3 * emb_dim * @sizeOf(f32);

            // 3b. Pre-attention RMSNorm * scale_msa -> ConvRot-256 -> INT8 -> QKV (`4608 -> 13824`)
            try cuda.launch(fns.dit_rms_scale_convrot, .{
                .grid = .{ .x = l_total },
                .block = .{ .x = 256 },
                .stream = stream,
            }, .{ h_dev, w_dev + ly.attn_norm1, scale_msa, a + self.off_xq, a + self.off_xs, emb_dim, block_norm_eps });

            try fns.launchLinearI8(a + self.off_xq, a + self.off_xs, w_dev, ly.qkv, 0, a + self.off_qkv, l_total, 3 * emb_dim, emb_dim, 0, stream);
            if (sess.loras_len > 0) {
                if (sess.hasLokrOn(li, .qkv)) {
                    try fns.launchDequantInvConvrot256(a + self.off_xq, a + self.off_xs, a + self.off_q, l_total, emb_dim, stream);
                }
                try sess.applyAdapter(li, .qkv, a + self.off_xq, a + self.off_xs, a + self.off_q, a + self.off_lora_h, a + self.off_lokr_t, a + self.off_qkv, l_total, 3 * emb_dim, emb_dim, stream);
            }

            // 3c. Fused Q/K RMSNorm(256, 1e-5) + 3D MRoPE + direct INT8 Q quant (`#107`, zero Q/V HBM copy!)
            try cuda.launch(fns.dit_qkv_rms_rope_256, .{
                .grid = .{ .x = l_total, .y = num_heads },
                .block = .{ .x = 128 },
                .stream = stream,
            }, .{
                a + self.off_qkv,
                w_dev + ly.norm_q,
                w_dev + ly.norm_k,
                a + self.off_rope,
                a + self.off_attn_sc + self.attn_sc.off_q_q,
                a + self.off_attn_sc + self.attn_sc.off_q_s,
                a + self.off_k,
                l_total,
                num_heads,
                block_norm_eps,
                attn_scale,
            });

            // 3d. Pure INT8 Tensor Core FlashAttention (`d_head = 256`), reading V straight from `qkv`!
            try fns.launchFlashAttnInt8Dim256PreQuantQ(
                a + self.off_k,
                a + self.off_qkv + @as(u64, 2) * emb_dim * @sizeOf(f32),
                3 * emb_dim,
                a + self.off_attn_sc,
                self.attn_sc,
                a + self.off_ao,
                l_total,
                l_total,
                num_heads,
                false,
                0,
                stream,
            );

            // 3e. Output projection `o` -> gated post-norm residual (`h += gate_msa * attn_norm2(ao)`)
            try fns.launchConvrotLinear(
                a + self.off_ao,
                a + self.off_xq,
                a + self.off_xs,
                w_dev + ly.o.w_q,
                w_dev + ly.o.w_s,
                0,
                0,
                0,
                a + self.off_q, // reuse `q` buffer for `attn_out`
                l_total,
                emb_dim,
                emb_dim,
                0,
                0,
                stream,
            );
            if (sess.loras_len > 0) {
                try sess.applyAdapter(li, .o, a + self.off_xq, a + self.off_xs, a + self.off_ao, a + self.off_lora_h, a + self.off_lokr_t, a + self.off_q, l_total, emb_dim, emb_dim, stream);
            }
            try cuda.launch(fns.dit_rms_gate_res_add, .{
                .grid = .{ .x = l_total },
                .block = .{ .x = 256 },
                .stream = stream,
            }, .{ h_dev, a + self.off_q, w_dev + ly.attn_norm2, gate_msa, emb_dim, block_norm_eps });

            // 3f. Pre-FFN RMSNorm * scale_mlp -> ConvRot-256 -> INT8 -> SwiGLU (`w1`, `w3` -> `SiLU(w1)*w3` -> `w2`)
            try cuda.launch(fns.dit_rms_scale_convrot, .{
                .grid = .{ .x = l_total },
                .block = .{ .x = 256 },
                .stream = stream,
            }, .{ h_dev, w_dev + ly.ffn_norm1, scale_mlp, a + self.off_xq, a + self.off_xs, emb_dim, block_norm_eps });

            try fns.launchLinearI8(a + self.off_xq, a + self.off_xs, w_dev, ly.w1, 0, a + self.off_ff1, l_total, intermediate_size, emb_dim, 0, stream);
            try fns.launchLinearI8(a + self.off_xq, a + self.off_xs, w_dev, ly.w3, 0, a + self.off_ff3, l_total, intermediate_size, emb_dim, 0, stream);
            if (sess.loras_len > 0) {
                if (sess.hasLokrOn(li, .w1) or sess.hasLokrOn(li, .w3)) {
                    try fns.launchDequantInvConvrot256(a + self.off_xq, a + self.off_xs, a + self.off_q, l_total, emb_dim, stream);
                }
                try sess.applyAdapter(li, .w1, a + self.off_xq, a + self.off_xs, a + self.off_q, a + self.off_lora_h, a + self.off_lokr_t, a + self.off_ff1, l_total, intermediate_size, emb_dim, stream);
                try sess.applyAdapter(li, .w3, a + self.off_xq, a + self.off_xs, a + self.off_q, a + self.off_lora_h, a + self.off_lokr_t, a + self.off_ff3, l_total, intermediate_size, emb_dim, stream);
            }

            try cuda.launch(fns.llm_swiglu_sep_convrot, .{
                .grid = .{ .x = l_total },
                .block = .{ .x = 256 },
                .stream = stream,
            }, .{ a + self.off_ff1, a + self.off_ff3, a + self.off_xq, a + self.off_xs, intermediate_size });

            try fns.launchLinearI8(a + self.off_xq, a + self.off_xs, w_dev, ly.w2, 0, a + self.off_q, l_total, emb_dim, intermediate_size, 0, stream);
            if (sess.loras_len > 0) {
                if (sess.hasLokrOn(li, .w2)) {
                    try fns.launchDequantInvConvrot256(a + self.off_xq, a + self.off_xs, a + self.off_ff1, l_total, intermediate_size, stream);
                }
                try sess.applyAdapter(li, .w2, a + self.off_xq, a + self.off_xs, a + self.off_ff1, a + self.off_lora_h, a + self.off_lokr_t, a + self.off_q, l_total, emb_dim, intermediate_size, stream);
            }

            // 3g. Gated post-norm residual (`h += gate_mlp * ffn_norm2(ff_out)`)
            try cuda.launch(fns.dit_rms_gate_res_add, .{
                .grid = .{ .x = l_total },
                .block = .{ .x = 256 },
                .stream = stream,
            }, .{ h_dev, a + self.off_q, w_dev + ly.ffn_norm2, gate_mlp, emb_dim, block_norm_eps });

            // 3h. Optional DiCache online shallow probe (`#96`): DtoH <= 64 KiB sketch and skip deep blocks if stable.
            if (dc) |c| {
                if (c.isActive() and li == probe_idx and (c.shouldRunProbeOnly(step, total_steps) or step + 1 < total_steps)) {
                    const n_probe = try dicache.copyProbeSketchFromDevice(h_img_dev, self.l_img, emb_dim, c.probeBuffer(), stream);
                    if (c.evaluateProbe(step, total_steps, c.probeBuffer()[0..n_probe])) {
                        c.emitCachedOutput(out_tokens);
                        return true;
                    }
                }
            }
        }

        // 4. FinalLayer on image tokens (`h[l_cond .. l_total]`):
        //    scale = final_layer.adaln_modulation(SiLU(adaln_in)) + bias
        //    out = final_layer.linear(LayerNorm(h_img, 1e-6) * (1 + scale)) + bias
        try fns.launchBf16Gemm(a + self.off_adaln_silu, w_dev + sess.layout.final_adaln_w, a + self.off_fin_scale, 1, emb_dim, adaln_dim, 0, stream);
        try fns.launchAddBiasF32(a + self.off_fin_scale, a + self.off_biases + self.b_fin_adaln_off, 1, emb_dim, stream);

        try cuda.launch(fns.dit_last_ln, .{
            .grid = .{ .x = self.l_img },
            .block = .{ .x = 256 },
            .stream = stream,
        }, .{ h_img_dev, a + self.off_fin_scale, a + self.off_ao, emb_dim });

        try fns.launchBf16Gemm(a + self.off_ao, w_dev + sess.layout.final_linear_w, a + self.off_img_out, self.l_img, in_channels, emb_dim, 0, stream);
        try fns.launchAddBiasF32(a + self.off_img_out, a + self.off_biases + self.b_fin_lin_off, self.l_img, in_channels, stream);

        if (stream) |s| try s.synchronize() else try cuda.Context.synchronize();
        try cuda.memory.copyDtoH(std.mem.sliceAsBytes(out_tokens), a + self.off_img_out);
        return false;
    }
};

// Wire `forwardStepOnce` cleanly using `RunState`!
/// Ephemerally run one Ideogram 4.6 denoising step returning `-tokens_to_img(out)` (`[128, h_lat, w_lat]`).
pub fn runSingleStep(
    dit: *const Ideogram46Dit,
    gpa: Allocator,
    io: std.Io,
    fns: *const KernelFns,
    x_nchw: []const f32,
    h_lat: u32,
    w_lat: u32,
    sigma: f32,
    llm_features: []const f32,
    n_tokens: u32,
    refs: []const RefLatent,
    loras: []const lora_mod.Spec,
    stream: ?cuda.Stream,
) Error![]f32 {
    const text_emb = try dit.projectTextCond(gpa, io, fns, llm_features, n_tokens, refs.len > 0, stream);
    defer gpa.free(text_emb);
    const l_text: u32 = @intCast(text_emb.len / emb_dim);

    var sess = try dit.loadSessionWithLoras(gpa, io, fns, loras);
    defer sess.deinit();

    var run = try RunState.init(gpa, dit, &sess, h_lat, w_lat, text_emb, l_text, refs, stream);
    defer run.deinit();

    const img_tokens = try gpa.alloc(f32, @as(usize, h_lat) * w_lat * in_channels);
    defer gpa.free(img_tokens);
    const out_tokens = try gpa.alloc(f32, @as(usize, h_lat) * w_lat * in_channels);
    defer gpa.free(out_tokens);
    imgToTokens(x_nchw, h_lat, w_lat, img_tokens);

    _ = try run.forwardStep(dit, &sess, img_tokens, sigma, out_tokens, null, 0, 1, stream);

    const out_img = try gpa.alloc(f32, @as(usize, h_lat) * w_lat * in_channels);
    @memset(out_img, 0.0);
    // `dt = 1.0` -> `out_img = 0 + (-tokens_to_img(out_tokens)) * 1.0 = -tokens_to_img(out_tokens)`.
    applyNegTokensEuler(out_tokens, h_lat, w_lat, 1.0, out_img);
    return out_img;
}

// ============================================================================
// Helpers
// ============================================================================

fn mapSpanErr(err: root.SpanLayoutError) Error {
    return switch (err) {
        error.ShapeMismatch, error.NameTooLong => error.InvalidDitShape,
        else => |e| e,
    };
}

fn buildBackboneLayout(gpa: Allocator, sf: *const SafetensorsFile) Error!BackboneLayout {
    var b: root.SpanLayoutBuilder = .{ .sf = sf, .gpa = gpa };
    errdefer b.deinit();

    const input_proj_w = b.addTensor("input_proj.weight") catch |err| return mapSpanErr(err);
    const ref_proj_w = b.addTensor("ref_latent_proj.weight") catch |err| return mapSpanErr(err);
    const t_mlp_in_w = b.addTensor("t_embedding.mlp_in.weight") catch |err| return mapSpanErr(err);
    const t_mlp_out_w = b.addTensor("t_embedding.mlp_out.weight") catch |err| return mapSpanErr(err);
    const adaln_proj_w = b.addTensor("adaln_proj.weight") catch |err| return mapSpanErr(err);
    const final_adaln_w = b.addTensor("final_layer.adaln_modulation.weight") catch |err| return mapSpanErr(err);
    const final_linear_w = b.addTensor("final_layer.linear.weight") catch |err| return mapSpanErr(err);

    var layers: [num_layers]LayerOffsets = undefined;
    for (0..num_layers) |li| {
        var nb: [128]u8 = undefined;
        layers[li] = .{
            .adaln_mod = b.addLinearI8(std.mem.print(&nb, "layers.{d}.adaln_modulation", .{li}) catch return error.InvalidDitShape) catch |err| return mapSpanErr(err),
            .adaln_bias = b.addTensor(std.mem.print(&nb, "layers.{d}.adaln_modulation.bias", .{li}) catch return error.InvalidDitShape) catch |err| return mapSpanErr(err),
            .attn_norm1 = b.addTensor(std.mem.print(&nb, "layers.{d}.attention_norm1.weight", .{li}) catch return error.InvalidDitShape) catch |err| return mapSpanErr(err),
            .qkv = b.addLinearI8(std.mem.print(&nb, "layers.{d}.attention.qkv", .{li}) catch return error.InvalidDitShape) catch |err| return mapSpanErr(err),
            .norm_q = b.addTensor(std.mem.print(&nb, "layers.{d}.attention.norm_q.weight", .{li}) catch return error.InvalidDitShape) catch |err| return mapSpanErr(err),
            .norm_k = b.addTensor(std.mem.print(&nb, "layers.{d}.attention.norm_k.weight", .{li}) catch return error.InvalidDitShape) catch |err| return mapSpanErr(err),
            .o = b.addLinearI8(std.mem.print(&nb, "layers.{d}.attention.o", .{li}) catch return error.InvalidDitShape) catch |err| return mapSpanErr(err),
            .attn_norm2 = b.addTensor(std.mem.print(&nb, "layers.{d}.attention_norm2.weight", .{li}) catch return error.InvalidDitShape) catch |err| return mapSpanErr(err),
            .ffn_norm1 = b.addTensor(std.mem.print(&nb, "layers.{d}.ffn_norm1.weight", .{li}) catch return error.InvalidDitShape) catch |err| return mapSpanErr(err),
            .w1 = b.addLinearI8(std.mem.print(&nb, "layers.{d}.feed_forward.w1", .{li}) catch return error.InvalidDitShape) catch |err| return mapSpanErr(err),
            .w3 = b.addLinearI8(std.mem.print(&nb, "layers.{d}.feed_forward.w3", .{li}) catch return error.InvalidDitShape) catch |err| return mapSpanErr(err),
            .w2 = b.addLinearI8(std.mem.print(&nb, "layers.{d}.feed_forward.w2", .{li}) catch return error.InvalidDitShape) catch |err| return mapSpanErr(err),
            .ffn_norm2 = b.addTensor(std.mem.print(&nb, "layers.{d}.ffn_norm2.weight", .{li}) catch return error.InvalidDitShape) catch |err| return mapSpanErr(err),
        };
    }

    return .{
        .input_proj_w = input_proj_w,
        .ref_proj_w = ref_proj_w,
        .t_mlp_in_w = t_mlp_in_w,
        .t_mlp_out_w = t_mlp_out_w,
        .adaln_proj_w = adaln_proj_w,
        .final_adaln_w = final_adaln_w,
        .final_linear_w = final_linear_w,
        .layers = layers,
        .ops = try b.toOwnedSlice(),
        .total_bytes = b.cur,
    };
}

/// `_img_to_tokens`: NCHW `[128=(32,2,2), gh, gw]` -> `[gh*gw, (pi, pj, c)]`.
fn imgToTokens(x_nchw: []const f32, gh: u32, gw: u32, out_toks: []f32) void {
    const n_pix: usize = @as(usize, gh) * gw;
    for (0..gh) |r| {
        for (0..gw) |col| {
            const tok = r * gw + col;
            const dst = out_toks[tok * 128 ..][0..128];
            for (0..2) |pi| {
                for (0..2) |pj| {
                    const p_off = (pi * 2 + pj) * 32;
                    for (0..32) |c| {
                        const ch128 = (c * 2 + pi) * 2 + pj;
                        dst[p_off + c] = x_nchw[ch128 * n_pix + tok];
                    }
                }
            }
        }
    }
}

/// Exact inverse of `_img_to_tokens`, negated and scaled by `dt` into `x_nchw`: `x += (-tokens_to_img(toks)) * dt`.
fn applyNegTokensEuler(out_toks: []const f32, gh: u32, gw: u32, dt: f32, x_nchw: []f32) void {
    const n_pix: usize = @as(usize, gh) * gw;
    const neg_dt = -dt;
    for (0..gh) |r| {
        for (0..gw) |col| {
            const tok = r * gw + col;
            const src = out_toks[tok * 128 ..][0..128];
            for (0..2) |pi| {
                for (0..2) |pj| {
                    const p_off = (pi * 2 + pj) * 32;
                    for (0..32) |c| {
                        const ch128 = (c * 2 + pi) * 2 + pj;
                        x_nchw[ch128 * n_pix + tok] += src[p_off + c] * neg_dt;
                    }
                }
            }
        }
    }
}

fn applyNegTokensEulerWithVel(out_toks: []const f32, gh: u32, gw: u32, dt: f32, x_nchw: []f32, v_nchw: []f32) void {
    const n_pix: usize = @as(usize, gh) * gw;
    const neg_dt = -dt;
    for (0..gh) |r| {
        for (0..gw) |col| {
            const tok = r * gw + col;
            const src = out_toks[tok * 128 ..][0..128];
            for (0..2) |pi| {
                for (0..2) |pj| {
                    const p_off = (pi * 2 + pj) * 32;
                    for (0..32) |c| {
                        const ch128 = (c * 2 + pi) * 2 + pj;
                        const idx = ch128 * n_pix + tok;
                        v_nchw[idx] = -src[p_off + c];
                        x_nchw[idx] += src[p_off + c] * neg_dt;
                    }
                }
            }
        }
    }
}

/// `_ref_to_tokens`: NCHW `[128, h_r, w_r]` (zero-padded to even) -> `[rh*rw, 512]` in `(rc, pi, cc, pj, c)` order.
fn refToTokens(r: RefLatent, rh: u32, rw: u32, dst: []f32) void {
    const n_pix: usize = @as(usize, r.h_lat) * r.w_lat;
    for (0..rh) |i| {
        for (0..rw) |j| {
            const tok = dst[(i * rw + j) * 512 ..][0..512];
            for (0..2) |rc| {
                const sy = i * 2 + rc;
                for (0..2) |pi| {
                    for (0..2) |cc| {
                        const sx = j * 2 + cc;
                        const in_bounds = sy < r.h_lat and sx < r.w_lat;
                        for (0..2) |pj| {
                            const off = (((rc * 2 + pi) * 2 + cc) * 2 + pj) * 32;
                            for (0..32) |c| {
                                const ch128 = (c * 2 + pi) * 2 + pj;
                                tok[off + c] = if (in_bounds) r.data[ch128 * n_pix + sy * r.w_lat + sx] else 0.0;
                            }
                        }
                    }
                }
            }
        }
    }
}

/// Build Qwen3-VL interleaved 3D MRoPE `(cos, sin)` table `[L, 128, 2]` (`mrope_section = (24, 20, 20)`).
fn buildInterleavedMropeTable(gpa: Allocator, pos_ids: []const [3]u32) Allocator.Error![]f32 {
    const half: usize = head_dim / 2; // 128
    var inv_freq: [half]f64 = undefined;
    for (0..half) |j| {
        const exp_val = @as(f64, @floatFromInt(j * 2)) / @as(f64, @floatFromInt(head_dim));
        inv_freq[j] = 1.0 / std.math.pow(f64, rope_theta, exp_val);
    }

    const out = try gpa.alloc(f32, pos_ids.len * half * 2);
    for (pos_ids, 0..) |pos, tok| {
        const base = tok * half * 2;
        for (0..half) |j| {
            // Interleaved MRoPE: T by default; H at 1,4,..,58 (20 dims); W at 2,5,..,59 (20 dims).
            const p: f64 = if (j < 60 and (j % 3) == 1)
                @floatFromInt(pos[1])
            else if (j < 60 and (j % 3) == 2)
                @floatFromInt(pos[2])
            else
                @floatFromInt(pos[0]);
            const ang = p * inv_freq[j];
            out[base + j * 2 + 0] = @floatCast(@cos(ang));
            out[base + j * 2 + 1] = @floatCast(@sin(ang));
        }
    }
    return out;
}

/// Sinusoidal scalar embedding matching `Ideogram4EmbedScalar` (`scale = 1e4`, `freq = log(1e4) / (half - 1)`).
fn fillSinusoidalEmbedding(t: f32, out: *[emb_dim]f32) void {
    const half: usize = emb_dim / 2;
    const scaled: f64 = 1e4 * @as(f64, t);
    const log_scale: f64 = @log(@as(f64, 1e4)) / @as(f64, @floatFromInt(half - 1));
    for (0..half) |i| {
        const freq = @exp(@as(f64, @floatFromInt(i)) * -log_scale);
        const ang = scaled * freq;
        out[i] = @floatCast(@sin(ang));
        out[half + i] = @floatCast(@cos(ang));
    }
}

fn siluF32(x: f32) f32 {
    return x / (1.0 + @exp(-x));
}

fn sigmoidF64(x: f64) f64 {
    if (x >= 0.0) return 1.0 / (1.0 + @exp(-x));
    const ex = @exp(x);
    return ex / (1.0 + ex);
}

/// Acklam rational approximation of inverse standard normal CDF (`ndtri`, accuracy `< 1.15e-9`).
fn ndtriF64(p: f64) f64 {
    const a = [6]f64{ -3.969683028665376e+01, 2.209460984245205e+02, -2.759285104469687e+02, 1.383577518672690e+02, -3.066479806614716e+01, 2.506628277459239e+00 };
    const b = [5]f64{ -5.447609879822406e+01, 1.615858368580409e+02, -1.556989798598866e+02, 6.680131188771972e+01, -1.328068155288572e+01 };
    const c = [6]f64{ -7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e+00, -2.549732539343734e+00, 4.374664141464968e+00, 2.938163982698783e+00 };
    const d = [4]f64{ 7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e+00, 3.754408661907416e+00 };
    const p_low: f64 = 0.02425;
    const p_high: f64 = 1.0 - p_low;

    if (p < p_low) {
        const q = @sqrt(-2.0 * @log(p));
        return (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) /
            ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0);
    }
    if (p <= p_high) {
        const q = p - 0.5;
        const r = q * q;
        return (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q /
            (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1.0);
    }
    const q = @sqrt(-2.0 * @log(1.0 - p));
    return -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) /
        ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0);
}

test "Ideogram 4.6 sigmas match ComfyUI Ideogram4Scheduler" {
    const gpa = std.testing.allocator;
    const sigmas = try computeSigmas(gpa, 12, 1024, 1024, 1.25, 2.25, 0.25);
    defer gpa.free(sigmas);
    const expected = [_]f32{
        0.999877, 0.991061, 0.977539, 0.957474, 0.928622, 0.887957,
        0.831539, 0.754565, 0.651908, 0.519733, 0.358904, 0.180175,
        0.0,
    };
    for (expected, 0..) |e, i| {
        try std.testing.expect(@abs(sigmas[i] - e) < 1e-5);
    }

    // Truncation for denoise=0.25 keeps 3 steps (len = 4) ending at 0.0 (#112).
    const trunc = flow.truncateSigmasForDenoise(sigmas, 0.25);
    try std.testing.expectEqual(@as(usize, 4), trunc.len);
    try std.testing.expectApproxEqAbs(sigmas[9], trunc[0], 1e-6);
    try std.testing.expectEqual(@as(f32, 0.0), trunc[3]);
}

test "applyNegTokensEulerWithVel is bit-exact with applyNegTokensEuler (#170)" {
    const gh: u32 = 2;
    const gw: u32 = 3;
    const n_lat: usize = @as(usize, gh) * gw * in_channels;
    var out_toks: [n_lat]f32 = undefined;
    var x_base: [n_lat]f32 = undefined;
    var x_obs: [n_lat]f32 = undefined;
    var v_obs: [n_lat]f32 = undefined;
    for (0..n_lat) |i| {
        out_toks[i] = @as(f32, @floatFromInt(@as(i32, @intCast(i % 29)) - 14)) * 0.125;
        x_base[i] = @as(f32, @floatFromInt(@as(i32, @intCast(i % 17)) - 8)) * 0.25;
        x_obs[i] = x_base[i];
    }
    const dt: f32 = -0.083333336;
    applyNegTokensEuler(&out_toks, gh, gw, dt, &x_base);
    applyNegTokensEulerWithVel(&out_toks, gh, gw, dt, &x_obs, &v_obs);
    try std.testing.expectEqualSlices(f32, &x_base, &x_obs);
    // Verify velocity sign: x_after - x_before == v * dt.
    for (0..n_lat) |i| {
        const x0 = @as(f32, @floatFromInt(@as(i32, @intCast(i % 17)) - 8)) * 0.25;
        try std.testing.expectApproxEqAbs(x_obs[i] - x0, v_obs[i] * dt, 1e-6);
    }
}
