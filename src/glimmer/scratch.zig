//! Contiguous GPU activation/Q8_1/Split-K/LoRA scratch arena for `GlimmerEngine` (`#152`, `#153`).

const std = @import("std");
const cuda = @import("cuda");
const cfg_mod = @import("config.zig");

const DevicePtr = cuda.DevicePtr;
const GlimmerConfig = cfg_mod.GlimmerConfig;

/// Maximum Split-K partitions for global Full NoPE attention.
pub const max_attn_splits: u32 = 32;
/// Number of stage-1 CTAs in two-stage vocabulary argmax.
pub const argmax_stage1_blocks: u32 = 256;
/// Byte alignment for every sub-slice inside the scratch arena.
pub const scratch_align: u64 = 256;

/// Contiguous device scratch pointers laid out once at `GlimmerEngine.init` (zero per-step alloc).
pub const ScratchArena = struct {
    base: DevicePtr = 0,
    total_bytes: u64 = 0,
    hidden: DevicePtr = 0,
    norm_f32: DevicePtr = 0,
    branch: DevicePtr = 0,
    q: DevicePtr = 0,
    k: DevicePtr = 0,
    v: DevicePtr = 0,
    attn_out: DevicePtr = 0,
    attn_gate: DevicePtr = 0,
    ffn_gate: DevicePtr = 0,
    ffn_up: DevicePtr = 0,
    x_q8: DevicePtr = 0,
    x_sc: DevicePtr = 0,
    x_sum: DevicePtr = 0,
    part_o: DevicePtr = 0,
    part_m: DevicePtr = 0,
    part_l: DevicePtr = 0,
    logits: DevicePtr = 0,
    token_ids: DevicePtr = 0,
    pos_ids: DevicePtr = 0,
    argmax_pv: DevicePtr = 0,
    argmax_pi: DevicePtr = 0,
    argmax_val: DevicePtr = 0,
    argmax_idx: DevicePtr = 0,
    topk_pv: DevicePtr = 0,
    topk_pi: DevicePtr = 0,
    topk_out_v: DevicePtr = 0,
    topk_out_i: DevicePtr = 0,
    rope_inv_freq: DevicePtr = 0,
    lora_z: DevicePtr = 0,

    /// Computes relative offsets and `total_bytes` for `max_rows` and `max_lora_rank`.
    pub fn plan(cfg: *const GlimmerConfig, max_rows: u32, max_lora_rank: u32) ScratchArena {
        var s: ScratchArena = .{};
        var off: u64 = 0;
        const r: u64 = max_rows;
        const logit_r: u64 = @min(r, 16);
        const h: u64 = cfg.hidden_size;
        const inter: u64 = cfg.intermediate_size;
        const qd: u64 = cfg.qDim();
        const kvd: u64 = cfg.kvDim();
        const max_q8_cols: u64 = @max(h, @max(qd, inter));
        const max_q8_blocks: u64 = max_q8_cols / 32;

        s.hidden = bump(&off, r * h * @sizeOf(f32));
        s.norm_f32 = bump(&off, r * h * @sizeOf(f32));
        s.branch = bump(&off, r * h * @sizeOf(f32));
        s.q = bump(&off, r * qd * @sizeOf(f32));
        s.k = bump(&off, r * kvd * @sizeOf(f32));
        s.v = bump(&off, r * kvd * @sizeOf(f32));
        s.attn_out = bump(&off, r * qd * @sizeOf(f32));
        s.attn_gate = bump(&off, r * qd * @sizeOf(f32));
        s.ffn_gate = bump(&off, r * inter * @sizeOf(f32));
        s.ffn_up = bump(&off, r * inter * @sizeOf(f32));
        s.x_q8 = bump(&off, r * max_q8_cols);
        s.x_sc = bump(&off, r * max_q8_blocks * @sizeOf(f32));
        s.x_sum = bump(&off, r * max_q8_blocks * @sizeOf(f32));
        s.part_o = bump(&off, r * @as(u64, cfg.num_heads) * max_attn_splits * @as(u64, cfg.head_dim) * @sizeOf(f32));
        s.part_m = bump(&off, r * @as(u64, cfg.num_heads) * max_attn_splits * @sizeOf(f32));
        s.part_l = bump(&off, r * @as(u64, cfg.num_heads) * max_attn_splits * @sizeOf(f32));
        s.logits = bump(&off, logit_r * @as(u64, cfg.vocab_size) * @sizeOf(f32));
        s.token_ids = bump(&off, r * @sizeOf(u32));
        s.pos_ids = bump(&off, r * @sizeOf(u32));
        s.argmax_pv = bump(&off, logit_r * argmax_stage1_blocks * @sizeOf(f32));
        s.argmax_pi = bump(&off, logit_r * argmax_stage1_blocks * @sizeOf(u32));
        s.argmax_val = bump(&off, logit_r * @sizeOf(f32));
        s.argmax_idx = bump(&off, logit_r * @sizeOf(u32));
        s.topk_pv = bump(&off, logit_r * 1024 * @sizeOf(f32));
        s.topk_pi = bump(&off, logit_r * 1024 * @sizeOf(u32));
        s.topk_out_v = bump(&off, logit_r * 16 * @sizeOf(f32));
        s.topk_out_i = bump(&off, logit_r * 16 * @sizeOf(u32));
        s.rope_inv_freq = bump(&off, (cfg.head_dim / 2) * @sizeOf(f32));
        if (max_lora_rank > 0) {
            s.lora_z = bump(&off, r * @as(u64, max_lora_rank) * @sizeOf(f32));
        }
        s.total_bytes = std.mem.alignForward(u64, off, scratch_align);
        return s;
    }

    /// Converts all planned relative offsets to absolute CUDA device pointers.
    pub fn rebase(self: *ScratchArena, base: DevicePtr) void {
        self.base = base;
        self.hidden += base;
        self.norm_f32 += base;
        self.branch += base;
        self.q += base;
        self.k += base;
        self.v += base;
        self.attn_out += base;
        self.attn_gate += base;
        self.ffn_gate += base;
        self.ffn_up += base;
        self.x_q8 += base;
        self.x_sc += base;
        self.x_sum += base;
        self.part_o += base;
        self.part_m += base;
        self.part_l += base;
        self.logits += base;
        self.token_ids += base;
        self.pos_ids += base;
        self.argmax_pv += base;
        self.argmax_pi += base;
        self.argmax_val += base;
        self.argmax_idx += base;
        self.topk_pv += base;
        self.topk_pi += base;
        self.topk_out_v += base;
        self.topk_out_i += base;
        self.rope_inv_freq += base;
        if (self.lora_z != 0) self.lora_z += base;
    }
};

fn bump(off: *u64, bytes: u64) u64 {
    const start = std.mem.alignForward(u64, off.*, scratch_align);
    off.* = start + bytes;
    return start;
}
