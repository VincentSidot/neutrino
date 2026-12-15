//! VoXtream3 weight packing, GPU scratch layout, sampling, phoneme-pointer
//! advancement, and CUDA kernel launch wrappers (`#90`).
//!
//! Extracted from `src/audio/tts/voxtream3.zig` so the core engine focuses on
//! residency, prefix caching, and streaming/batch synthesis orchestration.

const std = @import("std");
const log = std.log.scoped(.tts);
const cuda = @import("cuda");
const phonemizer = @import("phonemizer.zig");
const safetensors = @import("safetensors.zig");
const gguf_mod = @import("voxtream3_gguf.zig");
const mimi_mod = @import("mimi.zig");

const Allocator = std.mem.Allocator;
const DevicePtr = cuda.DevicePtr;
const SafetensorsFile = safetensors.SafetensorsFile;

/// Hidden dimension across `phone_former`, `temp_former`, `dep_former`, and `mog_head`.
pub const d_model: u32 = 1024;
/// Intermediate FFN dimension across all VoXtream3 stacks.
pub const ffn_dim: u32 = 4096;
/// Audio vocabulary size per embedded codebook (`2048` Mimi + `UNK(2048)` + `PAD(2049)`).
pub const audio_vocab_size: u32 = 2050;
/// Active Mimi RVQ codebook vocabulary size (`2048`).
pub const mimi_vocab_size: u32 = 2048;
/// Special token ID representing masked/unconditional CFG audio frames.
pub const audio_unk_token: u16 = 2048;
/// Special token ID representing delayed padding audio frames.
pub const audio_pad_token: u16 = 2049;
/// Semantic head output dimension (`6` phone shift states × `2050` tokens).
pub const sem_head_rows: u32 = 12300;
/// Number of phoneme pointer shift states predicted jointly with `c0`.
pub const num_phone_states: u32 = 6;
/// MoG continuous latent dimension (`256`).
pub const mog_latent_dim: u32 = 256;
/// Number of isotropic Gaussian components in the VoXtream3 MoG head (`1024`).
pub const mog_num_components: u32 = 1024;
/// Low-rank basis rank of each MoG component (`64`).
pub const mog_low_rank: u32 = 64;
/// Maximum phoneme sequence length supported by GPU scratch buffers (`1024` = ~770 phonemes
/// past a 20 s voice prompt, preventing mid-reply EOS truncation on long turns).
pub const max_phone_seq: u32 = 1024;
/// Maximum audio frame sequence length supported by `temp_former` KV cache (`1536` = ~102 s past a 20 s prompt).
pub const max_audio_seq: u32 = 1536;
/// Delay between semantic token `c0` and acoustic codebooks (`1` frame = 80 ms).
pub const audio_delay_frames: u32 = 1;

/// Whether to pack `temp_former` 12L linear weights into `Q4_0` on the fly.
/// Measured `Q4_0` dropped `cos(temp_h)` to `0.9898`, while `Q8_0 + dp4a` keeps `0.9999`.
pub const temp_former_q4_0: bool = false;

/// Phoneme pointer state transition rule (`state -> {shift, count}`).
pub const ShiftRule = struct { shift: u32, count: u32 };

/// Phoneme pointer state map matching VoXtream3 `generator.json`.
pub const phoneme_index_map = [6]ShiftRule{
    .{ .shift = 0, .count = 1 },
    .{ .shift = 0, .count = 2 },
    .{ .shift = 1, .count = 1 },
    .{ .shift = 1, .count = 2 },
    .{ .shift = 2, .count = 1 },
    .{ .shift = 2, .count = 2 },
};

/// Errors returned by weight packing and layout resolution helpers.
pub const PackError = error{
    OutOfMemory,
    InvalidConfig,
    ReadFailed,
} || cuda.Error || gguf_mod.Error || safetensors.Error;

/// Byte offsets of one Transformer layer (`phone_former`, `temp_former`, `dep_former`).
pub const LlamaLayerRef = struct {
    attn_norm: u64,
    attn_q: u64,
    attn_k: u64,
    attn_v: u64,
    attn_o: u64,
    ffn_norm: u64,
    ffn_gate: u64,
    ffn_up: u64,
    ffn_down: u64,
};

/// Byte offsets of one MoG head MLP layer.
pub const MogLayerRef = struct {
    ffn_norm: u64,
    ffn_gate: u64,
    ffn_up: u64,
    ffn_down: u64,
    post_ffw_norm: u64,
};

/// Byte offsets of host-only embedding lookup tables (`model_cpu.safetensors`).
pub const CpuHostRefs = struct {
    phone_emb: u64,
    phone_attr_emb: u64,
    lang_emb: u64,
    audio_emb: u64,
    mog_codebooks: u64,
    mog_input_special: u64,
    total_bytes: u64,
};

/// Byte offsets of GPU weights unpacked from `model_cpu.safetensors`.
pub const CpuWeightsRef = struct {
    phone_layers: [6]LlamaLayerRef,
    phone_norm: u64,
    spk_emb_proj: u64,
    mog_ar_head: u64,
    mog_input_proj_w: u64,
    mog_input_proj_b: u64,
    mog_prefix_proj: u64,
    mog_temp_proj: u64,
    mog_step_emb: u64,
    mog_proj_logits: u64,
    mog_proj_mu_res: u64,
    mog_proj_log_std: u64,
    mog_proj_mus_q8: u64,
    mog_proj_mus_scale: u64,
    mog_low_mat_q8: u64,
    mog_low_mat_scale: u64,
    total_bytes: u64,
};

/// Byte offsets of packed `temp_former` weights.
pub const TempRefs = struct {
    layers: [12]LlamaLayerRef,
    output_norm: u64,
    rope_freqs: u64,
    sem_head: u64,
    total_bytes: u64,
};

/// Byte offsets of packed `dep_former` weights.
pub const DepRefs = struct {
    layers: [2]LlamaLayerRef,
    output_norm: u64,
    rope_freqs: u64,
    total_bytes: u64,
};

/// Byte offsets of packed `mog_head` weights.
pub const MogRefs = struct {
    layers: [3]MogLayerRef,
    output_norm: u64,
    total_bytes: u64,
};

/// Single contiguous GPU scratch + KV cache allocation for all VoXtream3 stacks.
pub const WorkLayout = struct {
    phone_x: DevicePtr,
    phone_norm: DevicePtr,
    phone_q: DevicePtr,
    phone_k: DevicePtr,
    phone_v: DevicePtr,
    phone_attn: DevicePtr,
    phone_gate: DevicePtr,
    phone_up: DevicePtr,
    temp_x: DevicePtr,
    temp_norm: DevicePtr,
    temp_q: DevicePtr,
    temp_k_tmp: DevicePtr,
    temp_v_tmp: DevicePtr,
    temp_attn: DevicePtr,
    temp_gate: DevicePtr,
    temp_up: DevicePtr,
    temp_k_cache: DevicePtr,
    temp_v_cache: DevicePtr,
    sem_logits: DevicePtr,
    dep_x: DevicePtr,
    dep_norm: DevicePtr,
    dep_q: DevicePtr,
    dep_k_tmp: DevicePtr,
    dep_v_tmp: DevicePtr,
    dep_attn: DevicePtr,
    dep_gate: DevicePtr,
    dep_up: DevicePtr,
    dep_k_cache: DevicePtr,
    dep_v_cache: DevicePtr,
    ar_logits: DevicePtr,
    mog_x: DevicePtr,
    mog_norm: DevicePtr,
    mog_gate: DevicePtr,
    mog_up: DevicePtr,
    mog_down: DevicePtr,
    mog_tmp: DevicePtr,
    mog_h_cfg: DevicePtr,
    mog_logits: DevicePtr,
    mog_mu_res: DevicePtr,
    mog_log_std: DevicePtr,
    mog_mus: DevicePtr,
    mog_mean: DevicePtr,
    mog_lat_in: DevicePtr,
    mog_lat_out: DevicePtr,
    spk_in: DevicePtr,
    spk_out: DevicePtr,
    temp_step_params: DevicePtr,
    total_bytes: u64,

    fn next(cur: *u64, base: DevicePtr, elems: u64) DevicePtr {
        const off = align256(cur.*);
        cur.* = off + elems * @sizeOf(f32);
        return base + off;
    }

    /// Computes aligned device pointers inside one contiguous GPU work buffer starting at `base`.
    pub fn init(base: DevicePtr) WorkLayout {
        var cur: u64 = 0;
        var w: WorkLayout = undefined;
        // Overlay `phone_*` and `temp_*` transient activation buffers (never active concurrently).
        const p_rows: u64 = 2 * @as(u64, max_phone_seq);
        const scratch_start = cur;
        w.phone_x = next(&cur, base, p_rows * d_model);
        w.phone_norm = next(&cur, base, p_rows * d_model);
        w.phone_q = next(&cur, base, p_rows * d_model);
        w.phone_k = next(&cur, base, p_rows * 256);
        w.phone_v = next(&cur, base, p_rows * 256);
        w.phone_attn = next(&cur, base, p_rows * d_model);
        w.phone_gate = next(&cur, base, p_rows * ffn_dim);
        w.phone_up = next(&cur, base, p_rows * ffn_dim);
        const after_phone = cur;

        var t_cur = scratch_start;
        const t_prefill_rows: u64 = 2 * 512;
        w.temp_x = next(&t_cur, base, t_prefill_rows * d_model);
        w.temp_norm = next(&t_cur, base, t_prefill_rows * d_model);
        w.temp_q = next(&t_cur, base, t_prefill_rows * d_model);
        w.temp_k_tmp = next(&t_cur, base, t_prefill_rows * 256);
        w.temp_v_tmp = next(&t_cur, base, t_prefill_rows * 256);
        w.temp_attn = next(&t_cur, base, t_prefill_rows * d_model);
        w.temp_gate = next(&t_cur, base, t_prefill_rows * ffn_dim);
        w.temp_up = next(&t_cur, base, t_prefill_rows * ffn_dim);
        cur = @max(after_phone, t_cur);

        const kv_elems: u64 = 12 * 2 * @as(u64, max_audio_seq) * 256;
        w.temp_k_cache = next(&cur, base, kv_elems);
        w.temp_v_cache = next(&cur, base, kv_elems);
        w.sem_logits = next(&cur, base, 2 * sem_head_rows);

        w.dep_x = next(&cur, base, 4 * d_model);
        w.dep_norm = next(&cur, base, 4 * d_model);
        w.dep_q = next(&cur, base, 4 * d_model);
        w.dep_k_tmp = next(&cur, base, 4 * 256);
        w.dep_v_tmp = next(&cur, base, 4 * 256);
        w.dep_attn = next(&cur, base, 4 * d_model);
        w.dep_gate = next(&cur, base, 4 * ffn_dim);
        w.dep_up = next(&cur, base, 4 * ffn_dim);
        w.dep_k_cache = next(&cur, base, 2 * 2 * 8 * 256);
        w.dep_v_cache = next(&cur, base, 2 * 2 * 8 * 256);
        w.ar_logits = next(&cur, base, 2 * audio_vocab_size);

        w.mog_x = next(&cur, base, 2 * d_model);
        w.mog_norm = next(&cur, base, 2 * d_model);
        w.mog_gate = next(&cur, base, 2 * ffn_dim);
        w.mog_up = next(&cur, base, 2 * ffn_dim);
        w.mog_down = next(&cur, base, 2 * d_model);
        w.mog_tmp = next(&cur, base, 2 * d_model);
        w.mog_h_cfg = next(&cur, base, d_model);
        w.mog_logits = next(&cur, base, mog_num_components);
        w.mog_mu_res = next(&cur, base, mog_latent_dim);
        w.mog_log_std = next(&cur, base, 4);
        w.mog_mus = next(&cur, base, mog_low_rank);
        w.mog_mean = next(&cur, base, mog_latent_dim);
        w.mog_lat_in = next(&cur, base, mog_latent_dim);
        w.mog_lat_out = next(&cur, base, d_model);
        w.spk_in = next(&cur, base, 192);
        w.spk_out = next(&cur, base, d_model);
        w.temp_step_params = next(&cur, base, 4);
        w.total_bytes = align256(cur);
        return w;
    }
};

// ============================================================================
// Sampling, Phoneme Pointer Advancement, and Host Embedding Helpers
// ============================================================================

/// Sampled semantic codebook token (`c0`) and phoneme shift state (`pred_shift`).
pub const SemanticSample = struct {
    c0: u32,
    pred_shift: u32,
};

/// Sampling hyperparameters needed by `sampleSemanticToken`.
pub const SemanticSampleConfig = struct {
    greedy: bool,
    temperature: f32,
    /// Optional separate temperature for `pred_shift` duration sampling (`null` uses `temperature`).
    shift_temperature: ?f32 = null,
    top_p: f32,
    top_k: u32,
    cfg_gamma: f32,
    /// When true and `rate_state != null`, adopt `rate_state.cfg_gamma`; when false,
    /// preserve explicit/style `cfg_gamma` (`#109`).
    use_rate_cfg_gamma: bool = false,
};

/// Sliding-window (`2.0 s` = 25 frames) duration-state guidance matching VoXtream3's
/// `speaking_rate.json` and `voxtream/utils/generator/runtime.py`.
pub const SpeakingRateState = struct {
    const window_frames: usize = 25;
    const TableEntry = struct {
        rate: f32,
        target: [num_phone_states]f32,
        weight: f32,
        cfg_gamma: f32,
    };
    const table = [_]TableEntry{
        .{ .rate = 2.0, .target = .{ 52, 15, 1, 2, 1, 3 }, .weight = 2.0, .cfg_gamma = 1.25 },
        .{ .rate = 3.0, .target = .{ 29, 24, 2, 3, 1, 1 }, .weight = 2.0, .cfg_gamma = 1.50 },
        .{ .rate = 4.0, .target = .{ 40, 59, 5, 12, 1, 2 }, .weight = 2.0, .cfg_gamma = 2.00 },
        .{ .rate = 5.0, .target = .{ 27, 69, 6, 30, 2, 7 }, .weight = 2.0, .cfg_gamma = 2.50 },
        .{ .rate = 6.0, .target = .{ 24, 83, 6, 41, 1, 15 }, .weight = 2.0, .cfg_gamma = 3.00 },
    };

    target_log_p: [num_phone_states]f32,
    weight: f32,
    cfg_gamma: f32,
    cur_cnt: [num_phone_states]u32 = .{ 1, 1, 1, 1, 1, 1 },
    history: [window_frames]u32 = @splat(0),
    hist_len: usize = 0,
    hist_head: usize = 0,

    /// Initializes interpolated speaking-rate guidance clamped to `[2.0, 6.0]`.
    pub fn init(raw_rate: f32) SpeakingRateState {
        const rate = std.math.clamp(raw_rate, table[0].rate, table[table.len - 1].rate);
        var lo: usize = 0;
        var hi: usize = table.len - 1;
        for (1..table.len) |idx| {
            if (table[idx].rate >= rate) {
                lo = idx - 1;
                hi = idx;
                break;
            }
        }
        const a = table[lo];
        const b = table[hi];
        const span = b.rate - a.rate;
        const alpha: f32 = if (span > 0.0) (rate - a.rate) / span else 0.0;

        var sum_a: f32 = 0.0;
        var sum_b: f32 = 0.0;
        for (0..num_phone_states) |s| {
            sum_a += a.target[s];
            sum_b += b.target[s];
        }
        const target_total = sum_a + alpha * (sum_b - sum_a);
        var target_cnt: [num_phone_states]f32 = undefined;
        var norm_sum: f32 = 0.0;
        for (0..num_phone_states) |s| {
            const p = (a.target[s] / sum_a) + alpha * ((b.target[s] / sum_b) - (a.target[s] / sum_a));
            target_cnt[s] = @max(1.0, @round(target_total * p));
            norm_sum += target_cnt[s];
        }
        var log_p: [num_phone_states]f32 = undefined;
        for (0..num_phone_states) |s| {
            log_p[s] = @log(target_cnt[s] / norm_sum);
        }
        return .{
            .target_log_p = log_p,
            .weight = a.weight + alpha * (b.weight - a.weight),
            .cfg_gamma = a.cfg_gamma + alpha * (b.cfg_gamma - a.cfg_gamma),
        };
    }

    /// Applies log-probability guidance bias to the 6 phoneme-shift state logits.
    pub fn applyBias(self: *const SpeakingRateState, state_lse: *[num_phone_states]f32) void {
        var cur_sum: f32 = 0.0;
        for (self.cur_cnt) |c| cur_sum += @floatFromInt(c);
        const inv_sum = 1.0 / @max(cur_sum, 1.0);
        for (0..num_phone_states) |s| {
            const cur_p = @max(@as(f32, @floatFromInt(self.cur_cnt[s])) * inv_sum, 1.0e-6);
            state_lse[s] += self.weight * (self.target_log_p[s] - @log(cur_p));
        }
    }

    /// Records the sampled shift state into the 25-frame sliding window.
    pub fn record(self: *SpeakingRateState, pred_shift: u32) void {
        const s: usize = @min(pred_shift, num_phone_states - 1);
        self.cur_cnt[s] += 1;
        if (self.hist_len < window_frames) {
            self.history[self.hist_len] = @intCast(s);
            self.hist_len += 1;
        } else {
            const dropped = self.history[self.hist_head];
            if (self.cur_cnt[dropped] > 1) self.cur_cnt[dropped] -= 1;
            self.history[self.hist_head] = @intCast(s);
            self.hist_head = (self.hist_head + 1) % window_frames;
        }
    }
};

/// Jointly samples the phoneme shift state and semantic token `c0` with CFG.
pub fn sampleSemanticToken(
    logits: *const [2 * sem_head_rows]f32,
    cfg: SemanticSampleConfig,
    rate_state: ?*const SpeakingRateState,
    rng: std.Random,
) SemanticSample {
    const cond = logits[0..sem_head_rows];
    const uncond = logits[sem_head_rows .. 2 * sem_head_rows];

    var state_lse: [num_phone_states]f32 = undefined;
    for (0..num_phone_states) |s| {
        const row = cond[s * audio_vocab_size ..][0..audio_vocab_size];
        var m: f32 = -1.0e30;
        for (row) |v| m = @max(m, v);
        var sum: f32 = 0.0;
        for (row) |v| sum += @exp(v - m);
        state_lse[s] = m + @log(sum);
    }
    if (rate_state) |rs| rs.applyBias(&state_lse);

    const pred_shift: u32 = blk: {
        if (cfg.greedy) {
            var best: u32 = 0;
            for (1..num_phone_states) |s| {
                if (state_lse[s] > state_lse[best]) best = @intCast(s);
            }
            break :blk best;
        }
        const shift_t = cfg.shift_temperature orelse cfg.temperature;
        const inv_t = 1.0 / @max(shift_t, 1.0e-4);
        var m: f32 = -1.0e30;
        for (state_lse) |v| m = @max(m, v * inv_t);
        var probs: [num_phone_states]f32 = undefined;
        var sum: f32 = 0.0;
        for (0..num_phone_states) |s| {
            probs[s] = @exp(state_lse[s] * inv_t - m);
            sum += probs[s];
        }
        for (&probs) |*p| p.* /= sum;
        break :blk sampleTopP(&probs, cfg.top_p, rng);
    };

    const cfg_gamma: f32 = if (cfg.use_rate_cfg_gamma and rate_state != null) rate_state.?.cfg_gamma else cfg.cfg_gamma;
    const base = @as(usize, pred_shift) * audio_vocab_size;
    var cfg_row: [audio_vocab_size]f32 = undefined;
    for (0..audio_vocab_size) |k| {
        cfg_row[k] = cond[base + k] * cfg_gamma + (1.0 - cfg_gamma) * uncond[base + k];
    }

    const c0: u32 = blk: {
        if (cfg.greedy) {
            var best: u32 = 0;
            for (1..audio_vocab_size) |k| {
                if (cfg_row[k] > cfg_row[best]) best = @intCast(k);
            }
            break :blk best;
        }
        const inv_t = 1.0 / @max(cfg.temperature, 1.0e-4);
        var m: f32 = -1.0e30;
        for (cfg_row) |v| m = @max(m, v * inv_t);
        var probs: [audio_vocab_size]f32 = undefined;
        var sum: f32 = 0.0;
        for (0..audio_vocab_size) |k| {
            probs[k] = @exp(cfg_row[k] * inv_t - m);
            sum += probs[k];
        }
        for (&probs) |*p| p.* /= sum;
        break :blk sampleTopK(&probs, cfg.top_k, rng);
    };

    return .{ .c0 = c0, .pred_shift = pred_shift };
}

fn sampleTopP(probs: []const f32, top_p: f32, rng: std.Random) u32 {
    const Entry = struct { idx: u32, p: f32 };
    var entries: [num_phone_states]Entry = undefined;
    for (probs, 0..) |p, i| entries[i] = .{ .idx = @intCast(i), .p = p };
    std.mem.sort(Entry, &entries, {}, struct {
        fn gt(_: void, a: Entry, b: Entry) bool {
            return a.p > b.p;
        }
    }.gt);

    var cum: f32 = 0.0;
    var kept: usize = 0;
    for (entries) |e| {
        cum += e.p;
        kept += 1;
        if (cum >= top_p) break;
    }
    var r = rng.float(f32) * cum;
    for (entries[0..kept]) |e| {
        if (r <= e.p) return e.idx;
        r -= e.p;
    }
    return entries[0].idx;
}

fn sampleTopK(probs: []const f32, top_k: u32, rng: std.Random) u32 {
    const k_cap: usize = @min(@as(usize, @max(top_k, 1)), 64);
    const Entry = struct { idx: u32, p: f32 };
    var top: [64]Entry = undefined;
    var n: usize = 0;

    for (probs, 0..) |p, idx| {
        if (n < k_cap) {
            top[n] = .{ .idx = @intCast(idx), .p = p };
            n += 1;
        } else {
            var min_i: usize = 0;
            for (1..k_cap) |j| {
                if (top[j].p < top[min_i].p) min_i = j;
            }
            if (p > top[min_i].p) {
                top[min_i] = .{ .idx = @intCast(idx), .p = p };
            }
        }
    }
    var sum: f32 = 0.0;
    for (top[0..n]) |e| sum += e.p;
    var r = rng.float(f32) * sum;
    for (top[0..n]) |e| {
        if (r <= e.p) return e.idx;
        r -= e.p;
    }
    return top[0].idx;
}

/// Mutable phoneme-alignment cursor shared by batch and streaming TTS decoding.
pub const PhoneCursor = struct {
    max_idx: u32,
    pair: [2]u32,
    eos_idx: u32,

    /// Advances `(pair, max_idx, eos_idx)` after one frame using `pred_shift` and repeat guards.
    /// Returns `true` when EOS was already reached on this step and the loop should stop.
    pub fn advance(
        self: *PhoneCursor,
        gpa: Allocator,
        state_counter: *std.AutoHashMapUnmanaged(u64, u32),
        step: u32,
        pred_shift: u32,
        encoded_len: u32,
        eos_ready: bool,
        speech_onset_idx: ?u32,
    ) Allocator.Error!bool {
        const eos_reached = (eos_ready and self.eos_idx <= step);
        if (eos_reached) return true;

        const max_phone_idx: u32 = encoded_len - 1;
        const phone_seq_len: u32 = encoded_len - 1;
        const rule = phoneme_index_map[pred_shift];
        var start: u32 = self.max_idx + rule.shift;
        var key: u64 = (@as(u64, start) << 32) | @as(u64, start + rule.count);
        if (state_counter.get(key)) |repeats| {
            const hold: u32 = 4; // final_phone_hold_frames
            const spoken_ok = if (speech_onset_idx) |onset| (step >= onset + hold) else false;
            if (eos_ready and start + 1 >= phone_seq_len and repeats >= hold and spoken_ok) {
                start += 1;
                key = (@as(u64, start) << 32) | @as(u64, start + rule.count);
            } else if (repeats > 25) {
                start += 1;
                key = (@as(u64, start) << 32) | @as(u64, start + rule.count);
            }
        }
        if (eos_ready and start >= phone_seq_len) {
            const clamped = @min(start, max_phone_idx);
            self.pair = .{ clamped, clamped };
            self.eos_idx = step;
        } else {
            const idx0 = @min(start, max_phone_idx);
            const idx1 = if (rule.count >= 2) @min(start + 1, max_phone_idx) else idx0;
            self.pair = .{ idx0, idx1 };
        }
        self.max_idx = self.pair[1];
        const gop = try state_counter.getOrPut(gpa, key);
        gop.value_ptr.* = if (gop.found_existing) gop.value_ptr.* + 1 else 1;
        return false;
    }
};

/// Returns the delayed voice-prompt audio token at `(batch, codebook, t)`.
pub fn delayedPromptToken(prompt: *const phonemizer.VoicePrompt, batch: usize, cb: usize, t: usize) u16 {
    const raw_tok: u16 = blk: {
        if (cb == 0) {
            if (t == 0) break :blk audio_pad_token;
            break :blk prompt.audio_tokens[t - 1];
        }
        if (t < audio_delay_frames + 1) break :blk audio_pad_token;
        break :blk prompt.audio_tokens[cb * prompt.num_frames + (t - audio_delay_frames - 1)];
    };
    if (batch == 1 and raw_tok != audio_pad_token) return audio_unk_token;
    return raw_tok;
}

/// Returns `true` if a decoded 80 ms PCM frame exceeds `-50 dBFS` RMS energy.
pub fn frameHasSpeech(pcm: []const f32) bool {
    var sum_sq: f64 = 0.0;
    for (pcm) |s| sum_sq += @as(f64, s) * @as(f64, s);
    const power = sum_sq / @as(f64, @floatFromInt(pcm.len));
    return 10.0 * std.math.log10(power + 1.0e-12) > -50.0;
}

/// Accumulates one BF16 row from `blob[table_off + row_idx * cols * 2]` into `dst[0..cols]`.
pub fn addBf16Row(dst: []f32, blob: []const u8, table_off: u64, row_idx: u32, cols: u32) void {
    const start: usize = @intCast(table_off + @as(u64, row_idx) * @as(u64, cols) * 2);
    for (0..cols) |c| {
        const bits: u16 = std.mem.readInt(u16, blob[start + c * 2 ..][0..2], .little);
        const val: f32 = @bitCast(@as(u32, bits) << 16);
        dst[c] += val;
    }
}

/// Computes the Frobenius norm of `mog_codebooks[0]` (`2048 × 256` BF16) for Mimi latent rescaling.
pub fn computeMogCodebook0Norm(gpa: Allocator, io: std.Io, cpu_sf: *const SafetensorsFile) PackError!f64 {
    const info = try cpu_sf.get("mog_codebooks");
    const cb0_bytes: usize = mimi_vocab_size * mog_latent_dim * 2;
    if (info.dtype != .bf16 or info.byte_len < cb0_bytes) return error.InvalidConfig;
    const raw = try gpa.alloc(u8, cb0_bytes);
    defer gpa.free(raw);
    const file = std.Io.Dir.cwd().openFile(io, cpu_sf.path, .{ .mode = .read_only }) catch return error.ReadFailed;
    defer file.close(io);
    const n = file.readPositionalAll(io, raw, cpu_sf.data_offset + info.offset) catch return error.ReadFailed;
    if (n != cb0_bytes) return error.ReadFailed;
    var norm_sq: f64 = 0.0;
    for (0..mimi_vocab_size * mog_latent_dim) |i| {
        const bits = std.mem.readInt(u16, raw[i * 2 ..][0..2], .little);
        const v: f32 = @bitCast(@as(u32, bits) << 16);
        norm_sq += @as(f64, v) * @as(f64, v);
    }
    return @sqrt(norm_sq);
}

/// Allocates GPU memory matching `hb.len` and uploads `hb` asynchronously on `stream`.
pub fn uploadPinned(hb: cuda.memory.HostBuffer, stream: ?cuda.Stream) cuda.Error!DevicePtr {
    const dev = try cuda.memory.alloc(hb.len);
    errdefer cuda.memory.free(dev) catch |err| log.warn("voxtream3 uploadPinned errdefer free failed: {t}", .{err});
    try cuda.memory.copyHtoDAsync(dev, hb, stream);
    return dev;
}

/// Copies cached 12-layer prompt prefix KV slices back into `wl.temp_{k,v}_cache`.
pub fn restorePrefixKv(wl: WorkLayout, pk: DevicePtr, pv: DevicePtr, prefix_len: u32, stream: ?cuda.Stream) cuda.Error!void {
    const slice_bytes: u64 = @as(u64, prefix_len) * 256 * @sizeOf(f32);
    const dst_layer_stride: u64 = 2 * @as(u64, max_audio_seq) * 256 * @sizeOf(f32);
    const dst_batch_stride: u64 = @as(u64, max_audio_seq) * 256 * @sizeOf(f32);
    for (0..12) |li| {
        for (0..2) |b| {
            const dst_off = @as(u64, li) * dst_layer_stride + @as(u64, b) * dst_batch_stride;
            const src_off = (@as(u64, li) * 2 + @as(u64, b)) * slice_bytes;
            try cuda.memory.copyDtoDAsync(wl.temp_k_cache + dst_off, pk + src_off, slice_bytes, stream);
            try cuda.memory.copyDtoDAsync(wl.temp_v_cache + dst_off, pv + src_off, slice_bytes, stream);
        }
    }
}

// ============================================================================
// Checkpoint Tensor Offset Resolution & Packing
// ============================================================================

/// Rounds `v` up to a 256-byte GPU buffer alignment boundary.
pub fn align256(v: u64) u64 {
    return (v + 255) & ~@as(u64, 255);
}

fn fmtBuf(buf: *[128]u8, comptime fmt: []const u8, args: anytype) PackError![]const u8 {
    return std.mem.print(buf, fmt, args) catch return error.InvalidConfig;
}

fn allocSfRaw(cursor: *u64, sf: *const SafetensorsFile, name: []const u8) PackError!u64 {
    const info = try sf.get(name);
    const off = align256(cursor.*);
    cursor.* = off + info.byte_len;
    return off;
}

fn allocSfQ80(cursor: *u64, sf: *const SafetensorsFile, name: []const u8) PackError!u64 {
    const info = try sf.get(name);
    if (info.ndim != 2 or (info.shape[1] % 32) != 0) return error.InvalidConfig;
    const n_cols = info.shape[0];
    const k_dim = info.shape[1];
    const row_bytes = k_dim + (k_dim / 32) * 2;
    const off = align256(cursor.*);
    cursor.* = off + n_cols * row_bytes;
    return off;
}

/// Resolves byte offsets of host-only embedding tables in `model_cpu.safetensors`.
pub fn resolveCpuHostRefs(sf: *const SafetensorsFile) PackError!CpuHostRefs {
    var cur: u64 = 0;
    return .{
        .phone_emb = try allocSfRaw(&cur, sf, "phone_embeddings.weight"),
        .phone_attr_emb = try allocSfRaw(&cur, sf, "phone_attr_embeddings.weight"),
        .lang_emb = try allocSfRaw(&cur, sf, "lang_embeddings.weight"),
        .audio_emb = try allocSfRaw(&cur, sf, "audio_embeddings.weight"),
        .mog_codebooks = try allocSfRaw(&cur, sf, "mog_codebooks"),
        .mog_input_special = try allocSfRaw(&cur, sf, "mog_input_special.weight"),
        .total_bytes = align256(cur),
    };
}

/// Resolves byte offsets of GPU-bound `phone_former` and MoG projection weights.
pub fn resolveCpuRefs(sf: *const SafetensorsFile) PackError!CpuWeightsRef {
    var cur: u64 = 0;
    var r: CpuWeightsRef = undefined;
    var nbuf: [128]u8 = undefined;
    for (0..6) |li| {
        r.phone_layers[li] = .{
            .attn_norm = try allocSfRaw(&cur, sf, try fmtBuf(&nbuf, "phone_former.layers.{d}.sa_norm.scale", .{li})),
            .attn_q = try allocSfQ80(&cur, sf, try fmtBuf(&nbuf, "phone_former.layers.{d}.attn.q_proj.weight", .{li})),
            .attn_k = try allocSfQ80(&cur, sf, try fmtBuf(&nbuf, "phone_former.layers.{d}.attn.k_proj.weight", .{li})),
            .attn_v = try allocSfQ80(&cur, sf, try fmtBuf(&nbuf, "phone_former.layers.{d}.attn.v_proj.weight", .{li})),
            .attn_o = try allocSfQ80(&cur, sf, try fmtBuf(&nbuf, "phone_former.layers.{d}.attn.output_proj.weight", .{li})),
            .ffn_norm = try allocSfRaw(&cur, sf, try fmtBuf(&nbuf, "phone_former.layers.{d}.mlp_norm.scale", .{li})),
            .ffn_gate = try allocSfQ80(&cur, sf, try fmtBuf(&nbuf, "phone_former.layers.{d}.mlp.w1.weight", .{li})),
            .ffn_down = try allocSfQ80(&cur, sf, try fmtBuf(&nbuf, "phone_former.layers.{d}.mlp.w2.weight", .{li})),
            .ffn_up = try allocSfQ80(&cur, sf, try fmtBuf(&nbuf, "phone_former.layers.{d}.mlp.w3.weight", .{li})),
        };
    }
    r.phone_norm = try allocSfRaw(&cur, sf, "phone_former.norm.scale");
    r.spk_emb_proj = try allocSfRaw(&cur, sf, "spk_emb_proj.weight");
    r.mog_ar_head = try allocSfRaw(&cur, sf, "mog_ar_head");
    r.mog_input_proj_w = try allocSfRaw(&cur, sf, "mog_input_proj.weight");
    r.mog_input_proj_b = try allocSfRaw(&cur, sf, "mog_input_proj.bias");
    r.mog_prefix_proj = try allocSfRaw(&cur, sf, "mog_prefix_proj.weight");
    r.mog_temp_proj = try allocSfRaw(&cur, sf, "mog_temp_proj.weight");
    r.mog_step_emb = try allocSfRaw(&cur, sf, "mog_step_embedding");
    r.mog_proj_logits = try allocSfRaw(&cur, sf, "mog_head.proj_logits.weight");
    r.mog_proj_mu_res = try allocSfRaw(&cur, sf, "mog_head.proj_mu_res.weight");
    r.mog_proj_log_std = try allocSfRaw(&cur, sf, "mog_head.proj_log_std.weight");
    r.mog_proj_mus_q8 = try allocSfRaw(&cur, sf, "mog_head.proj_mus_q8");
    r.mog_proj_mus_scale = try allocSfRaw(&cur, sf, "mog_head.proj_mus_q8_scale");
    r.mog_low_mat_q8 = try allocSfRaw(&cur, sf, "mog_head.low_mat_q8");
    r.mog_low_mat_scale = try allocSfRaw(&cur, sf, "mog_head.low_mat_q8_scale");
    r.total_bytes = align256(cur);
    return r;
}

fn copySfRaw(raw: []const u8, sf: *const SafetensorsFile, name: []const u8, dst: []u8, dst_off: u64) PackError!void {
    const info = try sf.get(name);
    const src = raw[@intCast(info.offset)..][0..@intCast(info.byte_len)];
    const off: usize = @intCast(dst_off);
    @memcpy(dst[off .. off + src.len], src);
}

fn packSfBf16ToQ80(raw: []const u8, sf: *const SafetensorsFile, name: []const u8, dst: []u8, dst_off: u64) PackError!void {
    const info = try sf.get(name);
    if (info.dtype != .bf16 or info.ndim != 2 or (info.shape[1] % 32) != 0) return error.InvalidConfig;
    const n_cols: usize = @intCast(info.shape[0]);
    const k_dim: usize = @intCast(info.shape[1]);
    const n_blocks: usize = k_dim / 32;
    const dst_row_bytes: usize = k_dim + n_blocks * 2;
    const src = raw[@intCast(info.offset)..][0..@intCast(info.byte_len)];
    const base: usize = @intCast(dst_off);

    for (0..n_cols) |r| {
        const srow = src[r * k_dim * 2 ..][0 .. k_dim * 2];
        const drow = dst[base + r * dst_row_bytes ..][0..dst_row_bytes];
        for (0..n_blocks) |blk| {
            var vals: [32]f32 = undefined;
            var amax: f32 = 0.0;
            for (0..32) |j| {
                const bits = std.mem.readInt(u16, srow[(blk * 32 + j) * 2 ..][0..2], .little);
                const fv: f32 = @bitCast(@as(u32, bits) << 16);
                vals[j] = fv;
                amax = @max(amax, @abs(fv));
            }
            const scale_f16: f16 = @floatCast(amax / 127.0);
            const eff_scale: f32 = @floatCast(scale_f16);
            const inv: f32 = if (eff_scale > 0.0) 1.0 / eff_scale else 0.0;
            for (0..32) |j| {
                const clamped: i32 = @intFromFloat(std.math.clamp(@round(vals[j] * inv), -127.0, 127.0));
                drow[blk * 32 + j] = @bitCast(@as(i8, @intCast(clamped)));
            }
            std.mem.writeInt(u16, drow[k_dim + blk * 2 ..][0..2], @bitCast(scale_f16), .little);
        }
    }
}

/// Copies host-only embedding tables into the contiguous host buffer `dst`.
pub fn packCpuHostTables(raw: []const u8, sf: *const SafetensorsFile, refs: *const CpuHostRefs, dst: []u8) PackError!void {
    try copySfRaw(raw, sf, "phone_embeddings.weight", dst, refs.phone_emb);
    try copySfRaw(raw, sf, "phone_attr_embeddings.weight", dst, refs.phone_attr_emb);
    try copySfRaw(raw, sf, "lang_embeddings.weight", dst, refs.lang_emb);
    try copySfRaw(raw, sf, "audio_embeddings.weight", dst, refs.audio_emb);
    try copySfRaw(raw, sf, "mog_codebooks", dst, refs.mog_codebooks);
    try copySfRaw(raw, sf, "mog_input_special.weight", dst, refs.mog_input_special);
}

/// Packs `phone_former` (quantized to split-row `Q8_0`) and MoG heads into pinned host buffer `dst`.
pub fn packCpuGpuWeights(raw: []const u8, sf: *const SafetensorsFile, refs: *const CpuWeightsRef, dst: []u8) PackError!void {
    var nbuf: [128]u8 = undefined;
    for (0..6) |li| {
        const lr = refs.phone_layers[li];
        try copySfRaw(raw, sf, try fmtBuf(&nbuf, "phone_former.layers.{d}.sa_norm.scale", .{li}), dst, lr.attn_norm);
        try packSfBf16ToQ80(raw, sf, try fmtBuf(&nbuf, "phone_former.layers.{d}.attn.q_proj.weight", .{li}), dst, lr.attn_q);
        try packSfBf16ToQ80(raw, sf, try fmtBuf(&nbuf, "phone_former.layers.{d}.attn.k_proj.weight", .{li}), dst, lr.attn_k);
        try packSfBf16ToQ80(raw, sf, try fmtBuf(&nbuf, "phone_former.layers.{d}.attn.v_proj.weight", .{li}), dst, lr.attn_v);
        try packSfBf16ToQ80(raw, sf, try fmtBuf(&nbuf, "phone_former.layers.{d}.attn.output_proj.weight", .{li}), dst, lr.attn_o);
        try copySfRaw(raw, sf, try fmtBuf(&nbuf, "phone_former.layers.{d}.mlp_norm.scale", .{li}), dst, lr.ffn_norm);
        try packSfBf16ToQ80(raw, sf, try fmtBuf(&nbuf, "phone_former.layers.{d}.mlp.w1.weight", .{li}), dst, lr.ffn_gate);
        try packSfBf16ToQ80(raw, sf, try fmtBuf(&nbuf, "phone_former.layers.{d}.mlp.w2.weight", .{li}), dst, lr.ffn_down);
        try packSfBf16ToQ80(raw, sf, try fmtBuf(&nbuf, "phone_former.layers.{d}.mlp.w3.weight", .{li}), dst, lr.ffn_up);
    }
    try copySfRaw(raw, sf, "phone_former.norm.scale", dst, refs.phone_norm);
    try copySfRaw(raw, sf, "spk_emb_proj.weight", dst, refs.spk_emb_proj);
    try copySfRaw(raw, sf, "mog_ar_head", dst, refs.mog_ar_head);
    try copySfRaw(raw, sf, "mog_input_proj.weight", dst, refs.mog_input_proj_w);
    try copySfRaw(raw, sf, "mog_input_proj.bias", dst, refs.mog_input_proj_b);
    try copySfRaw(raw, sf, "mog_prefix_proj.weight", dst, refs.mog_prefix_proj);
    try copySfRaw(raw, sf, "mog_temp_proj.weight", dst, refs.mog_temp_proj);
    try copySfRaw(raw, sf, "mog_step_embedding", dst, refs.mog_step_emb);
    try copySfRaw(raw, sf, "mog_head.proj_logits.weight", dst, refs.mog_proj_logits);
    try copySfRaw(raw, sf, "mog_head.proj_mu_res.weight", dst, refs.mog_proj_mu_res);
    try copySfRaw(raw, sf, "mog_head.proj_log_std.weight", dst, refs.mog_proj_log_std);
    try copySfRaw(raw, sf, "mog_head.proj_mus_q8", dst, refs.mog_proj_mus_q8);
    try copySfRaw(raw, sf, "mog_head.proj_mus_q8_scale", dst, refs.mog_proj_mus_scale);
    try copySfRaw(raw, sf, "mog_head.low_mat_q8", dst, refs.mog_low_mat_q8);
    try copySfRaw(raw, sf, "mog_head.low_mat_q8_scale", dst, refs.mog_low_mat_scale);
}

fn allocPackedTensor(cursor: *u64, stack: *const gguf_mod.StackInfo, name: []const u8, as_q4_0: bool) PackError!u64 {
    const t = try stack.getTensor(name);
    const off = align256(cursor.*);
    const bytes: u64 = if (as_q4_0) blk: {
        const k_dim = t.ne[0];
        const n_cols = t.ne[1];
        if ((k_dim % 32) != 0) return error.InvalidConfig;
        break :blk n_cols * (k_dim / 2 + (k_dim / 32) * 2);
    } else t.byte_len;
    cursor.* = off + bytes;
    return off;
}

fn resolveLlamaStack(
    comptime n: usize,
    cursor: *u64,
    stack: *const gguf_mod.StackInfo,
    linear_q4_0: bool,
) PackError![n]LlamaLayerRef {
    var layers: [n]LlamaLayerRef = undefined;
    var nbuf: [128]u8 = undefined;
    for (0..n) |li| {
        layers[li] = .{
            .attn_norm = try allocPackedTensor(cursor, stack, try fmtBuf(&nbuf, "blk.{d}.attn_norm.weight", .{li}), false),
            .attn_q = try allocPackedTensor(cursor, stack, try fmtBuf(&nbuf, "blk.{d}.attn_q.weight", .{li}), linear_q4_0),
            .attn_k = try allocPackedTensor(cursor, stack, try fmtBuf(&nbuf, "blk.{d}.attn_k.weight", .{li}), linear_q4_0),
            .attn_v = try allocPackedTensor(cursor, stack, try fmtBuf(&nbuf, "blk.{d}.attn_v.weight", .{li}), linear_q4_0),
            .attn_o = try allocPackedTensor(cursor, stack, try fmtBuf(&nbuf, "blk.{d}.attn_output.weight", .{li}), linear_q4_0),
            .ffn_norm = try allocPackedTensor(cursor, stack, try fmtBuf(&nbuf, "blk.{d}.ffn_norm.weight", .{li}), false),
            .ffn_gate = try allocPackedTensor(cursor, stack, try fmtBuf(&nbuf, "blk.{d}.ffn_gate.weight", .{li}), linear_q4_0),
            .ffn_up = try allocPackedTensor(cursor, stack, try fmtBuf(&nbuf, "blk.{d}.ffn_up.weight", .{li}), linear_q4_0),
            .ffn_down = try allocPackedTensor(cursor, stack, try fmtBuf(&nbuf, "blk.{d}.ffn_down.weight", .{li}), linear_q4_0),
        };
    }
    return layers;
}

/// Resolves byte offsets of the 12-layer `temp_former` GGUF stack.
pub fn resolveTempRefs(stack: *const gguf_mod.StackInfo) PackError!TempRefs {
    var cur: u64 = 0;
    const layers = try resolveLlamaStack(12, &cur, stack, temp_former_q4_0);
    const output_norm = try allocPackedTensor(&cur, stack, "output_norm.weight", false);
    const rope_freqs = try allocPackedTensor(&cur, stack, "rope_freqs.weight", false);
    const sem_head = try allocPackedTensor(&cur, stack, "output.weight", false);
    return .{
        .layers = layers,
        .output_norm = output_norm,
        .rope_freqs = rope_freqs,
        .sem_head = sem_head,
        .total_bytes = align256(cur),
    };
}

/// Resolves byte offsets of the 2-layer `dep_former` GGUF stack.
pub fn resolveDepRefs(stack: *const gguf_mod.StackInfo) PackError!DepRefs {
    var cur: u64 = 0;
    const layers = try resolveLlamaStack(2, &cur, stack, false);
    const output_norm = try allocPackedTensor(&cur, stack, "output_norm.weight", false);
    const rope_freqs = try allocPackedTensor(&cur, stack, "rope_freqs.weight", false);
    return .{
        .layers = layers,
        .output_norm = output_norm,
        .rope_freqs = rope_freqs,
        .total_bytes = align256(cur),
    };
}

/// Resolves byte offsets of the 3-layer `mog_head` GGUF stack.
pub fn resolveMogRefs(stack: *const gguf_mod.StackInfo) PackError!MogRefs {
    var cur: u64 = 0;
    var layers: [3]MogLayerRef = undefined;
    var nbuf: [128]u8 = undefined;
    for (0..3) |li| {
        layers[li] = .{
            .ffn_norm = try allocPackedTensor(&cur, stack, try fmtBuf(&nbuf, "blk.{d}.ffn_norm.weight", .{li}), false),
            .ffn_gate = try allocPackedTensor(&cur, stack, try fmtBuf(&nbuf, "blk.{d}.ffn_gate.weight", .{li}), false),
            .ffn_up = try allocPackedTensor(&cur, stack, try fmtBuf(&nbuf, "blk.{d}.ffn_up.weight", .{li}), false),
            .ffn_down = try allocPackedTensor(&cur, stack, try fmtBuf(&nbuf, "blk.{d}.ffn_down.weight", .{li}), false),
            .post_ffw_norm = try allocPackedTensor(&cur, stack, try fmtBuf(&nbuf, "blk.{d}.post_ffw_norm.weight", .{li}), false),
        };
    }
    const output_norm = try allocPackedTensor(&cur, stack, "output_norm.weight", false);
    return .{
        .layers = layers,
        .output_norm = output_norm,
        .total_bytes = align256(cur),
    };
}

fn packGgufTensor(
    raw: []const u8,
    stack: *const gguf_mod.StackInfo,
    name: []const u8,
    dst: []u8,
    dst_off: u64,
    as_q4_0: bool,
) PackError!void {
    const t = try stack.getTensor(name);
    const src = raw[@intCast(t.offset)..][0..@intCast(t.byte_len)];
    const off: usize = @intCast(dst_off);
    if (t.format != .q8_0) {
        @memcpy(dst[off .. off + src.len], src);
        return;
    }

    const k_dim: usize = @intCast(t.ne[0]);
    const n_cols: usize = @intCast(t.ne[1]);
    const n_blocks: usize = k_dim / 32;
    const src_row_bytes: usize = n_blocks * 34;

    if (!as_q4_0) {
        const dst_row_bytes: usize = k_dim + n_blocks * 2;
        for (0..n_cols) |r| {
            const srow = src[r * src_row_bytes ..][0..src_row_bytes];
            const drow = dst[off + r * dst_row_bytes ..][0..dst_row_bytes];
            for (0..n_blocks) |blk| {
                const sb = srow[blk * 34 ..][0..34];
                @memcpy(drow[blk * 32 ..][0..32], sb[2..34]);
                @memcpy(drow[k_dim + blk * 2 ..][0..2], sb[0..2]);
            }
        }
        return;
    }

    const q_bytes: usize = k_dim / 2;
    const dst_row_bytes: usize = q_bytes + n_blocks * 2;
    for (0..n_cols) |r| {
        const srow = src[r * src_row_bytes ..][0..src_row_bytes];
        const drow = dst[off + r * dst_row_bytes ..][0..dst_row_bytes];
        for (0..n_blocks) |blk| {
            const sb = srow[blk * 34 ..][0..34];
            const d8: f32 = @floatCast(@as(f16, @bitCast(std.mem.readInt(u16, sb[0..2], .little))));
            var vals: [32]f32 = undefined;
            var max_abs: f32 = 0.0;
            var v_max: f32 = 0.0;
            for (0..32) |j| {
                const q8: i8 = @bitCast(sb[2 + j]);
                const fv = @as(f32, @floatFromInt(q8)) * d8;
                vals[j] = fv;
                const av = @abs(fv);
                if (av > max_abs) {
                    max_abs = av;
                    v_max = fv;
                }
            }
            const d4_f16: f16 = @floatCast(v_max / -8.0);
            const d4_eff: f32 = @floatCast(d4_f16);
            const inv: f32 = if (d4_eff != 0.0) 1.0 / d4_eff else 0.0;
            var u: [32]u8 = undefined;
            for (0..32) |j| {
                const s_i32: i32 = @intFromFloat(std.math.clamp(@round(vals[j] * inv), -8.0, 7.0));
                u[j] = @intCast(s_i32 + 8);
            }
            const db = drow[blk * 16 ..][0..16];
            for (0..4) |b| {
                db[b] = u[b] | (u[b + 4] << 4);
                db[4 + b] = u[8 + b] | (u[12 + b] << 4);
                db[8 + b] = u[16 + b] | (u[20 + b] << 4);
                db[12 + b] = u[24 + b] | (u[28 + b] << 4);
            }
            const d4_bits: u16 = @bitCast(d4_f16);
            std.mem.writeInt(u16, drow[q_bytes + blk * 2 ..][0..2], d4_bits, .little);
        }
    }
}

fn packLlamaLayers(
    comptime n: usize,
    raw: []const u8,
    stack: *const gguf_mod.StackInfo,
    layers: *const [n]LlamaLayerRef,
    dst: []u8,
    linear_q4_0: bool,
) PackError!void {
    var nbuf: [128]u8 = undefined;
    for (0..n) |li| {
        const lr = layers[li];
        try packGgufTensor(raw, stack, try fmtBuf(&nbuf, "blk.{d}.attn_norm.weight", .{li}), dst, lr.attn_norm, false);
        try packGgufTensor(raw, stack, try fmtBuf(&nbuf, "blk.{d}.attn_q.weight", .{li}), dst, lr.attn_q, linear_q4_0);
        try packGgufTensor(raw, stack, try fmtBuf(&nbuf, "blk.{d}.attn_k.weight", .{li}), dst, lr.attn_k, linear_q4_0);
        try packGgufTensor(raw, stack, try fmtBuf(&nbuf, "blk.{d}.attn_v.weight", .{li}), dst, lr.attn_v, linear_q4_0);
        try packGgufTensor(raw, stack, try fmtBuf(&nbuf, "blk.{d}.attn_output.weight", .{li}), dst, lr.attn_o, linear_q4_0);
        try packGgufTensor(raw, stack, try fmtBuf(&nbuf, "blk.{d}.ffn_norm.weight", .{li}), dst, lr.ffn_norm, false);
        try packGgufTensor(raw, stack, try fmtBuf(&nbuf, "blk.{d}.ffn_gate.weight", .{li}), dst, lr.ffn_gate, linear_q4_0);
        try packGgufTensor(raw, stack, try fmtBuf(&nbuf, "blk.{d}.ffn_up.weight", .{li}), dst, lr.ffn_up, linear_q4_0);
        try packGgufTensor(raw, stack, try fmtBuf(&nbuf, "blk.{d}.ffn_down.weight", .{li}), dst, lr.ffn_down, linear_q4_0);
    }
}

/// Reads and repacks the 12-layer `temp_former` GGUF stack into pinned host buffer `dst`.
pub fn packTempStack(gpa: Allocator, io: std.Io, stack: *const gguf_mod.StackInfo, refs: *const TempRefs, dst: []u8) PackError!void {
    const raw = try gpa.alloc(u8, @intCast(stack.weights_bytes));
    defer gpa.free(raw);
    try stack.readPayload(io, raw);
    try packLlamaLayers(12, raw, stack, &refs.layers, dst, temp_former_q4_0);
    try packGgufTensor(raw, stack, "output_norm.weight", dst, refs.output_norm, false);
    try packGgufTensor(raw, stack, "rope_freqs.weight", dst, refs.rope_freqs, false);
    try packGgufTensor(raw, stack, "output.weight", dst, refs.sem_head, false);
}

/// Reads and repacks the 2-layer `dep_former` GGUF stack into pinned host buffer `dst`.
pub fn packDepStack(gpa: Allocator, io: std.Io, stack: *const gguf_mod.StackInfo, refs: *const DepRefs, dst: []u8) PackError!void {
    const raw = try gpa.alloc(u8, @intCast(stack.weights_bytes));
    defer gpa.free(raw);
    try stack.readPayload(io, raw);
    try packLlamaLayers(2, raw, stack, &refs.layers, dst, false);
    try packGgufTensor(raw, stack, "output_norm.weight", dst, refs.output_norm, false);
    try packGgufTensor(raw, stack, "rope_freqs.weight", dst, refs.rope_freqs, false);
}

/// Reads and repacks the 3-layer `mog_head` GGUF stack into pinned host buffer `dst`.
pub fn packMogStack(gpa: Allocator, io: std.Io, stack: *const gguf_mod.StackInfo, refs: *const MogRefs, dst: []u8) PackError!void {
    const raw = try gpa.alloc(u8, @intCast(stack.weights_bytes));
    defer gpa.free(raw);
    try stack.readPayload(io, raw);

    var nbuf: [128]u8 = undefined;
    for (0..3) |li| {
        const ml = refs.layers[li];
        try packGgufTensor(raw, stack, try fmtBuf(&nbuf, "blk.{d}.ffn_norm.weight", .{li}), dst, ml.ffn_norm, false);
        try packGgufTensor(raw, stack, try fmtBuf(&nbuf, "blk.{d}.ffn_gate.weight", .{li}), dst, ml.ffn_gate, false);
        try packGgufTensor(raw, stack, try fmtBuf(&nbuf, "blk.{d}.ffn_up.weight", .{li}), dst, ml.ffn_up, false);
        try packGgufTensor(raw, stack, try fmtBuf(&nbuf, "blk.{d}.ffn_down.weight", .{li}), dst, ml.ffn_down, false);
        try packGgufTensor(raw, stack, try fmtBuf(&nbuf, "blk.{d}.post_ffw_norm.weight", .{li}), dst, ml.post_ffw_norm, false);
    }
    try packGgufTensor(raw, stack, "output_norm.weight", dst, refs.output_norm, false);
}

// ============================================================================
// CUDA Kernel Launch Wrappers
// ============================================================================

/// Launches `ttsRmsNorm` over `rows × dim`.
pub fn launchRmsNorm(
    func: cuda.Function,
    inp: DevicePtr,
    w: DevicePtr,
    out: DevicePtr,
    rows: u32,
    dim: u32,
    eps: f32,
    unit_offset: u32,
    stream: ?cuda.Stream,
) cuda.Error!void {
    var a_i = inp;
    var a_w = w;
    var a_o = out;
    var a_d = dim;
    var a_e = eps;
    var a_u = unit_offset;
    var params = [_]?*anyopaque{ &a_i, &a_w, &a_o, &a_d, &a_e, &a_u };
    try cuda.launchRaw(func, .{ .grid = .{ .x = rows }, .block = .{ .x = 256 }, .stream = stream }, &params);
}

/// Launches `ttsRopeInterleaved` over `(batch_size, seq_len, n_heads, head_dim)`.
pub fn launchRope(
    func: cuda.Function,
    buf: DevicePtr,
    rope_freqs: DevicePtr,
    batch_size: u32,
    seq_len: u32,
    n_heads: u32,
    head_dim: u32,
    pos_start: u32,
    rope_theta: f32,
    use_freqs: u32,
    pos_ptr: DevicePtr,
    pos_flags: u32,
    stream: ?cuda.Stream,
) cuda.Error!void {
    var a_b = buf;
    var a_rf = rope_freqs;
    var a_sl = seq_len;
    var a_nh = n_heads;
    var a_hd = head_dim;
    var a_ps = pos_start;
    var a_th = rope_theta;
    var a_uf = use_freqs;
    var a_pp = pos_ptr;
    var a_pf = pos_flags;
    var params = [_]?*anyopaque{ &a_b, &a_rf, &a_sl, &a_nh, &a_hd, &a_ps, &a_th, &a_uf, &a_pp, &a_pf };
    try cuda.launchRaw(func, .{ .grid = .{ .x = n_heads, .y = batch_size * seq_len }, .block = .{ .x = 64 }, .stream = stream }, &params);
}

/// Launches `ttsCopyToKv` to write projected K/V rows into the KV cache.
pub fn launchCopyToKv(
    func: cuda.Function,
    src: DevicePtr,
    cache: DevicePtr,
    batch_size: u32,
    seq_len: u32,
    kv_dim: u32,
    max_seq: u32,
    pos_start: u32,
    pos_ptr: DevicePtr,
    use_dev_pos: u32,
    stream: ?cuda.Stream,
) cuda.Error!void {
    const total = batch_size * seq_len * kv_dim;
    const grid = (total + 255) / 256;
    var a_s = src;
    var a_c = cache;
    var a_b = batch_size;
    var a_sl = seq_len;
    var a_kd = kv_dim;
    var a_ms = max_seq;
    var a_ps = pos_start;
    var a_pp = pos_ptr;
    var a_dp = use_dev_pos;
    var params = [_]?*anyopaque{ &a_s, &a_c, &a_b, &a_sl, &a_kd, &a_ms, &a_ps, &a_pp, &a_dp };
    try cuda.launchRaw(func, .{ .grid = .{ .x = grid }, .block = .{ .x = 256 }, .stream = stream }, &params);
}

/// Launches `ttsGqaBatched` causal / sliding-window / look-ahead GQA.
pub fn launchGqa(
    func: cuda.Function,
    q: DevicePtr,
    k_cache: DevicePtr,
    v_cache: DevicePtr,
    out: DevicePtr,
    batch_size: u32,
    q_len: u32,
    kv_len: u32,
    max_seq: u32,
    q_pos_offset: u32,
    look_ahead: u32,
    window: u32,
    prompt_len: u32,
    prompt_bias: f32,
    n_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    scale: f32,
    params_ptr: DevicePtr,
    dev_mode: u32,
    stream: ?cuda.Stream,
) cuda.Error!void {
    var a_q = q;
    var a_k = k_cache;
    var a_v = v_cache;
    var a_o = out;
    var a_ql = q_len;
    var a_kl = kv_len;
    var a_ms = max_seq;
    var a_qo = q_pos_offset;
    var a_la = look_ahead;
    var a_w = window;
    var a_pl = prompt_len;
    var a_pb = prompt_bias;
    var a_nh = n_heads;
    var a_nkv = n_kv_heads;
    var a_hd = head_dim;
    var a_sc = scale;
    var a_pp = params_ptr;
    var a_dm = dev_mode;
    var params = [_]?*anyopaque{ &a_q, &a_k, &a_v, &a_o, &a_ql, &a_kl, &a_ms, &a_qo, &a_la, &a_w, &a_pl, &a_pb, &a_nh, &a_nkv, &a_hd, &a_sc, &a_pp, &a_dm };
    try cuda.launchRaw(func, .{ .grid = .{ .x = n_heads, .y = batch_size * q_len }, .block = .{ .x = 128 }, .stream = stream }, &params);
}

/// Launches `ttsAddScale` residual addition (`dst += src * scale`).
pub fn launchAddScale(
    func: cuda.Function,
    dst: DevicePtr,
    src: DevicePtr,
    scale: DevicePtr,
    n_elems: u32,
    stride: u32,
    has_scale: u32,
    stream: ?cuda.Stream,
) cuda.Error!void {
    const grid = (n_elems + 255) / 256;
    var a_d = dst;
    var a_s = src;
    var a_sc = scale;
    var a_n = n_elems;
    var a_st = stride;
    var a_hs = has_scale;
    var params = [_]?*anyopaque{ &a_d, &a_s, &a_sc, &a_n, &a_st, &a_hs };
    try cuda.launchRaw(func, .{ .grid = .{ .x = grid }, .block = .{ .x = 256 }, .stream = stream }, &params);
}

/// Launches `ttsMatmulQ80Dp4a` (or `ttsMatmulQ40Dp4a`) quantized projection.
pub fn launchMatmulQ80(
    func: cuda.Function,
    x: DevicePtr,
    w: DevicePtr,
    bias: DevicePtr,
    y: DevicePtr,
    m_rows: u32,
    n_cols: u32,
    k_dim: u32,
    has_bias: u32,
    stream: ?cuda.Stream,
) cuda.Error!void {
    const gx = (n_cols + 3) / 4;
    const gy = (m_rows + 7) / 8;
    var a_x = x;
    var a_w = w;
    var a_b = bias;
    var a_y = y;
    var a_m = m_rows;
    var a_n = n_cols;
    var a_k = k_dim;
    var a_hb = has_bias;
    var params = [_]?*anyopaque{ &a_x, &a_w, &a_b, &a_y, &a_m, &a_n, &a_k, &a_hb };
    try cuda.launchRaw(func, .{ .grid = .{ .x = gx, .y = gy }, .block = .{ .x = 128 }, .stream = stream }, &params);
}

/// Launches `ttsMatmulBf16` dense BF16 linear projection.
pub fn launchMatmulBf16(
    func: cuda.Function,
    x: DevicePtr,
    w: DevicePtr,
    bias: DevicePtr,
    y: DevicePtr,
    m_rows: u32,
    n_cols: u32,
    k_dim: u32,
    has_bias: u32,
    trans: u32,
    stream: ?cuda.Stream,
) cuda.Error!void {
    const gx = (n_cols + 3) / 4;
    const gy = (m_rows + 7) / 8;
    var a_x = x;
    var a_w = w;
    var a_b = bias;
    var a_y = y;
    var a_m = m_rows;
    var a_n = n_cols;
    var a_k = k_dim;
    var a_hb = has_bias;
    var a_tr = trans;
    var params = [_]?*anyopaque{ &a_x, &a_w, &a_b, &a_y, &a_m, &a_n, &a_k, &a_hb, &a_tr };
    try cuda.launchRaw(func, .{ .grid = .{ .x = gx, .y = gy }, .block = .{ .x = 128 }, .stream = stream }, &params);
}

/// Launches `ttsMatmulSplitQ8` MoG split-Q8 projection.
pub fn launchMatmulSplitQ8(
    func: cuda.Function,
    x: DevicePtr,
    vals: DevicePtr,
    scales: DevicePtr,
    y: DevicePtr,
    n_cols: u32,
    k_dim: u32,
    stream: ?cuda.Stream,
) cuda.Error!void {
    const gx = (n_cols + 3) / 4;
    var a_x = x;
    var a_v = vals;
    var a_s = scales;
    var a_y = y;
    var a_n = n_cols;
    var a_k = k_dim;
    var params = [_]?*anyopaque{ &a_x, &a_v, &a_s, &a_y, &a_n, &a_k };
    try cuda.launchRaw(func, .{ .grid = .{ .x = gx }, .block = .{ .x = 128 }, .stream = stream }, &params);
}

/// Launches `ttsGatedAct` SwiGLU (`use_gelu=0`) or Gemma2 GeGLU tanh (`use_gelu=1`).
pub fn launchGatedAct(
    func: cuda.Function,
    gate: DevicePtr,
    up: DevicePtr,
    out: DevicePtr,
    n_elems: u32,
    use_gelu: u32,
    stream: ?cuda.Stream,
) cuda.Error!void {
    const grid = (n_elems + 255) / 256;
    var a_g = gate;
    var a_u = up;
    var a_o = out;
    var a_n = n_elems;
    var a_ug = use_gelu;
    var params = [_]?*anyopaque{ &a_g, &a_u, &a_o, &a_n, &a_ug };
    try cuda.launchRaw(func, .{ .grid = .{ .x = grid }, .block = .{ .x = 256 }, .stream = stream }, &params);
}

/// Unused import guard for Mimi types referenced by callers.
pub const mimi_frame_samples = mimi_mod.frame_samples;

test "SpeakingRateState interpolates VoXtream3 speaking_rate table and biases shift states" {
    const slow = SpeakingRateState.init(2.0);
    const mid = SpeakingRateState.init(4.0);
    const fast = SpeakingRateState.init(6.0);
    const interp = SpeakingRateState.init(4.5);

    try std.testing.expectApproxEqAbs(@as(f32, 1.25), slow.cfg_gamma, 1.0e-5);
    try std.testing.expectApproxEqAbs(@as(f32, 2.00), mid.cfg_gamma, 1.0e-5);
    try std.testing.expectApproxEqAbs(@as(f32, 3.00), fast.cfg_gamma, 1.0e-5);
    try std.testing.expectApproxEqAbs(@as(f32, 2.25), interp.cfg_gamma, 1.0e-5);

    var lse_slow: [num_phone_states]f32 = @splat(0.0);
    var lse_fast: [num_phone_states]f32 = @splat(0.0);
    slow.applyBias(&lse_slow);
    fast.applyBias(&lse_fast);
    try std.testing.expect(lse_slow[0] > lse_fast[0]);
    try std.testing.expect(lse_fast[5] > lse_slow[5]);

    var st = SpeakingRateState.init(5.0);
    for (0..30) |_| st.record(3);
    try std.testing.expectEqual(@as(u32, 26), st.cur_cnt[3]);
    for (0..30) |_| st.record(0);
    try std.testing.expectEqual(@as(u32, 1), st.cur_cnt[3]);
}

test "sampleSemanticToken honors explicit style cfg_gamma unless use_rate_cfg_gamma is set" {
    var logits: [2 * sem_head_rows]f32 = @splat(-10.0);
    // Force pred_shift = 0 strongly in conditional branch.
    // Token 7: cond=1.0, uncond=0.0 -> score = gamma
    // Token 9: cond=0.8, uncond=-1.0 -> score = 1.8*gamma - 1.0
    // Crossing point: gamma = 1.8*gamma - 1.0 => gamma = 1.25.
    // Wait: at gamma=1.75 -> tok7=1.75, tok9=2.15 (tok9 wins).
    // Let's pick crossing at gamma = 2.0:
    // Token 7: cond=1.0, uncond=0.5 -> 0.5*gamma + 0.5 (at 1.75: 1.375; at 2.3: 1.65)
    // Token 9: cond=1.5, uncond=1.5 -> 1.5 (at 1.75: 1.500 > 1.375 -> tok9; at 2.3: 1.500 < 1.65 -> tok7)
    logits[7] = 1.0;
    logits[sem_head_rows + 7] = 0.5;
    logits[9] = 1.5;
    logits[sem_head_rows + 9] = 1.5;

    const rs = SpeakingRateState.init(3.5); // rs.cfg_gamma = 1.75
    var prng = std.Random.DefaultPrng.init(1);
    const rng = prng.random();

    // Explicit style cfg_gamma=2.3 (`use_rate_cfg_gamma=false`) must win -> token 7.
    const explicit = sampleSemanticToken(&logits, .{
        .greedy = true,
        .temperature = 0.7,
        .top_p = 0.82,
        .top_k = 50,
        .cfg_gamma = 2.3,
        .use_rate_cfg_gamma = false,
    }, &rs, rng);
    try std.testing.expectEqual(@as(u32, 7), explicit.c0);

    // Rate-derived cfg_gamma (`use_rate_cfg_gamma=true`, 1.75) -> token 9.
    const from_rate = sampleSemanticToken(&logits, .{
        .greedy = true,
        .temperature = 0.7,
        .top_p = 0.82,
        .top_k = 50,
        .cfg_gamma = 2.3,
        .use_rate_cfg_gamma = true,
    }, &rs, rng);
    try std.testing.expectEqual(@as(u32, 9), from_rate.c0);
}
