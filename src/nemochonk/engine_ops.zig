//! Host-side dynamic KV pool resizing and batched CUDA kernel launch helpers
//! extracted from `src/nemochonk/engine.zig` (`#167`). Zero GPU kernel changes.

const std = @import("std");
const log = std.log.scoped(.nemochonk);
const cuda = @import("cuda");
const engine_mod = @import("engine.zig");
const dsa_mod = @import("dsa_indexer.zig");

const DevicePtr = cuda.DevicePtr;
const NemoChonkEngine = engine_mod.NemoChonkEngine;
const Error = engine_mod.Error;
const num_mqa_blocks = engine_mod.num_mqa_blocks;
const max_batch = engine_mod.max_batch;
const dim = engine_mod.dim;
const vocab_size = engine_mod.vocab_size;

/// Resizes `mqa_k/v`, `mtp_k/v`, and `dsa_state` to `new_cap`, preserving `copy_len`
/// tokens while staying strictly under `cfg.vram_ceiling_bytes` (`#140`).
pub fn resizeKvCapacity(self: *NemoChonkEngine, new_cap: u32, copy_len: u32) Error!void {
    if (new_cap == self.kv_cap) return;
    const old_cap = self.kv_cap;
    const old_slabs = self.num_slabs;
    const kv_row_bytes: usize = dsa_mod.kvRowBytes(self.kv_mode);
    const new_stride: usize = @as(usize, new_cap) * kv_row_bytes;
    const new_mqa_bytes: usize = num_mqa_blocks * new_stride;
    const new_mtp_bytes: usize = if (self.cfg.disable_native_mtp) 0 else new_stride;
    const eff_mtp_pin: u32 = if (self.cfg.disable_native_mtp) 0 else self.cfg.mtp_pin_slabs;
    const new_dsa_bytes: usize = dsa_mod.totalStateBytes(new_cap);
    const new_total_bytes: u64 = @intCast(2 * new_mqa_bytes + 2 * new_mtp_bytes + new_dsa_bytes);

    try self.stream.synchronize();
    try self.cache.drainAsync();
    if (self.prefill_ws) |ws| {
        ws.deinit(self.gpa);
        self.prefill_ws = null;
    }

    const mem0 = try cuda.memInfo();
    const used0 = mem0.total - mem0.free;
    const safety: u64 = 64 * 1024 * 1024;
    var did_shrink_cache = false;
    if (used0 + new_total_bytes + safety > self.cfg.vram_ceiling_bytes) {
        _ = try self.cache.resizeHotSlabs(0, self.cfg.vram_ceiling_bytes, eff_mtp_pin, self.stream);
        self.slab_pool = self.cache.slab_pool;
        self.num_slabs = self.cache.policy.num_cache_slabs;
        self.syncSlabTelemetry();
        did_shrink_cache = true;
    }

    const mem1 = try cuda.memInfo();
    const used1 = mem1.total - mem1.free;
    if (used1 + new_total_bytes > self.cfg.vram_ceiling_bytes) return error.VramLimitExceeded;

    const new_mqa_k = try cuda.memory.alloc(new_mqa_bytes);
    errdefer cuda.memory.free(new_mqa_k) catch |err| log.warn("nemochonk new_mqa_k free failed: {t}", .{err});
    const new_mqa_v = try cuda.memory.alloc(new_mqa_bytes);
    errdefer cuda.memory.free(new_mqa_v) catch |err| log.warn("nemochonk new_mqa_v free failed: {t}", .{err});
    const new_mtp_k: DevicePtr = if (new_mtp_bytes > 0) try cuda.memory.alloc(new_mtp_bytes) else 0;
    errdefer if (new_mtp_k != 0) cuda.memory.free(new_mtp_k) catch |err| log.warn("nemochonk new_mtp_k free failed: {t}", .{err});
    const new_mtp_v: DevicePtr = if (new_mtp_bytes > 0) try cuda.memory.alloc(new_mtp_bytes) else 0;
    errdefer if (new_mtp_v != 0) cuda.memory.free(new_mtp_v) catch |err| log.warn("nemochonk new_mtp_v free failed: {t}", .{err});

    const keep = @min(copy_len, @min(old_cap, new_cap));
    if (keep > 0) {
        const copy_b: usize = @as(usize, keep) * kv_row_bytes;
        for (0..num_mqa_blocks) |l| {
            try cuda.memory.copyDtoDAsync(new_mqa_k + l * new_stride, self.mqa_k_cache + l * self.mqa_kv_layer_stride, copy_b, self.stream);
            try cuda.memory.copyDtoDAsync(new_mqa_v + l * new_stride, self.mqa_v_cache + l * self.mqa_kv_layer_stride, copy_b, self.stream);
        }
        if (new_mtp_k != 0 and self.mtp_k_cache != 0) {
            try cuda.memory.copyDtoDAsync(new_mtp_k, self.mtp_k_cache, copy_b, self.stream);
            try cuda.memory.copyDtoDAsync(new_mtp_v, self.mtp_v_cache, copy_b, self.stream);
        }
        try self.stream.synchronize();
    }

    if (self.mtp_v_cache != 0) cuda.memory.free(self.mtp_v_cache) catch |err| log.warn("nemochonk old mtp_v free failed: {t}", .{err});
    if (self.mtp_k_cache != 0) cuda.memory.free(self.mtp_k_cache) catch |err| log.warn("nemochonk old mtp_k free failed: {t}", .{err});
    cuda.memory.free(self.mqa_v_cache) catch |err| log.warn("nemochonk old mqa_v free failed: {t}", .{err});
    cuda.memory.free(self.mqa_k_cache) catch |err| log.warn("nemochonk old mqa_k free failed: {t}", .{err});
    self.mqa_k_cache = new_mqa_k;
    self.mqa_v_cache = new_mqa_v;
    self.mtp_k_cache = new_mtp_k;
    self.mtp_v_cache = new_mtp_v;
    self.mqa_kv_layer_stride = new_stride;
    self.kv_cap = new_cap;
    self.kv_used_len = keep;

    try self.dsa_state.grow(new_cap, keep, self.stream);

    if (did_shrink_cache or new_cap < old_cap) {
        _ = try self.cache.resizeHotSlabs(self.cfg.hot_expert_budget_mib, self.cfg.vram_ceiling_bytes, eff_mtp_pin, self.stream);
        self.slab_pool = self.cache.slab_pool;
        self.num_slabs = self.cache.policy.num_cache_slabs;
        self.syncSlabTelemetry();
    }

    log.info("NemoChonk dynamic KV pool: kv_cap {d} -> {d} ({s}, kept {d} tok), hot_slabs {d} -> {d}", .{
        old_cap,
        new_cap,
        dsa_mod.kvModeName(self.kv_mode),
        keep,
        old_slabs,
        self.num_slabs,
    });
}

/// Launches batched `Q8_0` GEMV (`W in 1..8`) reading weights ONCE via `LDG.E.128`.
pub fn launchGemvQ8Batch(self: *NemoChonkEngine, w: DevicePtr, x_q8: DevicePtr, x_sc: DevicePtr, out: DevicePtr, n_rows: u32, k_cols: u32, n_tok: u32, act_mode: u32) cuda.Error!void {
    if (act_mode == 0 and n_tok >= 1 and n_tok <= 4) {
        if (k_cols == 1536) {
            return cuda.launch(self.k.gemv_q8_k1536[n_tok - 1], .{
                .grid = .{ .x = (n_rows + 7) / 8 },
                .block = .{ .x = 128 },
                .stream = self.stream,
            }, .{ w, x_q8, x_sc, out, n_rows });
        }
        if (k_cols == 768) {
            return cuda.launch(self.k.gemv_q8_k768[n_tok - 1], .{
                .grid = .{ .x = (n_rows + 15) / 16 },
                .block = .{ .x = 128 },
                .stream = self.stream,
            }, .{ w, x_q8, x_sc, out, n_rows });
        }
    }
    const grid_x = (n_rows + 3) / 4;
    switch (n_tok) {
        1 => try cuda.launch(self.k.gemv_q8, .{
            .grid = .{ .x = grid_x },
            .block = .{ .x = 128 },
            .stream = self.stream,
        }, .{ w, x_q8, x_sc, out, n_rows, k_cols, act_mode }),
        2 => try cuda.launch(self.k.gemv_q8_batch2, .{
            .grid = .{ .x = grid_x },
            .block = .{ .x = 128 },
            .stream = self.stream,
        }, .{ w, x_q8, x_sc, out, n_rows, k_cols, act_mode }),
        3 => try cuda.launch(self.k.gemv_q8_batch3, .{
            .grid = .{ .x = grid_x },
            .block = .{ .x = 128 },
            .stream = self.stream,
        }, .{ w, x_q8, x_sc, out, n_rows, k_cols, act_mode }),
        4 => try cuda.launch(self.k.gemv_q8_batch4, .{
            .grid = .{ .x = grid_x },
            .block = .{ .x = 128 },
            .stream = self.stream,
        }, .{ w, x_q8, x_sc, out, n_rows, k_cols, act_mode }),
        else => try cuda.launch(self.k.gemv_q8_batch, .{
            .grid = .{ .x = grid_x },
            .block = .{ .x = 128 },
            .stream = self.stream,
        }, .{ w, x_q8, x_sc, out, n_rows, k_cols, n_tok, act_mode }),
    }
}

/// Launches fused 6-way GDP input `Q8_0` GEMV (`18528` contiguous rows, `#137`).
pub fn launchGemvQ8FusedGdp(self: *NemoChonkEngine, wq: DevicePtr, n_tok: u32) cuda.Error!void {
    switch (n_tok) {
        2 => try cuda.launch(self.k.gemv_q8_fused_gdp_batch2, .{
            .grid = .{ .x = 18528 / 4 },
            .block = .{ .x = 128 },
            .stream = self.stream,
        }, .{ wq, self.d_x_q8, self.d_x_sc, self.d_q_raw, self.d_k_raw, self.d_v_raw, self.d_gate, self.d_decay, self.d_beta, @as(u32, dim) }),
        3 => try cuda.launch(self.k.gemv_q8_fused_gdp_batch3, .{
            .grid = .{ .x = 18528 / 4 },
            .block = .{ .x = 128 },
            .stream = self.stream,
        }, .{ wq, self.d_x_q8, self.d_x_sc, self.d_q_raw, self.d_k_raw, self.d_v_raw, self.d_gate, self.d_decay, self.d_beta, @as(u32, dim) }),
        4 => try cuda.launch(self.k.gemv_q8_fused_gdp_batch4, .{
            .grid = .{ .x = 18528 / 4 },
            .block = .{ .x = 128 },
            .stream = self.stream,
        }, .{ wq, self.d_x_q8, self.d_x_sc, self.d_q_raw, self.d_k_raw, self.d_v_raw, self.d_gate, self.d_decay, self.d_beta, @as(u32, dim) }),
        else => try cuda.launch(self.k.gemv_q8_fused_gdp, .{
            .grid = .{ .x = 18528 / 4 },
            .block = .{ .x = 128 },
            .stream = self.stream,
        }, .{ wq, self.d_x_q8, self.d_x_sc, self.d_q_raw, self.d_k_raw, self.d_v_raw, self.d_gate, self.d_decay, self.d_beta, @as(u32, dim), n_tok }),
    }
}

/// Launches fused 3-way MQA input `Q8_0` GEMV (`4608` contiguous rows, `#137`).
pub fn launchGemvQ8FusedMqa(self: *NemoChonkEngine, wq: DevicePtr, n_tok: u32) cuda.Error!void {
    switch (n_tok) {
        2 => try cuda.launch(self.k.gemv_q8_fused_mqa_batch2, .{
            .grid = .{ .x = 4608 / 4 },
            .block = .{ .x = 128 },
            .stream = self.stream,
        }, .{ wq, self.d_x_q8, self.d_x_sc, self.d_q_raw, self.d_k_raw, self.d_v_raw, @as(u32, dim) }),
        3 => try cuda.launch(self.k.gemv_q8_fused_mqa_batch3, .{
            .grid = .{ .x = 4608 / 4 },
            .block = .{ .x = 128 },
            .stream = self.stream,
        }, .{ wq, self.d_x_q8, self.d_x_sc, self.d_q_raw, self.d_k_raw, self.d_v_raw, @as(u32, dim) }),
        4 => try cuda.launch(self.k.gemv_q8_fused_mqa_batch4, .{
            .grid = .{ .x = 4608 / 4 },
            .block = .{ .x = 128 },
            .stream = self.stream,
        }, .{ wq, self.d_x_q8, self.d_x_sc, self.d_q_raw, self.d_k_raw, self.d_v_raw, @as(u32, dim) }),
        else => try cuda.launch(self.k.gemv_q8_fused_mqa, .{
            .grid = .{ .x = 4608 / 4 },
            .block = .{ .x = 128 },
            .stream = self.stream,
        }, .{ wq, self.d_x_q8, self.d_x_sc, self.d_q_raw, self.d_k_raw, self.d_v_raw, @as(u32, dim), n_tok }),
    }
}

/// Launches fused 2-way Shortcut MoE prologue `Q8_0` GEMV (`1280` contiguous rows, `#137`).
pub fn launchGemvQ8FusedMoePro(self: *NemoChonkEngine, gate: DevicePtr, n_tok: u32) cuda.Error!void {
    switch (n_tok) {
        2 => try cuda.launch(self.k.gemv_q8_fused_moe_pro_batch2, .{
            .grid = .{ .x = 1280 / 4 },
            .block = .{ .x = 128 },
            .stream = self.stream,
        }, .{ gate, self.d_x_q8, self.d_x_sc, self.d_router_logits, self.d_routed_in, @as(u32, dim) }),
        3 => try cuda.launch(self.k.gemv_q8_fused_moe_pro_batch3, .{
            .grid = .{ .x = 1280 / 4 },
            .block = .{ .x = 128 },
            .stream = self.stream,
        }, .{ gate, self.d_x_q8, self.d_x_sc, self.d_router_logits, self.d_routed_in, @as(u32, dim) }),
        4 => try cuda.launch(self.k.gemv_q8_fused_moe_pro_batch4, .{
            .grid = .{ .x = 1280 / 4 },
            .block = .{ .x = 128 },
            .stream = self.stream,
        }, .{ gate, self.d_x_q8, self.d_x_sc, self.d_router_logits, self.d_routed_in, @as(u32, dim) }),
        else => try cuda.launch(self.k.gemv_q8_fused_moe_pro, .{
            .grid = .{ .x = 1280 / 4 },
            .block = .{ .x = 128 },
            .stream = self.stream,
        }, .{ gate, self.d_x_q8, self.d_x_sc, self.d_router_logits, self.d_routed_in, @as(u32, dim), n_tok }),
    }
}

/// Quantizes `n_elems` FP32 values into `(out_q8, out_sc)` (`n_elems` multiple of 32).
pub fn launchQuantQ8(self: *NemoChonkEngine, src: DevicePtr, out_q8: DevicePtr, out_sc: DevicePtr, n_elems: u32) cuda.Error!void {
    const grid_x = (n_elems + 255) / 256;
    try cuda.launch(self.k.quantize_q8, .{
        .grid = .{ .x = grid_x },
        .block = .{ .x = 256 },
        .stream = self.stream,
    }, .{ src, out_q8, out_sc, n_elems });
}

/// Quantizes MoE expert inputs (`n_elems` multiple of 256) into `(out_q8, out_sc)`.
pub fn launchMoeInputQuant(self: *NemoChonkEngine, src: DevicePtr, out_q8: DevicePtr, out_sc: DevicePtr, n_elems: u32) cuda.Error!void {
    if (self.ckpt.is_g8i8) {
        std.debug.assert((n_elems % 256) == 0);
        try cuda.launch(self.k.rht256_quant_q8, .{
            .grid = .{ .x = n_elems / 256 },
            .block = .{ .x = 32 },
            .stream = self.stream,
        }, .{ src, out_q8, out_sc });
    } else {
        try launchQuantQ8(self, src, out_q8, out_sc, n_elems);
    }
}

/// Runs a 2-stage GPU Register-Tournament Top-64 reduction over `w` (`1..8`) logit rows.
pub fn extractTopKLogits(
    self: *NemoChonkEngine,
    w: usize,
    out_ids: *[max_batch][64]u32,
    out_vals: *[max_batch][64]f32,
) Error!void {
    std.debug.assert(w >= 1 and w <= max_batch);
    const w_u32: u32 = @intCast(w);
    try cuda.launch(self.k.topk64_stage1_batch, .{
        .grid = .{ .x = 64, .y = w_u32 },
        .block = .{ .x = 256 },
        .stream = self.stream,
    }, .{ self.d_logits, self.d_topk_part_val, self.d_topk_part_idx, @as(u32, vocab_size) });
    try cuda.launch(self.k.topk64_stage2_batch, .{
        .grid = .{ .x = w_u32 },
        .block = .{ .x = 256 },
        .stream = self.stream,
    }, .{ self.d_topk_part_val, self.d_topk_part_idx, self.d_topk_out_ids, self.d_topk_out_vals });

    const pack_bytes: usize = max_batch * 64 * 8;
    try cuda.memory.copyDtoHAsync(self.host_xfer[0..pack_bytes], self.d_topk_out_ids, self.stream);
    try self.syncStream();

    const ids_flat: []const u32 = @alignCast(std.mem.bytesAsSlice(u32, self.host_xfer[0 .. max_batch * 64 * 4]));
    const vals_flat: []const f32 = @alignCast(std.mem.bytesAsSlice(f32, self.host_xfer[max_batch * 64 * 4 .. pack_bytes]));
    for (0..w) |row| {
        @memcpy(&out_ids[row], ids_flat[row * 64 .. (row + 1) * 64]);
        @memcpy(&out_vals[row], vals_flat[row * 64 .. (row + 1) * 64]);
    }
}
