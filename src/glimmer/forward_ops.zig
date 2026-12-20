//! Linear projection, runtime LoRA, and LM-head/argmax launch helpers for `GlimmerEngine`.

const cuda = @import("cuda");
const weights = @import("weights");
const loader_mod = @import("loader.zig");
const scratch_mod = @import("scratch.zig");

const DevicePtr = cuda.DevicePtr;
const WeightTensor = loader_mod.WeightTensor;
const argmax_stage1_blocks: u32 = scratch_mod.argmax_stage1_blocks;

/// Launches final RMSNorm, `output.weight` LM head, softcap, and 2-stage GPU argmax on `n_rows_out` rows.
pub fn runLmHeadAndArgmax(
    eng: anytype,
    start_row: u32,
    n_rows_out: u32,
) cuda.Error!void {
    const h = eng.cfg.hidden_size;
    const v = eng.cfg.vocab_size;
    const hidden_slice = eng.scratch.hidden + @as(u64, start_row) * h * @sizeOf(f32);
    const need_lm_f32 = eng.model_weights.output.format != .q4_k;

    // Final RMSNorm (`output_norm.weight` is ALWAYS absolute: offset = 0.0)
    try cuda.launch(eng.kernels.rms_norm_q8, .{
        .grid = .{ .x = n_rows_out },
        .block = .{ .x = 256 },
        .stream = eng.stream,
    }, .{
        hidden_slice,
        eng.model_weights.output_norm.dev_ptr,
        if (need_lm_f32) eng.scratch.norm_f32 else @as(DevicePtr, 0),
        eng.scratch.x_q8,
        eng.scratch.x_sc,
        eng.scratch.x_sum,
        h,
        eng.cfg.rms_norm_eps,
        @as(f32, 0.0),
        weights.gguf.ggmlTypeOf(eng.model_weights.output_norm.format),
    });

    try launchLinear(eng, eng.model_weights.output, eng.scratch.norm_f32, eng.scratch.logits, v, h, n_rows_out);

    const total_logits: u32 = n_rows_out * v;
    try cuda.launch(eng.kernels.logit_softcap, .{
        .grid = .{ .x = divCeil(total_logits, 256) },
        .block = .{ .x = 256 },
        .stream = eng.stream,
    }, .{
        eng.scratch.logits,
        total_logits,
        eng.cfg.output_multiplier,
        eng.cfg.final_logit_softcapping,
    });

    try cuda.launch(eng.kernels.argmax_s1, .{
        .grid = .{ .x = argmax_stage1_blocks, .y = n_rows_out },
        .block = .{ .x = 256 },
        .stream = eng.stream,
    }, .{
        eng.scratch.logits,
        eng.scratch.argmax_pv,
        eng.scratch.argmax_pi,
        v,
    });

    try cuda.launch(eng.kernels.argmax_s2, .{
        .grid = .{ .x = n_rows_out },
        .block = .{ .x = 256 },
        .stream = eng.stream,
    }, .{
        eng.scratch.argmax_pv,
        eng.scratch.argmax_pi,
        eng.scratch.argmax_val,
        eng.scratch.argmax_idx,
    });
}

/// Applies one runtime FP16 LoRA adapter slot (`y += eff_scale * B @ (A @ x)`).
pub fn applyLoraSlot(
    eng: anytype,
    slot: loader_mod.RuntimeLoraSlot,
    x_f32: DevicePtr,
    y_f32: DevicePtr,
    in_dim: u32,
    out_dim: u32,
    n_tok: u32,
) cuda.Error!void {
    if (slot.rank == 0) return;
    const eff_scale = slot.base_scale * eng.lora_scale;
    if (eff_scale == 0.0) return;
    try cuda.launch(eng.kernels.lora_project_a, .{
        .grid = .{ .x = slot.rank, .y = n_tok },
        .block = .{ .x = 256 },
        .stream = eng.stream,
    }, .{
        slot.a_dev,
        x_f32,
        eng.scratch.lora_z,
        slot.rank,
        in_dim,
    });
    try cuda.launch(eng.kernels.lora_add_b, .{
        .grid = .{ .x = divCeil(out_dim, 256), .y = n_tok },
        .block = .{ .x = 256 },
        .stream = eng.stream,
    }, .{
        slot.b_t_dev,
        eng.scratch.lora_z,
        y_f32,
        eff_scale,
        slot.rank,
        out_dim,
    });
}

/// Dispatches a single dense linear projection (`Q4_K` `W=1`/`Imma8`/`Imma16`/`Imma64` or generic fallback).
pub fn launchLinear(
    eng: anytype,
    w: WeightTensor,
    x_f32: DevicePtr,
    out: DevicePtr,
    n_rows: u32,
    k_cols: u32,
    n_tok: u32,
) cuda.Error!void {
    if (w.format == .q4_k) {
        if (n_tok == 1) {
            try cuda.launch(eng.kernels.gemm_q4k_w1, .{
                .grid = .{ .x = divCeil(n_rows, 4) },
                .block = .{ .x = 128 },
                .stream = eng.stream,
            }, .{
                w.dev_ptr,
                eng.scratch.x_q8,
                eng.scratch.x_sc,
                eng.scratch.x_sum,
                out,
                n_rows,
                k_cols,
            });
        } else if (n_tok <= 16) {
            const use_m8 = n_tok <= 8;
            try cuda.launch(
                if (use_m8) eng.kernels.gemm_q4k_imma8 else eng.kernels.gemm_q4k_imma16,
                .{
                    .grid = .{ .x = divCeil(n_rows, 64), .y = 1 },
                    .block = .{ .x = 256 },
                    .stream = eng.stream,
                },
                .{
                    w.dev_ptr,
                    eng.scratch.x_q8,
                    eng.scratch.x_sc,
                    eng.scratch.x_sum,
                    out,
                    n_rows,
                    k_cols,
                    n_tok,
                },
            );
        } else {
            try cuda.launch(eng.kernels.gemm_q4k_imma64, .{
                .grid = .{ .x = divCeil(n_rows, 64) * divCeil(n_tok, 128) },
                .block = .{ .x = 256 },
                .stream = eng.stream,
            }, .{
                w.dev_ptr,
                eng.scratch.x_q8,
                eng.scratch.x_sc,
                eng.scratch.x_sum,
                out,
                n_rows,
                k_cols,
                n_tok,
            });
        }
        return;
    }
    try cuda.launch(eng.kernels.gemm_generic, .{
        .grid = .{ .x = divCeil(n_rows, 4), .y = n_tok },
        .block = .{ .x = 128 },
        .stream = eng.stream,
    }, .{
        w.dev_ptr,
        x_f32,
        out,
        n_rows,
        k_cols,
        n_tok,
        weights.gguf.ggmlTypeOf(w.format),
    });
}

fn divCeil(n: u32, d: u32) u32 {
    return (n + d - 1) / d;
}
