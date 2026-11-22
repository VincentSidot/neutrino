//! The operations of one Inkling 2 layer visit, unfused: fusion level 0, the
//! definition every faster version must reproduce.
//!
//! Each operation is a phase named after the tensor llama.cpp gives the same
//! result (`Qcur`, `kqv_out`, `ffn_moe_logits`, ...), so that it can be checked
//! against the reference dumps one by one; operations the reference does not
//! name have descriptive names of their own. Every intermediate lives in a
//! register: nothing is fused, nothing is kept in a kernel's registers.
//!
//! Semantics read in llama.cpp 690b87d88: `src/models/inkling2.cpp`
//! (`build_layer`, `mix`, `clip`, `convolve`), `src/llama-graph.cpp`
//! (`build_norm`, `build_attn`, `build_moe_ffn`) and the CPU operators of ggml.
//! Where the reference rounds (activations to 8 bits in its quantised
//! products, the attention bias to F16) this code does not: it is the exact
//! model up to the 16-bit operands of `quant.act`.
//!
//! Supported so far: sliding-window layers on the first loop pass. Global
//! layers and loop controllers arrive with roadmap step 5.

const std = @import("std");
const quant = @import("quant");
const mathx = @import("mathx");
const model = @import("model");
const desc = model.desc;
const family = @import("root.zig");
const moe = @import("moe.zig");

/// A phase that runs `body(b, token, index)` for `count` indices per token row.
fn each(comptime name: []const u8, comptime count: u32, comptime output: ?[]const u8, comptime body: anytype) desc.Phase {
    const impl = struct {
        fn items(rows: u32) u32 {
            return rows * count;
        }
        fn run(_: anytype, b: anytype, item: u32) void {
            body(b, item / count, item % count);
        }
    };
    return .{ .name = name, .lanes = if (count < 64) 32 else 128, .items = impl.items, .run = impl.run, .output = output };
}

/// The address space of a pointer type: on the device it must be carried
/// along so that loads are `LDG` and not generic.
fn spaceOf(comptime Pointer: type) std.lang.AddressSpace {
    return @typeInfo(Pointer).pointer.attrs.@"addrspace" orelse .generic;
}

/// `ptr` as a pointer to elements of `T`, same address space.
inline fn view(comptime T: type, ptr: anytype) [*]addrspace(spaceOf(@TypeOf(ptr))) const T {
    return @ptrCast(@alignCast(ptr));
}

/// `1 / sqrt(mean(v^2) + eps)` over `len` elements, squares summed in the
/// canonical lane order.
inline fn rmsScale(vector: anytype, comptime len: u32, comptime eps: f32) f32 {
    return 1.0 / @sqrt(quant.float.dotRow(f32, vector, vector, len) / @as(f32, @floatFromInt(len)) + eps);
}

/// Factor that brings a vector of `len` elements down to an L2 norm of at
/// most `threshold` (the reference's `clip`: norm + 1e-6, factor clamped to
/// [0, 1]).
inline fn clipFactor(vector: anytype, comptime len: u32, comptime threshold: f32) f32 {
    const norm = @sqrt(quant.float.dotRow(f32, vector, vector, len)) + 1e-6;
    return @min(@max(threshold / norm, 0.0), 1.0);
}

/// Row `row` of a dense quantised matrix times the 16-bit operand in
/// registers `acts` / `act_scales`. `elems` is the row length.
inline fn denseRowDot(b: anytype, comptime field: []const u8, row: u32, comptime elems: u32, acts: anytype, act_scales: anytype) f32 {
    switch (comptime @TypeOf(b).format(field)) {
        .q8_0 => {
            const row_bytes = comptime quant.Format.q8_0.bytesFor(elems);
            const bytes = b.tensor(field) + @as(u64, row) * row_bytes;
            return quant.q8_0.dotRow(view(u32, bytes), view(f16, bytes + elems), acts, act_scales, elems / quant.act.sub_elems);
        },
        else => |format| @compileError("no dense kernel for " ++ @tagName(format) ++ " yet (" ++ field ++ ")"),
    }
}

/// Phases that quantise register `source` (`elems` per token row) to 16 bits
/// in natural order, into registers `words` and `scales`.
fn quantise(comptime name: []const u8, comptime source: []const u8, comptime elems: u32, comptime words: []const u8, comptime scales: []const u8) desc.Phase {
    const subs = elems / quant.act.sub_elems;
    const impl = struct {
        fn body(b: anytype, token: u32, idx: u32) void {
            quant.act.quantizeSub(.natural, b.reg(source, token) + idx * quant.act.sub_elems, b.regInts(words, token) + idx * quant.act.words, &b.reg(scales, token)[idx]);
        }
    };
    return each(name, subs, null, impl.body);
}

/// A dense quantised matrix times a 16-bit operand: one item per output row.
fn gemv(comptime name: []const u8, comptime field: []const u8, comptime rows: u32, comptime elems: u32, comptime words: []const u8, comptime scales: []const u8, comptime out: []const u8) desc.Phase {
    const impl = struct {
        fn body(b: anytype, token: u32, idx: u32) void {
            b.reg(out, token)[idx] = denseRowDot(b, field, idx, elems, b.regInts(words, token), b.reg(scales, token));
        }
    };
    return each(name, rows, null, impl.body);
}

/// The rows of an F32 or BF16 matrix times an unquantised vector.
fn floatGemv(comptime name: []const u8, comptime field: []const u8, comptime rows: u32, comptime elems: u32, comptime source: []const u8, comptime out: []const u8, comptime output: ?[]const u8) desc.Phase {
    const impl = struct {
        fn body(b: anytype, token: u32, idx: u32) void {
            const x = b.reg(source, token);
            b.reg(out, token)[idx] = switch (comptime @TypeOf(b).format(field)) {
                .f32 => quant.float.dotRow(f32, b.tensor(field) + idx * elems, x, elems),
                .bf16 => quant.float.dotRow(u16, view(u16, b.tensor(field)) + idx * elems, x, elems),
                else => |format| @compileError("floatGemv on " ++ @tagName(format)),
            };
        }
    };
    return each(name, rows, output, impl.body);
}

/// The operations of an Inkling layer visit with configuration `cfg`.
pub fn Ops(comptime cfg: family.LayerConfig) type {
    const dims = cfg.dims;
    return struct {
        /// Whether the operations of this configuration are written yet.
        pub const supported = cfg.attn == .window and !cfg.control;

        const width = dims.d_model;
        const head_dim = dims.head_dim;
        const q_width = dims.n_head * head_dim;
        const kv_width = dims.n_kv_head * head_dim;
        const rel_width = dims.n_head * dims.rel_dim;
        const heads_per_kv = dims.n_head / dims.n_kv_head;
        const window = cfg.attn.window;
        const lags = dims.conv_taps - 1;
        /// Cells of the KV ring: the window plus the row being written
        /// (`model.budget.stateBytes` with one token row).
        const kv_cells = window + 1;
        /// States the attention input is mixed from: the stack, and `cur`.
        const attn_states = cfg.depth_before + 1;
        /// Same for the FFN input, after a stream start pushed one more.
        const ffn_depth = cfg.depth_before + @intFromBool(cfg.starts_stream);

        const inv_sqrt_width: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(width)));
        const attn_scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(head_dim)));
        const conv_scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(dims.conv_taps + 1)));

        /// Channel offsets of the four short convolutions in the conv state,
        /// in the reference's order.
        const conv_k = 0;
        const conv_v = kv_width;
        const conv_attn = 2 * kv_width;
        const conv_ffn = 2 * kv_width + width;

        const experts = moe.Experts(dims);

        /// The operations, in order.
        pub const list: []const desc.Phase =
            (if (cfg.res_mix) mix("attn", cfg.depth_before, "cur", "attn_res_query", "attn_in") else no_phases) ++
            norm("attn", if (cfg.res_mix) "attn_in" else "cur", "attn_normed", "attn_norm", "attn_x") ++
            attention ++
            mix("ffn", ffn_depth, "ffn_inp", "ffn_res_query", "ffn_in") ++
            norm("ffn", "ffn_in", "ffn_normed", "ffn_norm", "moe_x") ++
            feed_forward;

        const no_phases: []const desc.Phase = &.{};

        // ---- depth mix -----------------------------------------------------

        /// Mixes the first `depth` entries of the stack and register `last`
        /// with the learned query `query`, into register `out`. Each state is
        /// RMS-normalised (no weight); the weights are a softmax of the
        /// states' scores against the query.
        fn mix(comptime prefix: []const u8, comptime depth: u32, comptime last: []const u8, comptime query: []const u8, comptime out: []const u8) []const desc.Phase {
            const states = depth + 1;
            const impl = struct {
                inline fn state(b: anytype, token: u32, idx: u32) @TypeOf(b.reg(last, token)) {
                    return if (idx < depth) b.regEntry("depth", token, idx) else b.reg(last, token);
                }
                fn scale(b: anytype, token: u32, idx: u32) void {
                    b.reg("mix_scale", token)[idx] = rmsScale(state(b, token, idx), width, 1e-6);
                }
                fn normalise(b: anytype, token: u32, item: u32) void {
                    const idx = item / width;
                    b.regEntry("mix_states", token, idx)[item % width] = state(b, token, idx)[item % width] * b.reg("mix_scale", token)[idx];
                }
                fn weights(b: anytype, token: u32, _: u32) void {
                    var logits: [states]f32 = undefined;
                    var most: f32 = -std.math.inf(f32);
                    inline for (0..states) |idx| {
                        logits[idx] = quant.float.dotRow(f32, b.regEntry("mix_states", token, idx), b.tensor(query), width) * inv_sqrt_width;
                        most = @max(most, logits[idx]);
                    }
                    var sum: f32 = 0;
                    inline for (0..states) |idx| {
                        logits[idx] = mathx.exp(logits[idx] - most);
                        sum += logits[idx];
                    }
                    inline for (0..states) |idx| b.reg("mix_w", token)[idx] = logits[idx] / sum;
                }
                fn combine(b: anytype, token: u32, idx: u32) void {
                    var acc: f32 = 0;
                    inline for (0..states) |which| acc = @mulAdd(f32, b.reg("mix_w", token)[which], b.regEntry("mix_states", token, which)[idx], acc);
                    b.reg(out, token)[idx] = acc;
                }
            };
            return &.{
                each(prefix ++ "_mix_scale", states, null, impl.scale),
                each(prefix ++ "_mix_states", states * width, null, impl.normalise),
                each(prefix ++ "_mix_weights", 1, null, impl.weights),
                each(prefix ++ "_mix", width, null, impl.combine),
            };
        }

        // ---- weighted RMS norm ---------------------------------------------

        /// `normed = source / rms(source)`, then `out = normed * weight`. The
        /// reference names the first one `norm`.
        fn norm(comptime prefix: []const u8, comptime source: []const u8, comptime normed: []const u8, comptime weight: []const u8, comptime out: []const u8) []const desc.Phase {
            const impl = struct {
                fn scale(b: anytype, token: u32, _: u32) void {
                    b.reg("norm_scale", token)[0] = rmsScale(b.reg(source, token), width, dims.norm_eps);
                }
                fn apply(b: anytype, token: u32, idx: u32) void {
                    const value = b.reg(source, token)[idx] * b.reg("norm_scale", token)[0];
                    b.reg(normed, token)[idx] = value;
                    b.reg(out, token)[idx] = value * b.tensor(weight)[idx];
                }
            };
            return &.{
                each(prefix ++ "_norm_scale", 1, null, impl.scale),
                each("norm", width, normed, impl.apply),
            };
        }

        // ---- short convolution ---------------------------------------------

        /// Causal convolution over the last `conv_taps` values of each channel,
        /// plus the value itself, scaled. The past `lags` raw inputs of every
        /// channel live in the conv state as a ring indexed by position.
        fn conv(comptime name: []const u8, comptime weight: []const u8, comptime channels: u32, comptime offset: u32, comptime source: []const u8, comptime out: []const u8, comptime output: ?[]const u8) desc.Phase {
            const impl = struct {
                fn body(b: anytype, token: u32, idx: u32) void {
                    const pos = b.step().pos + token;
                    const ring = b.state("conv") + (offset + idx) * lags;
                    const taps = b.tensor(weight) + idx * dims.conv_taps;
                    const fresh = b.reg(source, token)[idx];
                    // Oldest input first, as the reference does.
                    var sum: f32 = 0;
                    inline for (0..lags) |lag| sum = @mulAdd(f32, ring[(pos + lag) % lags], taps[lag], sum);
                    sum = @mulAdd(f32, fresh, taps[lags], sum);
                    ring[pos % lags] = fresh;
                    b.reg(out, token)[idx] = (fresh + sum) * conv_scale;
                }
            };
            return each(name, channels, output, impl.body);
        }

        // ---- attention -----------------------------------------------------

        const attention: []const desc.Phase = &.{
            quantise("attn_x_quantised", "attn_x", width, "attn_xq", "attn_xs"),
            gemv("attn_q_raw", "attn_q", q_width, width, "attn_xq", "attn_xs", "q_raw"),
            gemv("attn_k_raw", "attn_k", kv_width, width, "attn_xq", "attn_xs", "k_raw"),
            gemv("attn_v_raw", "attn_v", kv_width, width, "attn_xq", "attn_xs", "v_raw"),
            gemv("attn_r_raw", "attn_rel", rel_width, width, "attn_xq", "attn_xs", "r_raw"),
            gemv("attn_gate_logit", "attn_gate", q_width, width, "attn_xq", "attn_xs", "gate_logit"),
            floatGemv("attn_sink", "attn_sink_proj", dims.n_head, width, "attn_x", "sink", null),
            conv("attn_k_conv", "attn_k_conv", kv_width, conv_k, "k_raw", "k_conv", null),
            conv("attn_v_conv", "attn_v_conv", kv_width, conv_v, "v_raw", "v_conv", null),
            each("attn_q_scaled", q_width, null, qScaled),
            each("attn_q_factor", dims.n_head, null, qFactor),
            each("Qcur", q_width, "Qcur", qClipped),
            each("attn_k_factor", dims.n_kv_head, null, kFactor),
            each("Kcur", kv_width, "Kcur", kClipped),
            each("attn_v_scale", dims.n_kv_head, null, vScale),
            each("Vcur", kv_width, "Vcur", vNormed),
            each("attn_r_scaled", rel_width, null, rScaled),
            each("attn_r_factor", dims.n_head, null, rFactor),
            each("Rcur", rel_width, "Rcur", rClipped),
            each("attn_kv_store", kv_width, null, kvStore),
            each("attn_rel_table", (window + 1) * dims.n_head, null, relTable),
            each("attn_scores", dims.n_head * window, null, scores),
            each("attn_softmax", dims.n_head, null, softmax),
            each("attn_weights", dims.n_head * window, null, weights),
            each("kqv_out", q_width, "kqv_out", attend),
            each("attn_gated", q_width, null, gated),
            quantise("attn_gated_quantised", "attn_gated", q_width, "attn_gq", "attn_gs"),
            gemv("attn_proj", "attn_output", width, q_width, "attn_gq", "attn_gs", "attn_proj"),
            conv("attn_out", "attn_post_conv", width, conv_attn, "attn_proj", "attn_out", if (cfg.starts_stream) null else "attn_out"),
            each("ffn_inp", width, "ffn_inp", ffnInput),
        };

        fn qScaled(b: anytype, token: u32, idx: u32) void {
            b.reg("q_scaled", token)[idx] = b.reg("q_raw", token)[idx] * b.tensor("attn_q_clip")[idx];
        }

        fn qFactor(b: anytype, token: u32, head: u32) void {
            b.reg("q_factor", token)[head] = clipFactor(b.reg("q_scaled", token) + head * head_dim, head_dim, dims.qk_clip);
        }

        fn qClipped(b: anytype, token: u32, idx: u32) void {
            b.reg("Qcur", token)[idx] = b.reg("q_scaled", token)[idx] * b.reg("q_factor", token)[idx / head_dim];
        }

        fn kFactor(b: anytype, token: u32, head: u32) void {
            b.reg("k_factor", token)[head] = clipFactor(b.reg("k_conv", token) + head * head_dim, head_dim, dims.qk_clip);
        }

        fn kClipped(b: anytype, token: u32, idx: u32) void {
            b.reg("Kcur", token)[idx] = b.reg("k_conv", token)[idx] * b.reg("k_factor", token)[idx / head_dim];
        }

        fn vScale(b: anytype, token: u32, head: u32) void {
            b.reg("v_scale", token)[head] = rmsScale(b.reg("v_conv", token) + head * head_dim, head_dim, dims.norm_eps);
        }

        fn vNormed(b: anytype, token: u32, idx: u32) void {
            b.reg("Vcur", token)[idx] = b.reg("v_conv", token)[idx] * b.reg("v_scale", token)[idx / head_dim];
        }

        fn rScaled(b: anytype, token: u32, idx: u32) void {
            b.reg("r_scaled", token)[idx] = b.reg("r_raw", token)[idx] * b.tensor("attn_rel_clip")[idx];
        }

        fn rFactor(b: anytype, token: u32, head: u32) void {
            b.reg("r_factor", token)[head] = clipFactor(b.reg("r_scaled", token) + head * dims.rel_dim, dims.rel_dim, dims.relative_clip);
        }

        fn rClipped(b: anytype, token: u32, idx: u32) void {
            b.reg("Rcur", token)[idx] = b.reg("r_scaled", token)[idx] * b.reg("r_factor", token)[idx / dims.rel_dim];
        }

        /// The KV ring: K then V, `kv_cells` cells of `kv_width` elements,
        /// cell = position modulo `kv_cells`. Elements are F16, the
        /// reference's default; attention reads them back through the same
        /// two accessors, so another element format changes only these.
        const KvElem = f16;

        inline fn keys(b: anytype, pos: u32) @TypeOf(b.stateAs(KvElem, "kv")) {
            return b.stateAs(KvElem, "kv") + (pos % kv_cells) * kv_width;
        }

        inline fn values(b: anytype, pos: u32) @TypeOf(b.stateAs(KvElem, "kv")) {
            return b.stateAs(KvElem, "kv") + (kv_cells + pos % kv_cells) * kv_width;
        }

        /// The current token's K and V go to the cache first and are read
        /// back from it, rounded, like every other cell.
        fn kvStore(b: anytype, token: u32, idx: u32) void {
            const pos = b.step().pos + token;
            keys(b, pos)[idx] = @floatCast(b.reg("Kcur", token)[idx]);
            values(b, pos)[idx] = @floatCast(b.reg("Vcur", token)[idx]);
        }

        /// Bias of each head for each distance: the relative query projected
        /// on the bias table, minus the head's sink logit. Distance `window`
        /// is the reference's padded zero row: minus the sink only.
        fn relTable(b: anytype, token: u32, item: u32) void {
            const distance = item / dims.n_head;
            const head = item % dims.n_head;
            var acc: f32 = 0;
            if (distance < window) {
                const bias = b.tensor("attn_rel_bias") + distance * dims.rel_dim;
                const query = b.reg("Rcur", token) + head * dims.rel_dim;
                inline for (0..dims.rel_dim) |idx| acc = @mulAdd(f32, bias[idx], query[idx], acc);
            }
            b.reg("rel_table", token)[item] = acc - b.reg("sink", token)[head];
        }

        /// Score of key at distance `age` for query head `head`. Visible keys
        /// are the positions `pos - age` for `age` up to `min(pos, window - 1)`.
        fn scores(b: anytype, token: u32, item: u32) void {
            const head = item / window;
            const age = item % window;
            const pos = b.step().pos + token;
            if (age > pos) return;
            const key = keys(b, pos - age) + (head / heads_per_kv) * head_dim;
            const dot = quant.float.dotRow(KvElem, key, b.reg("Qcur", token) + head * head_dim, head_dim);
            b.reg("attn_score", token)[item] = @mulAdd(f32, dot, attn_scale, b.reg("rel_table", token)[age * dims.n_head + head]);
        }

        /// Per head: the largest score, counting the sink (a key with score 0
        /// and no value), and the inverse of the sum of exponentials, oldest
        /// key first, sink last.
        fn softmax(b: anytype, token: u32, head: u32) void {
            const pos = b.step().pos + token;
            const visible = @min(pos, window - 1) + 1;
            const row = b.reg("attn_score", token) + head * window;
            var most: f32 = 0;
            var age: u32 = 0;
            while (age < visible) : (age += 1) most = @max(most, row[age]);
            var sum: f32 = 0;
            age = visible;
            while (age > 0) : (age -= 1) sum += mathx.exp(row[age - 1] - most);
            sum += mathx.exp(-most);
            b.reg("attn_stat", token)[2 * head] = most;
            b.reg("attn_stat", token)[2 * head + 1] = 1.0 / sum;
        }

        fn weights(b: anytype, token: u32, item: u32) void {
            const head = item / window;
            const age = item % window;
            if (age > b.step().pos + token) return;
            const stat = b.reg("attn_stat", token) + 2 * head;
            b.reg("attn_w", token)[item] = mathx.exp(b.reg("attn_score", token)[item] - stat[0]) * stat[1];
        }

        /// One output element: the values of the visible keys weighted by the
        /// head's attention, oldest key first.
        fn attend(b: anytype, token: u32, idx: u32) void {
            const head = idx / head_dim;
            const pos = b.step().pos + token;
            const column = (head / heads_per_kv) * head_dim + idx % head_dim;
            const row = b.reg("attn_w", token) + head * window;
            var acc: f32 = 0;
            var age: u32 = @min(pos, window - 1) + 1;
            while (age > 0) : (age -= 1) acc = @mulAdd(f32, row[age - 1], @as(f32, values(b, pos - (age - 1))[column]), acc);
            b.reg("kqv_out", token)[idx] = acc;
        }

        fn gated(b: anytype, token: u32, idx: u32) void {
            b.reg("attn_gated", token)[idx] = b.reg("kqv_out", token)[idx] * mathx.sigmoid(b.reg("gate_logit", token)[idx]);
        }

        /// A layer that starts a stream pushes its input on the stack and
        /// continues from its attention output alone; any other adds the two.
        fn ffnInput(b: anytype, token: u32, idx: u32) void {
            const input = b.reg("cur", token)[idx];
            const attn = b.reg("attn_out", token)[idx];
            if (cfg.starts_stream) {
                b.regEntry("depth", token, cfg.depth_before)[idx] = input;
                b.reg("ffn_inp", token)[idx] = attn;
            } else {
                b.reg("ffn_inp", token)[idx] = input + attn;
            }
        }

        // ---- mixture of experts --------------------------------------------

        const feed_forward: []const desc.Phase = &.{
            floatGemv("ffn_moe_logits", "ffn_gate_inp", dims.n_expert, width, "moe_x", "moe_logits", "moe_logits"),
            each("ffn_moe_probs", dims.n_expert, "moe_probs", probs),
            each("ffn_moe_probs_biased", dims.n_expert, "moe_biased", biased),
            each("ffn_moe_topk", 1, "moe_topk", topK),
            each("ffn_moe_weights_scaled", 1, "moe_wscaled", routeWeights),
            experts.quantise_x,
            experts.gate_up_op,
            each("ffn_moe_situ", dims.top_k * dims.d_ff, "moe_hidden", situ),
            experts.quantise_hidden,
            experts.down_op,
            each("ffn_moe_weighted", dims.top_k * width, "moe_weighted", weighted),
            each("ffn_moe_out", width, "moe_out", expertSum),
            conv("ffn_out", "ffn_post_conv", width, conv_ffn, "moe_out", "ffn_out", "ffn_out"),
            each("l_out", width, "cur", layerOut),
        };

        fn probs(b: anytype, token: u32, idx: u32) void {
            b.reg("moe_probs", token)[idx] = mathx.sigmoid(b.reg("moe_logits", token)[idx]);
        }

        fn biased(b: anytype, token: u32, idx: u32) void {
            b.reg("moe_biased", token)[idx] = b.reg("moe_probs", token)[idx] + b.tensor("exp_probs_b")[idx];
        }

        /// The `top_k` largest biased probabilities, largest first; among
        /// equals, the lowest expert index (what llama.cpp's CUDA top-k does).
        fn topK(b: anytype, token: u32, _: u32) void {
            const candidates = b.reg("moe_biased", token);
            var taken: [(dims.n_expert + 31) / 32]u32 = @splat(0);
            inline for (0..dims.top_k) |pick| {
                var best: u32 = dims.n_expert;
                var best_value: f32 = -std.math.inf(f32);
                var expert: u32 = 0;
                while (expert < dims.n_expert) : (expert += 1) {
                    const free = (taken[expert / 32] >> @intCast(expert % 32)) & 1 == 0;
                    if (free and (best == dims.n_expert or candidates[expert] > best_value)) {
                        best = expert;
                        best_value = candidates[expert];
                    }
                }
                taken[best / 32] |= @as(u32, 1) << @intCast(best % 32);
                b.regInts("moe_topk", token)[pick] = best;
            }
        }

        /// Routing weights: the unbiased probabilities of the selected
        /// experts, normalised to sum to one, times the model's scale.
        fn routeWeights(b: anytype, token: u32, _: u32) void {
            var picked: [dims.top_k]f32 = undefined;
            var sum: f32 = 0;
            inline for (0..dims.top_k) |pick| {
                picked[pick] = b.reg("moe_probs", token)[b.regInts("moe_topk", token)[pick]];
                sum += picked[pick];
            }
            // The reference adds 1e-20 here; it vanishes in F32 unless the sum is 0.
            sum += 1e-20;
            inline for (0..dims.top_k) |pick| b.reg("moe_wscaled", token)[pick] = picked[pick] / sum * dims.expert_weights_scale;
        }

        /// SITU: `beta tanh(g / beta) sigmoid(g)` on the gate half, times
        /// `lb tanh(u / lb)` on the up half. The reference multiplies by the
        /// reciprocals.
        fn situ(b: anytype, token: u32, item: u32) void {
            const pick = item / dims.d_ff;
            const row = b.reg("moe_gate_up", token) + pick * 2 * dims.d_ff;
            const gate = row[item % dims.d_ff];
            const upper = row[dims.d_ff + item % dims.d_ff];
            const act = mathx.tanh(gate * (1.0 / dims.situ_beta)) * dims.situ_beta * mathx.sigmoid(gate);
            const lin = mathx.tanh(upper * (1.0 / dims.situ_linear_beta)) * dims.situ_linear_beta;
            b.reg("moe_hidden", token)[item] = act * lin;
        }

        fn weighted(b: anytype, token: u32, item: u32) void {
            b.reg("moe_weighted", token)[item] = b.reg("moe_down", token)[item] * b.reg("moe_wscaled", token)[item / width];
        }

        /// Sum over the selected experts, in routing order, left to right.
        fn expertSum(b: anytype, token: u32, idx: u32) void {
            const terms = b.reg("moe_weighted", token);
            var acc = terms[idx];
            inline for (1..dims.top_k) |pick| acc += terms[pick * width + idx];
            b.reg("moe_out", token)[idx] = acc;
        }

        fn layerOut(b: anytype, token: u32, idx: u32) void {
            b.reg("cur", token)[idx] = b.reg("ffn_inp", token)[idx] + b.reg("ffn_out", token)[idx];
        }
    };
}

/// The registers a model made of Inkling layers needs, for layers whose
/// window is `window` and whose depth stack holds up to `depth` entries.
pub fn registers(comptime dims: family.Dims, comptime window: u32, comptime depth: u32) []const desc.Register {
    const width = dims.d_model;
    const q_width = dims.n_head * dims.head_dim;
    const kv_width = dims.n_kv_head * dims.head_dim;
    const rel_width = dims.n_head * dims.rel_dim;
    const sub = quant.act.sub_elems;
    const words = quant.act.words;
    return &.{
        .{ .name = "tokens", .width = 1, .input = true },
        .{ .name = "embd", .width = width },
        .{ .name = "embd_normed", .width = width },
        .{ .name = "cur", .width = width },
        .{ .name = "depth", .width = width, .depth = depth },
        .{ .name = "norm_scale", .width = 1 },
        .{ .name = "mix_scale", .width = depth + 1 },
        .{ .name = "mix_states", .width = width, .depth = depth + 1 },
        .{ .name = "mix_w", .width = depth + 1 },
        .{ .name = "attn_in", .width = width },
        .{ .name = "attn_normed", .width = width },
        .{ .name = "attn_x", .width = width },
        .{ .name = "attn_xq", .width = width / sub * words },
        .{ .name = "attn_xs", .width = width / sub },
        .{ .name = "q_raw", .width = q_width },
        .{ .name = "k_raw", .width = kv_width },
        .{ .name = "v_raw", .width = kv_width },
        .{ .name = "r_raw", .width = rel_width },
        .{ .name = "gate_logit", .width = q_width },
        .{ .name = "sink", .width = dims.n_head },
        .{ .name = "k_conv", .width = kv_width },
        .{ .name = "v_conv", .width = kv_width },
        .{ .name = "q_scaled", .width = q_width },
        .{ .name = "q_factor", .width = dims.n_head },
        .{ .name = "k_factor", .width = dims.n_kv_head },
        .{ .name = "v_scale", .width = dims.n_kv_head },
        .{ .name = "r_scaled", .width = rel_width },
        .{ .name = "r_factor", .width = dims.n_head },
        .{ .name = "Qcur", .width = q_width },
        .{ .name = "Kcur", .width = kv_width },
        .{ .name = "Vcur", .width = kv_width },
        .{ .name = "Rcur", .width = rel_width },
        .{ .name = "rel_table", .width = (window + 1) * dims.n_head },
        .{ .name = "attn_score", .width = dims.n_head * window },
        .{ .name = "attn_stat", .width = 2 * dims.n_head },
        .{ .name = "attn_w", .width = dims.n_head * window },
        .{ .name = "kqv_out", .width = q_width },
        .{ .name = "attn_gated", .width = q_width },
        .{ .name = "attn_gq", .width = q_width / sub * words },
        .{ .name = "attn_gs", .width = q_width / sub },
        .{ .name = "attn_proj", .width = width },
        .{ .name = "attn_out", .width = width },
        .{ .name = "ffn_inp", .width = width },
        .{ .name = "ffn_in", .width = width },
        .{ .name = "ffn_normed", .width = width },
        .{ .name = "moe_x", .width = width },
        .{ .name = "moe_xq", .width = width / sub * words },
        .{ .name = "moe_xs", .width = width / sub },
        .{ .name = "moe_logits", .width = dims.n_expert },
        .{ .name = "moe_probs", .width = dims.n_expert },
        .{ .name = "moe_biased", .width = dims.n_expert },
        .{ .name = "moe_topk", .width = dims.top_k },
        .{ .name = "moe_wscaled", .width = dims.top_k },
        .{ .name = "moe_gate_up", .width = dims.top_k * 2 * dims.d_ff },
        .{ .name = "moe_hidden", .width = dims.top_k * dims.d_ff },
        .{ .name = "moe_hq", .width = dims.top_k * dims.d_ff / sub * words },
        .{ .name = "moe_hs", .width = dims.top_k * dims.d_ff / sub },
        .{ .name = "moe_down", .width = dims.top_k * width },
        .{ .name = "moe_weighted", .width = dims.top_k * width },
        .{ .name = "moe_out", .width = width },
        .{ .name = "ffn_out", .width = width },
    };
}

/// The operations of the embedding block: the token's row of the embedding
/// table, then a weighted RMS norm into `cur`.
pub fn EmbedOps(comptime dims: family.Dims) type {
    return struct {
        const width = dims.d_model;

        /// The operations, in order.
        pub const list: []const desc.Phase = &.{
            each("embd", width, "embd", lookup),
            each("embd_norm_scale", 1, null, scale),
            each("norm", width, "embd_normed", apply),
        };

        /// Row `token id` of the table, decoded as ggml does: weight times
        /// the block's scale.
        fn lookup(b: anytype, token: u32, idx: u32) void {
            switch (comptime @TypeOf(b).format("table")) {
                .q8_0 => {
                    const row_bytes = comptime quant.Format.q8_0.bytesFor(width);
                    const row = b.tensor("table") + @as(u64, b.regInts("tokens", token)[0]) * row_bytes;
                    const weight: f32 = @floatFromInt(view(i8, row)[idx]);
                    b.reg("embd", token)[idx] = weight * @as(f32, view(f16, row + width)[idx / quant.q8_0.block_elems]);
                },
                else => |format| @compileError("no embedding lookup for " ++ @tagName(format) ++ " yet"),
            }
        }

        fn scale(b: anytype, token: u32, _: u32) void {
            b.reg("norm_scale", token)[0] = rmsScale(b.reg("embd", token), width, dims.norm_eps);
        }

        fn apply(b: anytype, token: u32, idx: u32) void {
            const value = b.reg("embd", token)[idx] * b.reg("norm_scale", token)[0];
            b.reg("embd_normed", token)[idx] = value;
            b.reg("cur", token)[idx] = value * b.tensor("norm")[idx];
        }
    };
}
