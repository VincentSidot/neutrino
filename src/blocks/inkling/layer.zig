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
//! Covers every layer shape of the model: sliding-window and global
//! attention, with or without the loop controllers of passes 2 and 3; plus
//! the embedding, the pass boundary and the head.

const std = @import("std");
const quant = @import("quant");
const mathx = @import("mathx");
const model = @import("model");
const desc = model.desc;
const family = @import("root.zig");
const moe = @import("moe.zig");

/// A phase that runs `body(b, token, index)` for `count` indices per token row.
fn each(comptime name: []const u8, comptime count: u32, comptime output: ?desc.Output, comptime body: anytype) desc.Phase {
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

/// The register a phase leaves its result in, for validation.
fn tap(comptime register: []const u8) desc.Output {
    return .{ .register = register };
}

/// Same, for one entry of a register with several.
fn tapOf(comptime register: []const u8, comptime entry: u32) desc.Output {
    return .{ .register = register, .entry = entry };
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

/// Row `row` of a dense quantised matrix times a 16-bit operand. `elems` is
/// the row length.
inline fn denseRowDot(b: anytype, comptime field: []const u8, row: u32, comptime elems: u32, acts: anytype, act_scales: anytype, act_sums: anytype) f32 {
    const layout = comptime @TypeOf(b).format(field).deviceLayout();
    if (layout == .verbatim) @compileError("no dense kernel for " ++ @tagName(@TypeOf(b).format(field)) ++ " (" ++ field ++ ")");
    const bytes = b.tensor(field) + @as(u64, row) * comptime layout.rowBytes(elems);
    return quant.rows.dotRow(layout, bytes, elems, acts, act_scales, act_sums);
}

/// A 16-bit operand in three registers: 8 words, a scale and an integer sum
/// per 16-element sub-block. The registers may hold several operands, one per
/// entry.
const Operand = struct {
    words: []const u8,
    scales: []const u8,
    sums: []const u8,
};

/// Entry `entry` of a register as elements of `T`.
inline fn entryAs(comptime T: type, b: anytype, comptime name: []const u8, token: u32, comptime entry: u32) [*]addrspace(spaceOf(@TypeOf(b.reg(name, token)))) T {
    return @ptrCast(b.regEntry(name, token, entry));
}

/// Phase that quantises entry `source_entry` of register `source` (`elems`
/// elements) to 16 bits in natural order, into entry `entry` of `operand`.
fn quantise(comptime name: []const u8, comptime source: []const u8, comptime source_entry: u32, comptime elems: u32, comptime operand: Operand, comptime entry: u32) desc.Phase {
    const subs = elems / quant.act.sub_elems;
    const impl = struct {
        fn body(b: anytype, token: u32, idx: u32) void {
            quant.act.quantizeSub(
                quant.rows.act_order,
                b.regEntry(source, token, source_entry) + idx * quant.act.sub_elems,
                entryAs(u32, b, operand.words, token, entry) + idx * quant.act.words,
                &b.regEntry(operand.scales, token, entry)[idx],
                &entryAs(i32, b, operand.sums, token, entry)[idx],
            );
        }
    };
    return each(name, subs, null, impl.body);
}

/// A dense quantised matrix times a 16-bit operand: one item per output row.
fn gemv(comptime name: []const u8, comptime field: []const u8, comptime rows: u32, comptime elems: u32, comptime operand: Operand, comptime entry: u32, comptime out: []const u8) desc.Phase {
    const impl = struct {
        fn body(b: anytype, token: u32, idx: u32) void {
            b.reg(out, token)[idx] = denseRowDot(b, field, idx, elems, entryAs(u32, b, operand.words, token, entry), b.regEntry(operand.scales, token, entry), entryAs(i32, b, operand.sums, token, entry));
        }
    };
    return each(name, rows, null, impl.body);
}

/// The rows of an F32 or BF16 matrix times an unquantised vector (entry
/// `source_entry` of register `source`).
fn floatGemv(comptime name: []const u8, comptime field: []const u8, comptime rows: u32, comptime elems: u32, comptime source: []const u8, comptime source_entry: u32, comptime out: []const u8, comptime output: ?desc.Output) desc.Phase {
    const impl = struct {
        fn body(b: anytype, token: u32, idx: u32) void {
            const x = b.regEntry(source, token, source_entry);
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
        const width = dims.d_model;
        const head_dim = dims.head_dim;
        const q_width = dims.n_head * head_dim;
        const kv_width = dims.n_kv_head * head_dim;
        const rel_width = dims.n_head * dims.rel_dim;
        const heads_per_kv = dims.n_head / dims.n_kv_head;
        const global = cfg.attn == .global;
        /// Distances the relative bias is defined for; beyond it a key only
        /// gets minus the sink.
        const extent = switch (cfg.attn) {
            .window => |window| window,
            .global => |full| full.rel_extent,
        };
        /// Keys a query can see at most.
        const span = switch (cfg.attn) {
            .window => |window| window,
            .global => |full| full.max_ctx,
        };
        const lags = dims.conv_taps - 1;
        /// Distinct attention inputs. A plain window layer feeds Q, K and V
        /// from one vector; global layers and controlled ones from three.
        const inputs = if (global or cfg.control) 3 else 1;
        /// Which input K and V read.
        const k_input = if (inputs == 3) 1 else 0;
        const v_input = if (inputs == 3) 2 else 0;
        /// Queries of the attention depth mix: one on window layers (shared
        /// by Q, K and V), three on global ones.
        const mixes = if (global) 3 else 1;
        /// Entries of the stack the FFN mixes, after a stream start pushed one.
        const ffn_depth = cfg.depth_before + @intFromBool(cfg.starts_stream);

        const inv_sqrt_width: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(width)));
        const attn_scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(head_dim)));
        /// The reference divides by sqrt(taps + 1), or sqrt(2 taps + 1) when
        /// the convolution also has input-dependent taps.
        const conv_scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(dims.conv_taps + 1)));
        const dyn_conv_scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(2 * dims.conv_taps + 1)));

        /// Channel offsets of the four short convolutions in the conv state,
        /// in the reference's order.
        const conv_k = 0;
        const conv_v = kv_width;
        const conv_attn = 2 * kv_width;
        const conv_ffn = 2 * kv_width + width;

        const experts = moe.Experts(dims);

        /// The operations, in order.
        pub const list: []const desc.Phase =
            (if (cfg.control) messages else no_phases) ++
            attn_inputs ++
            attention ++
            mix("ffn", ffn_depth, "ffn_inp", 0, "ffn_res_query", 1, "ffn_in") ++
            (if (cfg.control) control("ffn", "ffn", 3, "ffn_in", 0, "ffn_ctl", 0) else no_phases) ++
            norm("ffn", if (cfg.control) "ffn_ctl" else "ffn_in", 0, "ffn_normed", 0, "ffn_norm", "moe_x", 0) ++
            feed_forward;

        const no_phases: []const desc.Phase = &.{};

        /// The inputs of attention: the depth mix (when the layer has one),
        /// the loop controllers (on later passes), then one weighted norm per
        /// distinct input.
        const attn_inputs: []const desc.Phase = blk: {
            var phases: []const desc.Phase = &.{};
            if (cfg.res_mix) phases = phases ++ mix("attn", cfg.depth_before, "cur", 0, "attn_res_query", mixes, "attn_in");
            for (0..inputs) |which| {
                const mixed: []const u8 = if (cfg.res_mix) "attn_in" else "cur";
                const mixed_entry = if (cfg.res_mix and mixes == 3) which else 0;
                if (cfg.control) phases = phases ++ control("attn_" ++ target_names[which], target_names[which], which, mixed, mixed_entry, "attn_ctl", which);
                const source: []const u8 = if (cfg.control) "attn_ctl" else mixed;
                const source_entry = if (cfg.control) which else mixed_entry;
                const weight: []const u8 = if (global) "attn_" ++ target_names[which] ++ "_inp_norm" else "attn_norm";
                phases = phases ++ norm("attn_" ++ target_names[which], source, source_entry, "attn_normed", which, weight, "attn_x", which);
            }
            break :blk phases;
        };

        /// The four controlled inputs, in the reference's order.
        const target_names = [_][]const u8{ "q", "k", "v", "ffn" };

        // ---- depth mix -----------------------------------------------------

        /// Mixes the first `depth` entries of the stack and entry
        /// `last_entry` of register `last` with each of the `queries` learned
        /// queries of tensor `query`, into the entries of register `out`.
        /// Each state is RMS-normalised (no weight); the weights are a
        /// softmax of the states' scores against a query.
        fn mix(comptime prefix: []const u8, comptime depth: u32, comptime last: []const u8, comptime last_entry: u32, comptime query: []const u8, comptime queries: u32, comptime out: []const u8) []const desc.Phase {
            const states = depth + 1;
            const impl = struct {
                inline fn state(b: anytype, token: u32, idx: u32) @TypeOf(b.reg(last, token)) {
                    return if (idx < depth) b.regEntry("depth", token, idx) else b.regEntry(last, token, last_entry);
                }
                fn scale(b: anytype, token: u32, idx: u32) void {
                    b.reg("mix_scale", token)[idx] = rmsScale(state(b, token, idx), width, 1e-6);
                }
                fn normalise(b: anytype, token: u32, item: u32) void {
                    const idx = item / width;
                    b.regEntry("mix_states", token, idx)[item % width] = state(b, token, idx)[item % width] * b.reg("mix_scale", token)[idx];
                }
                fn weights(b: anytype, token: u32, which: u32) void {
                    softmaxWeights(b, token, states, b.tensor(query) + which * width, b.reg("mix_w", token) + which * states);
                }
                fn combine(b: anytype, token: u32, item: u32) void {
                    const which = item / width;
                    var acc: f32 = 0;
                    inline for (0..states) |idx| acc = @mulAdd(f32, b.reg("mix_w", token)[which * states + idx], b.regEntry("mix_states", token, idx)[item % width], acc);
                    b.regEntry(out, token, which)[item % width] = acc;
                }
            };
            return &.{
                each(prefix ++ "_mix_scale", states, null, impl.scale),
                each(prefix ++ "_mix_states", states * width, null, impl.normalise),
                each(prefix ++ "_mix_weights", queries, null, impl.weights),
                each(prefix ++ "_mix", queries * width, null, impl.combine),
            };
        }

        /// Softmax over the first `states` entries of `mix_states` of their
        /// scores against `query`, scaled by 1 / sqrt(width).
        inline fn softmaxWeights(b: anytype, token: u32, comptime states: u32, query: anytype, out: anytype) void {
            var logits: [states]f32 = undefined;
            var most: f32 = -std.math.inf(f32);
            inline for (0..states) |idx| {
                logits[idx] = quant.float.dotRow(f32, b.regEntry("mix_states", token, idx), query, width) * inv_sqrt_width;
                most = @max(most, logits[idx]);
            }
            var sum: f32 = 0;
            inline for (0..states) |idx| {
                logits[idx] = mathx.exp(logits[idx] - most);
                sum += logits[idx];
            }
            inline for (0..states) |idx| out[idx] = logits[idx] / sum;
        }

        // ---- loop messages and controllers ---------------------------------

        /// The four messages of a later pass: mixes of the previous pass's
        /// mid-core state and of its output (register `bank`), one per
        /// controlled input, with this layer's message queries.
        const messages: []const desc.Phase = &.{
            each("loop_msg_scale", 2, null, msgScale),
            each("loop_msg_states", 2 * width, null, msgStates),
            each("loop_msg_weights", 4, null, msgWeights),
            each("loop_msg", 4 * width, null, msgCombine),
        };

        fn msgScale(b: anytype, token: u32, idx: u32) void {
            b.reg("mix_scale", token)[idx] = rmsScale(b.regEntry("bank", token, idx), width, 1e-6);
        }

        fn msgStates(b: anytype, token: u32, item: u32) void {
            const idx = item / width;
            b.regEntry("mix_states", token, idx)[item % width] = b.regEntry("bank", token, idx)[item % width] * b.reg("mix_scale", token)[idx];
        }

        fn msgWeights(b: anytype, token: u32, which: u32) void {
            softmaxWeights(b, token, 2, b.tensor("loop_msg_query") + which * width, b.reg("mix_w", token) + which * 2);
        }

        fn msgCombine(b: anytype, token: u32, item: u32) void {
            const which = item / width;
            var acc: f32 = 0;
            inline for (0..2) |idx| acc = @mulAdd(f32, b.reg("mix_w", token)[which * 2 + idx], b.regEntry("mix_states", token, idx)[item % width], acc);
            b.regEntry("msg", token, which)[item % width] = acc;
        }

        /// One loop controller: blends message `which` into an input.
        /// `out = input - forget * input + gain * message`, where gain and
        /// forget are tanh of two projections of a low-rank gate computed from
        /// the RMS-normalised input and message.
        fn control(comptime prefix: []const u8, comptime target: []const u8, comptime which: u32, comptime source: []const u8, comptime source_entry: u32, comptime out: []const u8, comptime out_entry: u32) []const desc.Phase {
            const tensor = "loop_" ++ target ++ "_ctrl_";
            const impl = struct {
                inline fn half(b: anytype, token: u32, idx: u32) @TypeOf(b.reg(source, token)) {
                    return if (idx == 0) b.regEntry(source, token, source_entry) else b.regEntry("msg", token, which);
                }
                fn scales(b: anytype, token: u32, idx: u32) void {
                    b.reg("ctrl_scale", token)[idx] = rmsScale(half(b, token, idx), width, 1e-6);
                }
                fn concat(b: anytype, token: u32, item: u32) void {
                    b.reg("ctrl_cat", token)[item] = half(b, token, item / width)[item % width] * b.reg("ctrl_scale", token)[item / width];
                }
                fn gate(b: anytype, token: u32, idx: u32) void {
                    b.reg("ctrl_gate", token)[idx] = quant.float.dotRow(f32, b.tensor(tensor ++ "down") + idx * 2 * width, b.reg("ctrl_cat", token), 2 * width);
                }
                fn gain(b: anytype, token: u32, idx: u32) void {
                    b.reg("ctrl_gain", token)[idx] = mathx.tanh(quant.float.dotRow(f32, b.tensor(tensor ++ "gain") + idx * dims.ctrl_rank, b.reg("ctrl_gate", token), dims.ctrl_rank));
                }
                fn forget(b: anytype, token: u32, idx: u32) void {
                    b.reg("ctrl_forget", token)[idx] = mathx.tanh(quant.float.dotRow(f32, b.tensor(tensor ++ "forget") + idx * dims.ctrl_rank, b.reg("ctrl_gate", token), dims.ctrl_rank));
                }
                fn apply(b: anytype, token: u32, idx: u32) void {
                    const input = b.regEntry(source, token, source_entry)[idx];
                    const kept = input - b.reg("ctrl_forget", token)[idx] * input;
                    b.regEntry(out, token, out_entry)[idx] = kept + b.reg("ctrl_gain", token)[idx] * b.regEntry("msg", token, which)[idx];
                }
            };
            return &.{
                each(prefix ++ "_ctrl_scales", 2, null, impl.scales),
                each(prefix ++ "_ctrl_concat", 2 * width, null, impl.concat),
                each(prefix ++ "_ctrl_gate", dims.ctrl_rank, null, impl.gate),
                each(prefix ++ "_ctrl_gain", width, null, impl.gain),
                each(prefix ++ "_ctrl_forget", width, null, impl.forget),
                each(prefix ++ "_ctrl", width, null, impl.apply),
            };
        }

        // ---- weighted RMS norm ---------------------------------------------

        /// `normed = source / rms(source)`, then `out = normed * weight`. The
        /// reference names the first one `norm`.
        fn norm(comptime prefix: []const u8, comptime source: []const u8, comptime source_entry: u32, comptime normed: []const u8, comptime normed_entry: u32, comptime weight: []const u8, comptime out: []const u8, comptime out_entry: u32) []const desc.Phase {
            const impl = struct {
                fn scale(b: anytype, token: u32, _: u32) void {
                    b.reg("norm_scale", token)[0] = rmsScale(b.regEntry(source, token, source_entry), width, dims.norm_eps);
                }
                fn apply(b: anytype, token: u32, idx: u32) void {
                    const value = b.regEntry(source, token, source_entry)[idx] * b.reg("norm_scale", token)[0];
                    b.regEntry(normed, token, normed_entry)[idx] = value;
                    b.regEntry(out, token, out_entry)[idx] = value * b.tensor(weight)[idx];
                }
            };
            return &.{
                each(prefix ++ "_norm_scale", 1, null, impl.scale),
                each("norm", width, tapOf(normed, normed_entry), impl.apply),
            };
        }

        // ---- short convolution ---------------------------------------------

        /// Causal convolution over the last `conv_taps` values of each channel,
        /// plus the value itself, scaled. The past `lags` raw inputs of every
        /// channel live in the conv state as a ring indexed by position.
        /// `dynamic`, on global layers, is a register of input-dependent taps
        /// per KV head, added on top (lag 0 is the current value).
        fn conv(comptime name: []const u8, comptime weight: []const u8, comptime channels: u32, comptime offset: u32, comptime source: []const u8, comptime out: []const u8, comptime output: ?desc.Output, comptime dynamic: ?[]const u8) desc.Phase {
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
                    if (dynamic) |register| {
                        const head_taps = b.reg(register, token) + (idx / head_dim) * dims.conv_taps;
                        sum = sum + head_taps[0] * fresh;
                        inline for (1..dims.conv_taps) |lag| sum = sum + head_taps[lag] * ring[(pos + 2 * lags - lag) % lags];
                    }
                    ring[pos % lags] = fresh;
                    b.reg(out, token)[idx] = (fresh + sum) * (if (dynamic != null) dyn_conv_scale else conv_scale);
                }
            };
            return each(name, channels, output, impl.body);
        }

        // ---- attention -----------------------------------------------------

        const attn_operand: Operand = .{ .words = "attn_xq", .scales = "attn_xs", .sums = "attn_xn" };
        const gated_operand: Operand = .{ .words = "attn_gq", .scales = "attn_gs", .sums = "attn_gn" };

        const attention: []const desc.Phase = blk: {
            var phases: []const desc.Phase = &.{};
            for (0..inputs) |which| phases = phases ++ [_]desc.Phase{quantise("attn_x_quantised", "attn_x", which, width, attn_operand, which)};
            phases = phases ++ [_]desc.Phase{
                gemv("attn_q_raw", "attn_q", q_width, width, attn_operand, 0, "q_raw"),
                gemv("attn_k_raw", "attn_k", kv_width, width, attn_operand, k_input, "k_raw"),
                gemv("attn_v_raw", "attn_v", kv_width, width, attn_operand, v_input, "v_raw"),
                gemv("attn_r_raw", "attn_rel", rel_width, width, attn_operand, 0, "r_raw"),
                gemv("attn_gate_logit", "attn_gate", q_width, width, attn_operand, 0, "gate_logit"),
                floatGemv("attn_sink", "attn_sink_proj", dims.n_head, width, "attn_x", 0, "sink", null),
            };
            if (global) phases = phases ++ [_]desc.Phase{
                floatGemv("attn_k_dyn", "attn_k_conv_proj", dims.conv_taps * dims.n_kv_head, width, "attn_x", k_input, "k_dyn", null),
                floatGemv("attn_v_dyn", "attn_v_conv_proj", dims.conv_taps * dims.n_kv_head, width, "attn_x", v_input, "v_dyn", null),
                each("attn_tau", 1, null, tau),
            };
            phases = phases ++ [_]desc.Phase{
                conv("attn_k_conv", "attn_k_conv", kv_width, conv_k, "k_raw", "k_conv", null, if (global) "k_dyn" else null),
                conv("attn_v_conv", "attn_v_conv", kv_width, conv_v, "v_raw", "v_conv", null, if (global) "v_dyn" else null),
                each("attn_q_scaled", q_width, null, qScaled),
                each("attn_q_factor", dims.n_head, null, qFactor),
                each("Qcur", q_width, tap("Qcur"), qClipped),
                each("attn_k_factor", dims.n_kv_head, null, kFactor),
                each("Kcur", kv_width, tap("Kcur"), kClipped),
                each("attn_v_scale", dims.n_kv_head, null, vScale),
                each("Vcur", kv_width, tap("Vcur"), vNormed),
                each("attn_r_scaled", rel_width, null, rScaled),
                each("attn_r_factor", dims.n_head, null, rFactor),
                each("Rcur", rel_width, tap("Rcur"), rClipped),
                each("attn_kv_store", kv_width, null, kvStore),
                each("attn_rel_table", (extent + 1) * dims.n_head, null, relTable),
                each("attn_scores", dims.n_head * span, null, scores),
                each("attn_softmax", dims.n_head, null, softmax),
                each("attn_weights", dims.n_head * span, null, weights),
                each("kqv_out", q_width, tap("kqv_out"), attend),
                each("attn_gated", q_width, null, gated),
                quantise("attn_gated_quantised", "attn_gated", 0, q_width, gated_operand, 0),
                gemv("attn_proj", "attn_output", width, q_width, gated_operand, 0, "attn_proj"),
                conv("attn_out", "attn_post_conv", width, conv_attn, "attn_proj", "attn_out", if (cfg.starts_stream) null else tap("attn_out"), null),
                each("ffn_inp", width, tap("ffn_inp"), ffnInput),
            };
            break :blk phases;
        };

        /// Log-scaled position of global layers: 1 + alpha log(max(1, (pos + 1) / floor)).
        /// It multiplies Q and R after their clips, and is exactly 1 below `floor`.
        fn tau(b: anytype, token: u32, _: u32) void {
            const ratio = @as(f32, @floatFromInt(b.step().pos + token + 1)) * (1.0 / dims.log_scale_floor);
            b.reg("tau", token)[0] = if (ratio > 1.0) @mulAdd(f32, mathx.log(ratio), dims.log_scale_alpha, 1.0) else 1.0;
        }

        fn qScaled(b: anytype, token: u32, idx: u32) void {
            b.reg("q_scaled", token)[idx] = b.reg("q_raw", token)[idx] * b.tensor("attn_q_clip")[idx];
        }

        fn qFactor(b: anytype, token: u32, head: u32) void {
            b.reg("q_factor", token)[head] = clipFactor(b.reg("q_scaled", token) + head * head_dim, head_dim, dims.qk_clip);
        }

        fn qClipped(b: anytype, token: u32, idx: u32) void {
            var value = b.reg("q_scaled", token)[idx] * b.reg("q_factor", token)[idx / head_dim];
            if (global) value *= b.reg("tau", token)[0];
            b.reg("Qcur", token)[idx] = value;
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
            var value = b.reg("r_scaled", token)[idx] * b.reg("r_factor", token)[idx / dims.rel_dim];
            if (global) value *= b.reg("tau", token)[0];
            b.reg("Rcur", token)[idx] = value;
        }

        /// The KV cache: one cell per position, K then V, `kv_width` elements
        /// each. A window layer keeps a ring of `window + 1` cells (the
        /// window plus the token being written, one token row); a global
        /// layer keeps every position. Elements are F16, the reference's
        /// default. Attention reaches the cache only through these two
        /// accessors, so another element format changes only them and the
        /// store.
        const KvElem = f16;
        const kv_cells = span + 1;

        /// Keys the query at `pos` sees: itself and up to `span - 1` before.
        /// `@min` with a comptime bound returns the narrowest type that
        /// holds the bound (`u10` for 1023): adding to it overflowed, and
        /// without safety checks the window came out empty from position
        /// `span - 1` on. Hence the explicit `u32` here and in `scores`.
        inline fn visibleAt(pos: u32) u32 {
            return @as(u32, @min(pos, span - 1)) + 1;
        }

        inline fn cellOf(pos: u32) u32 {
            return if (global) pos else pos % kv_cells;
        }

        inline fn keys(b: anytype, pos: u32) @TypeOf(b.stateAs(KvElem, "kv")) {
            return b.stateAs(KvElem, "kv") + @as(u64, cellOf(pos)) * 2 * kv_width;
        }

        inline fn values(b: anytype, pos: u32) @TypeOf(b.stateAs(KvElem, "kv")) {
            return b.stateAs(KvElem, "kv") + (@as(u64, cellOf(pos)) * 2 + 1) * kv_width;
        }

        /// The current token's K and V go to the cache first and are read
        /// back from it, rounded, like every other cell.
        fn kvStore(b: anytype, token: u32, idx: u32) void {
            const pos = b.step().pos + token;
            keys(b, pos)[idx] = @floatCast(b.reg("Kcur", token)[idx]);
            values(b, pos)[idx] = @floatCast(b.reg("Vcur", token)[idx]);
        }

        /// Bias of each head for each distance: the relative query projected
        /// on the bias table, minus the head's sink logit. Distance `extent`
        /// stands for every distance beyond the table (the reference's padded
        /// zero row): minus the sink only.
        fn relTable(b: anytype, token: u32, item: u32) void {
            const distance = item / dims.n_head;
            const head = item % dims.n_head;
            var acc: f32 = 0;
            if (distance < extent) {
                const bias = b.tensor("attn_rel_bias") + distance * dims.rel_dim;
                const query = b.reg("Rcur", token) + head * dims.rel_dim;
                inline for (0..dims.rel_dim) |idx| acc = @mulAdd(f32, bias[idx], query[idx], acc);
            }
            b.reg("rel_table", token)[item] = acc - b.reg("sink", token)[head];
        }

        /// Score of the key at distance `age` for query head `head`. Visible
        /// keys are the positions `pos - age` for `age` up to
        /// `min(pos, span - 1)`.
        fn scores(b: anytype, token: u32, item: u32) void {
            const head = item / span;
            const age = item % span;
            const pos = b.step().pos + token;
            if (age > pos) return;
            const key = keys(b, pos - age) + (head / heads_per_kv) * head_dim;
            const dot = quant.float.dotRow(KvElem, key, b.reg("Qcur", token) + head * head_dim, head_dim);
            b.reg("attn_score", token)[item] = @mulAdd(f32, dot, attn_scale, b.reg("rel_table", token)[@as(u32, @min(age, extent)) * dims.n_head + head]);
        }

        /// Per head: the largest score, counting the sink (a key with score 0
        /// and no value), and the inverse of the sum of exponentials, oldest
        /// key first, sink last.
        fn softmax(b: anytype, token: u32, head: u32) void {
            const pos = b.step().pos + token;
            const visible = visibleAt(pos);
            const row = b.reg("attn_score", token) + head * span;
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
            const head = item / span;
            const age = item % span;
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
            const row = b.reg("attn_w", token) + head * span;
            var acc: f32 = 0;
            var age = visibleAt(pos);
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
            floatGemv("ffn_moe_logits", "ffn_gate_inp", dims.n_expert, width, "moe_x", 0, "moe_logits", tap("moe_logits")),
            each("ffn_moe_probs", dims.n_expert, tap("moe_probs"), probs),
            each("ffn_moe_probs_biased", dims.n_expert, tap("moe_biased"), biased),
            each("ffn_moe_topk", 1, tap("moe_topk"), topK),
            each("ffn_moe_weights_scaled", 1, tap("moe_wscaled"), routeWeights),
            experts.quantise_x,
            experts.gate_up_op,
            each("ffn_moe_situ", dims.top_k * dims.d_ff, tap("moe_hidden"), situ),
            experts.quantise_hidden,
            experts.down_op,
            each("ffn_moe_weighted", dims.top_k * width, tap("moe_weighted"), weighted),
            each("ffn_moe_out", width, tap("moe_out"), expertSum),
            conv("ffn_out", "ffn_post_conv", width, conv_ffn, "moe_out", "ffn_out", tap("ffn_out"), null),
            each("l_out", width, tap("cur"), layerOut),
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

/// The registers a model made of Inkling layers needs. `extent` is the reach
/// of the relative bias, `span` the largest number of keys a query sees (the
/// window, or the context of global layers), `depth` the height of the stack.
pub fn registers(comptime dims: family.Dims, comptime extent: u32, comptime span: u32, comptime depth: u32) []const desc.Register {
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
        // Loop: the stream entering the core, the previous pass's two states,
        // the four messages of a visit, a controller's scratch.
        .{ .name = "prelude", .width = width },
        .{ .name = "bank", .width = width, .depth = 2 },
        .{ .name = "msg", .width = width, .depth = 4 },
        .{ .name = "ctrl_scale", .width = 2 },
        .{ .name = "ctrl_cat", .width = 2 * width },
        .{ .name = "ctrl_gate", .width = dims.ctrl_rank },
        .{ .name = "ctrl_gain", .width = width },
        .{ .name = "ctrl_forget", .width = width },
        .{ .name = "norm_scale", .width = 1 },
        .{ .name = "mix_scale", .width = depth + 1 },
        .{ .name = "mix_states", .width = width, .depth = depth + 1 },
        // Up to three queries on `depth + 1` states, or four on two.
        .{ .name = "mix_w", .width = @max(3 * (depth + 1), 8) },
        // Attention inputs: one per distinct input of Q, K and V.
        .{ .name = "attn_in", .width = width, .depth = 3 },
        .{ .name = "attn_ctl", .width = width, .depth = 3 },
        .{ .name = "attn_normed", .width = width, .depth = 3 },
        .{ .name = "attn_x", .width = width, .depth = 3 },
        .{ .name = "attn_xq", .width = width / sub * words, .depth = 3 },
        .{ .name = "attn_xs", .width = width / sub, .depth = 3 },
        .{ .name = "attn_xn", .width = width / sub, .depth = 3 },
        .{ .name = "q_raw", .width = q_width },
        .{ .name = "k_raw", .width = kv_width },
        .{ .name = "v_raw", .width = kv_width },
        .{ .name = "r_raw", .width = rel_width },
        .{ .name = "gate_logit", .width = q_width },
        .{ .name = "sink", .width = dims.n_head },
        .{ .name = "k_dyn", .width = dims.conv_taps * dims.n_kv_head },
        .{ .name = "v_dyn", .width = dims.conv_taps * dims.n_kv_head },
        .{ .name = "tau", .width = 1 },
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
        .{ .name = "rel_table", .width = (extent + 1) * dims.n_head },
        .{ .name = "attn_score", .width = dims.n_head * span },
        .{ .name = "attn_stat", .width = 2 * dims.n_head },
        .{ .name = "attn_w", .width = dims.n_head * span },
        .{ .name = "kqv_out", .width = q_width },
        .{ .name = "attn_gated", .width = q_width },
        .{ .name = "attn_gq", .width = q_width / sub * words },
        .{ .name = "attn_gs", .width = q_width / sub },
        .{ .name = "attn_gn", .width = q_width / sub },
        .{ .name = "attn_proj", .width = width },
        .{ .name = "attn_out", .width = width },
        .{ .name = "ffn_inp", .width = width },
        .{ .name = "ffn_in", .width = width },
        .{ .name = "ffn_ctl", .width = width },
        .{ .name = "ffn_normed", .width = width },
        .{ .name = "moe_x", .width = width },
        .{ .name = "moe_xq", .width = width / sub * words },
        .{ .name = "moe_xs", .width = width / sub },
        .{ .name = "moe_xn", .width = width / sub },
        .{ .name = "moe_logits", .width = dims.n_expert },
        .{ .name = "moe_probs", .width = dims.n_expert },
        .{ .name = "moe_biased", .width = dims.n_expert },
        .{ .name = "moe_topk", .width = dims.top_k },
        .{ .name = "moe_wscaled", .width = dims.top_k },
        .{ .name = "moe_gate_up", .width = dims.top_k * 2 * dims.d_ff },
        .{ .name = "moe_hidden", .width = dims.top_k * dims.d_ff },
        .{ .name = "moe_hq", .width = dims.top_k * dims.d_ff / sub * words },
        .{ .name = "moe_hs", .width = dims.top_k * dims.d_ff / sub },
        .{ .name = "moe_hn", .width = dims.top_k * dims.d_ff / sub },
        .{ .name = "moe_down", .width = dims.top_k * width },
        .{ .name = "moe_weighted", .width = dims.top_k * width },
        .{ .name = "moe_out", .width = width },
        .{ .name = "ffn_out", .width = width },
        // Head.
        .{ .name = "head_in", .width = width },
        .{ .name = "head_normed", .width = width },
        .{ .name = "head_x", .width = width },
        .{ .name = "head_xq", .width = width / sub * words },
        .{ .name = "head_xs", .width = width / sub },
        .{ .name = "head_xn", .width = width / sub },
        .{ .name = "result_norm", .width = width },
        .{ .name = "logits_raw", .width = dims.vocab },
        .{ .name = "logits", .width = dims.vocab },
    };
}

/// The operations of the embedding block: the token's row of the embedding
/// table, then a weighted RMS norm into `cur`.
pub fn EmbedOps(comptime dims: family.Dims) type {
    return struct {
        const width = dims.d_model;

        /// The operations, in order.
        pub const list: []const desc.Phase = &.{
            each("embd", width, tap("embd"), lookup),
            each("embd_norm_scale", 1, null, scale),
            each("norm", width, tap("embd_normed"), apply),
        };

        /// Row `token id` of the table, decoded as ggml does: weight times
        /// the block's scale.
        fn lookup(b: anytype, token: u32, idx: u32) void {
            switch (comptime @TypeOf(b).format("table").deviceLayout()) {
                .q8_0_rows => {
                    const row_bytes = comptime quant.DeviceLayout.q8_0_rows.rowBytes(width);
                    const row = b.tensor("table") + @as(u64, b.regInts("tokens", token)[0]) * row_bytes;
                    const weight: f32 = @floatFromInt(view(i8, row)[idx]);
                    b.reg("embd", token)[idx] = weight * @as(f32, view(f16, row + width)[idx / 32]);
                },
                else => |layout| @compileError("no embedding lookup for layout " ++ @tagName(layout) ++ " yet"),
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

/// The operations at the start of a loop pass. The first pass saves the
/// stream entering the core. A later pass banks what the previous one left
/// (its mid-core state, entry `bank_entry` of the stack, and its output) and
/// restarts from the saved stream; the stack is rebuilt by the layers.
pub fn BoundaryOps(comptime dims: family.Dims, comptime bank_entry: u32, comptime pass: u32) type {
    return struct {
        /// The operations, in order.
        pub const list: []const desc.Phase = &.{
            each(if (pass == 0) "loop_prelude" else "loop_bank", dims.d_model, null, body),
        };

        fn body(b: anytype, token: u32, idx: u32) void {
            if (pass == 0) {
                b.reg("prelude", token)[idx] = b.reg("cur", token)[idx];
            } else {
                b.regEntry("bank", token, 0)[idx] = b.regEntry("depth", token, bank_entry)[idx];
                b.regEntry("bank", token, 1)[idx] = b.reg("cur", token)[idx];
                b.reg("cur", token)[idx] = b.reg("prelude", token)[idx];
            }
        }
    };
}

/// The operations of the head: depth mix over the whole stack, weighted RMS
/// norm, output projection on the real vocabulary, soft cap.
pub fn HeadOps(comptime dims: family.Dims, comptime depth: u32) type {
    // The mix and the norm are those of a layer; only their dimensions matter.
    const shared = Ops(.{ .dims = dims, .attn = .{ .window = 1 }, .starts_stream = false, .res_mix = true, .control = false, .depth_before = depth });
    return struct {
        const operand: Operand = .{ .words = "head_xq", .scales = "head_xs", .sums = "head_xn" };

        /// The operations, in order.
        pub const list: []const desc.Phase =
            shared.mix("head", depth, "cur", 0, "res_query", 1, "head_in") ++
            shared.norm("head", "head_in", 0, "head_normed", 0, "norm", "head_x", 0) ++
            &[_]desc.Phase{
                each("result_norm", dims.d_model, tap("result_norm"), resultNorm),
                quantise("head_x_quantised", "head_x", 0, dims.d_model, operand, 0),
                gemv("head_logits", "table", dims.vocab, dims.d_model, operand, 0, "logits_raw"),
                each("result_output", dims.vocab, tap("logits"), softCap),
            };

        /// The reference names the weighted norm `result_norm`.
        fn resultNorm(b: anytype, token: u32, idx: u32) void {
            b.reg("result_norm", token)[idx] = b.reg("head_x", token)[idx];
        }

        /// `cap tanh(logit / cap)`; the reference multiplies by the reciprocal.
        fn softCap(b: anytype, token: u32, idx: u32) void {
            b.reg("logits", token)[idx] = mathx.tanh(b.reg("logits_raw", token)[idx] * (1.0 / dims.logit_softcap)) * dims.logit_softcap;
        }
    };
}
