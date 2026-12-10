//! Model descriptions. Nothing outside this directory and model-family blocks
//! names a model.

const std = @import("std");

/// Inkling 2 Mini, the first target.
pub const inkling2_mini = @import("inkling2_mini.zig");

/// Qwen4-35B-A3B, the second target (`qwen4exp`).
pub const qwen4_35b_a3b = @import("qwen4_35b_a3b.zig");

/// The embedding and first layer (`blk.0`) of Qwen4-35B-A3B.
pub const qwen4_first_layer = @import("qwen4_first_layer.zig");

/// Native MTP (`blk.40`) draft block of Qwen4-35B-A3B.
pub const qwen4_mtp = @import("qwen4_mtp.zig");

/// Companion batched-prefill model (`rows = 32..64`) of Qwen4-35B-A3B.
pub const qwen4_prefill = @import("qwen4_prefill.zig");

/// Companion batched-prefill model for Qwen4-35B-A3B native MTP (`blk.40`).
pub const qwen4_mtp_prefill = @import("qwen4_mtp_prefill.zig");

/// The toy model that proves and measures the engine.
pub const toy = @import("toy.zig");

/// The expert products of one Inkling layer, for the first hot kernel.
pub const expert_probe = @import("expert_probe.zig");

/// The embedding and first layer of Inkling, checked against the reference.
pub const inkling_first_layer = @import("inkling_first_layer.zig");

/// A short run of consecutive positions where position indexing changes regime
/// (sliding-window fill, ring wrap, end of context), for the reference harness.
pub const EdgeRun = struct {
    first: u32,
    count: u32,
};

/// Build-target names recognised by `ByName`.
pub const target_names: []const []const u8 = &.{ "toy", "expert_probe", "inkling_first_layer", "inkling2_mini", "qwen4_first_layer", "qwen4_35b_a3b", "qwen4_mtp", "qwen4_prefill", "qwen4_mtp_prefill" };

/// Looks up a model module by its build-target name (`-Dtarget-model=...`).
pub fn ByName(comptime name: []const u8) type {
    if (std.mem.eql(u8, name, "toy")) return toy;
    if (std.mem.eql(u8, name, "expert_probe")) return expert_probe;
    if (std.mem.eql(u8, name, "inkling_first_layer")) return inkling_first_layer;
    if (std.mem.eql(u8, name, "inkling2_mini")) return inkling2_mini;
    if (std.mem.eql(u8, name, "qwen4_first_layer")) return qwen4_first_layer;
    if (std.mem.eql(u8, name, "qwen4_35b_a3b")) return qwen4_35b_a3b;
    if (std.mem.eql(u8, name, "qwen4_mtp")) return qwen4_mtp;
    if (std.mem.eql(u8, name, "qwen4_prefill")) return qwen4_prefill;
    if (std.mem.eql(u8, name, "qwen4_mtp_prefill")) return qwen4_mtp_prefill;
    @compileError("unknown model target '" ++ name ++ "'");
}

/// Whether `name` also exports a megakernel entry point.
pub fn hasMega(comptime name: []const u8) bool {
    return std.mem.eql(u8, name, "toy") or std.mem.eql(u8, name, "expert_probe");
}

test {
    _ = inkling_first_layer;
    _ = expert_probe;
    _ = inkling2_mini;
    _ = qwen4_first_layer;
    _ = qwen4_35b_a3b;
    _ = qwen4_mtp;
    _ = qwen4_prefill;
    _ = qwen4_mtp_prefill;
    _ = toy;
}
