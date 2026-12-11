//! Binds a model description to a quantisation profile, at comptime.
//!
//! This is where "silent numerical bug" classes are turned into build errors:
//! a tensor the description needs but the file lacks, a format no kernel
//! accepts, a shape that differs, a companion scale that is missing, and a
//! tensor of the file that no block consumes (a forgotten operation).

const std = @import("std");
const quant = @import("quant");
const desc = @import("desc.zig");
const schedule = @import("schedule.zig");
const profile = @import("profile.zig");

/// Why a description and a profile do not match.
pub const Code = enum {
    arch_mismatch,
    missing_tensor,
    format_not_accepted,
    shape_mismatch,
    size_mismatch,
    missing_companion,
    unexpected_companion,
    companion_mismatch,
    unused_tensor,
};

/// A mismatch, with a message that names the tensor and the visit.
pub const Failure = struct {
    code: Code,
    message: []const u8,
};

/// A file tensor and where it lives in the weights arena.
///
/// The arena holds only the tensors the model consumes, each once, in order of
/// first use by the program, so that a model which uses part of a file (a
/// probe of one block) loads only that part. Tensor bytes are copied verbatim.
pub const Placed = struct {
    tensor: profile.Tensor,
    /// Byte offset in the weights arena, a multiple of `arena_align`.
    arena_offset: u64,
    /// Bytes it takes there, in its device layout
    /// (`quant.Format.deviceLayout`): more than in the file for the formats
    /// that are converted to 8-bit rows.
    device_bytes: u64,
};

/// Bytes of a file tensor in its device layout. Rows are `shape[0]` long.
pub fn deviceBytes(tensor: profile.Tensor) u64 {
    return tensor.format.deviceBytes(tensor.shape[0], tensor.elems() / tensor.shape[0]);
}

/// Alignment of every tensor in the weights arena: enough for 128-bit loads
/// and a whole number of 32-byte L2 sectors.
pub const arena_align = 64;

/// A tensor slot with the file tensor that fills it.
pub const BoundTensor = struct {
    slot: desc.TensorSlot,
    tensor: profile.Tensor,
    arena_offset: u64,
    device_bytes: u64,
    /// True when the tensor lives in a parent model's weights arena rather than
    /// this model's own `placements`.
    shared: bool = false,
    /// Parallel to `slot.companions`; null where the format does not need one.
    companions: []const ?Placed,
};

/// A visit with its tensors resolved.
pub const BoundVisit = struct {
    visit: schedule.Visit,
    tensors: []const BoundTensor,
    /// Index of the code variant: visits with the same block type and the same
    /// tensor formats share generated code.
    variant: u32,
};

/// A model bound to one weights file.
pub const Bound = struct {
    model: desc.Desc,
    prof: profile.Profile,
    visits: []const BoundVisit,
    variant_count: u32,
    /// Bytes of all file tensors consumed by the model (each counted once).
    weight_bytes: u64,
    /// The consumed tensors and their place in the weights arena.
    placements: []const Placed,
    /// Elastic MoE expert tensors excluded from the fixed weights arena (`#22`):
    /// `arena_offset` points to the `u64[n_experts]` device pointer table inside
    /// `gpu.weights`, while `device_bytes` is the full expert tensor size.
    elastic_placements: []const Placed = &.{},
    /// Size of the weights arena.
    arena_bytes: u64,
    /// Per-profile-tensor arena offset (`std.math.maxInt(u64)` if unused, `-1` if shared),
    /// paired with `name_order` for O(log N) comptime lookup (`#64`).
    arena_of: []const u64 = &.{},
    /// Profile tensor indices sorted by `name` for O(log N) binary search (`#64`).
    name_order: []const u32 = &.{},

    /// O(log N) comptime lookup of a placed (or elastic) tensor's arena offset.
    pub fn findPlacedOffset(comptime self: Bound, comptime want: profile.Tensor) u64 {
        var low: usize = 0;
        var high: usize = self.name_order.len;
        while (low < high) {
            const mid = low + (high - low) / 2;
            const pos = self.name_order[mid];
            const have = self.prof.tensors[pos];
            switch (std.mem.order(u8, have.name, want.name)) {
                .eq => {
                    const off = self.arena_of[pos];
                    if (off >= std.math.maxInt(u64) - 1) @compileError("shared tensor '" ++ want.name ++ "' is not placed in parent layout");
                    if (have.format != want.format or !std.mem.eql(u64, have.shape, want.shape)) {
                        @compileError("shared tensor '" ++ want.name ++ "' format or shape differs from parent layout");
                    }
                    return off;
                },
                .lt => low = mid + 1,
                .gt => high = mid,
            }
        }
        @compileError("shared tensor '" ++ want.name ++ "' is not placed in parent layout");
    }
};

/// Outcome of `check`.
pub const Result = union(enum) {
    bound: Bound,
    failure: Failure,
};

/// Options of `check` and `resolve`.
pub const Options = struct {
    /// File tensors the model deliberately does not consume.
    ignore: []const []const u8 = &.{},
    /// File tensors borrowed from another model's weights arena (validated
    /// against the profile, excluded from this model's own `placements` and
    /// `arena_bytes`).
    shared: []const []const u8 = &.{},
    /// Accept any number of unconsumed file tensors. Only for probes that
    /// exercise one block of a model: a full model must consume its file.
    allow_unused: bool = false,
    /// Exclude routed MoE expert tensors (`traffic.outer > 0`, 3D `[k, n, n_exp]`)
    /// from the fixed VRAM weights arena, reserving only `u64[n_exp]` pointer
    /// tables in `gpu.weights` for `ElasticExpertPool` (`#22`).
    elastic_experts: bool = false,
};

/// Binds `model` to `prof`, or stops the build with the mismatch.
pub fn resolve(comptime model: desc.Desc, comptime prof: profile.Profile, comptime options: Options) Bound {
    return switch (comptime check(model, prof, options)) {
        .bound => |bound| bound,
        .failure => |failure| @compileError(model.name ++ " does not match profile of " ++ prof.file ++ ": " ++ failure.message),
    };
}

/// Binds `model` to `prof`. Comptime only; returns the first mismatch instead
/// of failing the build, so that mismatches can be unit-tested.
pub fn check(comptime model: desc.Desc, comptime prof: profile.Profile, comptime options: Options) Result {
    comptime {
        // Sorting 744 names and ~2000 binary searches for the first target.
        @setEvalBranchQuota(20_000_000);

        if (!std.mem.eql(u8, model.arch, prof.arch)) return fail(.arch_mismatch, "description is for arch '{s}', file is '{s}'", .{ model.arch, prof.arch });

        const index = Index.init(prof);
        // Arena offset of each file tensor, assigned at its first use.
        const unplaced = std.math.maxInt(u64);
        const shared_mark = std.math.maxInt(u64) - 1;
        var arena_of: [prof.tensors.len]u64 = @splat(unplaced);
        var arena_bytes: u64 = 0;
        var placements_buf: [prof.tensors.len]Placed = undefined;
        var n_placements: usize = 0;
        var elastic_buf: [prof.tensors.len]Placed = undefined;
        var n_elastic: usize = 0;
        const flat = schedule.flatten(model);
        var bound_buf: [flat.len]BoundVisit = undefined;
        var variants_buf: [flat.len]BoundVisit = undefined;
        var n_variants: usize = 0;

        for (flat, 0..) |visit, visit_idx| {
            var tensors_buf: [visit.block.tensors.len]BoundTensor = undefined;
            for (visit.block.tensors, 0..) |slot, t_idx| {
                const name = desc.expandName(slot.name, visit.layer);
                // Only formatted on the error paths: formatting at comptime is slow.
                const where: Where = .{ .name = name, .kind = visit.block.kind, .field = slot.field, .visit = visit_idx };
                const pos = index.find(prof, name) orelse return fail(.missing_tensor, "tensor {s} is not in the file", .{where.text()});
                const tensor = prof.tensors[pos];
                if (std.mem.findScalar(quant.Format, slot.accept, tensor.format) == null) {
                    return fail(.format_not_accepted, "tensor {s} is {s}, which the block does not accept", .{ where.text(), @tagName(tensor.format) });
                }
                if (!std.mem.eql(u64, slot.shape, tensor.shape)) {
                    return fail(.shape_mismatch, "tensor {s} has shape {any}, expected {any}", .{ where.text(), tensor.shape, slot.shape });
                }
                if (tensor.bytes != tensor.format.bytesFor(tensor.elems())) {
                    return fail(.size_mismatch, "tensor {s} is {d} bytes, {s} of that shape takes {d}", .{ where.text(), tensor.bytes, @tagName(tensor.format), tensor.format.bytesFor(tensor.elems()) });
                }
                var is_shared = false;
                for (options.shared) |shared_name| is_shared = is_shared or std.mem.eql(u8, shared_name, tensor.name);
                const is_elastic = options.elastic_experts and !is_shared and slot.traffic == .outer and tensor.shape.len == 3;
                if (is_shared) {
                    arena_of[pos] = shared_mark;
                } else if (arena_of[pos] == unplaced) {
                    arena_of[pos] = arena_bytes;
                    if (is_elastic) {
                        // Reserve only the `u64[n_experts]` device pointer table in `gpu.weights`.
                        const ptr_table_bytes = tensor.shape[2] * @sizeOf(u64);
                        arena_bytes = std.mem.alignForward(u64, arena_bytes + ptr_table_bytes, arena_align);
                        elastic_buf[n_elastic] = .{ .tensor = tensor, .arena_offset = arena_of[pos], .device_bytes = deviceBytes(tensor) };
                        n_elastic += 1;
                    } else {
                        arena_bytes = std.mem.alignForward(u64, arena_bytes + deviceBytes(tensor), arena_align);
                        placements_buf[n_placements] = .{ .tensor = tensor, .arena_offset = arena_of[pos], .device_bytes = deviceBytes(tensor) };
                        n_placements += 1;
                    }
                }

                var companions_buf: [slot.companions.len]?Placed = undefined;
                for (slot.companions, 0..) |comp, c_idx| {
                    const comp_name = desc.expandName(comp.name, visit.layer);
                    const needed = std.mem.findScalar(quant.Format, comp.required_for, tensor.format) != null;
                    const found = index.find(prof, comp_name);
                    if (needed) {
                        const comp_pos = found orelse return fail(.missing_companion, "tensor {s} is {s} and needs companion '{s}', which is not in the file", .{ where.text(), @tagName(tensor.format), comp_name });
                        const have = prof.tensors[comp_pos];
                        if (arena_of[comp_pos] == unplaced) {
                            arena_of[comp_pos] = arena_bytes;
                            arena_bytes = std.mem.alignForward(u64, arena_bytes + deviceBytes(have), arena_align);
                            placements_buf[n_placements] = .{ .tensor = have, .arena_offset = arena_of[comp_pos], .device_bytes = deviceBytes(have) };
                            n_placements += 1;
                        }
                        if (have.format != comp.format or !std.mem.eql(u64, have.shape, comp.shape)) {
                            return fail(.companion_mismatch, "companion '{s}' is {s} {any}, expected {s} {any}", .{ comp_name, @tagName(have.format), have.shape, @tagName(comp.format), comp.shape });
                        }
                        companions_buf[c_idx] = .{ .tensor = have, .arena_offset = arena_of[comp_pos], .device_bytes = deviceBytes(have) };
                    } else {
                        // A scale nobody applies is the #32704 bug seen from the other side.
                        if (found != null) return fail(.unexpected_companion, "file has companion '{s}' but tensor {s} is {s}, which does not use it", .{ comp_name, where.text(), @tagName(tensor.format) });
                        companions_buf[c_idx] = null;
                    }
                }
                const frozen_companions = companions_buf;
                tensors_buf[t_idx] = .{
                    .slot = slot,
                    .tensor = tensor,
                    .arena_offset = if (is_shared) 0 else arena_of[pos],
                    .device_bytes = deviceBytes(tensor),
                    .shared = is_shared,
                    .companions = &frozen_companions,
                };
            }
            const frozen_tensors = tensors_buf;

            var variant: u32 = n_variants;
            for (variants_buf[0..n_variants], 0..) |other, other_idx| {
                if (sameVariant(other, visit, &frozen_tensors)) {
                    variant = other_idx;
                    break;
                }
            }
            const entry: BoundVisit = .{ .visit = visit, .tensors = &frozen_tensors, .variant = variant };
            if (variant == n_variants) {
                variants_buf[n_variants] = entry;
                n_variants += 1;
            }
            bound_buf[visit_idx] = entry;
        }

        var weight_bytes: u64 = 0;
        for (prof.tensors, arena_of) |tensor, place| {
            if (place == shared_mark) continue;
            if (place != unplaced) {
                weight_bytes += tensor.bytes;
                continue;
            }
            if (options.allow_unused) continue;
            var ignored = false;
            for (options.ignore) |name| ignored = ignored or std.mem.eql(u8, name, tensor.name);
            if (!ignored) return fail(.unused_tensor, "file tensor '{s}' is not consumed by any block", .{tensor.name});
        }

        const frozen_bound = bound_buf;
        const frozen_placements = placements_buf[0..n_placements].*;
        const frozen_elastic = elastic_buf[0..n_elastic].*;
        const frozen_arena_of = arena_of;
        return .{ .bound = .{
            .model = model,
            .prof = prof,
            .visits = &frozen_bound,
            .variant_count = n_variants,
            .weight_bytes = weight_bytes,
            .placements = &frozen_placements,
            .elastic_placements = &frozen_elastic,
            .arena_bytes = arena_bytes,
            .arena_of = &frozen_arena_of,
            .name_order = index.order,
        } };
    }
}

const Where = struct {
    name: []const u8,
    kind: []const u8,
    field: []const u8,
    visit: usize,

    fn text(comptime self: Where) []const u8 {
        return std.fmt.comptimePrint("'{s}' ({s}.{s}, visit {d})", .{ self.name, self.kind, self.field, self.visit });
    }
};

fn fail(comptime code: Code, comptime fmt: []const u8, comptime args: anytype) Result {
    return .{ .failure = .{ .code = code, .message = std.fmt.comptimePrint(fmt, args) } };
}

fn sameVariant(comptime other: BoundVisit, comptime visit: schedule.Visit, comptime tensors: []const BoundTensor) bool {
    if (other.visit.block.Impl != visit.block.Impl) return false;
    // Same block type implies the same slots; only formats can differ.
    for (other.tensors, tensors) |lhs, rhs| {
        if (lhs.tensor.format != rhs.tensor.format) return false;
    }
    return true;
}

/// Tensor positions sorted by name, for binary search at comptime.
const Index = struct {
    order: []const u32,

    fn init(comptime prof: profile.Profile) Index {
        var order: [prof.tensors.len]u32 = undefined;
        for (&order, 0..) |*slot, pos| slot.* = pos;
        std.sort.heap(u32, &order, prof, struct {
            fn lessThan(ctx: profile.Profile, lhs: u32, rhs: u32) bool {
                return std.mem.order(u8, ctx.tensors[lhs].name, ctx.tensors[rhs].name) == .lt;
            }
        }.lessThan);
        const frozen = order;
        return .{ .order = &frozen };
    }

    fn find(comptime self: Index, comptime prof: profile.Profile, comptime name: []const u8) ?u32 {
        var low: usize = 0;
        var high: usize = self.order.len;
        while (low < high) {
            const mid = low + (high - low) / 2;
            switch (std.mem.order(u8, prof.tensors[self.order[mid]].name, name)) {
                .eq => return self.order[mid],
                .lt => low = mid + 1,
                .gt => high = mid,
            }
        }
        return null;
    }
};

const toy = @import("toy.zig");
const toy_profile: profile.Profile = @import("testdata/toy.zon");

test "resolve: toy model binds to its profile" {
    const bound = comptime resolve(toy.model, toy_profile, .{ .ignore = &.{"extra.weight"} });
    try std.testing.expectEqual(@as(usize, 11), bound.visits.len);

    // Layer 2 is visited twice with the same file tensors.
    const first = bound.visits[4];
    const again = bound.visits[7];
    try std.testing.expectEqualStrings("blk.2.w.weight", first.tensors[0].tensor.name);
    try std.testing.expectEqualStrings("blk.2.w.weight", again.tensors[0].tensor.name);
    try std.testing.expectEqual(first.tensors[0].tensor.offset, again.tensors[0].tensor.offset);
    try std.testing.expectEqual(first.tensors[0].arena_offset, again.tensors[0].arena_offset);

    // NVFP4 experts carry their scale on every visit; Q8_0 experts carry none.
    try std.testing.expect(first.tensors[1].tensor.format == .nvfp4);
    try std.testing.expect(first.tensors[1].companions[0] != null);
    try std.testing.expect(again.tensors[1].companions[0] != null);
    const requantised = bound.visits[9];
    try std.testing.expect(requantised.tensors[1].tensor.format == .q8_0);
    try std.testing.expect(requantised.tensors[1].companions[0] == null);

    // Variants: embed, layer(nvfp4), layer(f32 mat), boundary x2, layer+ctrl, layer(q8 experts), head.
    try std.testing.expectEqual(@as(u32, 8), bound.variant_count);
    try std.testing.expectEqual(bound.visits[1].variant, bound.visits[4].variant);
    try std.testing.expect(bound.visits[1].variant != bound.visits[2].variant);

    var total: u64 = 0;
    for (toy_profile.tensors) |tensor| {
        if (!std.mem.eql(u8, tensor.name, "extra.weight")) total += tensor.bytes;
    }
    try std.testing.expectEqual(total, bound.weight_bytes);

    // The arena holds each consumed tensor once, in order of first use, without overlap.
    try std.testing.expectEqual(toy_profile.tensors.len - 1, bound.placements.len);
    try std.testing.expectEqualStrings("embd.weight", bound.placements[0].tensor.name);
    var end: u64 = 0;
    for (bound.placements) |placed| {
        try std.testing.expect(placed.arena_offset >= end);
        try std.testing.expectEqual(@as(u64, 0), placed.arena_offset % arena_align);
        end = placed.arena_offset + placed.device_bytes;
    }
    try std.testing.expect(bound.arena_bytes >= end);
}

test "resolve: a probe may consume part of a file" {
    const bound = comptime resolve(toy.model, toy_profile, .{ .allow_unused = true });
    try std.testing.expectEqual(toy_profile.tensors.len - 1, bound.placements.len);
}

fn mutated(comptime edit: fn (*[toy_profile.tensors.len]profile.Tensor) void) profile.Profile {
    var tensors: [toy_profile.tensors.len]profile.Tensor = toy_profile.tensors[0..].*;
    edit(&tensors);
    const frozen = tensors;
    var prof = toy_profile;
    prof.tensors = &frozen;
    return prof;
}

fn position(comptime name: []const u8) usize {
    for (toy_profile.tensors, 0..) |tensor, pos| {
        if (std.mem.eql(u8, tensor.name, name)) return pos;
    }
    @compileError("no such toy tensor: " ++ name);
}

fn expectFailure(comptime code: Code, comptime prof: profile.Profile, comptime options: Options) !void {
    const result = comptime check(toy.model, prof, options);
    switch (result) {
        .bound => return error.TestExpectedFailure,
        .failure => |failure| try std.testing.expectEqual(code, failure.code),
    }
}

test "resolve: every mismatch class is caught" {
    try expectFailure(.arch_mismatch, comptime blk: {
        var prof = toy_profile;
        prof.arch = "other";
        break :blk prof;
    }, .{});

    try expectFailure(.missing_tensor, comptime mutated(struct {
        fn edit(tensors: *[toy_profile.tensors.len]profile.Tensor) void {
            tensors[position("blk.3.w.weight")].name = "blk.3.renamed.weight";
        }
    }.edit), .{ .ignore = &.{"blk.3.renamed.weight"} });

    try expectFailure(.format_not_accepted, comptime mutated(struct {
        fn edit(tensors: *[toy_profile.tensors.len]profile.Tensor) void {
            tensors[position("blk.0.w.weight")].format = .q6_k;
        }
    }.edit), .{});

    try expectFailure(.shape_mismatch, comptime mutated(struct {
        fn edit(tensors: *[toy_profile.tensors.len]profile.Tensor) void {
            tensors[position("blk.0.w.weight")].shape = &.{ 64, 32 };
        }
    }.edit), .{});

    try expectFailure(.size_mismatch, comptime mutated(struct {
        fn edit(tensors: *[toy_profile.tensors.len]profile.Tensor) void {
            tensors[position("blk.0.w.weight")].bytes -= 34;
        }
    }.edit), .{});

    // The #32704 class: an NVFP4 expert tensor whose per-expert scale is gone.
    try expectFailure(.missing_companion, comptime mutated(struct {
        fn edit(tensors: *[toy_profile.tensors.len]profile.Tensor) void {
            tensors[position("blk.2.exps.scale")].name = "blk.2.exps.lost";
        }
    }.edit), .{ .ignore = &.{"blk.2.exps.lost"} });

    try expectFailure(.companion_mismatch, comptime mutated(struct {
        fn edit(tensors: *[toy_profile.tensors.len]profile.Tensor) void {
            tensors[position("blk.2.exps.scale")].shape = &.{8};
            tensors[position("blk.2.exps.scale")].bytes = 32;
        }
    }.edit), .{});

    // ...and the reverse: a scale in the file that the kernels would not apply.
    try expectFailure(.unexpected_companion, comptime mutated(struct {
        fn edit(tensors: *[toy_profile.tensors.len]profile.Tensor) void {
            tensors[position("extra.weight")].name = "blk.4.exps.scale";
        }
    }.edit), .{});

    try expectFailure(.unused_tensor, toy_profile, .{ .ignore = &.{} });
}

test "resolve: shared tensors are validated but excluded from own arena" {
    const full = comptime resolve(toy.model, toy_profile, .{ .ignore = &.{"extra.weight"} });
    const shared = comptime resolve(toy.model, toy_profile, .{
        .ignore = &.{"extra.weight"},
        .shared = &.{"blk.0.w.weight"},
    });
    try std.testing.expectEqual(full.placements.len - 1, shared.placements.len);
    try std.testing.expect(shared.arena_bytes < full.arena_bytes);
    const found_shared = comptime blk: {
        for (shared.visits) |visit| {
            for (visit.tensors) |item| {
                if (std.mem.eql(u8, item.tensor.name, "blk.0.w.weight")) break :blk item.shared;
            }
        }
        break :blk false;
    };
    try std.testing.expect(found_shared);
    // Shape mismatch on a shared tensor is still caught at comptime.
    try expectFailure(.shape_mismatch, comptime mutated(struct {
        fn edit(tensors: *[toy_profile.tensors.len]profile.Tensor) void {
            tensors[position("blk.0.w.weight")].shape = &.{ 64, 32 };
        }
    }.edit), .{ .ignore = &.{"extra.weight"}, .shared = &.{"blk.0.w.weight"} });
}
