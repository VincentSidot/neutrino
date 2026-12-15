//! Everything the host and the kernels must agree on for one bound model:
//! the shape of the visit table, where registers and state live, which kernels
//! exist and in which order they run at each fusion level.
//!
//! Computed once at comptime from the bound model; both compilations import
//! this file, so they cannot disagree.

const std = @import("std");
const builtin = @import("builtin");
const quant = @import("quant");
const model = @import("model");
const abi = @import("abi.zig");

/// Which implementation of the blocks a plan uses.
pub const Level = enum {
    /// One phase per op: the specification, every intermediate observable.
    ops,
    /// Hand-fused phases where a block provides them, its ops otherwise.
    phases,
};

/// A kernel that runs one phase of one code variant on one visit.
pub const Kernel = struct {
    /// Exported symbol.
    name: [:0]const u8,
    variant: usize,
    /// The list the phase comes from, and its index in it.
    list: Level,
    index: usize,
    phase: model.desc.Phase,
};

/// What the host needs to launch a kernel, as run-time data: `Kernel` holds
/// the phase itself, which only exists at comptime. With it the host walks
/// tables in loops. Unrolling a plan launch by launch at comptime made the
/// host binary of the whole model minutes of code generation (3837
/// launches; architecture.md section 20).
pub const KernelInfo = struct {
    /// Exported symbol.
    name: [:0]const u8,
    /// Name of the phase.
    phase: []const u8,
    /// Threads per CTA when the phase is launched alone.
    lanes: u32,
    /// Threads that compute one item together.
    width: u32,
    /// Work items for `rows` token rows.
    items: *const fn (rows: u32) u32,
    /// The phase is a sequence: it runs on the sequence grid.
    sequence: bool,
};

/// One launch of a plan.
pub const Launch = struct {
    /// Index into `kernels`.
    kernel: usize,
    visit: usize,
};

/// Placement of a register in the register arena.
pub const Register = struct {
    name: []const u8,
    /// Byte offset of row 0.
    offset: u64,
    /// Bytes of one token row (all entries of a stack).
    row_bytes: u64,
    /// Bytes of one entry of one row.
    entry_bytes: u64,
    /// Aliasing group (`0` = persistent, `> 0` = overlays other non-zero groups, `#49`).
    alias_group: u8 = 0,
};

/// Address space of everything a kernel reaches through the tables. On the
/// device it must be spelled out: a pointer made from an integer is otherwise
/// "generic", and the loads come out as `LD` (address-space check at run time)
/// instead of `LDG`. On the host there is only one address space.
pub const space: std.lang.AddressSpace = if (builtin.cpu.arch == .nvptx64) .global else .generic;

/// Alignment of every device buffer and of every state slot: enough for
/// 128-bit loads, and a whole number of 32-byte L2 sectors.
pub const buffer_align = 256;

/// The layout of `bound` sized for `limits`.
pub fn Layout(comptime bound: model.resolve.Bound, comptime limits: model.budget.Limits) type {
    comptime {
        @setEvalBranchQuota(20_000_000);

        var first_visit: [bound.variant_count]usize = undefined;
        var seen: [bound.variant_count]bool = @splat(false);
        var most_tensors: usize = 0;
        var most_state: usize = 0;
        for (bound.visits, 0..) |entry, idx| {
            if (!seen[entry.variant]) {
                seen[entry.variant] = true;
                first_visit[entry.variant] = idx;
            }
            var count: usize = 0;
            for (entry.tensors) |item| count += 1 + item.companions.len;
            most_tensors = @max(most_tensors, count);
            most_state = @max(most_state, entry.visit.block.state.len);
        }
        const firsts = first_visit;

        var regs: [bound.model.registers.len]Register = undefined;
        var base_bytes: u64 = 0;
        for (bound.model.registers, 0..) |reg, idx| {
            if (reg.alias_group != 0) continue;
            const entry_bytes = @as(u64, reg.width) * @sizeOf(f32);
            const row_bytes = entry_bytes * reg.depth;
            const reg_rows: u64 = if (reg.max_rows_cap > 0) @min(limits.max_rows, reg.max_rows_cap) else limits.max_rows;
            regs[idx] = .{ .name = reg.name, .offset = base_bytes, .row_bytes = row_bytes, .entry_bytes = entry_bytes, .alias_group = 0 };
            base_bytes = std.mem.alignForward(u64, base_bytes + row_bytes * reg_rows, buffer_align);
        }
        var group_cursor: [256]u64 = @splat(base_bytes);
        var reg_bytes: u64 = base_bytes;
        for (bound.model.registers, 0..) |reg, idx| {
            if (reg.alias_group == 0) continue;
            if (reg.input) @compileError("input register '" ++ reg.name ++ "' cannot use a non-zero alias_group (#49)");
            const entry_bytes = @as(u64, reg.width) * @sizeOf(f32);
            const row_bytes = entry_bytes * reg.depth;
            const reg_rows: u64 = if (reg.max_rows_cap > 0) @min(limits.max_rows, reg.max_rows_cap) else limits.max_rows;
            const off = group_cursor[reg.alias_group];
            regs[idx] = .{ .name = reg.name, .offset = off, .row_bytes = row_bytes, .entry_bytes = entry_bytes, .alias_group = reg.alias_group };
            const next = std.mem.alignForward(u64, off + row_bytes * reg_rows, buffer_align);
            group_cursor[reg.alias_group] = next;
            reg_bytes = @max(reg_bytes, next);
        }
        const reg_table = regs;

        const state_width = @max(1, most_state);
        var state_table: [bound.visits.len][state_width]u64 = @splat(@splat(0));
        var state_host_flags: [bound.visits.len][state_width]bool = @splat(@splat(false));
        var state_total: u64 = 0;
        var host_state_total: u64 = 0;
        for (bound.visits, 0..) |entry, idx| {
            for (entry.visit.block.state, 0..) |slot, slot_idx| {
                const slot_bytes = model.budget.stateBytes(slot.kind, limits);
                if (limits.kv_host and slot.kind == .kv_full) {
                    state_table[idx][slot_idx] = host_state_total;
                    state_host_flags[idx][slot_idx] = true;
                    host_state_total = std.mem.alignForward(u64, host_state_total + slot_bytes, buffer_align);
                } else {
                    state_table[idx][slot_idx] = state_total;
                    state_total = std.mem.alignForward(u64, state_total + slot_bytes, buffer_align);
                }
            }
        }
        const state_offsets = state_table;
        const state_is_host = state_host_flags;

        const prefix = symbolPrefix(bound.model.name);
        // First kernel of each (variant, list); `no_kernels` when the block
        // has no such list.
        const no_kernels = std.math.maxInt(usize);
        var kernel_base: [bound.variant_count][2]usize = @splat(.{ no_kernels, no_kernels });
        var all_kernels: []const Kernel = &.{};
        for (0..bound.variant_count) |variant| {
            const block = bound.visits[firsts[variant]].visit.block;
            for ([_]Level{ .ops, .phases }) |list| {
                const phases: []const model.desc.Phase = switch (list) {
                    .ops => block.ops,
                    .phases => block.phases orelse continue,
                };
                kernel_base[variant][@backingInt(list)] = all_kernels.len;
                var batch: [phases.len]Kernel = undefined;
                for (phases, &batch, 0..) |phase, *kernel, index| {
                    kernel.* = .{
                        .name = std.fmt.comptimePrint("{s}_v{d}_{c}{d}", .{ prefix, variant, @tagName(list)[0], index }),
                        .variant = variant,
                        .list = list,
                        .index = index,
                        .phase = phase,
                    };
                }
                const frozen = batch;
                all_kernels = all_kernels ++ &frozen;
            }
        }
        const kernel_bases = kernel_base;
        const kernel_table = all_kernels;

        // Comptime check: any phase output targeting an aliased register must
        // declare the matching `alias_group` (`#49`).
        for (kernel_table) |kernel| {
            const stages: []const model.desc.Phase = if (kernel.phase.stages.len != 0) kernel.phase.stages else &.{kernel.phase};
            for (stages) |stage| {
                if (stage.output) |out| {
                    for (reg_table) |reg| {
                        if (std.mem.eql(u8, reg.name, out.register)) {
                            if (reg.alias_group != 0 and reg.alias_group != stage.alias_group) {
                                @compileError(std.fmt.comptimePrint(
                                    "phase '{s}' (alias_group {d}) declares output register '{s}' in alias_group {d} (#49)",
                                    .{ stage.name, stage.alias_group, reg.name, reg.alias_group },
                                ));
                            }
                            break;
                        }
                    }
                }
            }
        }

        return struct {
            /// The model this layout is for.
            pub const model_bound = bound;
            /// The worst case its buffers are sized for.
            pub const sized_for = limits;
            /// Whether any visit holds a context-sized buffer (`kv_full`):
            /// stepping past `sized_for.max_ctx` would write past that slot.
            pub const has_full_kv: bool = blk: {
                for (bound.visits) |entry| {
                    for (entry.visit.block.state) |slot| {
                        if (slot.kind == .kv_full) break :blk true;
                    }
                }
                break :blk false;
            };

            /// Entries of the visit table.
            pub const visit_count = bound.visits.len;
            /// Distinct code variants.
            pub const variant_count = bound.variant_count;
            /// Device layout of one visit table entry.
            pub const Visit = abi.Visit(most_tensors, most_state);

            /// Bytes of the weights arena: the tensors the model consumes.
            pub const weights_bytes = @max(buffer_align, std.mem.alignForward(u64, bound.arena_bytes, buffer_align));
            /// Where each consumed file tensor goes in the weights arena.
            pub const placements = bound.placements;
            /// Elastic MoE expert tensors excluded from the fixed weights arena (`#22`).
            pub const elastic_placements = bound.elastic_placements;
            /// Bytes of the optional GPU MoE routing log (`u32[n_layer][max_rows][top_k]`).
            pub const moe_log_bytes: u64 = if (bound.elastic_placements.len > 0)
                @max(buffer_align, std.mem.alignForward(u64, 40 * @as(u64, limits.max_rows) * 8 * @sizeOf(u32), buffer_align))
            else
                0;
            /// Bytes of the state arena.
            pub const state_bytes = @max(buffer_align, state_total);
            /// Bytes of the zero-copy pinned host-RAM state arena (`0` when `kv_host` is false).
            pub const host_state_bytes: u64 = if (host_state_total == 0) 0 else std.mem.alignForward(u64, host_state_total, buffer_align);
            /// Bytes of the register arena.
            pub const registers_bytes = @max(buffer_align, reg_bytes);
            /// Number of KV/indexer pages per sequence slot (`0` when `max_slots == 1`).
            pub const max_pages: u32 = if (limits.max_slots > 1)
                (limits.max_ctx + limits.page_size - 1) / limits.page_size
            else
                0;
            /// Bytes of the device page table (`u32[max_slots][max_pages]`), `0` when `max_slots == 1`.
            pub const page_table_bytes: u64 = if (limits.max_slots > 1)
                std.mem.alignForward(u64, @as(u64, limits.max_slots) * max_pages * @sizeOf(u32), buffer_align)
            else
                0;
            /// Bytes of device memory the model needs, weights included.
            pub const device_bytes = weights_bytes + state_bytes + registers_bytes + page_table_bytes +
                std.mem.alignForward(u64, @sizeOf(Visit) * visit_count, buffer_align) + 2 * buffer_align;

            /// Largest scratch memory any phase asks for.
            pub const scratch_bytes: u32 = blk: {
                @setEvalBranchQuota(1_000_000);
                var most: u32 = 0;
                for (kernel_table) |kernel| most = @max(most, kernel.phase.scratch_bytes);
                break :blk most;
            };

            /// Every kernel of the model, megakernel excluded.
            pub const kernels: []const Kernel = kernel_table;
            /// The same kernels as run-time data, same indices.
            pub const kernel_info: [kernel_table.len]KernelInfo = blk: {
                @setEvalBranchQuota(1_000_000);
                var out: [kernel_table.len]KernelInfo = undefined;
                for (kernel_table, &out) |kernel, *info| {
                    // A function of its own: the address of the field of a
                    // comptime phase is not a function the host can call.
                    const count = struct {
                        fn items(rows: u32) u32 {
                            return kernel.phase.items(rows);
                        }
                    };
                    info.* = .{
                        .name = kernel.name,
                        .phase = kernel.phase.name,
                        .lanes = kernel.phase.lanes,
                        .width = kernel.phase.width,
                        .items = &count.items,
                        .sequence = kernel.phase.stages.len != 0,
                    };
                }
                break :blk out;
            };
            /// Symbol of the megakernel.
            pub const mega_name: [:0]const u8 = prefix ++ "_mega";
            /// Grid barriers one megakernel step goes through: one per phase.
            pub const barriers_per_step: u32 = blk: {
                @setEvalBranchQuota(20_000_000);
                var count: u32 = 0;
                for (launches(.phases)) |launch| count += @max(1, kernel_table[launch.kernel].phase.stages.len);
                break :blk count;
            };

            /// The block of a variant.
            pub fn blockOf(comptime variant: usize) model.desc.Block {
                return bound.visits[firsts[variant]].visit.block;
            }

            /// The list a level uses for a variant: a block without hand-fused
            /// phases runs its ops at every level.
            pub fn listOf(comptime variant: usize, comptime level: Level) Level {
                return if (level == .phases and blockOf(variant).phases != null) .phases else .ops;
            }

            /// The phases a level runs for a variant, in order.
            pub fn phasesOf(comptime variant: usize, comptime level: Level) []const model.desc.Phase {
                const block = blockOf(variant);
                return switch (listOf(variant, level)) {
                    .ops => block.ops,
                    .phases => block.phases.?,
                };
            }

            /// The launches of one token step at `level`, in order.
            pub fn launches(comptime level: Level) []const Launch {
                return comptime plan(level);
            }

            fn plan(comptime level: Level) []const Launch {
                @setEvalBranchQuota(20_000_000);
                comptime var total: usize = 0;
                for (bound.visits) |entry| {
                    total += phasesOf(entry.variant, level).len;
                }
                var steps: [total]Launch = undefined;
                var out_idx: usize = 0;
                for (bound.visits, 0..) |entry, visit| {
                    const list = listOf(entry.variant, level);
                    for (0..phasesOf(entry.variant, level).len) |index| {
                        steps[out_idx] = .{ .kernel = kernelIndex(entry.variant, list, index), .visit = visit };
                        out_idx += 1;
                    }
                }
                const done = steps;
                return &done;
            }

            fn kernelIndex(comptime variant: usize, comptime list: Level, comptime index: usize) usize {
                return kernel_bases[variant][@backingInt(list)] + index;
            }

            /// Position of a tensor (or companion) of a variant in `Visit.tensors`.
            pub fn tensorIndex(comptime variant: usize, comptime field: []const u8) usize {
                return comptime findTensor(variant, field).index;
            }

            /// Storage format of a tensor (or companion) of a variant.
            pub fn formatOf(comptime variant: usize, comptime field: []const u8) quant.Format {
                return comptime findTensor(variant, field).format;
            }

            /// Pointer type of a tensor: typed for float formats, bytes otherwise.
            pub fn TensorPtr(comptime variant: usize, comptime field: []const u8) type {
                return switch (findTensor(variant, field).format) {
                    .f32 => [*]addrspace(space) const f32,
                    .f16 => [*]addrspace(space) const f16,
                    else => [*]addrspace(space) const u8,
                };
            }

            const Found = struct { index: usize, format: quant.Format };

            fn findTensor(comptime variant: usize, comptime field: []const u8) Found {
                comptime {
                    @setEvalBranchQuota(1_000_000);
                    var index: usize = 0;
                    for (bound.visits[firsts[variant]].tensors) |item| {
                        if (std.mem.eql(u8, item.slot.field, field)) return .{ .index = index, .format = item.tensor.format };
                        index += 1;
                        for (item.slot.companions) |comp| {
                            if (std.mem.eql(u8, comp.field, field)) return .{ .index = index, .format = comp.format };
                            index += 1;
                        }
                    }
                    @compileError(blockOf(variant).kind ++ " has no tensor '" ++ field ++ "'");
                }
            }

            /// Position of a state slot of a variant in `Visit.state`.
            pub fn stateIndex(comptime variant: usize, comptime field: []const u8) usize {
                @setEvalBranchQuota(1_000_000);
                for (blockOf(variant).state, 0..) |slot, index| {
                    if (std.mem.eql(u8, slot.field, field)) return index;
                }
                @compileError(blockOf(variant).kind ++ " has no state '" ++ field ++ "'");
            }

            /// Placement of a register.
            pub fn register(comptime name: []const u8) Register {
                @setEvalBranchQuota(1_000_000);
                for (reg_table) |reg| {
                    if (std.mem.eql(u8, reg.name, name)) return reg;
                }
                @compileError("model " ++ bound.model.name ++ " has no register '" ++ name ++ "'");
            }

            const WeightBase = enum(u8) { zero, own, shared };
            const VisitTemplate = struct {
                variant: u32,
                pass: u32,
                layer: u32,
                tensor_count: u16,
                state_count: u16,
                tensor_offsets: [most_tensors]u64,
                tensor_bases: [most_tensors]WeightBase,
                state_offsets: [most_state]u64,
                state_is_host: [most_state]bool,
            };

            fn applyTemplates(
                table: *[visit_count]Visit,
                templates: *const [visit_count]VisitTemplate,
                own_weights_base: u64,
                shared_weights_base: u64,
                state_base: u64,
                host_state_base: u64,
            ) void {
                for (templates, table) |*tpl, *dst| {
                    var visit: Visit = std.mem.zeroes(Visit);
                    visit.variant = tpl.variant;
                    visit.pass = tpl.pass;
                    visit.layer = tpl.layer;
                    if (comptime most_tensors > 0) {
                        for (0..tpl.tensor_count) |slot| {
                            visit.tensors[slot] = switch (tpl.tensor_bases[slot]) {
                                .zero => 0,
                                .own => own_weights_base + tpl.tensor_offsets[slot],
                                .shared => shared_weights_base + tpl.tensor_offsets[slot],
                            };
                        }
                    }
                    if (comptime most_state > 0) {
                        for (0..tpl.state_count) |s_idx| {
                            const base = if (tpl.state_is_host[s_idx]) host_state_base else state_base;
                            visit.state[s_idx] = base + tpl.state_offsets[s_idx];
                        }
                    }
                    dst.* = visit;
                }
            }

            /// Writes the visit table for arenas at the given addresses.
            /// Device-only convenience wrapper around `fillWithHost`.
            pub fn fill(table: *[visit_count]Visit, weights_base: u64, state_base: u64) void {
                fillWithHost(table, weights_base, state_base, 0);
            }

            /// Fills the visit table, resolving `.kv_full` slots against `host_state_base`
            /// when `sized_for.kv_host` is enabled.
            pub fn fillWithHost(table: *[visit_count]Visit, weights_base: u64, state_base: u64, host_state_base: u64) void {
                const templates = comptime blk: {
                    @setEvalBranchQuota(10_000_000);
                    var out: [visit_count]VisitTemplate = undefined;
                    for (bound.visits, 0..) |entry, idx| {
                        var tpl: VisitTemplate = .{
                            .variant = entry.variant,
                            .pass = entry.visit.pass,
                            .layer = entry.visit.layer orelse abi.no_layer,
                            .tensor_count = 0,
                            .state_count = @intCast(entry.visit.block.state.len),
                            .tensor_offsets = @splat(0),
                            .tensor_bases = @splat(.zero),
                            .state_offsets = @splat(0),
                            .state_is_host = @splat(false),
                        };
                        var slot: usize = 0;
                        for (entry.tensors) |item| {
                            if (item.shared) @compileError("tensor '" ++ item.tensor.name ++ "' is shared: use fillShared");
                            tpl.tensor_offsets[slot] = item.arena_offset;
                            tpl.tensor_bases[slot] = .own;
                            slot += 1;
                            for (item.companions) |maybe| {
                                if (maybe) |comp| {
                                    tpl.tensor_offsets[slot] = comp.arena_offset;
                                    tpl.tensor_bases[slot] = .own;
                                }
                                slot += 1;
                            }
                        }
                        tpl.tensor_count = @intCast(slot);
                        for (0..entry.visit.block.state.len) |state_idx| {
                            tpl.state_offsets[state_idx] = state_offsets[idx][state_idx];
                            tpl.state_is_host[state_idx] = state_is_host[idx][state_idx];
                        }
                        out[idx] = tpl;
                    }
                    break :blk out;
                };
                applyTemplates(table, &templates, weights_base, 0, state_base, host_state_base);
            }

            /// Like `fill`, resolving tensors marked `shared` against
            /// `SharedLayout.placements` at `shared_weights_base`.
            pub fn fillShared(comptime SharedLayout: type, table: *[visit_count]Visit, weights_base: u64, shared_weights_base: u64, state_base: u64) void {
                fillSharedWithHost(SharedLayout, table, weights_base, shared_weights_base, state_base, 0);
            }

            /// Like `fillShared`, also resolving host-resident `.kv_full` slots
            /// against `host_state_base`.
            pub fn fillSharedWithHost(comptime SharedLayout: type, table: *[visit_count]Visit, weights_base: u64, shared_weights_base: u64, state_base: u64, host_state_base: u64) void {
                const templates = comptime blk: {
                    @setEvalBranchQuota(20_000_000);
                    var out: [visit_count]VisitTemplate = undefined;
                    for (bound.visits, 0..) |entry, idx| {
                        var tpl: VisitTemplate = .{
                            .variant = entry.variant,
                            .pass = entry.visit.pass,
                            .layer = entry.visit.layer orelse abi.no_layer,
                            .tensor_count = 0,
                            .state_count = @intCast(entry.visit.block.state.len),
                            .tensor_offsets = @splat(0),
                            .tensor_bases = @splat(.zero),
                            .state_offsets = @splat(0),
                            .state_is_host = @splat(false),
                        };
                        var slot: usize = 0;
                        for (entry.tensors) |item| {
                            if (item.shared) {
                                tpl.tensor_offsets[slot] = findSharedOffset(SharedLayout, item.tensor);
                                tpl.tensor_bases[slot] = .shared;
                            } else {
                                tpl.tensor_offsets[slot] = item.arena_offset;
                                tpl.tensor_bases[slot] = .own;
                            }
                            slot += 1;
                            for (item.companions) |maybe| {
                                if (maybe) |comp| {
                                    tpl.tensor_offsets[slot] = comp.arena_offset;
                                    tpl.tensor_bases[slot] = .own;
                                }
                                slot += 1;
                            }
                        }
                        tpl.tensor_count = @intCast(slot);
                        for (0..entry.visit.block.state.len) |state_idx| {
                            tpl.state_offsets[state_idx] = state_offsets[idx][state_idx];
                            tpl.state_is_host[state_idx] = state_is_host[idx][state_idx];
                        }
                        out[idx] = tpl;
                    }
                    break :blk out;
                };
                applyTemplates(table, &templates, weights_base, shared_weights_base, state_base, host_state_base);
            }

            /// Per-sequence-slot VRAM state descriptor (derived automatically from
            /// `.shift` and `.recurrent.per_slot_elems > 0` slots for generic
            /// checkpointing, slot clearing, and Free Agent Fork cloning, `#30`).
            pub const PerSlotState = struct {
                offset: u64,
                slot_bytes: usize,
                is_host: bool,
                uses_solo_ring: bool,
            };

            /// All per-sequence-slot state buffers of this layout (empty for pure Transformers).
            pub const per_slot_states: []const PerSlotState = blk: {
                @setEvalBranchQuota(10_000_000);
                var list: []const PerSlotState = &.{};
                for (bound.visits, 0..) |entry, idx| {
                    for (entry.visit.block.state, 0..) |slot, slot_idx| {
                        switch (slot.kind) {
                            .shift => |sh| {
                                const bytes: usize = @intCast(@as(u64, model.desc.shiftCells(sh.lags, limits.max_rows)) * sh.channels * @sizeOf(f32));
                                list = list ++ [_]PerSlotState{.{
                                    .offset = state_offsets[idx][slot_idx],
                                    .slot_bytes = bytes,
                                    .is_host = state_is_host[idx][slot_idx],
                                    .uses_solo_ring = false,
                                }};
                            },
                            .recurrent => |rec| {
                                if (rec.per_slot_elems > 0) {
                                    list = list ++ [_]PerSlotState{.{
                                        .offset = state_offsets[idx][slot_idx],
                                        .slot_bytes = @intCast(rec.per_slot_elems * @sizeOf(f32)),
                                        .is_host = state_is_host[idx][slot_idx],
                                        .uses_solo_ring = rec.uses_solo_ring,
                                    }};
                                }
                            },
                            .kv_full, .kv_ring => {},
                        }
                    }
                }
                break :blk list;
            };

            /// Flat array of `slot_bytes` matching `per_slot_states` (for `RecurrentSnapshot.alloc`).
            pub const per_slot_state_sizes: []const usize = blk: {
                var sizes: [per_slot_states.len]usize = undefined;
                for (per_slot_states, 0..) |s, i| sizes[i] = s.slot_bytes;
                const frozen = sizes;
                break :blk &frozen;
            };

            /// Full-context KV buffer descriptor (for generic CoW page copies).
            pub const KvFullBuffer = struct {
                offset: u64,
                is_host: bool,
                pos_bytes: u64,
            };

            /// All `.kv_full` state buffers in this layout.
            pub const kv_full_buffers: []const KvFullBuffer = blk: {
                @setEvalBranchQuota(10_000_000);
                var list: []const KvFullBuffer = &.{};
                for (bound.visits, 0..) |entry, idx| {
                    for (entry.visit.block.state, 0..) |slot, slot_idx| {
                        switch (slot.kind) {
                            .kv_full => |kv| {
                                const pos_b = 2 * @as(u64, kv.heads) * limits.kv_format.bytesFor(kv.head_dim);
                                list = list ++ [_]KvFullBuffer{.{
                                    .offset = state_offsets[idx][slot_idx],
                                    .is_host = state_is_host[idx][slot_idx],
                                    .pos_bytes = pos_b,
                                }};
                            },
                            else => {},
                        }
                    }
                }
                break :blk list;
            };

            /// Hot-cache metadata buffer descriptor (zeroed on recycled physical page IDs).
            pub const HotMetaBuffer = struct {
                offset: u64,
                bytes: usize,
            };

            /// All `kv_hot_meta` buffers in this layout.
            pub const kv_hot_meta_buffers: []const HotMetaBuffer = blk: {
                @setEvalBranchQuota(10_000_000);
                var list: []const HotMetaBuffer = &.{};
                for (bound.visits, 0..) |entry, idx| {
                    for (entry.visit.block.state, 0..) |slot, slot_idx| {
                        if (std.mem.eql(u8, slot.field, "kv_hot_meta")) {
                            const slot_bytes = model.budget.stateBytes(slot.kind, limits);
                            list = list ++ [_]HotMetaBuffer{.{
                                .offset = state_offsets[idx][slot_idx],
                                .bytes = @intCast(slot_bytes),
                            }};
                        }
                    }
                }
                break :blk list;
            };

            /// Location of a state slot inside this layout's VRAM or pinned host arena.
            pub const StateLoc = struct {
                offset: u64,
                is_host: bool,
            };

            /// Returns the byte offset and arena flag of state slot `(layer, field)`.
            pub fn findStateLoc(comptime layer: ?u32, comptime field: []const u8) StateLoc {
                @setEvalBranchQuota(10_000_000);
                for (bound.visits, 0..) |entry, idx| {
                    if (entry.visit.layer == layer) {
                        for (entry.visit.block.state, 0..) |slot, slot_idx| {
                            if (std.mem.eql(u8, slot.field, field)) {
                                return .{ .offset = state_offsets[idx][slot_idx], .is_host = state_is_host[idx][slot_idx] };
                            }
                        }
                    }
                }
                @compileError("shared state slot '" ++ field ++ "' not found in parent layout");
            }

            /// Returns the byte offset of state slot `(layer, field)` inside
            /// this layout's state arena.
            pub fn findStateOffset(comptime layer: ?u32, comptime field: []const u8) u64 {
                return findStateLoc(layer, field).offset;
            }

            /// Like `fillShared`, resolving every tensor and state slot against
            /// `SharedLayout` (`shared_state_base` + optional `shared_host_state_base`).
            pub fn fillSharedAll(comptime SharedLayout: type, table: *[visit_count]Visit, shared_weights_base: u64, shared_state_base: u64) void {
                fillSharedAllWithHost(SharedLayout, table, shared_weights_base, shared_state_base, 0);
            }

            /// Like `fillSharedAll`, also resolving host-resident `.kv_full` slots
            /// against `shared_host_state_base`.
            pub fn fillSharedAllWithHost(comptime SharedLayout: type, table: *[visit_count]Visit, shared_weights_base: u64, shared_state_base: u64, shared_host_state_base: u64) void {
                const templates = comptime blk: {
                    @setEvalBranchQuota(20_000_000);
                    var out: [visit_count]VisitTemplate = undefined;
                    for (bound.visits, 0..) |entry, idx| {
                        var tpl: VisitTemplate = .{
                            .variant = entry.variant,
                            .pass = entry.visit.pass,
                            .layer = entry.visit.layer orelse abi.no_layer,
                            .tensor_count = 0,
                            .state_count = @intCast(entry.visit.block.state.len),
                            .tensor_offsets = @splat(0),
                            .tensor_bases = @splat(.zero),
                            .state_offsets = @splat(0),
                            .state_is_host = @splat(false),
                        };
                        var slot: usize = 0;
                        for (entry.tensors) |item| {
                            tpl.tensor_offsets[slot] = findSharedOffset(SharedLayout, item.tensor);
                            tpl.tensor_bases[slot] = .shared;
                            slot += 1;
                            for (item.companions) |maybe| {
                                if (maybe) |comp| {
                                    tpl.tensor_offsets[slot] = findSharedOffset(SharedLayout, comp.tensor);
                                    tpl.tensor_bases[slot] = .shared;
                                }
                                slot += 1;
                            }
                        }
                        tpl.tensor_count = @intCast(slot);
                        for (entry.visit.block.state, 0..) |state_slot, state_idx| {
                            const loc = SharedLayout.findStateLoc(entry.visit.layer, state_slot.field);
                            tpl.state_offsets[state_idx] = loc.offset;
                            tpl.state_is_host[state_idx] = loc.is_host;
                        }
                        out[idx] = tpl;
                    }
                    break :blk out;
                };
                applyTemplates(table, &templates, 0, shared_weights_base, shared_state_base, shared_host_state_base);
            }

            /// Fills the visit table for a companion engine whose own tensors live
            /// in `OwnLayout` (`own_weights_base`) and shared tensors live in
            /// `SharedLayout` (`shared_weights_base`), while its persistent state
            /// (`kv`, `idx_k`, etc.) is shared directly with `OwnLayout`.
            pub fn fillSharedDual(
                comptime OwnLayout: type,
                comptime SharedLayout: type,
                table: *[visit_count]Visit,
                own_weights_base: u64,
                shared_weights_base: u64,
                own_state_base: u64,
                own_host_state_base: u64,
            ) void {
                const templates = comptime blk: {
                    @setEvalBranchQuota(20_000_000);
                    var out: [visit_count]VisitTemplate = undefined;
                    for (bound.visits, 0..) |entry, idx| {
                        var tpl: VisitTemplate = .{
                            .variant = entry.variant,
                            .pass = entry.visit.pass,
                            .layer = entry.visit.layer orelse abi.no_layer,
                            .tensor_count = 0,
                            .state_count = @intCast(entry.visit.block.state.len),
                            .tensor_offsets = @splat(0),
                            .tensor_bases = @splat(.zero),
                            .state_offsets = @splat(0),
                            .state_is_host = @splat(false),
                        };
                        var slot: usize = 0;
                        for (entry.tensors) |item| {
                            if (item.shared) {
                                tpl.tensor_offsets[slot] = findSharedOffset(SharedLayout, item.tensor);
                                tpl.tensor_bases[slot] = .shared;
                            } else {
                                tpl.tensor_offsets[slot] = findSharedOffset(OwnLayout, item.tensor);
                                tpl.tensor_bases[slot] = .own;
                            }
                            slot += 1;
                            for (item.companions) |maybe| {
                                if (maybe) |comp| {
                                    if (item.shared) {
                                        tpl.tensor_offsets[slot] = findSharedOffset(SharedLayout, comp.tensor);
                                        tpl.tensor_bases[slot] = .shared;
                                    } else {
                                        tpl.tensor_offsets[slot] = findSharedOffset(OwnLayout, comp.tensor);
                                        tpl.tensor_bases[slot] = .own;
                                    }
                                }
                                slot += 1;
                            }
                        }
                        tpl.tensor_count = @intCast(slot);
                        for (entry.visit.block.state, 0..) |state_slot, state_idx| {
                            const loc = OwnLayout.findStateLoc(entry.visit.layer, state_slot.field);
                            tpl.state_offsets[state_idx] = loc.offset;
                            tpl.state_is_host[state_idx] = loc.is_host;
                        }
                        out[idx] = tpl;
                    }
                    break :blk out;
                };
                applyTemplates(table, &templates, own_weights_base, shared_weights_base, own_state_base, own_host_state_base);
            }

            fn findSharedOffset(comptime SharedLayout: type, comptime want: model.profile.Tensor) u64 {
                @setEvalBranchQuota(1_000_000);
                return SharedLayout.model_bound.findPlacedOffset(want);
            }
        };
    }
}

/// A model name as the start of a symbol: `my-model-2` -> `my_model_2`.
fn symbolPrefix(comptime name: []const u8) []const u8 {
    var out: [name.len]u8 = undefined;
    for (name, 0..) |char, idx| out[idx] = if (std.ascii.isAlphanumeric(char)) char else '_';
    const done = out;
    return &done;
}

/// What a phase body uses to reach the data of the visit it runs on.
/// Addresses come from the visit table; which entry is which is comptime.
pub fn Binding(comptime Model: type, comptime variant: usize) type {
    return PhaseBinding(Model, variant, 0, "<unbound>");
}

/// Phase-scoped binding that enforces `alias_group` isolation at comptime on
/// every `reg*` access (`#49`), with zero runtime overhead.
pub fn PhaseBinding(
    comptime Model: type,
    comptime variant: usize,
    comptime phase_alias_group: u8,
    comptime phase_name: []const u8,
) type {
    return struct {
        ctx: *const abi.Ctx,
        visit: *addrspace(space) const Model.Visit,

        const Self = @This();

        /// Narrows this binding to `phase`, enabling comptime `alias_group`
        /// verification for all register accesses inside `phase` (`#49`).
        pub inline fn forPhase(self: Self, comptime phase: model.desc.Phase) PhaseBinding(Model, variant, phase.alias_group, phase.name) {
            return .{ .ctx = self.ctx, .visit = self.visit };
        }

        /// Storage format of a tensor of the visit, known at comptime: a
        /// phase body switches on it to pick its decoder.
        pub fn format(comptime field: []const u8) quant.Format {
            return Model.formatOf(variant, field);
        }

        /// A weight tensor of the visit, by field name.
        pub inline fn tensor(self: Self, comptime field: []const u8) Model.TensorPtr(variant, field) {
            return @ptrFromInt(self.visit.tensors[comptime Model.tensorIndex(variant, field)]);
        }

        /// A state buffer of the visit, by field name.
        pub inline fn state(self: Self, comptime field: []const u8) [*]addrspace(space) f32 {
            return @ptrFromInt(self.visit.state[comptime Model.stateIndex(variant, field)]);
        }

        /// A state buffer of the visit as elements of `T` (a KV cache holds
        /// its own element type, not F32).
        pub inline fn stateAs(self: Self, comptime T: type, comptime field: []const u8) [*]addrspace(space) T {
            return @ptrFromInt(self.visit.state[comptime Model.stateIndex(variant, field)]);
        }

        /// Entry `entry` of a register, for token row `row`.
        pub inline fn regEntry(self: Self, comptime name: []const u8, row: u32, entry: u32) [*]addrspace(space) f32 {
            const info = comptime Model.register(name);
            comptime {
                if (info.alias_group != 0 and info.alias_group != phase_alias_group) {
                    @compileError(std.fmt.comptimePrint(
                        "alias_group violation in phase '{s}' (group {d}): accessed register '{s}' in alias_group {d} — overlapping groups share the same VRAM bytes (#49)",
                        .{ phase_name, phase_alias_group, name, info.alias_group },
                    ));
                }
            }
            return @ptrFromInt(self.ctx.registers + info.offset + @as(u64, row) * info.row_bytes + @as(u64, entry) * info.entry_bytes);
        }

        /// A register, for token row `row`.
        pub inline fn reg(self: Self, comptime name: []const u8, row: u32) [*]addrspace(space) f32 {
            return self.regEntry(name, row, 0);
        }

        /// A register as elements of `T` (32 bits wide), for token row `row`.
        pub inline fn regAs(self: Self, comptime T: type, comptime name: []const u8, row: u32) [*]addrspace(space) T {
            comptime std.debug.assert(@sizeOf(T) == @sizeOf(f32));
            return @ptrCast(self.regEntry(name, row, 0));
        }

        /// A register holding 32-bit integers (indices), for token row `row`.
        pub inline fn regInts(self: Self, comptime name: []const u8, row: u32) [*]addrspace(space) u32 {
            return @ptrCast(self.regEntry(name, row, 0));
        }

        /// The state of the decode step.
        pub inline fn step(self: Self) *addrspace(space) abi.Step {
            return @ptrFromInt(self.ctx.step);
        }

        /// Device page table (`u32[max_slots][max_pages]`), non-null when `max_slots > 1`.
        pub inline fn pageTable(self: Self) [*]addrspace(space) const u32 {
            return @ptrFromInt(self.ctx.page_table);
        }

        /// Optional GPU MoE routing log (`u32[n_layer][max_rows][top_k]`), non-null when `elastic_vram == true`.
        pub inline fn moeLog(self: Self) [*]addrspace(space) u32 {
            return @ptrFromInt(self.ctx.moe_log);
        }

        /// Physical layer index of the visit (`abi.no_layer` if unlayered).
        pub inline fn layer(self: Self) u32 {
            return self.visit.layer;
        }

        /// Loop pass of the visit.
        pub inline fn pass(self: Self) u32 {
            return self.visit.pass;
        }
    };
}

test "symbolPrefix normalizes non-alphanumeric model name characters" {
    try std.testing.expectEqualStrings("my_model_2_mini", comptime symbolPrefix("my-model-2.mini"));
    try std.testing.expectEqualStrings("toy_v1_0", comptime symbolPrefix("toy/v1:0"));
}

test "Layout aligns registers, overlays non-zero alias groups, and populates visit tables" {
    const dummy_block = struct {
        /// Synthetic block kind for layout unit testing.
        pub const kind = "test.Dummy";
        /// Single weight tensor per layer.
        pub const tensors: []const model.desc.TensorSlot = &.{
            .{ .field = "w", .name = "blk.{l}.w.weight", .shape = &.{ 32, 32 }, .accept = &.{.f32} },
        };
        /// Single recurrent state buffer per visit.
        pub const state: []const model.desc.StateSlot = &.{
            .{ .field = "s", .kind = .{ .recurrent = .{ .elems = 64, .per_slot_elems = 64 } } },
        };
        /// Input register read.
        pub const reads: []const []const u8 = &.{"x"};
        /// Output register written.
        pub const writes: []const []const u8 = &.{"x"};
        /// Minimal single-op phase list.
        pub const ops: []const model.desc.Phase = &.{
            .{
                .name = "noop",
                .lanes = 32,
                .items = itemsOne,
                .run = noopBody,
            },
        };
        fn itemsOne(_: u32) u32 {
            return 1;
        }
        fn noopBody(_: anytype, _: anytype, _: u32) void {
            // Deliberately empty no-op test phase.
        }
    };

    const make_layer = struct {
        fn make(_: u32, _: u32) model.desc.Block {
            return .of(dummy_block);
        }
    }.make;

    const test_desc: model.Desc = .{
        .name = "test-model-1",
        .arch = "test_arch",
        .registers = &.{
            .{ .name = "x", .width = 32, .input = true, .alias_group = 0 },
            .{ .name = "tmp_a", .width = 64, .alias_group = 1 },
            .{ .name = "tmp_b", .width = 128, .alias_group = 2 },
        },
        .program = &.{
            .{ .layers = .{ .from = 0, .end = 2, .make = make_layer } },
        },
    };
    const test_profile: model.Profile = .{
        .arch = "test_arch",
        .file = "test.gguf",
        .header_sha256 = "0000000000000000000000000000000000000000000000000000000000000000",
        .data_offset = 0,
        .tensors = &.{
            .{ .name = "blk.0.w.weight", .format = .f32, .shape = &.{ 32, 32 }, .offset = 0, .bytes = 32 * 32 * 4 },
            .{ .name = "blk.1.w.weight", .format = .f32, .shape = &.{ 32, 32 }, .offset = 32 * 32 * 4, .bytes = 32 * 32 * 4 },
        },
    };

    const bound = comptime model.resolve.resolve(test_desc, test_profile, .{});
    const L = Layout(bound, .{ .max_ctx = 16, .max_rows = 4 });

    // Persistent register `x` sits at offset 0; alias_group 1 and 2 share the exact same base offset!
    const rx = comptime L.register("x");
    const ra = comptime L.register("tmp_a");
    const rb = comptime L.register("tmp_b");
    try std.testing.expectEqual(@as(u64, 0), rx.offset);
    try std.testing.expectEqual(@as(u64, 0), ra.offset % buffer_align);
    try std.testing.expectEqual(ra.offset, rb.offset);
    try std.testing.expect(ra.offset >= rx.row_bytes * 4);
    try std.testing.expectEqual(
        std.mem.alignForward(u64, rb.offset + rb.row_bytes * 4, buffer_align),
        L.registers_bytes,
    );

    // State offsets are 256B-aligned and distinct across the 2 visits.
    try std.testing.expectEqual(@as(usize, 2), L.visit_count);
    try std.testing.expect(L.state_bytes >= 2 * buffer_align);
    try std.testing.expectEqual(@as(u64, 0), L.state_bytes % buffer_align);

    // Populate visit table in heap memory allocated with std.testing.allocator (leak-checked).
    const gpa = std.testing.allocator;
    const visits = try gpa.create([L.visit_count]L.Visit);
    defer gpa.destroy(visits);
    const weights_base: u64 = 0x10000;
    const state_base: u64 = 0x20000;
    L.fill(visits, weights_base, state_base);

    try std.testing.expectEqual(@as(u32, 0), visits[0].layer);
    try std.testing.expectEqual(@as(u32, 1), visits[1].layer);
    try std.testing.expect(visits[1].tensors[0] > visits[0].tensors[0]);
    try std.testing.expect(visits[1].state[0] > visits[0].state[0]);
    try std.testing.expectEqual(@as(u64, 0), (visits[0].state[0] - state_base) % buffer_align);
    try std.testing.expectEqual(@as(u64, 0), (visits[1].state[0] - state_base) % buffer_align);
}
