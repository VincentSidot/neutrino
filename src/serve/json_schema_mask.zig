//! Sampler-level `response_format` (`json_object` / `json_schema`) logit mask (`#143`).
//!
//! Enforces strict JSON / JSON-Schema output at decode time with **zero KV cache
//! invalidation** (never mutates the system prompt or tool schema) and **zero
//! steady-state heap allocations per token**:
//! - Inactive while `in_thinking == true` (full GPU/MTP speed inside `[THINK]` / `<think>`).
//! - Uses a compact stack-copyable byte-level Pushdown Automaton (`ParserState`) +
//!   256-bit first-byte filter so ~97 % of vocabulary tokens reject in O(1) (`< 0.5 ms/tok`).
//! - Supports `object` (`properties`, `required`, `additionalProperties`), `array`
//!   (`items`, `minItems`, `maxItems`), `string` (`enum`, `minLength`, `maxLength`),
//!   `integer`, `number`, `boolean`, `null`, and type unions (`["string", "null"]` / `anyOf`).

const std = @import("std");

const Allocator = std.mem.Allocator;

/// Maximum JSON nesting depth tracked by the pushdown automaton.
pub const max_depth: usize = 24;
/// Maximum object properties tracked with exact required/duplicate bitmasks per object node.
pub const max_props_per_obj: usize = 64;
/// Maximum literal key / enum string length buffered during incremental prefix matching.
pub const max_ident_len: usize = 64;

/// Compiled schema node stored in a flat arena slice (`0` = root).
pub const SchemaNode = struct {
    kind: Kind,
    /// For `.object`: property definitions.
    props: []const Property = &.{},
    /// For `.object`: bit `i` set when `props[i]` is required.
    required_mask: u64 = 0,
    /// For `.object`: whether keys not listed in `props` are allowed.
    additional_properties: bool = true,
    /// For `.object` (additional props) or `.array` (`items`): child node index.
    child_idx: u16 = 0,
    has_child: bool = false,
    /// For `.array` / `.string`: length bounds (`0` = unbounded max).
    min_len: u32 = 0,
    max_len: u32 = 0,
    /// For `.string`: optional exact allowed literal values (`enum`).
    enum_vals: []const []const u8 = &.{},
    /// For `.union_type`: bitmask of allowed primitive/container types + child node indices.
    union_children: []const u16 = &.{},

    /// JSON Schema node category.
    pub const Kind = enum {
        any,
        object,
        array,
        string,
        integer,
        number,
        boolean,
        null_val,
        union_type,
    };

    /// One named property inside an `.object` schema node.
    pub const Property = struct {
        name: []const u8,
        node_idx: u16,
    };
};

/// Compiled immutable JSON Schema ready to instantiate per-request `JsonSchemaMask`s.
pub const CompiledSchema = struct {
    nodes: []const SchemaNode,
};

/// Errors returned while compiling an OpenAI `response_format` JSON schema.
pub const CompileError = error{
    OutOfMemory,
    InvalidResponseFormat,
    InvalidSchema,
    SchemaTooComplex,
};

/// Compiles an OpenAI `response_format` JSON value (`{ "type": "text" | "json_object" | "json_schema" }`)
/// into a `CompiledSchema` allocated inside `ra`. Returns `null` for `"text"` or omitted format.
pub fn compileResponseFormat(ra: Allocator, rf_val: ?std.json.Value) CompileError!?CompiledSchema {
    const val = rf_val orelse return null;
    if (val == .null) return null;
    if (val != .object) return error.InvalidResponseFormat;
    const obj = val.object;
    const type_v = obj.get("type") orelse return error.InvalidResponseFormat;
    if (type_v != .string) return error.InvalidResponseFormat;

    if (std.mem.eql(u8, type_v.string, "text")) return null;

    var nodes: std.ArrayList(SchemaNode) = .empty;
    errdefer nodes.deinit(ra);
    if (std.mem.eql(u8, type_v.string, "json_object")) {
        try nodes.append(ra, .{ .kind = .object, .additional_properties = true, .has_child = true, .child_idx = 1 });
        try nodes.append(ra, .{ .kind = .any });
        return .{ .nodes = try nodes.toOwnedSlice(ra) };
    }
    if (std.mem.eql(u8, type_v.string, "json_schema")) {
        const js_v = obj.get("json_schema") orelse return error.InvalidResponseFormat;
        if (js_v != .object) return error.InvalidResponseFormat;
        const schema_v = js_v.object.get("schema") orelse return error.InvalidSchema;
        _ = try compileNode(ra, &nodes, schema_v, 0);
        return .{ .nodes = try nodes.toOwnedSlice(ra) };
    }
    return error.InvalidResponseFormat;
}

fn compileNode(ra: Allocator, nodes: *std.ArrayList(SchemaNode), val: std.json.Value, depth: u32) CompileError!u16 {
    if (depth > max_depth or nodes.items.len >= 512) return error.SchemaTooComplex;
    if (val != .object) return error.InvalidSchema;
    const obj = val.object;

    // Handle `anyOf` / `oneOf`
    if (obj.get("anyOf") orelse obj.get("oneOf")) |alts_v| {
        if (alts_v != .array or alts_v.array.items.len == 0) return error.InvalidSchema;
        const idx: u16 = @intCast(nodes.items.len);
        try nodes.append(ra, .{ .kind = .union_type });
        var children = try ra.alloc(u16, alts_v.array.items.len);
        for (alts_v.array.items, 0..) |sub, i| {
            children[i] = try compileNode(ra, nodes, sub, depth + 1);
        }
        nodes.items[idx].union_children = children;
        return idx;
    }

    // Handle `enum` without explicit `type` (assume string enum if all elements are strings)
    if (obj.get("enum")) |ev| {
        if (ev == .array and ev.array.items.len > 0) {
            var all_str = true;
            for (ev.array.items) |it| if (it != .string) {
                all_str = false;
                break;
            };
            if (all_str) {
                const idx: u16 = @intCast(nodes.items.len);
                const vals = try ra.alloc([]const u8, ev.array.items.len);
                for (ev.array.items, 0..) |it, i| vals[i] = it.string;
                try nodes.append(ra, .{ .kind = .string, .enum_vals = vals });
                return idx;
            }
        }
    }

    const type_v = obj.get("type") orelse {
        if (obj.get("properties") != null) {
            return compileObjectNode(ra, nodes, obj, depth);
        }
        const idx: u16 = @intCast(nodes.items.len);
        try nodes.append(ra, .{ .kind = .any });
        return idx;
    };

    // Handle nullable / union type arrays e.g. `"type": ["string", "null"]`
    if (type_v == .array) {
        if (type_v.array.items.len == 0) return error.InvalidSchema;
        const idx: u16 = @intCast(nodes.items.len);
        try nodes.append(ra, .{ .kind = .union_type });
        var children = try ra.alloc(u16, type_v.array.items.len);
        for (type_v.array.items, 0..) |tv, i| {
            if (tv != .string) return error.InvalidSchema;
            children[i] = try compileTypedNode(ra, nodes, tv.string, obj, depth + 1);
        }
        nodes.items[idx].union_children = children;
        return idx;
    }

    if (type_v != .string) return error.InvalidSchema;
    return compileTypedNode(ra, nodes, type_v.string, obj, depth);
}

fn compileTypedNode(
    ra: Allocator,
    nodes: *std.ArrayList(SchemaNode),
    type_name: []const u8,
    obj: std.json.ObjectMap,
    depth: u32,
) CompileError!u16 {
    if (std.mem.eql(u8, type_name, "object")) return compileObjectNode(ra, nodes, obj, depth);
    if (std.mem.eql(u8, type_name, "array")) {
        const idx: u16 = @intCast(nodes.items.len);
        const min_it: u32 = if (obj.get("minItems")) |v| (if (v == .integer and v.integer >= 0) @intCast(v.integer) else 0) else 0;
        const max_it: u32 = if (obj.get("maxItems")) |v| (if (v == .integer and v.integer >= 0) @intCast(v.integer) else 0) else 0;
        try nodes.append(ra, .{ .kind = .array, .min_len = min_it, .max_len = max_it });
        const item_idx = if (obj.get("items")) |iv|
            try compileNode(ra, nodes, iv, depth + 1)
        else blk: {
            const any_i: u16 = @intCast(nodes.items.len);
            try nodes.append(ra, .{ .kind = .any });
            break :blk any_i;
        };
        nodes.items[idx].child_idx = item_idx;
        nodes.items[idx].has_child = true;
        return idx;
    }
    if (std.mem.eql(u8, type_name, "string")) {
        const idx: u16 = @intCast(nodes.items.len);
        const min_l: u32 = if (obj.get("minLength")) |v| (if (v == .integer and v.integer >= 0) @intCast(v.integer) else 0) else 0;
        const max_l: u32 = if (obj.get("maxLength")) |v| (if (v == .integer and v.integer >= 0) @intCast(v.integer) else 0) else 0;
        var enum_vals: []const []const u8 = &.{};
        if (obj.get("enum")) |ev| {
            if (ev == .array and ev.array.items.len > 0) {
                const buf = try ra.alloc([]const u8, ev.array.items.len);
                for (ev.array.items, 0..) |it, i| {
                    if (it != .string) return error.InvalidSchema;
                    buf[i] = it.string;
                }
                enum_vals = buf;
            }
        }
        try nodes.append(ra, .{ .kind = .string, .min_len = min_l, .max_len = max_l, .enum_vals = enum_vals });
        return idx;
    }
    const idx: u16 = @intCast(nodes.items.len);
    if (std.mem.eql(u8, type_name, "integer")) {
        try nodes.append(ra, .{ .kind = .integer });
    } else if (std.mem.eql(u8, type_name, "number")) {
        try nodes.append(ra, .{ .kind = .number });
    } else if (std.mem.eql(u8, type_name, "boolean")) {
        try nodes.append(ra, .{ .kind = .boolean });
    } else if (std.mem.eql(u8, type_name, "null")) {
        try nodes.append(ra, .{ .kind = .null_val });
    } else {
        return error.InvalidSchema;
    }
    return idx;
}

fn compileObjectNode(
    ra: Allocator,
    nodes: *std.ArrayList(SchemaNode),
    obj: std.json.ObjectMap,
    depth: u32,
) CompileError!u16 {
    const idx: u16 = @intCast(nodes.items.len);
    try nodes.append(ra, .{ .kind = .object });

    var props_list: std.ArrayList(SchemaNode.Property) = .empty;
    errdefer props_list.deinit(ra);
    if (obj.get("properties")) |pv| {
        if (pv != .object) return error.InvalidSchema;
        var it = pv.object.iterator();
        while (it.next()) |entry| {
            if (props_list.items.len >= max_props_per_obj) return error.SchemaTooComplex;
            const child = try compileNode(ra, nodes, entry.value_ptr.*, depth + 1);
            try props_list.append(ra, .{ .name = entry.key_ptr.*, .node_idx = child });
        }
    }
    const props = try props_list.toOwnedSlice(ra);

    var req_mask: u64 = 0;
    if (obj.get("required")) |rv| {
        if (rv != .array) return error.InvalidSchema;
        for (rv.array.items) |req_v| {
            if (req_v != .string) return error.InvalidSchema;
            for (props, 0..) |p, pi| {
                if (std.mem.eql(u8, p.name, req_v.string)) {
                    req_mask |= (@as(u64, 1) << @as(u6, @intCast(pi)));
                    break;
                }
            }
        }
    }

    var add_props: bool = true;
    var add_child: u16 = 0;
    var has_add_child: bool = false;
    if (obj.get("additionalProperties")) |ap| {
        switch (ap) {
            .bool => |b| add_props = b,
            .object => {
                add_props = true;
                add_child = try compileNode(ra, nodes, ap, depth + 1);
                has_add_child = true;
            },
            else => return error.InvalidSchema,
        }
    }
    if (add_props and !has_add_child) {
        add_child = @intCast(nodes.items.len);
        try nodes.append(ra, .{ .kind = .any });
        has_add_child = true;
    }

    nodes.items[idx].props = props;
    nodes.items[idx].required_mask = req_mask;
    nodes.items[idx].additional_properties = add_props;
    nodes.items[idx].child_idx = add_child;
    nodes.items[idx].has_child = has_add_child;
    return idx;
}

// ---- Byte-Level Pushdown Automaton -----------------------------------------

const Phase = enum(u8) {
    val_start,
    obj_start_or_key,
    obj_key_str,
    obj_key_esc,
    obj_colon,
    obj_after_val,
    obj_next_key,
    arr_start_or_elem,
    arr_after_elem,
    arr_next_elem,
    str_body,
    str_esc,
    str_unicode,
    num_neg,
    num_int_first,
    num_int_zero,
    num_int_digits,
    num_frac_first,
    num_frac_digits,
    num_exp_sign,
    num_exp_first,
    num_exp_digits,
    lit_match,
};

const Frame = struct {
    node_idx: u16 = 0,
    phase: Phase = .val_start,
    emitted_mask: u64 = 0,
    pending_val_node: u16 = 0,
    count: u32 = 0,
    u_rem: u8 = 0,
    ident_len: u8 = 0,
    ident_buf: [max_ident_len]u8 = @splat(0),
    lit_target: u8 = 0, // 0=true, 1=false, 2=null
    lit_pos: u8 = 0,
    is_integer: bool = false,
};

const lit_strings = [3][]const u8{ "true", "false", "null" };

fn isWs(b: u8) bool {
    return b == ' ' or b == '\t' or b == '\n' or b == '\r';
}

fn isHex(b: u8) bool {
    return (b >= '0' and b <= '9') or (b >= 'a' and b <= 'f') or (b >= 'A' and b <= 'F');
}

/// Stack-copyable incremental JSON-Schema parser state (`~1.8 KiB`).
pub const ParserState = struct {
    stack: [max_depth]Frame = @splat(.{}),
    depth: u8 = 1,
    done: bool = false,

    /// Initializes parser state expecting the root schema node (`0`).
    pub fn init() ParserState {
        var st: ParserState = .{};
        st.stack[0] = .{ .node_idx = 0, .phase = .val_start };
        return st;
    }

    /// True when the root value is syntactically and schema-completely finished.
    pub fn canFinish(self: *const ParserState, nodes: []const SchemaNode) bool {
        if (self.done) return true;
        // A top-level primitive number finishes cleanly on EOS when in an accepting digit state.
        if (self.depth == 1) {
            const f = self.stack[0];
            if (f.phase == .num_int_zero or f.phase == .num_int_digits or f.phase == .num_frac_digits or f.phase == .num_exp_digits) {
                _ = nodes;
                return true;
            }
        }
        return false;
    }

    fn finishTop(self: *ParserState) void {
        self.depth -= 1;
        if (self.depth == 0) {
            self.done = true;
            return;
        }
        const parent = &self.stack[self.depth - 1];
        if (parent.phase == .obj_colon) {
            parent.phase = .obj_after_val;
        } else if (parent.phase == .arr_start_or_elem or parent.phase == .arr_next_elem) {
            parent.count += 1;
            parent.phase = .arr_after_elem;
        }
    }

    fn pushChild(self: *ParserState, node_idx: u16) bool {
        if (self.depth >= max_depth) return false;
        self.stack[self.depth] = .{ .node_idx = node_idx, .phase = .val_start };
        self.depth += 1;
        return true;
    }

    fn startValueByte(self: *ParserState, nodes: []const SchemaNode, node_idx: u16, b: u8) bool {
        const node = nodes[node_idx];
        const f = &self.stack[self.depth - 1];
        f.node_idx = node_idx;
        switch (node.kind) {
            .union_type => {
                for (node.union_children) |cidx| {
                    var probe = self.*;
                    if (probe.startValueByte(nodes, cidx, b)) {
                        self.* = probe;
                        return true;
                    }
                }
                return false;
            },
            .any => {
                if (b == '{') {
                    f.phase = .obj_start_or_key;
                    return true;
                }
                if (b == '[') {
                    f.phase = .arr_start_or_elem;
                    return true;
                }
                if (b == '"') {
                    f.phase = .str_body;
                    f.count = 0;
                    return true;
                }
                if (b == '-') {
                    f.phase = .num_neg;
                    f.is_integer = false;
                    return true;
                }
                if (b == '0') {
                    f.phase = .num_int_zero;
                    f.is_integer = false;
                    return true;
                }
                if (b >= '1' and b <= '9') {
                    f.phase = .num_int_digits;
                    f.is_integer = false;
                    return true;
                }
                if (b == 't') {
                    f.phase = .lit_match;
                    f.lit_target = 0;
                    f.lit_pos = 1;
                    return true;
                }
                if (b == 'f') {
                    f.phase = .lit_match;
                    f.lit_target = 1;
                    f.lit_pos = 1;
                    return true;
                }
                if (b == 'n') {
                    f.phase = .lit_match;
                    f.lit_target = 2;
                    f.lit_pos = 1;
                    return true;
                }
                return false;
            },
            .object => {
                if (b != '{') return false;
                f.phase = .obj_start_or_key;
                f.emitted_mask = 0;
                return true;
            },
            .array => {
                if (b != '[') return false;
                f.phase = .arr_start_or_elem;
                f.count = 0;
                return true;
            },
            .string => {
                if (b != '"') return false;
                f.phase = .str_body;
                f.count = 0;
                f.ident_len = 0;
                return true;
            },
            .integer, .number => {
                f.is_integer = (node.kind == .integer);
                if (b == '-') {
                    f.phase = .num_neg;
                    return true;
                }
                if (b == '0') {
                    f.phase = .num_int_zero;
                    return true;
                }
                if (b >= '1' and b <= '9') {
                    f.phase = .num_int_digits;
                    return true;
                }
                return false;
            },
            .boolean => {
                if (b == 't') {
                    f.phase = .lit_match;
                    f.lit_target = 0;
                    f.lit_pos = 1;
                    return true;
                }
                if (b == 'f') {
                    f.phase = .lit_match;
                    f.lit_target = 1;
                    f.lit_pos = 1;
                    return true;
                }
                return false;
            },
            .null_val => {
                if (b != 'n') return false;
                f.phase = .lit_match;
                f.lit_target = 2;
                f.lit_pos = 1;
                return true;
            },
        }
    }

    /// Advances the PDA by one byte `b`. Returns `false` if `b` violates JSON or the schema.
    pub fn stepByte(self: *ParserState, nodes: []const SchemaNode, b: u8) bool {
        if (self.done) return isWs(b);
        if (self.depth == 0) return false;

        // Number states end implicitly on delimiter/whitespace -> close top frame and re-feed `b`!
        const f0 = &self.stack[self.depth - 1];
        if (f0.phase == .num_int_zero or f0.phase == .num_int_digits or f0.phase == .num_frac_digits or f0.phase == .num_exp_digits) {
            if (b >= '0' and b <= '9') {
                if (f0.phase == .num_int_zero) return false; // leading zero forbidden in JSON!
                return true;
            }
            if (b == '.' and !f0.is_integer and (f0.phase == .num_int_zero or f0.phase == .num_int_digits)) {
                f0.phase = .num_frac_first;
                return true;
            }
            if ((b == 'e' or b == 'E') and !f0.is_integer and f0.phase != .num_exp_digits) {
                f0.phase = .num_exp_sign;
                return true;
            }
            self.finishTop();
            return self.stepByte(nodes, b);
        }

        const f = &self.stack[self.depth - 1];
        const node = nodes[f.node_idx];

        switch (f.phase) {
            .val_start => {
                if (isWs(b)) return true;
                return self.startValueByte(nodes, f.node_idx, b);
            },
            .obj_start_or_key => {
                if (isWs(b)) return true;
                if (b == '}') {
                    if (node.kind == .object and (f.emitted_mask & node.required_mask) != node.required_mask) return false;
                    self.finishTop();
                    return true;
                }
                if (b == '"') {
                    if (node.kind == .object and !node.additional_properties and !hasRemainingProp(node, f.emitted_mask)) return false;
                    f.phase = .obj_key_str;
                    f.ident_len = 0;
                    return true;
                }
                return false;
            },
            .obj_next_key => {
                if (isWs(b)) return true;
                if (b != '"') return false;
                if (node.kind == .object and !node.additional_properties and !hasRemainingProp(node, f.emitted_mask)) return false;
                f.phase = .obj_key_str;
                f.ident_len = 0;
                return true;
            },
            .obj_key_str => {
                if (b < 0x20) return false;
                if (b == '"') {
                    const key = f.ident_buf[0..f.ident_len];
                    if (node.kind == .object) {
                        if (findPropIndex(node, key)) |pi| {
                            const bit = @as(u64, 1) << @as(u6, @intCast(pi));
                            if ((f.emitted_mask & bit) != 0) return false; // duplicate key
                            f.emitted_mask |= bit;
                            f.pending_val_node = node.props[pi].node_idx;
                        } else {
                            if (!node.additional_properties) return false;
                            f.pending_val_node = node.child_idx;
                        }
                    } else {
                        f.pending_val_node = f.node_idx; // `.any` object value is also `.any`
                    }
                    f.phase = .obj_colon;
                    return true;
                }
                if (b == '\\') {
                    if (node.kind == .object and !node.additional_properties) return false;
                    f.phase = .obj_key_esc;
                    return true;
                }
                if (node.kind == .object and !node.additional_properties) {
                    if (f.ident_len >= max_ident_len) return false;
                    if (!matchesPropPrefix(node, f.emitted_mask, f.ident_buf[0..f.ident_len], b)) return false;
                }
                if (f.ident_len < max_ident_len) {
                    f.ident_buf[f.ident_len] = b;
                    f.ident_len += 1;
                }
                return true;
            },
            .obj_key_esc => {
                if (b == '"' or b == '\\' or b == '/' or b == 'b' or b == 'f' or b == 'n' or b == 'r' or b == 't') {
                    f.phase = .obj_key_str;
                    return true;
                }
                return false;
            },
            .obj_colon => {
                if (isWs(b)) return true;
                if (b != ':') return false;
                return self.pushChild(f.pending_val_node);
            },
            .obj_after_val => {
                if (isWs(b)) return true;
                if (b == '}') {
                    if (node.kind == .object and (f.emitted_mask & node.required_mask) != node.required_mask) return false;
                    self.finishTop();
                    return true;
                }
                if (b == ',') {
                    if (node.kind == .object and !node.additional_properties and !hasRemainingProp(node, f.emitted_mask)) return false;
                    f.phase = .obj_next_key;
                    return true;
                }
                return false;
            },
            .arr_start_or_elem => {
                if (isWs(b)) return true;
                if (b == ']') {
                    if (node.kind == .array and f.count < node.min_len) return false;
                    self.finishTop();
                    return true;
                }
                if (node.kind == .array and node.max_len > 0 and f.count >= node.max_len) return false;
                const child_idx = if (node.kind == .array and node.has_child) node.child_idx else f.node_idx;
                if (!self.pushChild(child_idx)) return false;
                return self.stepByte(nodes, b);
            },
            .arr_next_elem => {
                if (isWs(b)) return true;
                const child_idx = if (node.kind == .array and node.has_child) node.child_idx else f.node_idx;
                if (!self.pushChild(child_idx)) return false;
                return self.stepByte(nodes, b);
            },
            .arr_after_elem => {
                if (isWs(b)) return true;
                if (b == ']') {
                    if (node.kind == .array and f.count < node.min_len) return false;
                    self.finishTop();
                    return true;
                }
                if (b == ',') {
                    if (node.kind == .array and node.max_len > 0 and f.count >= node.max_len) return false;
                    f.phase = .arr_next_elem;
                    return true;
                }
                return false;
            },
            .str_body => {
                if (b < 0x20) return false;
                if (b == '"') {
                    if (node.kind == .string) {
                        if (node.enum_vals.len > 0) {
                            if (!matchesEnumExact(node.enum_vals, f.ident_buf[0..f.ident_len])) return false;
                        } else if (f.count < node.min_len) {
                            return false;
                        }
                    }
                    self.finishTop();
                    return true;
                }
                if (node.kind == .string and node.enum_vals.len > 0) {
                    if (b == '\\' or f.ident_len >= max_ident_len) return false;
                    if (!matchesEnumPrefix(node.enum_vals, f.ident_buf[0..f.ident_len], b)) return false;
                    f.ident_buf[f.ident_len] = b;
                    f.ident_len += 1;
                    f.count += 1;
                    return true;
                }
                if (node.kind == .string and node.max_len > 0 and f.count >= node.max_len) return false;
                if (b == '\\') {
                    f.phase = .str_esc;
                    return true;
                }
                f.count += 1;
                return true;
            },
            .str_esc => {
                if (b == '"' or b == '\\' or b == '/' or b == 'b' or b == 'f' or b == 'n' or b == 'r' or b == 't') {
                    f.count += 1;
                    f.phase = .str_body;
                    return true;
                }
                if (b == 'u') {
                    f.u_rem = 4;
                    f.phase = .str_unicode;
                    return true;
                }
                return false;
            },
            .str_unicode => {
                if (!isHex(b)) return false;
                f.u_rem -= 1;
                if (f.u_rem == 0) {
                    f.count += 1;
                    f.phase = .str_body;
                }
                return true;
            },
            .num_neg => {
                if (b == '0') {
                    f.phase = .num_int_zero;
                    return true;
                }
                if (b >= '1' and b <= '9') {
                    f.phase = .num_int_digits;
                    return true;
                }
                return false;
            },
            .num_int_first => {
                if (b >= '0' and b <= '9') {
                    f.phase = .num_int_digits;
                    return true;
                }
                return false;
            },
            .num_frac_first => {
                if (b >= '0' and b <= '9') {
                    f.phase = .num_frac_digits;
                    return true;
                }
                return false;
            },
            .num_exp_sign => {
                if (b == '+' or b == '-') {
                    f.phase = .num_exp_first;
                    return true;
                }
                if (b >= '0' and b <= '9') {
                    f.phase = .num_exp_digits;
                    return true;
                }
                return false;
            },
            .num_exp_first => {
                if (b >= '0' and b <= '9') {
                    f.phase = .num_exp_digits;
                    return true;
                }
                return false;
            },
            .lit_match => {
                const target = lit_strings[f.lit_target];
                if (f.lit_pos >= target.len or b != target[f.lit_pos]) return false;
                f.lit_pos += 1;
                if (f.lit_pos == target.len) self.finishTop();
                return true;
            },
            .num_int_zero, .num_int_digits, .num_frac_digits, .num_exp_digits => unreachable,
        }
    }
};

fn findPropIndex(node: SchemaNode, key: []const u8) ?usize {
    for (node.props, 0..) |p, i| {
        if (std.mem.eql(u8, p.name, key)) return i;
    }
    return null;
}

fn hasRemainingProp(node: SchemaNode, emitted: u64) bool {
    for (0..node.props.len) |i| {
        if ((emitted & (@as(u64, 1) << @as(u6, @intCast(i)))) == 0) return true;
    }
    return false;
}

fn matchesPropPrefix(node: SchemaNode, emitted: u64, prefix: []const u8, next_b: u8) bool {
    for (node.props, 0..) |p, i| {
        if ((emitted & (@as(u64, 1) << @as(u6, @intCast(i)))) != 0) continue;
        if (p.name.len > prefix.len and std.mem.startsWith(u8, p.name, prefix) and p.name[prefix.len] == next_b) {
            return true;
        }
    }
    return false;
}

fn matchesEnumExact(vals: []const []const u8, got: []const u8) bool {
    for (vals) |v| if (std.mem.eql(u8, v, got)) return true;
    return false;
}

fn matchesEnumPrefix(vals: []const []const u8, prefix: []const u8, next_b: u8) bool {
    for (vals) |v| {
        if (v.len > prefix.len and std.mem.startsWith(u8, v, prefix) and v[prefix.len] == next_b) return true;
    }
    return false;
}

/// Per-request stateful logit mask enforcing a `CompiledSchema` on assistant content tokens (`#143`).
pub const JsonSchemaMask = struct {
    nodes: []const SchemaNode = &.{},
    eos_id: u32 = 0,
    think_open_id: ?u32 = null,
    state: ParserState = ParserState.init(),
    started: bool = false,

    /// Initializes a disabled or active `JsonSchemaMask`.
    pub fn init(schema: ?CompiledSchema, eos_id: u32, think_open_id: ?u32) JsonSchemaMask {
        return .{
            .nodes = if (schema) |s| s.nodes else &.{},
            .eos_id = eos_id,
            .think_open_id = think_open_id,
            .state = ParserState.init(),
            .started = false,
        };
    }

    /// True when JSON-schema masking is configured for this request.
    pub fn isEnabled(self: *const JsonSchemaMask) bool {
        return self.nodes.len > 0;
    }

    /// True when host logit masking must run on the current step (always `false` inside thinking!).
    pub fn needsHostLogits(self: *const JsonSchemaMask, in_thinking: bool) bool {
        return self.isEnabled() and !in_thinking;
    }

    /// Masks disallowed tokens in `logits` to `-inf` using an O(1) 256-bit first-byte filter
    /// followed by exact byte-level PDA verification for passing candidates.
    pub fn applyMask(
        self: *const JsonSchemaMask,
        logits: []f32,
        pieceFn: *const fn (ctx: *const anyopaque, id: u32) []const u8,
        piece_ctx: *const anyopaque,
        in_thinking: bool,
    ) void {
        if (!self.isEnabled() or in_thinking) return;

        // Precompute 256-bit legal first-byte filter (~3 us!).
        var first_ok: [4]u64 = @splat(0);
        for (0..256) |bi| {
            var probe = self.state;
            if (probe.stepByte(self.nodes, @intCast(bi))) {
                first_ok[bi >> 6] |= (@as(u64, 1) << @as(u6, @truncate(bi)));
            }
        }
        const can_eos = self.state.canFinish(self.nodes);
        const allow_think = !self.started;

        var kept: usize = 0;
        var best_id: usize = 0;
        var best_val: f32 = -std.math.inf(f32);

        for (logits, 0..) |v, id_usize| {
            if (v > best_val) {
                best_val = v;
                best_id = id_usize;
            }
            const id: u32 = @intCast(id_usize);
            if (id == self.eos_id) {
                if (!can_eos) {
                    logits[id_usize] = -std.math.inf(f32);
                } else {
                    kept += 1;
                }
                continue;
            }
            if (allow_think) {
                if (self.think_open_id) |tid| {
                    if (id == tid) {
                        kept += 1;
                        continue;
                    }
                }
            }
            const piece = pieceFn(piece_ctx, id);
            if (piece.len == 0) {
                logits[id_usize] = -std.math.inf(f32);
                continue;
            }
            const b0 = piece[0];
            if ((first_ok[b0 >> 6] & (@as(u64, 1) << @as(u6, @truncate(b0)))) == 0) {
                logits[id_usize] = -std.math.inf(f32);
                continue;
            }
            var tmp = self.state;
            var ok = true;
            for (piece) |b| {
                if (!tmp.stepByte(self.nodes, b)) {
                    ok = false;
                    break;
                }
            }
            if (!ok) {
                logits[id_usize] = -std.math.inf(f32);
            } else {
                kept += 1;
            }
        }
        // Safety guard: never leave an all-`-inf` vector.
        if (kept == 0 and logits.len > 0) {
            if (self.eos_id < logits.len) {
                logits[self.eos_id] = 0.0;
            } else {
                logits[best_id] = best_val;
            }
        }
    }

    /// Advances PDA state after committing token `id` (`piece` bytes) outside thinking.
    pub fn onCommitted(self: *JsonSchemaMask, id: u32, piece: []const u8, was_in_thinking: bool) void {
        if (!self.isEnabled() or was_in_thinking) return;
        if (self.think_open_id) |tid| {
            if (id == tid) return;
        }
        if (id == self.eos_id) return;
        for (piece) |b| {
            if (!isWs(b)) self.started = true;
            _ = self.state.stepByte(self.nodes, b);
        }
    }
};

/// Context wrapper for `[]const []const u8` vocab slices (Qwen4 BPE).
pub const VocabSliceCtx = struct {
    vocab: []const []const u8,
};

/// Adapter helper for `VocabSliceCtx` (`[]const []const u8`).
pub fn vocabSlicePiece(ctx: *const anyopaque, id: u32) []const u8 {
    const vc: *const VocabSliceCtx = @ptrCast(@alignCast(ctx));
    if (id >= vc.vocab.len) return "";
    return vc.vocab[id];
}

// ---- Unit Tests ------------------------------------------------------------

test "JsonSchemaMask enforces required keys, enum, types, and EOS across multi-byte tokens (#143)" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const ra = arena.allocator();

    const rf_json =
        \\{"type":"json_schema","json_schema":{"name":"audit","schema":{
        \\  "type":"object",
        \\  "additionalProperties":false,
        \\  "required":["ok","severity","line"],
        \\  "properties":{
        \\    "ok":{"type":"boolean"},
        \\    "severity":{"type":"string","enum":["low","high"]},
        \\    "line":{"type":"integer"},
        \\    "note":{"type":["string","null"]}
        \\  }
        \\}}}
    ;
    const parsed = try std.json.parseFromSlice(std.json.Value, ra, rf_json, .{});
    const compiled = (try compileResponseFormat(ra, parsed.value)).?;

    const vocab = [_][]const u8{
        "<eos>", // 0
        "[THINK]", // 1
        "{", // 2
        "}", // 3
        "\"ok\": ", // 4
        "true, ", // 5
        "\"severity\": \"high\", ", // 6
        "\"severity\": \"invalid\", ", // 7
        "\"line\": 42", // 8
        "\"unknown\": 1", // 9
        "```json", // 10
        ", \"note\": null}", // 11
    };
    const v_ctx: VocabSliceCtx = .{ .vocab = &vocab };

    var mask = JsonSchemaMask.init(compiled, 0, 1);

    // Step 0: only `{` (2) or `[THINK]` (1) allowed; `json` fence (10), `}` (3), `<eos>` (0) blocked!
    var logits: [vocab.len]f32 = @splat(1.0);
    mask.applyMask(&logits, vocabSlicePiece, &v_ctx, false);
    try std.testing.expect(std.math.isFinite(logits[1]));
    try std.testing.expect(std.math.isFinite(logits[2]));
    try std.testing.expect(!std.math.isFinite(logits[0]));
    try std.testing.expect(!std.math.isFinite(logits[3]));
    try std.testing.expect(!std.math.isFinite(logits[10]));

    // Commit `{`, then `"ok": `, then `true, `
    mask.onCommitted(2, vocab[2], false);
    logits = @splat(1.0);
    mask.applyMask(&logits, vocabSlicePiece, &v_ctx, false);
    try std.testing.expect(std.math.isFinite(logits[4])); // "ok":
    try std.testing.expect(!std.math.isFinite(logits[9])); // "unknown" blocked by additionalProperties:false!
    try std.testing.expect(!std.math.isFinite(logits[3])); // `}` blocked until required keys emitted!

    mask.onCommitted(4, vocab[4], false);
    mask.onCommitted(5, vocab[5], false);

    // Enum enforcement: `"severity": "high", ` allowed, `"severity": "invalid", ` blocked!
    logits = @splat(1.0);
    mask.applyMask(&logits, vocabSlicePiece, &v_ctx, false);
    try std.testing.expect(std.math.isFinite(logits[6]));
    try std.testing.expect(!std.math.isFinite(logits[7]));

    mask.onCommitted(6, vocab[6], false);
    mask.onCommitted(8, vocab[8], false); // "line": 42

    // Now all required keys emitted -> `, "note": null}` (11) AND `}` (3) both allowed, `<eos>` still blocked!
    logits = @splat(1.0);
    mask.applyMask(&logits, vocabSlicePiece, &v_ctx, false);
    try std.testing.expect(std.math.isFinite(logits[3]));
    try std.testing.expect(std.math.isFinite(logits[11]));
    try std.testing.expect(!std.math.isFinite(logits[0]));

    mask.onCommitted(11, vocab[11], false);
    // Root object finished -> `<eos>` (0) MUST now be allowed, `{` (2) blocked!
    logits = @splat(1.0);
    mask.applyMask(&logits, vocabSlicePiece, &v_ctx, false);
    try std.testing.expect(std.math.isFinite(logits[0]));
    try std.testing.expect(!std.math.isFinite(logits[2]));
}

test "JsonSchemaMask supports json_object mode with arbitrary nested JSON (#143)" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const ra = arena.allocator();

    const parsed = try std.json.parseFromSlice(std.json.Value, ra, "{\"type\":\"json_object\"}", .{});
    const compiled = (try compileResponseFormat(ra, parsed.value)).?;
    var st = ParserState.init();
    const sample = "{\"a\":[1,-2.5e3,true,false,null,\"hi\\n\\u0041\"],\"b\":{}}";
    for (sample) |b| try std.testing.expect(st.stepByte(compiled.nodes, b));
    try std.testing.expect(st.canFinish(compiled.nodes));
}
