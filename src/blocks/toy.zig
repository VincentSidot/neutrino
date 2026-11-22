//! A toy model family with real kernels. It exists to prove the machinery that
//! turns one description into unfused kernels, fused kernels and a megakernel
//! (roadmap step 1), and to measure launch and barrier costs. Its arithmetic is
//! meaningless but exercises what real blocks need: a matrix read by many
//! threads, a reduction whose order must not depend on the grid, element-wise
//! chains, state carried between tokens, a loop with pass-dependent code.
//!
//! Numerical rule shown here and required of every block: all multiply-adds
//! are explicit `@mulAdd`, and every sum has an order fixed by the data layout.
//! Then all levels, on any grid, and the CPU twin give the same bits.

const model = @import("model");
const desc = model.desc;

/// Dimensions of a toy model.
pub const Dims = struct {
    /// Width of the stream. A multiple of `chunk`.
    width: u32,
    vocab: u32,
    /// Past outputs kept by each layer visit.
    lags: u32,
};

/// Elements per partial sum of the norm. Fixed by the data layout, not by the
/// grid: this is what keeps the reduction order independent of the plan.
pub const chunk = 32;

const float32: []const @import("quant").Format = &.{.f32};

/// `cur = table[pos % vocab]`.
pub fn Embed(comptime dims: Dims) type {
    return struct {
        /// Block kind, for messages.
        pub const kind = "toy.Embed";
        /// Weights.
        pub const tensors: []const desc.TensorSlot = &.{
            .{ .field = "table", .name = "embd.weight", .shape = &.{ dims.width, dims.vocab }, .accept = float32, .traffic = .{ .outer = 1 } },
        };
        /// Registers written.
        pub const writes: []const []const u8 = &.{"cur"};
        /// Level 0.
        pub const ops: []const desc.Phase = &.{
            .{ .name = "lookup", .lanes = 64, .items = perElement, .run = lookup },
        };

        fn perElement(rows: u32) u32 {
            return rows * dims.width;
        }

        fn lookup(x: anytype, b: anytype) void {
            const table = b.tensor("table");
            const step = b.step();
            var work = x.each(perElement(step.rows));
            while (work.next()) |item| {
                const row = item / dims.width;
                const col = item % dims.width;
                const token = (step.pos + row) % dims.vocab;
                b.reg("cur", row)[col] = table[token * dims.width + col];
            }
        }
    };
}

/// `y = mat . cur`, RMS-normalise, add bias (and a controlled share of the
/// previous pass), add the mean of the last `lags` outputs, remember the output.
pub fn Layer(comptime dims: Dims, comptime control: bool) type {
    if (dims.width % chunk != 0) @compileError("toy width must be a multiple of the norm chunk");
    const width = dims.width;
    const chunks = width / chunk;

    return struct {
        /// Block kind, for messages.
        pub const kind = "toy.Layer";
        /// Weights of the physical layer.
        pub const tensors: []const desc.TensorSlot = base ++ (if (control) ctrl else none);
        /// Per-visit state: a ring of the last outputs, indexed by position.
        pub const state: []const desc.StateSlot = &.{
            .{ .field = "ring", .kind = .{ .shift = .{ .lags = dims.lags, .channels = width } } },
        };
        /// Registers read before being written.
        pub const reads: []const []const u8 = if (control) &.{ "cur", "bank" } else &.{"cur"};
        /// Registers written.
        pub const writes: []const []const u8 = &.{ "cur", "proj", "partials", "scale" };

        /// Level 0: one phase per operation, every intermediate in a register.
        pub const ops: []const desc.Phase = &.{
            .{ .name = "gemv", .lanes = 64, .items = perElement, .run = gemv },
            .{ .name = "sumsq_partial", .lanes = 32, .items = perChunk, .run = sumsqPartial },
            .{ .name = "sumsq_final", .lanes = 32, .items = perRow, .run = sumsqFinal },
            .{ .name = "normalise", .lanes = 64, .items = perElement, .run = normalise },
            .{ .name = "ring_mix", .lanes = 64, .items = perElement, .run = ringMix },
            .{ .name = "ring_write", .lanes = 64, .items = perElement, .run = ringWrite },
        };
        /// Level 1 and 2: the same arithmetic in two phases. The boundary
        /// between them is the only grid-wide dependency: the norm needs every
        /// row of the product.
        pub const phases: []const desc.Phase = &.{
            .{ .name = "gemv+sumsq_partial", .lanes = 32, .items = perChunk, .run = gemvPartial },
            .{ .name = "sumsq_final+normalise+ring_mix+ring_write", .lanes = 64, .items = perElement, .run = finish },
        };

        const none: []const desc.TensorSlot = &.{};
        const base: []const desc.TensorSlot = &.{
            .{ .field = "mat", .name = "blk.{l}.mat.weight", .shape = &.{ width, width }, .accept = float32 },
            .{ .field = "bias", .name = "blk.{l}.bias.weight", .shape = &.{width}, .accept = float32 },
        };
        const ctrl: []const desc.TensorSlot = &.{
            .{ .field = "ctrl", .name = "blk.{l}.ctrl.weight", .shape = &.{width}, .accept = float32 },
        };

        // ---- arithmetic shared by both levels -----------------------------

        inline fn dot(mat: anytype, cur: anytype, out_row: u32) f32 {
            var acc: f32 = 0;
            for (0..width) |col| acc = @mulAdd(f32, mat[out_row * width + col], cur[col], acc);
            return acc;
        }

        inline fn scaleOf(partials: anytype) f32 {
            var sum: f32 = 0;
            for (0..chunks) |idx| sum += partials[idx];
            return 1.0 / @sqrt(sum / @as(f32, @floatFromInt(width)) + 1e-6);
        }

        inline fn normalised(b: anytype, row: u32, col: u32, scale: f32) f32 {
            var value = @mulAdd(f32, b.reg("proj", row)[col], scale, b.tensor("bias")[col]);
            if (control) value = @mulAdd(f32, b.tensor("ctrl")[col], b.reg("bank", row)[col], value);
            return value;
        }

        inline fn ringMean(ring: anytype, col: u32) f32 {
            var sum: f32 = 0;
            for (0..dims.lags) |lag| sum += ring[lag * width + col];
            return sum * (1.0 / @as(f32, @floatFromInt(dims.lags)));
        }

        fn perElement(rows: u32) u32 {
            return rows * width;
        }

        fn perChunk(rows: u32) u32 {
            return rows * chunks;
        }

        fn perRow(rows: u32) u32 {
            return rows;
        }

        // ---- level 0 -------------------------------------------------------

        fn gemv(x: anytype, b: anytype) void {
            var work = x.each(perElement(b.step().rows));
            while (work.next()) |item| {
                const row = item / width;
                b.reg("proj", row)[item % width] = dot(b.tensor("mat"), b.reg("cur", row), item % width);
            }
        }

        fn sumsqPartial(x: anytype, b: anytype) void {
            var work = x.each(perChunk(b.step().rows));
            while (work.next()) |item| {
                const row = item / chunks;
                const proj = b.reg("proj", row) + (item % chunks) * chunk;
                var acc: f32 = 0;
                for (0..chunk) |idx| acc = @mulAdd(f32, proj[idx], proj[idx], acc);
                b.reg("partials", row)[item % chunks] = acc;
            }
        }

        fn sumsqFinal(x: anytype, b: anytype) void {
            var work = x.each(perRow(b.step().rows));
            while (work.next()) |row| b.reg("scale", row)[0] = scaleOf(b.reg("partials", row));
        }

        fn normalise(x: anytype, b: anytype) void {
            var work = x.each(perElement(b.step().rows));
            while (work.next()) |item| {
                const row = item / width;
                b.reg("cur", row)[item % width] = normalised(b, row, item % width, b.reg("scale", row)[0]);
            }
        }

        fn ringMix(x: anytype, b: anytype) void {
            var work = x.each(perElement(b.step().rows));
            while (work.next()) |item| {
                b.reg("cur", item / width)[item % width] += ringMean(b.state("ring"), item % width);
            }
        }

        fn ringWrite(x: anytype, b: anytype) void {
            const step = b.step();
            var work = x.each(perElement(step.rows));
            while (work.next()) |item| {
                const row = item / width;
                const slot = (step.pos + row) % dims.lags;
                b.state("ring")[slot * width + item % width] = b.reg("cur", row)[item % width];
            }
        }

        // ---- level 1 -------------------------------------------------------

        /// One item per norm chunk: its `chunk` rows of the product and their
        /// partial sum of squares, without the product going through memory
        /// twice.
        fn gemvPartial(x: anytype, b: anytype) void {
            var work = x.each(perChunk(b.step().rows));
            while (work.next()) |item| {
                const row = item / chunks;
                const first = (item % chunks) * chunk;
                var acc: f32 = 0;
                for (0..chunk) |idx| {
                    const value = dot(b.tensor("mat"), b.reg("cur", row), first + @as(u32, @intCast(idx)));
                    b.reg("proj", row)[first + idx] = value;
                    acc = @mulAdd(f32, value, value, acc);
                }
                b.reg("partials", row)[item % chunks] = acc;
            }
        }

        /// Everything after the norm's reduction is element-wise, so it is one
        /// phase and the value stays in a register until its two stores.
        fn finish(x: anytype, b: anytype) void {
            const step = b.step();
            var work = x.each(perElement(step.rows));
            while (work.next()) |item| {
                const row = item / width;
                const col = item % width;
                const ring = b.state("ring");
                const value = normalised(b, row, col, scaleOf(b.reg("partials", row))) + ringMean(ring, col);
                b.reg("cur", row)[col] = value;
                ring[((step.pos + row) % dims.lags) * width + col] = value;
            }
        }
    };
}

/// Start of a loop pass: the first pass banks the stream, later passes average
/// it with the bank and bank the stream they received.
pub fn Boundary(comptime dims: Dims, comptime pass: u32) type {
    return struct {
        /// Block kind, for messages.
        pub const kind = "toy.Boundary";
        /// Registers read before being written.
        pub const reads: []const []const u8 = if (pass == 0) &.{"cur"} else &.{ "cur", "bank" };
        /// Registers written.
        pub const writes: []const []const u8 = if (pass == 0) &.{"bank"} else &.{ "bank", "cur" };
        /// Level 0.
        pub const ops: []const desc.Phase = &.{
            .{ .name = "exchange", .lanes = 64, .items = perElement, .run = exchange },
        };

        fn perElement(rows: u32) u32 {
            return rows * dims.width;
        }

        fn exchange(x: anytype, b: anytype) void {
            var work = x.each(perElement(b.step().rows));
            while (work.next()) |item| {
                const cur = &b.reg("cur", item / dims.width)[item % dims.width];
                const bank = &b.reg("bank", item / dims.width)[item % dims.width];
                const received = cur.*;
                if (pass != 0) cur.* = 0.5 * (received + bank.*);
                bank.* = received;
            }
        }
    };
}

/// `logits = out . cur`.
pub fn Head(comptime dims: Dims) type {
    return struct {
        /// Block kind, for messages.
        pub const kind = "toy.Head";
        /// Weights.
        pub const tensors: []const desc.TensorSlot = &.{
            .{ .field = "table", .name = "output.weight", .shape = &.{ dims.width, dims.vocab }, .accept = float32 },
        };
        /// Registers read before being written.
        pub const reads: []const []const u8 = &.{"cur"};
        /// Registers written.
        pub const writes: []const []const u8 = &.{"logits"};
        /// Level 0.
        pub const ops: []const desc.Phase = &.{
            .{ .name = "project", .lanes = 32, .items = perLogit, .run = project },
        };

        fn perLogit(rows: u32) u32 {
            return rows * dims.vocab;
        }

        fn project(x: anytype, b: anytype) void {
            const table = b.tensor("table");
            var work = x.each(perLogit(b.step().rows));
            while (work.next()) |item| {
                const row = item / dims.vocab;
                const cur = b.reg("cur", row);
                var acc: f32 = 0;
                for (0..dims.width) |col| acc = @mulAdd(f32, table[(item % dims.vocab) * dims.width + col], cur[col], acc);
                b.reg("logits", row)[item % dims.vocab] = acc;
            }
        }
    };
}
