//! Execution contexts of phase bodies on the device, and the grid barrier.
//! The host-side counterpart is `runtime.exec.Cpu`.

const runtime = @import("runtime");
const abi = runtime.abi;

/// Number of CTAs of the running grid (`%nctaid.x`); Zig has no builtin for it.
pub inline fn gridSize() u32 {
    return asm volatile ("mov.u32 %[ret], %nctaid.x;"
        : [ret] "=r" (-> u32),
    );
}

/// The cycle counter of the SM the calling thread runs on.
pub inline fn clock() u64 {
    return asm volatile ("mov.u64 %[ret], %clock64;"
        : [ret] "=l" (-> u64),
    );
}

/// Where thread 0 of a sequence kernel keeps the time stamps of its stages
/// until the last one is done (`runtime.abi.clock`): two per stage. In
/// shared memory, so that the stamps are not registers of every thread.
pub const stamps = struct {
    /// Start and end of each stage, in order.
    pub var buffer: [2 * abi.clock.max_stages]u64 align(16) addrspace(.shared) = undefined;
};

/// Barrier across the threads of one CTA.
pub inline fn blockBarrier() void {
    asm volatile ("bar.sync 0;" ::: .{ .memory = true });
}

/// Makes the calling thread's earlier global writes visible device-wide.
inline fn fence() void {
    asm volatile ("membar.gl;" ::: .{ .memory = true });
}

/// One butterfly step: the value of the lane whose index differs by `mask`.
inline fn shuffleXor(bits: u32, mask: u32) u32 {
    return asm volatile ("shfl.sync.bfly.b32 %[out], %[in], %[mask], 0x1f, 0xffffffff;"
        : [out] "=r" (-> u32),
        : [in] "r" (bits),
          [mask] "r" (mask),
    );
}

/// Sum over the calling lane's group of `width` lanes, in the butterfly order
/// of `quant.group.sum`. Every lane of the warp must call it.
pub inline fn groupSum(comptime width: u32, value: f32) f32 {
    var sum = value;
    comptime var step: u32 = 1;
    inline while (step < width) : (step *= 2) {
        const other: f32 = @bitCast(shuffleXor(@bitCast(sum), step));
        sum += other;
    }
    return sum;
}

/// What `runtime.exec.runOnDevice` needs from the device.
pub fn ops(comptime width: u32) runtime.exec.DeviceOps(width) {
    return .{ .barrier = blockBarrier, .groupSum = groupSum };
}

/// The same for a phase alone in its kernel, launched on a grid of its size:
/// one round.
pub fn opsOnOwnGrid(comptime width: u32) runtime.exec.DeviceOps(width) {
    return .{ .barrier = blockBarrier, .groupSum = groupSum, .one_round = true };
}

/// The same on a grid that is not the phase's own (the megakernel's): it
/// can hold CTAs with no item.
pub fn opsOnSharedGrid(comptime width: u32) runtime.exec.DeviceOps(width) {
    return .{ .barrier = blockBarrier, .groupSum = groupSum, .surplus = true };
}

/// Scratch memory of a phase: a static shared-memory array per size, so that
/// a kernel only reserves what its own phase asks for.
fn Scratch(comptime bytes: u32) type {
    return struct {
        var buffer: [bytes]u8 align(runtime.exec.scratch_align) addrspace(.shared) = undefined;
    };
}

/// This thread among those of the running one-dimensional grid, with the
/// scratch memory of a phase that asks for `scratch_bytes`.
pub inline fn current(comptime scratch_bytes: u32) runtime.exec.Thread {
    return .{
        .index = @workGroupId(0) * @workGroupSize(0) + @workItemId(0),
        .count = gridSize() * @workGroupSize(0),
        .lane = @workItemId(0),
        .lanes = @workGroupSize(0),
        // Never dereferenced when the phase has no scratch memory.
        .scratch = if (scratch_bytes == 0) @ptrFromInt(runtime.exec.scratch_align) else &Scratch(scratch_bytes).buffer,
    };
}

/// Set by a CTA's first thread when its barrier gives up; read by the others.
var gave_up: u32 addrspace(.shared) = 0;

/// Spins a waiting thread makes before declaring the grid stuck. A spin is one
/// uncached global load, measured at ~210 ns on the RTX 3090 (2026-11-22), so
/// this is a little under a second: far above any phase, short enough that a
/// stuck grid does not hold the card. A time-based limit would be better.
const spin_budget: u32 = 1 << 22;

/// Options of a grid barrier, for measuring what each part costs.
pub const GateOptions = struct {
    /// Fence each thread's writes before the barrier.
    fence: bool = true,
    /// Count arrivals in `Step.seq_arrivals` from `Step.seq_base` (a
    /// sequence kernel) instead of `Step.barrier` from a launch argument.
    sequence: bool = false,
};

/// Grid-wide barrier of a persistent kernel: every thread of every CTA calls
/// `pass` at the same points, and none returns from it before all have arrived.
///
/// Arrivals are counted in `Step.barrier`, which is never reset between
/// launches: each launch is told the count it starts from. All CTAs must be
/// resident at once, or the barrier never completes (and gives up).
pub fn Gate(comptime options: GateOptions) type {
    return struct {
        step: *addrspace(.global) abi.Step,
        base: u32,
        passed: u32 = 0,

        const Self = @This();

        /// To be called by every thread at kernel entry.
        pub inline fn init(step: *addrspace(.global) abi.Step, base: u32) Self {
            if (@workItemId(0) == 0) gave_up = 0;
            blockBarrier();
            return .{ .step = step, .base = base };
        }

        /// To be called by every thread of a sequence kernel when it is
        /// done: its first thread tells the next sequence kernel where the
        /// count stands. Nothing else of this launch reads that word.
        pub inline fn finish(self: *Self) void {
            if (!options.sequence) @compileError("only a sequence kernel keeps its base on the device");
            if (@workGroupId(0) == 0 and @workItemId(0) == 0) self.step.seq_base = self.base +% self.passed *% gridSize();
        }

        inline fn counter(self: *Self) *addrspace(.global) u32 {
            return if (options.sequence) &self.step.seq_arrivals else &self.step.barrier;
        }

        /// Waits for the whole grid. False means the grid is stuck or the host
        /// asked to stop: the caller must return from the kernel.
        pub inline fn pass(self: *Self) bool {
            self.passed += 1;
            if (options.fence) fence();
            blockBarrier();
            if (@workItemId(0) == 0) {
                _ = @atomicRmw(u32, self.counter(), .Add, 1, .monotonic);
                const target = self.passed *% gridSize();
                // Volatile: an ordinary load could be served from the SM's
                // cache and never see the other CTAs arrive.
                const arrivals: *addrspace(.global) volatile u32 = self.counter();
                const abort: *addrspace(.global) volatile u32 = &self.step.abort;
                var spins: u32 = 0;
                while (arrivals.* -% self.base < target) {
                    spins += 1;
                    if (spins & 0xff == 0 and (abort.* != 0 or spins > spin_budget)) {
                        abort.* = 1;
                        gave_up = 1;
                        break;
                    }
                }
            }
            blockBarrier();
            return gave_up == 0;
        }
    };
}
