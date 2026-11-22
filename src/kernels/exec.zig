//! Execution contexts of phase bodies on the device, and the grid barrier.
//! The host-side counterpart is `runtime.exec.Cpu`.

const runtime = @import("runtime");
const abi = runtime.abi;

/// Number of CTAs of the running grid (`%nctaid.x`); Zig has no builtin for it.
inline fn gridSize() u32 {
    return asm volatile ("mov.u32 %[ret], %nctaid.x;"
        : [ret] "=r" (-> u32),
    );
}

/// Barrier across the threads of one CTA.
inline fn blockBarrier() void {
    asm volatile ("bar.sync 0;");
}

/// Makes the calling thread's earlier global writes visible device-wide.
inline fn fence() void {
    asm volatile ("membar.gl;");
}

/// This thread among those of the running one-dimensional grid: what a phase
/// body receives, in a kernel of its own or between two grid barriers.
pub inline fn current() runtime.exec.Thread {
    return .{
        .index = @workGroupId(0) * @workGroupSize(0) + @workItemId(0),
        .count = gridSize() * @workGroupSize(0),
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

        /// Waits for the whole grid. False means the grid is stuck or the host
        /// asked to stop: the caller must return from the kernel.
        pub inline fn pass(self: *Self) bool {
            self.passed += 1;
            if (options.fence) fence();
            blockBarrier();
            if (@workItemId(0) == 0) {
                _ = @atomicRmw(u32, &self.step.barrier, .Add, 1, .monotonic);
                const target = self.passed *% gridSize();
                // Volatile: an ordinary load could be served from the SM's
                // cache and never see the other CTAs arrive.
                const arrivals: *addrspace(.global) volatile u32 = &self.step.barrier;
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
