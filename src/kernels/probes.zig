//! Kernels that only exist to be measured or to test the driver bindings.

const runtime = @import("runtime");
const abi = runtime.abi;
const exec = @import("exec.zig");

/// `y[i] = a * x[i] + y[i]`. Driver smoke test.
pub fn smokeSaxpy(x: [*]const f32, y: [*]f32, n: u32, a: f32) callconv(.kernel) void {
    const i = @workGroupId(0) * @workGroupSize(0) + @workItemId(0);
    if (i >= n) return;
    y[i] = @mulAdd(f32, a, x[i], y[i]);
}

/// Does nothing: the cost of a launch (measurement E2).
pub fn empty() callconv(.kernel) void {}

/// `count` grid barriers and nothing else (measurement E1).
pub fn BarrierProbe(comptime options: exec.GateOptions) type {
    return struct {
        /// Kernel entry point.
        pub fn entry(step: *addrspace(.global) abi.Step, base: u32, count: u32) callconv(.kernel) void {
            var gate = exec.Gate(options).init(step, base);
            var done: u32 = 0;
            while (done < count) : (done += 1) {
                if (!gate.pass()) return;
            }
        }
    };
}

/// The grid barrier's stress test: data exchanged between CTAs across
/// barriers, as the stages of a sequence or of a megakernel exchange it.
///
/// In every round each thread reads, with ordinary loads, the words a thread
/// of another CTA wrote before the last barrier, compares them with what
/// that thread must have written, writes its own words with ordinary stores
/// and passes the barrier. Two buffers alternate, as a stage reads one
/// register and writes another: a round's writes go where the reads of the
/// round before went, so a load served from an old copy finds the words of
/// two rounds before.
///
/// `cells` holds 2 x threads x `abi.exchange.words` words, `report` the fields of
/// `abi.exchange.report`, zeroed by the host. `hop` picks the CTA read (1 to
/// grid - 1 ahead); with `vary` it and the lane read change every round,
/// without it a thread reads the same addresses all along. CTAs wait up to
/// `delay_mask` turns before they write, each its own count. `bad_round` is
/// a round in which thread 0 writes a wrong word on purpose (none if it is
/// not below `rounds`).
pub fn BarrierExchange(comptime options: exec.GateOptions) type {
    return struct {
        /// Kernel entry point.
        pub fn entry(
            step: *addrspace(.global) abi.Step,
            base: u32,
            rounds: u32,
            cells: [*]addrspace(.global) u32,
            report: [*]addrspace(.global) u32,
            epoch: u32,
            hop: u32,
            vary: u32,
            delay_mask: u32,
            bad_round: u32,
        ) callconv(.kernel) void {
            var gate = exec.Gate(options).init(step, if (options.sequence) step.seq_base else base);
            const grid = exec.gridSize();
            const lanes = @workGroupSize(0);
            const cta = @workGroupId(0);
            const lane = @workItemId(0);
            const self_thread = cta * lanes + lane;
            const side = grid * lanes * abi.exchange.words;
            var checked: u32 = 0;
            var round: u32 = 0;
            while (true) : (round += 1) {
                if (round != 0) {
                    const wrote = round - 1;
                    const ahead = 1 + (hop + (if (vary != 0) wrote *% 7 else 0)) % (grid - 1);
                    const source = ((cta + ahead) % grid) * lanes + (lane + (if (vary != 0) wrote else 0)) % lanes;
                    const from = cells + (wrote & 1) * side + source * abi.exchange.words;
                    inline for (0..abi.exchange.words) |slot| {
                        const found = from[slot];
                        const expected = abi.exchange.word(epoch, wrote, source, slot);
                        checked += 1;
                        if (found != expected) {
                            if (@atomicRmw(u32, &report[abi.exchange.report.mismatches], .Add, 1, .monotonic) == 0) {
                                report[abi.exchange.report.round] = wrote;
                                report[abi.exchange.report.reader] = self_thread;
                                report[abi.exchange.report.source] = source;
                                report[abi.exchange.report.expected] = expected;
                                report[abi.exchange.report.found] = found;
                            }
                        }
                    }
                }
                if (round == rounds) break;
                var turns = (((cta +% round) *% 0x9e3779b1) >> 16) & delay_mask;
                while (turns != 0) : (turns -= 1) _ = exec.clock();
                const dest = cells + (round & 1) * side + self_thread * abi.exchange.words;
                inline for (0..abi.exchange.words) |slot| {
                    const word = abi.exchange.word(epoch, round, self_thread, slot);
                    dest[slot] = if (round == bad_round and self_thread == 0 and slot == 0) ~word else word;
                }
                if (!gate.pass()) return;
            }
            if (options.sequence) gate.finish();
            _ = @atomicRmw(u32, &report[abi.exchange.report.checked], .Add, checked, .monotonic);
        }
    };
}

/// Words exchanged between CTAs from one launch to the next, with no barrier
/// and no fence: what a kernel of the engine does when it reads what the
/// kernel before it wrote. Launch `launch` of a series queued back to back
/// reads the words a thread of another CTA wrote in launch `launch - 1`,
/// compares them, and writes its own; buffers, words and report as in
/// `BarrierExchange`, the launch standing for the round. A thread reads the
/// same addresses every other launch.
pub fn launchExchange(
    cells: [*]addrspace(.global) u32,
    report: [*]addrspace(.global) u32,
    epoch: u32,
    launch: u32,
    hop: u32,
) callconv(.kernel) void {
    const grid = exec.gridSize();
    const lanes = @workGroupSize(0);
    const cta = @workGroupId(0);
    const self_thread = cta * lanes + @workItemId(0);
    const side = grid * lanes * abi.exchange.words;
    var checked: u32 = 0;
    if (launch != 0) {
        const wrote = launch - 1;
        const source = ((cta + 1 + hop % (grid - 1)) % grid) * lanes + @workItemId(0);
        const from = cells + (wrote & 1) * side + source * abi.exchange.words;
        inline for (0..abi.exchange.words) |slot| {
            const found = from[slot];
            const expected = abi.exchange.word(epoch, wrote, source, slot);
            checked += 1;
            if (found != expected) {
                if (@atomicRmw(u32, &report[abi.exchange.report.mismatches], .Add, 1, .monotonic) == 0) {
                    report[abi.exchange.report.round] = wrote;
                    report[abi.exchange.report.reader] = self_thread;
                    report[abi.exchange.report.source] = source;
                    report[abi.exchange.report.expected] = expected;
                    report[abi.exchange.report.found] = found;
                }
            }
        }
    }
    const dest = cells + (launch & 1) * side + self_thread * abi.exchange.words;
    inline for (0..abi.exchange.words) |slot| dest[slot] = abi.exchange.word(epoch, launch, self_thread, slot);
    _ = @atomicRmw(u32, &report[abi.exchange.report.checked], .Add, checked, .monotonic);
}
