//! Structures seen by both the host and the kernels. Extern layout: the host
//! writes them, the device reads them, and the two are different compilations.

/// State of a decode step, in device memory so that neither a captured graph
/// nor a persistent kernel embeds a position.
pub const Step = extern struct {
    /// Position of the first token row of the step.
    pos: u32 = 0,
    /// Token rows processed by the step.
    rows: u32 = 1,
    /// Non-zero makes every spinning kernel return. Set by the host watchdog,
    /// or by a kernel whose grid barrier ran out of budget.
    abort: u32 = 0,
    /// Arrivals at grid barriers since the buffers were reset. Monotonic,
    /// wraps; each megakernel launch is told the value it starts from.
    barrier: u32 = 0,
    /// Arrivals at the grid barriers of sequence kernels (`Phase.stages`).
    /// Monotonic, wraps. A counter of their own: these kernels run from a
    /// captured graph, whose launch arguments are fixed, so the host cannot
    /// tell each launch where the count stands.
    seq_arrivals: u32 = 0,
    /// `seq_arrivals` once the sequence kernels launched so far are done.
    /// Each one reads it on entry and its first thread advances it on exit.
    seq_base: u32 = 0,
    /// Step mode flags. Bit 0 (`flag_multi_client`): per-row `row_pos`/`row_slot`
    /// active; `advance` leaves `pos` untouched (host updates per-row positions).
    flags: u32 = 0,
    /// Monotonic step counter incremented unconditionally by `advance` (used as
    /// `step_stamp` by `qsaKvFill` even when `pos` is per-row).
    epoch: u32 = 0,
    /// M-RoPE position offset subtracted from sequential `pos` during solo
    /// decode / MTP after multimodal image prompts (`0` for text-only, `#67`).
    rope_delta: u32 = 0,

    /// Bit 0 of `flags`: multi-client parallel batch mode (`row_pos`/`row_slot`/`row_prev_slot`
    /// per row; `advance` does not bump `pos`).
    pub const flag_multi_client: u32 = 1;
    /// Bit 1 of `flags`: direct slot mode for chunked prefill (`ssm_state` reads/writes
    /// `row_slot[0]` directly instead of the solo MTP rollback ring; `advance` still bumps `pos`).
    pub const flag_slot_direct: u32 = 2;
    /// Bit 2 of `flags`: external embeddings mode (`Embed` leaves `embd[row]` intact for
    /// any row where `tokens[row] == ext_embd_sentinel`, `#67`).
    pub const flag_ext_embd: u32 = 4;
    /// Bit 3 of `flags`: per-row 3D M-RoPE `(t, h, w)` active in `mrope_pos` (`#67`).
    pub const flag_mrope: u32 = 8;

    /// Sentinel token ID marking rows whose `embd[row]` was pre-filled externally
    /// (e.g. vision encoder output) when `flag_ext_embd` is set.
    pub const ext_embd_sentinel: u32 = 0xffff_ffff;
};

/// The clock table (`-Dclock=true`): every kernel times itself with the
/// cycle counter of its SM and adds what it measured to a row of its own,
/// `slots` words of 64 bits, `offset` bytes after the `Step`. The host
/// clears the table and reads it back. Without the option nothing of it is
/// compiled, on either side.
///
/// A kernel of one phase: word 0 counts launches, word 1 adds the cycles
/// thread 0 of CTA 0 spends from entry to the end of its work, words 2 to 4
/// are the sum, the largest and the number of the same thing taken by lane 0
/// of every CTA. A sequence: word 0 counts launches, word `1 + 2 s` adds the
/// cycles thread 0 of CTA 0 spends in stage `s`, word `2 + 2 s` those from
/// there to the start of the next stage (the wait for the other threads and
/// the grid barrier), the last word those from entry to the first stage.
///
/// The counter is per SM: only differences taken by one thread mean
/// anything. Measured against nsys, a sequence is 1.5 to 1.8 us longer in a
/// trace than from its entry to the end of thread 0's last stage, and the
/// table costs 0.2 ms per token of the whole model (architecture.md
/// section 27).
pub const clock = struct {
    /// Whether the kernels and the engine are built with the table.
    pub const enabled: bool = @import("plan_options").clock;
    /// Bytes from the `Step` to the table.
    pub const offset: u64 = 4096;
    /// Words per kernel.
    pub const slots: u32 = 32;
    /// Stages a sequence can have and still fit its row.
    pub const max_stages: u32 = (slots - 2) / 2;
};

/// What every kernel receives: where the tables are.
pub const Ctx = extern struct {
    /// Address of the visit table.
    visits: u64,
    /// Address of the `Step`.
    step: u64,
    /// Address of the register arena.
    registers: u64,
    /// Optional address of the `u32[max_slots][max_pages]` paged KV/indexer table
    /// (`0` when `max_slots == 1`).
    page_table: u64 = 0,
    /// Optional address of the `u32[n_layer][max_rows][top_k]` MoE routing log
    /// (`0` when `elastic_vram == false`).
    moe_log: u64 = 0,
};

/// One entry of the visit table. Its shape (how many addresses) comes from the
/// model at comptime; the loader fills in the addresses.
pub fn Visit(comptime max_tensors: usize, comptime max_state: usize) type {
    return extern struct {
        /// Index of the code variant.
        variant: u32,
        /// Loop pass of the visit.
        pass: u32,
        /// Physical layer, or `no_layer`.
        layer: u32,
        reserved: u32 = 0,
        /// Addresses of the visit's tensors, companions included, in slot
        /// order. Zero for a companion the format does not use.
        tensors: [@max(1, max_tensors)]u64,
        /// Addresses of the visit's state buffers, in slot order.
        state: [@max(1, max_state)]u64,
    };
}

/// `Visit.layer` of a visit outside any layer range.
pub const no_layer: u32 = 0xffff_ffff;

/// What the grid barrier's stress test (`kernels/probes.zig`,
/// `BarrierExchange`) and the host that checks it agree on.
pub const exchange = struct {
    /// Words a thread writes in a round.
    pub const words = 4;

    /// What the kernel leaves in its report buffer, one `u32` each.
    pub const report = struct {
        /// Words read that were not the ones expected.
        pub const mismatches = 0;
        /// Words read and compared, summed over the threads at the end.
        pub const checked = 1;
        /// The first mismatch, by the thread that counted it first: the
        /// round whose writes it read.
        pub const round = 2;
        /// The thread that read it.
        pub const reader = 3;
        /// The thread whose words it read.
        pub const source = 4;
        /// The word that thread must have written.
        pub const expected = 5;
        /// The word found there.
        pub const found = 6;
        /// Words of the report buffer.
        pub const len = 8;
    };

    /// The word thread `thread` writes at `slot` in round `round` of a
    /// launch whose epoch is `epoch`. Differs from the word of two rounds
    /// before at the same place, which is what a stale read would find.
    pub inline fn word(epoch: u32, round: u32, thread: u32, slot: u32) u32 {
        return ((epoch +% round) *% 0x9e3779b1) ^ ((thread *% words +% slot) *% 0x85ebca6b);
    }
};
