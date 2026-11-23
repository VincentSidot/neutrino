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
};

/// What every kernel receives: where the tables are.
pub const Ctx = extern struct {
    /// Address of the visit table.
    visits: u64,
    /// Address of the `Step`.
    step: u64,
    /// Address of the register arena.
    registers: u64,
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
