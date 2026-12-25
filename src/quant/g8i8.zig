//! Gauss8D-i8-63 (`g8i8`): Ampere-native 2.0625 bpw 8D vector quantisation.
//!
//! Block geometry (`block_elems = 256`, `block_bytes = 66`, `2.0625 bpw`):
//! - On disk (GGUF, `ggml_type = 41`):
//!   - `bytes[0..2]`  : `scale`, F16 super-block scale (aligned with `RHT-256`)
//!   - `bytes[2..66]` : 32 pairs `(idx: u8, sign: u8)` covering 32 x 8 = 256 weights.
//!     Each `idx` indexes `codebook_v2[256]` (8 positive `u8` magnitudes in `[6..63]`),
//!     and bit `k` of `sign` negates coordinate `k` (`1` -> `-w`, `0` -> `+w`).
//! - On device (`DeviceLayout.repacked`, `0` bytes overhead, `66 * B` bytes per
//!   row of `256 * B` elements):
//!   - `[0 .. 64*B)`     : contiguous packed `(idx, sign)` pairs (`1 u32` = 16 weights =
//!     1 `act.sub_elems` sub-block; 16-byte aligned `LDG.E.128` for `K = 2048`,
//!     4-byte coalesced 128 B/warp `LDG.E.32` for `K = 512`)
//!   - `[64*B .. 66*B)`  : contiguous F16 scales (`1` per 256-elem block)
//!
//! All magnitudes fit in `[6..63]` (signed `i8` after sign flip), so dot products
//! run natively via `1 LDS.64 + 2 dp4a.s32.s32` per 8 weights in decode and
//! `IMMA.16832` Tensor Cores in batched prefill with zero register spills.
//!
//! Shared by host and device code.

const std = @import("std");
const act = @import("act.zig");
const float = @import("float.zig");
const group = @import("group.zig");

/// Elements per `g8i8` super-block (aligned with `RHT-256`).
pub const block_elems = 256;
/// Bytes per `g8i8` super-block (`2 B` f16 scale + `64 B` codes/signs = `2.0625 bpw`).
pub const block_bytes = 66;
/// Bytes of the 256-entry `u8[8]` shared-memory codebook LUT (`2 KiB`).
pub const lut_bytes = 256 * 8;
/// Lanes that share one row in the canonical `g8i8` dot product.
pub const row_lanes = 32;
/// Order in which the operand of a `g8i8` product is quantised.
pub const act_order: act.Order = .natural;

fn spaceOf(comptime Pointer: type) std.lang.AddressSpace {
    return @typeInfo(Pointer).pointer.attrs.@"addrspace" orelse .generic;
}

/// Universal 256-entry 8D half-Gaussian `|N(0, I_8)|` k-means codebook quantized
/// to exact positive `u8` integers in `[6..63]` (2 x `u32` little-endian words per
/// entry = 8 bytes; SHA-256 `ec7e5884...`, shared bit-for-bit with Python quantizer).
pub const codebook_v2: [256]@Vector(2, u32) = .{
    .{ 0x0e191809, 0x0709161d },
    .{ 0x0e0c0e34, 0x0c0a0c23 },
    .{ 0x1f0f290e, 0x0b0c0d29 },
    .{ 0x0e0b2027, 0x1c1e0b0d },
    .{ 0x06140917, 0x0a140808 },
    .{ 0x0b070d09, 0x0b090833 },
    .{ 0x1f100f0a, 0x2c130d28 },
    .{ 0x14161408, 0x08080807 },
    .{ 0x0c1d0c0b, 0x1e1c0c1c },
    .{ 0x21070709, 0x0809081a },
    .{ 0x2a171314, 0x0d0f300f },
    .{ 0x09080a0b, 0x091b0a29 },
    .{ 0x1a090809, 0x0a270a09 },
    .{ 0x07090708, 0x07071314 },
    .{ 0x11281124, 0x0a0e220d },
    .{ 0x1c1c0b0b, 0x0b1d1c1b },
    .{ 0x0c0a0a09, 0x310c1e0e },
    .{ 0x18090816, 0x18140909 },
    .{ 0x0c1d0b0d, 0x101b0a36 },
    .{ 0x080a092a, 0x09090809 },
    .{ 0x08071209, 0x08250909 },
    .{ 0x0b0a0b30, 0x0c0a1e0b },
    .{ 0x120c0f0b, 0x0c3b090b },
    .{ 0x17070a0c, 0x08180616 },
    .{ 0x081b0808, 0x07071608 },
    .{ 0x08090a1d, 0x1c1c090b },
    .{ 0x23230c20, 0x0b0c0b0a },
    .{ 0x0a0c1225, 0x0b212010 },
    .{ 0x07091308, 0x16150907 },
    .{ 0x09090b1d, 0x0a0a092c },
    .{ 0x0a0a1e0f, 0x181b1e08 },
    .{ 0x163b1a0d, 0x0c0e100e },
    .{ 0x07080716, 0x07070807 },
    .{ 0x0b090a0a, 0x21240923 },
    .{ 0x200c0922, 0x09151e09 },
    .{ 0x0c0d3e0c, 0x0e0d0f0a },
    .{ 0x0e0e0c1f, 0x0c2a0e2a },
    .{ 0x08090809, 0x1a0a2208 },
    .{ 0x0b252109, 0x0f0c0921 },
    .{ 0x060c1713, 0x06070b07 },
    .{ 0x0a09271b, 0x19081310 },
    .{ 0x0b0a0b0a, 0x2d1d0b0a },
    .{ 0x09220907, 0x0808081a },
    .{ 0x09171a09, 0x07131a07 },
    .{ 0x07190a1f, 0x08081709 },
    .{ 0x17160813, 0x08081d08 },
    .{ 0x2f0a0a0b, 0x090b1e0c },
    .{ 0x220b0b23, 0x270b0c0a },
    .{ 0x14090918, 0x091a1818 },
    .{ 0x1a09080b, 0x1a090a25 },
    .{ 0x09160809, 0x17171808 },
    .{ 0x081c080b, 0x1c080818 },
    .{ 0x0f2f0b0e, 0x1d0a0b23 },
    .{ 0x06080708, 0x14070711 },
    .{ 0x0c240c22, 0x0c230c0a },
    .{ 0x1a1b101b, 0x200c220a },
    .{ 0x1d091a0b, 0x071b0809 },
    .{ 0x17130908, 0x14080716 },
    .{ 0x0b0d200d, 0x0b0e2d26 },
    .{ 0x1f09190b, 0x080c1f1d },
    .{ 0x0b090809, 0x0a182609 },
    .{ 0x090a0909, 0x0a2b0a1a },
    .{ 0x0a0a2b0a, 0x080a1c0b },
    .{ 0x0a18280b, 0x211e0d0b },
    .{ 0x0b0b0c0a, 0x2326240e },
    .{ 0x1008091c, 0x16081a08 },
    .{ 0x07141307, 0x0a080711 },
    .{ 0x1919180a, 0x11081807 },
    .{ 0x09120912, 0x1e090707 },
    .{ 0x0b111f1c, 0x09240d09 },
    .{ 0x220b1411, 0x0d2a200c },
    .{ 0x18071418, 0x0a08081b },
    .{ 0x0c1f1f08, 0x1f090a0a },
    .{ 0x0a1e0815, 0x08070808 },
    .{ 0x17280b1b, 0x090a0c27 },
    .{ 0x120a0d0e, 0x230b340a },
    .{ 0x0a0a201e, 0x0919091f },
    .{ 0x0b0c0a22, 0x0c0b310c },
    .{ 0x1b0a1c1e, 0x0a0a1b0a },
    .{ 0x1e1e230c, 0x0b210c0c },
    .{ 0x1607070d, 0x07081507 },
    .{ 0x07190907, 0x130b191a },
    .{ 0x09091817, 0x290c0808 },
    .{ 0x08071607, 0x08081707 },
    .{ 0x0b091907, 0x220b1808 },
    .{ 0x08160808, 0x09230808 },
    .{ 0x0b09220c, 0x1b090924 },
    .{ 0x0707170a, 0x0807071b },
    .{ 0x12071f09, 0x1b1e0908 },
    .{ 0x1808070a, 0x250a0911 },
    .{ 0x1a2a090b, 0x0a0a0809 },
    .{ 0x08340709, 0x0a0a0a0a },
    .{ 0x0a190b09, 0x09092710 },
    .{ 0x09080b0a, 0x09083109 },
    .{ 0x06070807, 0x07160815 },
    .{ 0x08062308, 0x07080808 },
    .{ 0x14060a08, 0x10181507 },
    .{ 0x08081721, 0x09070814 },
    .{ 0x15130719, 0x09070813 },
    .{ 0x0a080828, 0x0b180b19 },
    .{ 0x0a07060a, 0x09160606 },
    .{ 0x091a1816, 0x080b0a16 },
    .{ 0x08281708, 0x09080a09 },
    .{ 0x07080709, 0x07071e07 },
    .{ 0x200a0920, 0x090c0e24 },
    .{ 0x0e0c0e0d, 0x0c22350d },
    .{ 0x1d0a0808, 0x1b081a08 },
    .{ 0x0a0b0a09, 0x09281b09 },
    .{ 0x0b0b1f0c, 0x20101e22 },
    .{ 0x130c1d0a, 0x0d2a0b21 },
    .{ 0x0b070909, 0x19071817 },
    .{ 0x090b1b1e, 0x0a0a1b1f },
    .{ 0x0c230c0a, 0x0c320c0f },
    .{ 0x0b0d090c, 0x1f0b2b21 },
    .{ 0x0d1c0d0c, 0x0d0d3b0d },
    .{ 0x17071a06, 0x0c080907 },
    .{ 0x0a0a0607, 0x0707071f },
    .{ 0x0a0a1f09, 0x140a2b0b },
    .{ 0x0927080a, 0x0a190b08 },
    .{ 0x25090809, 0x09170b08 },
    .{ 0x0b0d0b25, 0x160e2325 },
    .{ 0x0c320c0c, 0x210b0b09 },
    .{ 0x1b091808, 0x22090907 },
    .{ 0x0b0c0a21, 0x1e1c1f09 },
    .{ 0x07090806, 0x06161509 },
    .{ 0x0b0a2b1b, 0x080a090a },
    .{ 0x0d211615, 0x140a0808 },
    .{ 0x1b0d1808, 0x1b081518 },
    .{ 0x2d0a1d0b, 0x0a0a0a0c },
    .{ 0x0b1c1e22, 0x160b0b25 },
    .{ 0x0907191b, 0x09160908 },
    .{ 0x0b0d0f11, 0x0a37200e },
    .{ 0x0d0b0d32, 0x0a1f0c09 },
    .{ 0x0c0a2a0c, 0x310c0b10 },
    .{ 0x080c191c, 0x16080808 },
    .{ 0x0807071a, 0x07200909 },
    .{ 0x340c0f23, 0x0d0d1010 },
    .{ 0x1f122a0a, 0x0b0d260d },
    .{ 0x081b0707, 0x14080707 },
    .{ 0x281e0e0a, 0x090d0a1c },
    .{ 0x16080720, 0x090a0908 },
    .{ 0x190c1a08, 0x07080818 },
    .{ 0x19150a09, 0x080c0929 },
    .{ 0x190c0808, 0x08081916 },
    .{ 0x080a1d09, 0x09180815 },
    .{ 0x22170809, 0x09090a08 },
    .{ 0x14080707, 0x0608070a },
    .{ 0x320d110c, 0x0c280b0b },
    .{ 0x1e091909, 0x15160918 },
    .{ 0x0709090b, 0x171a1917 },
    .{ 0x0909090a, 0x0a091928 },
    .{ 0x090a0a0c, 0x33080809 },
    .{ 0x0e0b2732, 0x0d0b0c0d },
    .{ 0x080b1a16, 0x09092409 },
    .{ 0x0e160b18, 0x0b1f0819 },
    .{ 0x221f0d1d, 0x1c0d0c1b },
    .{ 0x0b0d0c20, 0x2c0b0d23 },
    .{ 0x18091f0a, 0x091a190a },
    .{ 0x2112090b, 0x110a2428 },
    .{ 0x0a2d0c0d, 0x0a1f0c1f },
    .{ 0x0a200c0f, 0x0a0c1f2b },
    .{ 0x09170e09, 0x18080a2b },
    .{ 0x0925250c, 0x0e0b210d },
    .{ 0x0a0a0608, 0x18180711 },
    .{ 0x0908090a, 0x19260a08 },
    .{ 0x172c0e0c, 0x2321100d },
    .{ 0x0b2f0a0b, 0x0a0b201a },
    .{ 0x0a1c0927, 0x09100b1a },
    .{ 0x25070a07, 0x09070907 },
    .{ 0x0b25110b, 0x0f23250c },
    .{ 0x0e233214, 0x0b0c0b0f },
    .{ 0x0d102a23, 0x0c102a0c },
    .{ 0x1a10191f, 0x08090809 },
    .{ 0x2324090c, 0x0a230b0c },
    .{ 0x08080a19, 0x2409190c },
    .{ 0x1e0f0f0e, 0x390e0e0b },
    .{ 0x0b1b0822, 0x170a0909 },
    .{ 0x0b0d0c0b, 0x0d232329 },
    .{ 0x17160a17, 0x08160a08 },
    .{ 0x1d090a1a, 0x17091b18 },
    .{ 0x28260c0b, 0x0b0b1d0b },
    .{ 0x1c0a2d0a, 0x0a0a0a0b },
    .{ 0x26090919, 0x0a080a0a },
    .{ 0x11170607, 0x07130a11 },
    .{ 0x200c0d32, 0x0e0d0b0b },
    .{ 0x14061412, 0x09080808 },
    .{ 0x0b2a0b0c, 0x0c0b2207 },
    .{ 0x090c2a09, 0x1a0b090a },
    .{ 0x08070a17, 0x09161908 },
    .{ 0x2f210e0b, 0x1e0b0c0c },
    .{ 0x070a1a0f, 0x1b1b0a18 },
    .{ 0x220b0b0b, 0x23220a0c },
    .{ 0x0a0a071a, 0x08081b17 },
    .{ 0x090d0708, 0x12071306 },
    .{ 0x081e091a, 0x1a0b1a10 },
    .{ 0x0a310c20, 0x0b0b0a0d },
    .{ 0x270f2b0c, 0x230f0b0d },
    .{ 0x1c0a1d1c, 0x1c0a090b },
    .{ 0x19170e08, 0x141a0809 },
    .{ 0x16080808, 0x15080707 },
    .{ 0x091e1d26, 0x080c0c09 },
    .{ 0x220c090a, 0x1d1a200b },
    .{ 0x0a1d1909, 0x0a1a0809 },
    .{ 0x2d09090a, 0x1f0b0a0d },
    .{ 0x3b100c0b, 0x0a0d0a0b },
    .{ 0x2c0b1e0d, 0x1d0f1f0e },
    .{ 0x10170d29, 0x1f270e16 },
    .{ 0x210a0b20, 0x0b210a0b },
    .{ 0x290e2a1e, 0x0b130c0f },
    .{ 0x08150707, 0x06090707 },
    .{ 0x080b1508, 0x22090815 },
    .{ 0x0809080a, 0x280b0d23 },
    .{ 0x0c1d0b39, 0x0e0c0c0b },
    .{ 0x320a0e0c, 0x0f0b0c27 },
    .{ 0x06060a07, 0x08060707 },
    .{ 0x0714170b, 0x1407180b },
    .{ 0x0c102019, 0x2d0c210c },
    .{ 0x09071908, 0x0a091918 },
    .{ 0x120c1012, 0x100c133f },
    .{ 0x17230809, 0x0d081414 },
    .{ 0x09091607, 0x06140906 },
    .{ 0x080a1e0b, 0x091f1e14 },
    .{ 0x07180d07, 0x081b0b1c },
    .{ 0x0d180921, 0x2e120b0b },
    .{ 0x0b1e100a, 0x340c0c17 },
    .{ 0x1e09090b, 0x0b0c2e0c },
    .{ 0x0e0a3511, 0x0e1e0c14 },
    .{ 0x16070a07, 0x0b18171c },
    .{ 0x08060819, 0x17090908 },
    .{ 0x0d0e130d, 0x24350d0e },
    .{ 0x090a091a, 0x18090a1b },
    .{ 0x18190a08, 0x08191907 },
    .{ 0x08070f1e, 0x08071607 },
    .{ 0x07190815, 0x09090920 },
    .{ 0x0a09090b, 0x080d2a1d },
    .{ 0x081a0909, 0x24071308 },
    .{ 0x07070816, 0x070d0817 },
    .{ 0x0a23260c, 0x0c260f16 },
    .{ 0x081c0a0b, 0x211c0908 },
    .{ 0x08081809, 0x16060908 },
    .{ 0x09060b08, 0x150a071f },
    .{ 0x090b2c0b, 0x09080a1c },
    .{ 0x2221220c, 0x0b0a0b0b },
    .{ 0x0d0a0b21, 0x0c320b0c },
    .{ 0x270b0a0b, 0x0b230c21 },
    .{ 0x0b0a0c2f, 0x22090b0b },
    .{ 0x0a0c220a, 0x09140d2d },
    .{ 0x07190815, 0x081b1c0b },
    .{ 0x0e220c09, 0x250c250d },
    .{ 0x09192508, 0x09090909 },
    .{ 0x07070707, 0x1f0a0a06 },
    .{ 0x0c242120, 0x220d0d0e },
    .{ 0x18090f1b, 0x1d1a0a22 },
    .{ 0x090b2609, 0x0a290b08 },
    .{ 0x1b071508, 0x09081d07 },
    .{ 0x1a1b090b, 0x20090a08 },
};

/// Stages the 2 KiB `codebook_v2` LUT into CTA shared memory (`dst` has at least
/// 256 `@Vector(2, u32)` entries, 8-byte aligned).
pub inline fn stageLut(dst: anytype, tid: u32, stride: u32) void {
    var idx: u32 = tid;
    while (idx < 256) : (idx += stride) {
        dst[idx] = codebook_v2[idx];
    }
}

/// Branchless two's-complement per-byte negation of four positive `u8` weights
/// (`w` bytes in `0..127`) controlled by the low 4 bits of `s4` (`bit k == 1` ->
/// negate byte `k`). Safe even when a byte of `w` is `0` (zero inter-byte carry).
pub inline fn applySign4(w: u32, s4: u32) u32 {
    const m_sub = (s4 *% 0x0020_4081) & 0x0101_0101;
    const m_nz = m_sub & ((w +% 0x7f7f_7f7f) >> 7);
    const mask = m_nz *% 0xff;
    return (w ^ mask) +% m_nz;
}

/// Branchless two's-complement per-byte negation for strictly non-zero positive `u8`
/// weights (`w` bytes in `[1..127]`, guaranteed by `codebook_v2` where `min = 6`).
/// Drops the zero-guard (`4` INT32 ops instead of `8`, bit-identical on `codebook_v2`!).
pub inline fn applySign4NonZero(w: u32, s4: u32) u32 {
    const m = (s4 *% 0x0020_4081) & 0x0101_0101;
    const mask = m *% 0xff;
    return (w ^ mask) +% m;
}

/// Fast `codebook_v2` decoder for one 8-weight vector `(idx, sign)` (assumes all LUT
/// magnitudes are non-zero `[6..63]`, cutting sign-flip ALU ops in half).
pub inline fn decodePair8Fast(lut: anytype, idx: u32, sign: u32) [2]u32 {
    const pair = lut[idx];
    return .{
        applySign4NonZero(pair[0], sign & 0x0f),
        applySign4NonZero(pair[1], (sign >> 4) & 0x0f),
    };
}

/// Fast `codebook_v2` decoder for one 32-bit word (`[idx0, sign0, idx1, sign1]`, 16 weights).
pub inline fn decodeSub16Fast(lut: anytype, word: u32) [4]u32 {
    const p0 = decodePair8Fast(lut, word & 0xff, (word >> 8) & 0xff);
    const p1 = decodePair8Fast(lut, (word >> 16) & 0xff, (word >> 24) & 0xff);
    return .{ p0[0], p0[1], p1[0], p1[1] };
}

/// Decodes one 8-weight vector `(idx, sign)` via a single `LDS.64` (`@Vector(2, u32)`)
/// lookup in `lut` followed by two branchless `applySign4` calls -> two packed
/// `i8x4` words ready for `dp4a.s32.s32` or `IMMA.16832`.
pub inline fn decodePair8(lut: anytype, idx: u32, sign: u32) [2]u32 {
    const pair = lut[idx];
    return .{
        applySign4(pair[0], sign & 0x0f),
        applySign4(pair[1], (sign >> 4) & 0x0f),
    };
}

/// Decodes one 32-bit word (`[idx0, sign0, idx1, sign1]`, 16 weights = 1 sub-block)
/// into four packed `i8x4` words ready for `act.subSum`.
pub inline fn decodeSub16(lut: anytype, word: u32) [4]u32 {
    const p0 = decodePair8(lut, word & 0xff, (word >> 8) & 0xff);
    const p1 = decodePair8(lut, (word >> 16) & 0xff, (word >> 24) & 0xff);
    return .{ p0[0], p0[1], p1[0], p1[1] };
}

/// Decodes the 4-weight `i8x4` word for `IMMA.16832` thread `tid` (`0..3`) from
/// one 16-weight sub-block `sub16_word` (`[idx0, sign0, idx1, sign1]`):
/// `tid=0` -> elems `0..3`, `1` -> `4..7`, `2` -> `8..11`, `3` -> `12..15`.
pub inline fn decodeQuad4(lut: anytype, sub16_word: u32, tid: u32) u32 {
    const shift: u5 = @intCast((tid >> 1) * 16);
    const pair16 = (sub16_word >> shift) & 0xffff;
    const idx = pair16 & 0xff;
    const sign = (pair16 >> 8) & 0xff;
    const pair = lut[idx];
    const half = tid & 1;
    const raw = if (half == 0) pair[0] else pair[1];
    const s4 = if (half == 0) (sign & 0x0f) else ((sign >> 4) & 0x0f);
    return applySign4(raw, s4);
}

/// Repacks one `g8i8` row from GGUF AoS layout (`B` blocks of `[f16 scale][64 B codes]`)
/// into coalesced SoA device layout (`[64*B B codes][2*B B f16 scales]`, 0 B overhead).
pub fn repackRow(file_row: []const u8, device_row: []u8) void {
    std.debug.assert(file_row.len % block_bytes == 0 and device_row.len == file_row.len);
    const blocks = file_row.len / block_bytes;
    const scales_off = blocks * 64;
    for (0..blocks) |blk| {
        const src = file_row[blk * block_bytes ..][0..block_bytes];
        @memcpy(device_row[scales_off + blk * 2 ..][0..2], src[0..2]);
        @memcpy(device_row[blk * 64 ..][0..64], src[2..66]);
    }
}

/// Reference f32 decoder for one on-disk `g8i8` block (`66 B` -> `256` floats).
pub fn decodeBlock(src: *const [block_bytes]u8, out: *[block_elems]f32) void {
    const scale: f32 = @as(f16, @bitCast(std.mem.readInt(u16, src[0..2], .little)));
    for (0..32) |vec_i| {
        const idx = src[2 + vec_i * 2];
        const sign = src[2 + vec_i * 2 + 1];
        const w = decodePair8(&codebook_v2, idx, sign);
        inline for (0..2) |half| {
            inline for (0..4) |b| {
                const byte: i8 = @bitCast(@as(u8, @truncate(w[half] >> @intCast(8 * b))));
                out[vec_i * 8 + half * 4 + b] = scale * @as(f32, @floatFromInt(byte));
            }
        }
    }
}

inline fn loadScaleG8(row: anytype, comptime elems: u32, block: usize) f32 {
    const space = comptime spaceOf(@TypeOf(row));
    const blocks: usize = comptime elems / block_elems;
    const ptr = row + 64 * blocks + block * 2;
    const Half = *align(2) addrspace(space) const f16;
    return @as(Half, @ptrCast(@alignCast(ptr))).*;
}

inline fn loadSubWord1(row: anytype, sub: u32) u32 {
    const space = comptime spaceOf(@TypeOf(row));
    const Word = *align(4) addrspace(space) const u32;
    return @as(Word, @ptrCast(@alignCast(row + @as(usize, sub) * 4))).*;
}

inline fn loadSubWords4(row: anytype, comptime elems: u32, first_sub: u32) [4]u32 {
    const space = comptime spaceOf(@TypeOf(row));
    const blocks: usize = comptime elems / block_elems;
    const ptr = row + @as(usize, first_sub) * 4;
    if (comptime (blocks * block_bytes) % 16 == 0) {
        const Wide16 = *align(16) addrspace(space) const @Vector(4, u32);
        const v = @as(Wide16, @ptrCast(@alignCast(ptr))).*;
        return .{ v[0], v[1], v[2], v[3] };
    }
    const p: [*]align(4) addrspace(space) const u32 = @ptrCast(@alignCast(ptr));
    return .{ p[0], p[1], p[2], p[3] };
}

/// A lane's loaded share of a repacked SoA `g8i8` row, reusable across token rows.
pub fn RowShareG8(comptime elems: u32) type {
    const most = (elems / act.sub_elems + row_lanes - 1) / row_lanes;
    return struct { words: [most]u32, scales: [most]f32 };
}

/// Loads lane `member`'s share of a repacked SoA `g8i8` row (packed `u32` words
/// + F16 scales, compact in registers before SMEM LUT decode).
pub inline fn rowLoadG8(row: anytype, comptime elems: u32, member: u32) RowShareG8(elems) {
    const sub_blocks = elems / act.sub_elems;
    const first = member * sub_blocks / row_lanes;
    const most = comptime (sub_blocks + row_lanes - 1) / row_lanes;
    var share: RowShareG8(elems) = undefined;
    if (comptime most == 4 and sub_blocks == 4 * row_lanes) {
        share.words = loadSubWords4(row, elems, first);
        const sc = loadScaleG8(row, elems, first / 16);
        share.scales = @splat(sc);
        return share;
    }
    inline for (0..most) |turn| {
        const sub: u32 = @min(first + turn, sub_blocks - 1);
        share.words[turn] = loadSubWord1(row, sub);
        share.scales[turn] = loadScaleG8(row, elems, sub / 16);
    }
    return share;
}

/// Computes lane `member`'s contribution from an already-loaded `g8i8` share using `lut`.
pub inline fn rowUseG8Lut(comptime elems: u32, share: RowShareG8(elems), lut: anytype, acts: anytype, act_scales: anytype, member: u32) f32 {
    const sub_blocks = elems / act.sub_elems;
    const first = member * sub_blocks / row_lanes;
    const end = (member + 1) * sub_blocks / row_lanes;
    const most = comptime (sub_blocks + row_lanes - 1) / row_lanes;
    var acc: f32 = 0;
    inline for (0..most) |turn| {
        const sub = first + turn;
        if ((comptime sub_blocks >= row_lanes and turn == 0) or sub < end) {
            const w = decodeSub16(lut, share.words[turn]);
            acc = @mulAdd(f32, @floatFromInt(act.subSum(w, acts + sub * act.words)), share.scales[turn] * act_scales[sub], acc);
        }
    }
    return acc;
}

/// Computes lane `member`'s contribution from an already-loaded `g8i8` share using `codebook_v2`.
pub inline fn rowUseG8(comptime elems: u32, share: RowShareG8(elems), acts: anytype, act_scales: anytype, member: u32) f32 {
    return rowUseG8Lut(elems, share, &codebook_v2, acts, act_scales, member);
}

/// What lane `member` contributes to the dot product of one repacked SoA `g8i8`
/// row with a quantised operand in `.natural` order, reading the 2 KiB codebook
/// from `lut` (typically CTA SMEM on GPU, `&codebook_v2` on CPU).
pub inline fn rowPartG8Lut(row: anytype, comptime elems: u32, lut: anytype, acts: anytype, act_scales: anytype, member: u32) f32 {
    const sub_blocks = elems / act.sub_elems;
    // Fast path `elems == 2048` (4 sub-blocks per lane, all inside 1 block of 256):
    // 1 x LDG.E.128 + 1 x LDG.E.16 -> 8 x LDS.64 + 16 x dp4a!
    if (comptime sub_blocks == 4 * row_lanes) {
        const first_sub = member * 4;
        const block: usize = member / 4;
        const words = loadSubWords4(row, elems, first_sub);
        const scale = loadScaleG8(row, elems, block);
        float.loadsIssued();
        var acc: f32 = 0;
        inline for (0..4) |s| {
            const sub = first_sub + @as(u32, @intCast(s));
            const w = decodeSub16(lut, words[s]);
            acc = @mulAdd(f32, @floatFromInt(act.subSum(w, acts + sub * act.words)), act_scales[sub], acc);
        }
        return acc * scale;
    }
    // Fast path `elems == 512` (1 sub-block per lane, coalesced 128 B/warp LDG.E.32):
    if (comptime sub_blocks == row_lanes) {
        const word = loadSubWord1(row, member);
        const scale = loadScaleG8(row, elems, member / 16);
        float.loadsIssued();
        const w = decodeSub16(lut, word);
        return @as(f32, @floatFromInt(act.subSum(w, acts + member * act.words))) * (scale * act_scales[member]);
    }
    const share = rowLoadG8(row, elems, member);
    return rowUseG8Lut(elems, share, lut, acts, act_scales, member);
}

/// Same as `rowPartG8Lut` using the constant `codebook_v2` directly.
pub inline fn rowPartG8(row: anytype, comptime elems: u32, acts: anytype, act_scales: anytype, member: u32) f32 {
    return rowPartG8Lut(row, elems, &codebook_v2, acts, act_scales, member);
}

/// Dual-row pipelined `g8i8` dot product for fused MoE `gate + up` (`elems == 2048`):
/// issues both rows' `LDG.E.128` + F16 scales upfront, then reuses decoded weights
/// across every active token in `row_mask` (`max_rows` in 1..8).
pub inline fn rowPartsG8PairLut(
    comptime max_rows: u32,
    gate_row: anytype,
    up_row: anytype,
    comptime elems: u32,
    row_mask: u32,
    lut: anytype,
    acts_ptrs: anytype,
    scales_ptrs: anytype,
    member: u32,
) struct { gate: [max_rows]f32, up: [max_rows]f32 } {
    comptime std.debug.assert(max_rows >= 1 and max_rows <= 8);
    var gate_acc: [max_rows]f32 = @splat(0);
    var up_acc: [max_rows]f32 = @splat(0);
    const sub_blocks = elems / act.sub_elems;
    if (comptime sub_blocks == 4 * row_lanes) {
        const first_sub = member * 4;
        const block: usize = member / 4;
        const gw = loadSubWords4(gate_row, elems, first_sub);
        const gs = loadScaleG8(gate_row, elems, block);
        const uw = loadSubWords4(up_row, elems, first_sub);
        const us = loadScaleG8(up_row, elems, block);
        float.loadsIssued();

        inline for (0..4) |s| {
            const sub = first_sub + @as(u32, @intCast(s));
            const wg = decodeSub16(lut, gw[s]);
            inline for (0..max_rows) |token| {
                if ((row_mask & (@as(u32, 1) << @intCast(token))) != 0) {
                    gate_acc[token] = @mulAdd(f32, @floatFromInt(act.subSum(wg, acts_ptrs[token] + sub * act.words)), scales_ptrs[token][sub], gate_acc[token]);
                }
            }
        }
        inline for (0..4) |s| {
            const sub = first_sub + @as(u32, @intCast(s));
            const wu = decodeSub16(lut, uw[s]);
            inline for (0..max_rows) |token| {
                if ((row_mask & (@as(u32, 1) << @intCast(token))) != 0) {
                    up_acc[token] = @mulAdd(f32, @floatFromInt(act.subSum(wu, acts_ptrs[token] + sub * act.words)), scales_ptrs[token][sub], up_acc[token]);
                }
            }
        }
        inline for (0..max_rows) |token| {
            if ((row_mask & (@as(u32, 1) << @intCast(token))) != 0) {
                gate_acc[token] *= gs;
                up_acc[token] *= us;
            }
        }
        return .{ .gate = gate_acc, .up = up_acc };
    }
    const g_share = rowLoadG8(gate_row, elems, member);
    const u_share = rowLoadG8(up_row, elems, member);
    inline for (0..max_rows) |token| {
        if ((row_mask & (@as(u32, 1) << @intCast(token))) != 0) {
            gate_acc[token] = rowUseG8Lut(elems, g_share, lut, acts_ptrs[token], scales_ptrs[token], member);
            up_acc[token] = rowUseG8Lut(elems, u_share, lut, acts_ptrs[token], scales_ptrs[token], member);
        }
    }
    return .{ .gate = gate_acc, .up = up_acc };
}

/// Full-row dot product of one repacked SoA `g8i8` row with a quantised operand.
pub inline fn dotRowG8(row: anytype, comptime elems: u32, acts: anytype, act_scales: anytype) f32 {
    var parts: [row_lanes]f32 = undefined;
    for (&parts, 0..) |*part, member| part.* = rowPartG8(row, elems, acts, act_scales, @intCast(member));
    return group.sum(row_lanes, &parts);
}

const testing = std.testing;

test "applySign4 is bit-exact for all magnitudes [0..63] and sign masks [0..15]" {
    for (0..16) |s4| {
        for ([_]u8{ 0, 1, 6, 17, 31, 63 }) |b0| {
            for ([_]u8{ 0, 7, 42, 63 }) |b1| {
                const b2: u8 = if ((b0 & 1) == 0) 0 else 55;
                const b3: u8 = if ((b1 & 1) == 0) 63 else 12;
                const w: u32 = @as(u32, b0) | (@as(u32, b1) << 8) | (@as(u32, b2) << 16) | (@as(u32, b3) << 24);
                const got = applySign4(w, @intCast(s4));
                const bytes = [4]u8{ b0, b1, b2, b3 };
                inline for (0..4) |k| {
                    const got_i8: i8 = @bitCast(@as(u8, @truncate(got >> (8 * k))));
                    const want_i8: i8 = if (((s4 >> k) & 1) != 0) -@as(i8, @intCast(bytes[k])) else @as(i8, @intCast(bytes[k]));
                    try testing.expectEqual(want_i8, got_i8);
                }
            }
        }
    }
    // Exhaustive check: `decodePair8Fast` == `decodePair8` for all 256 x 256 (idx, sign) on `codebook_v2`.
    for (0..256) |idx| {
        for (0..256) |sign| {
            try testing.expectEqual(
                decodePair8(&codebook_v2, @intCast(idx), @intCast(sign)),
                decodePair8Fast(&codebook_v2, @intCast(idx), @intCast(sign)),
            );
        }
    }
}

test "g8i8 codebook entries stay within [6..63] and dotRowG8 matches exact f64" {
    for (codebook_v2) |pair| {
        inline for (0..2) |h| {
            inline for (0..4) |b| {
                const v: u8 = @truncate(pair[h] >> (8 * b));
                try testing.expect(v >= 6 and v <= 63);
            }
        }
    }

    inline for (.{ 512, 2048 }) |elems| {
        const blocks = elems / block_elems;
        var prng: std.Random.DefaultPrng = .init(0x6818_0000 + elems);
        const rng = prng.random();
        var file_row: [blocks * block_bytes]u8 = undefined;
        var exact_w: [elems]f32 = undefined;

        for (0..blocks) |b| {
            const dst = file_row[b * block_bytes ..][0..block_bytes];
            const sc: f16 = @floatCast(0.002 + rng.float(f32) * 0.01);
            std.mem.writeInt(u16, dst[0..2], @bitCast(sc), .little);
            for (2..block_bytes) |k| dst[k] = rng.int(u8);
            decodeBlock(dst, exact_w[b * block_elems ..][0..block_elems]);
        }

        var dev_row: [blocks * block_bytes]u8 align(16) = undefined;
        repackRow(&file_row, &dev_row);

        var x: [elems]f32 = undefined;
        for (&x) |*val| val.* = rng.floatNorm(f32);
        const subs = elems / act.sub_elems;
        var acts: [subs * act.words]u32 = undefined;
        var act_scales: [subs]f32 = undefined;
        var act_sums: [subs]i32 = undefined;
        for (0..subs) |sub| act.quantizeSub(act_order, x[sub * 16 ..].ptr, acts[sub * act.words ..].ptr, &act_scales[sub], &act_sums[sub]);

        var exact: f64 = 0;
        var mag: f64 = 0;
        for (exact_w, x) |w, xv| {
            exact += @as(f64, w) * @as(f64, xv);
            mag += @abs(@as(f64, w) * @as(f64, xv));
        }
        const dev_ptr: [*]align(16) const u8 = &dev_row;
        const got = dotRowG8(dev_ptr, elems, @as([*]const u32, &acts), @as([*]const f32, &act_scales));
        const tol: f64 = if (act.bits == 8) 2e-2 else 1e-4;
        try testing.expect(@abs(@as(f64, got) - exact) < tol * mag);
    }

    // Verify `decodeQuad4` matches `decodeSub16` for every `tid in 0..3`.
    const sample_word: u32 = 0x5a_7f_c3_12;
    const sub16 = decodeSub16(&codebook_v2, sample_word);
    for (0..4) |tid| {
        try testing.expectEqual(sub16[tid], decodeQuad4(&codebook_v2, sample_word, @intCast(tid)));
    }
}
