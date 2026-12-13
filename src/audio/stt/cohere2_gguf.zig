//! Runtime layout-compatible GGUF v3 parser, tensor directory, and tokenizer
//! for **Cohere Transcribe 2.0 Nano** (`cohere-transcribe-v2`, `#73`).
//!
//! Reuses `weights.gguf` directly (zero duplicated GGUF parsing), validates all
//! 915 encoder/decoder tensors for `Q8_0`, `Q4_K`, `F16`, and `F32`, loads
//! `fe.window` and `fe.mel_fb` straight from the checkpoint, and provides the
//! 6-token decoder prompt builder + SentencePiece detokenizer.

const std = @import("std");
const weights = @import("weights");
const quant = @import("quant");
const mel = @import("../mel.zig");

const Allocator = std.mem.Allocator;
const gguf = weights.gguf;

/// Expected `general.architecture` string inside Cohere Transcribe 2.0 GGUF files.
pub const expected_arch: []const u8 = "cohere-transcribe-v2";

/// Resolved byte range & format of one validated tensor in the GGUF data section.
pub const TensorRef = struct {
    /// Byte offset relative to the start of the GGUF tensor data section (`header.data_offset`).
    offset: u64,
    /// Byte size of the quantized/raw tensor payload.
    bytes: u64,
    /// Element storage format (`f32`, `f16`, `q8_0`, `q4_k`).
    format: quant.Format,
    /// Number of dimensions (1..4).
    n_dims: u8,
    /// GGML dimension order `(ne0, ne1, ne2, ne3)`.
    dims: [gguf.max_dims]u64,
};

/// Architectural hyperparameters parsed from `cohere_transcribe_v2.*` GGUF metadata.
pub const HyperParams = struct {
    vocab_size: u32,
    enc_layers: u32,
    enc_d_model: u32,
    enc_heads: u32,
    enc_head_dim: u32,
    enc_ffn_dim: u32,
    enc_conv_kernel: u32,
    subsampling_factor: u32,
    subsampling_channels: u32,
    enc_rms_eps: f32,
    enc_rope_theta: f32,
    ff_residual_scale: f32,
    enc_qk_norm: bool,

    dec_layers: u32,
    dec_d_model: u32,
    dec_heads: u32,
    dec_kv_heads: u32,
    dec_head_dim: u32,
    dec_ffn_dim: u32,
    dec_max_ctx: u32,
    dec_rms_eps: f32,
    dec_rope_theta: f32,
    dec_start_token_id: u32,
    dec_max_length: u32,
    residual_stream_scale: f32,

    mel_cfg: mel.Config,

    bos_token_id: u32,
    eos_token_id: u32,
    pad_token_id: u32,
    unk_token_id: u32,
};

/// Validated tensor references for one FastConformer encoder layer (`enc.blk.<l>.*`).
pub const EncoderLayerRefs = struct {
    ff1_norm: TensorRef,
    ff1_gate: TensorRef,
    ff1_gate_bias: TensorRef,
    ff1_up: TensorRef,
    ff1_up_bias: TensorRef,
    ff1_down: TensorRef,
    ff1_down_bias: TensorRef,

    attn_norm: TensorRef,
    attn_q: TensorRef,
    attn_k: TensorRef,
    attn_v: TensorRef,
    attn_q_norm: TensorRef,
    attn_k_norm: TensorRef,
    attn_out: TensorRef,
    attn_out_bias: TensorRef,

    conv_norm: TensorRef,
    conv_pw1: TensorRef,
    conv_pw1_bias: TensorRef,
    conv_dw: TensorRef,
    conv_dw_bias: TensorRef,
    conv_bn_weight: TensorRef,
    conv_bn_bias: TensorRef,
    conv_bn_mean: TensorRef,
    conv_bn_var: TensorRef,
    conv_pw2: TensorRef,
    conv_pw2_bias: TensorRef,

    ff2_norm: TensorRef,
    ff2_gate: TensorRef,
    ff2_gate_bias: TensorRef,
    ff2_up: TensorRef,
    ff2_up_bias: TensorRef,
    ff2_down: TensorRef,
    ff2_down_bias: TensorRef,
};

/// Validated tensor references for one GQA + cross-attention decoder layer (`dec.blk.<l>.*`).
pub const DecoderLayerRefs = struct {
    attn_norm: TensorRef,
    attn_q: TensorRef,
    attn_k: TensorRef,
    attn_v: TensorRef,
    attn_o: TensorRef,
    attn_q_norm: TensorRef,
    attn_k_norm: TensorRef,

    cross_norm: TensorRef,
    cross_q: TensorRef,
    cross_k: TensorRef,
    cross_v: TensorRef,
    cross_o: TensorRef,
    cross_q_norm: TensorRef,
    cross_k_norm: TensorRef,

    ffn_norm: TensorRef,
    ffn_gate: TensorRef,
    ffn_up: TensorRef,
    ffn_down: TensorRef,
};

/// All validated tensor offsets for Cohere Transcribe 2.0 inference (frontend + encoder + decoder).
pub const ModelTensors = struct {
    fe_mel_fb: TensorRef,
    fe_window: TensorRef,

    pre_conv0_w: TensorRef,
    pre_conv0_b: TensorRef,
    pre_conv2_w: TensorRef,
    pre_conv2_b: TensorRef,
    pre_conv3_w: TensorRef,
    pre_conv3_b: TensorRef,
    pre_conv5_w: TensorRef,
    pre_conv5_b: TensorRef,
    pre_conv6_w: TensorRef,
    pre_conv6_b: TensorRef,
    pre_out_w: TensorRef,
    pre_out_b: TensorRef,

    enc_layers: []EncoderLayerRefs,
    enc_out_norm: TensorRef,
    enc_bridge: TensorRef,

    dec_emb: TensorRef,
    dec_layers: []DecoderLayerRefs,
    dec_out_norm: TensorRef,

    /// Releases layer reference slices.
    pub fn deinit(self: *ModelTensors, gpa: Allocator) void {
        gpa.free(self.enc_layers);
        gpa.free(self.dec_layers);
        self.* = undefined;
    }
};

/// Embedded SentencePiece/BPE vocabulary and Cohere Transcribe 2.0 prompt builder.
pub const Tokenizer = struct {
    /// Arena owning all decoded vocabulary token strings.
    arena: std.heap.ArenaAllocator,
    tokens: []const []const u8,
    start_id: u32,
    start_of_context_id: u32,
    start_of_transcript_id: u32,
    pnc_id: u32,
    nopnc_id: u32,
    clean_id: u32,
    verbatim_id: u32,
    unklang_id: u32,
    eos_id: u32,
    nospeech_id: u32,

    /// Builds a `Tokenizer` by cloning `vocab` tokens and resolving Cohere2 special IDs.
    pub fn init(gpa: Allocator, vocab: []const []const u8, start_token_id: u32, eos_token_id: u32) Error!Tokenizer {
        var arena = std.heap.ArenaAllocator.init(gpa);
        errdefer arena.deinit();
        const a = arena.allocator();

        const owned = try a.alloc([]const u8, vocab.len);
        for (vocab, 0..) |tok, i| {
            owned[i] = try a.dupe(u8, tok);
        }

        const start_of_context = findTokenId(owned, "<|startofcontext|>") orelse return error.MissingSpecialToken;
        const start_of_transcript = findTokenId(owned, "<|startoftranscript|>") orelse return error.MissingSpecialToken;
        const pnc = findTokenId(owned, "<|pnc|>") orelse return error.MissingSpecialToken;
        const nopnc = findTokenId(owned, "<|nopnc|>") orelse return error.MissingSpecialToken;
        const clean = findTokenId(owned, "<|clean|>") orelse return error.MissingSpecialToken;
        const verbatim = findTokenId(owned, "<|verbatim|>") orelse return error.MissingSpecialToken;
        const unklang = findTokenId(owned, "<|unklang|>") orelse return error.MissingSpecialToken;
        const nospeech = findTokenId(owned, "<|nospeech|>") orelse 1;

        if (start_token_id >= owned.len or eos_token_id >= owned.len) return error.MissingSpecialToken;

        return .{
            .arena = arena,
            .tokens = owned,
            .start_id = start_token_id,
            .start_of_context_id = start_of_context,
            .start_of_transcript_id = start_of_transcript,
            .pnc_id = pnc,
            .nopnc_id = nopnc,
            .clean_id = clean,
            .verbatim_id = verbatim,
            .unklang_id = unklang,
            .eos_id = eos_token_id,
            .nospeech_id = nospeech,
        };
    }

    /// Releases the vocabulary arena.
    pub fn deinit(self: *Tokenizer) void {
        self.arena.deinit();
        self.* = undefined;
    }

    /// Resolves a language tag like `"fr"` or `"en"` to `<|fr|>` / `<|en|>`, or `unklang_id` for `null`/`"auto"`.
    pub fn resolveLanguageToken(self: *const Tokenizer, language_opt: ?[]const u8) u32 {
        const raw = language_opt orelse return self.unklang_id;
        const trimmed = std.mem.trim(u8, raw, " \t\r\n");
        if (trimmed.len == 0 or std.ascii.eqlIgnoreCase(trimmed, "auto")) return self.unklang_id;
        var buf: [32]u8 = undefined;
        if (trimmed.len + 4 > buf.len) return self.unklang_id;
        buf[0] = '<';
        buf[1] = '|';
        for (trimmed, 0..) |c, i| buf[2 + i] = std.ascii.toLower(c);
        buf[2 + trimmed.len] = '|';
        buf[3 + trimmed.len] = '>';
        const tag = buf[0 .. 4 + trimmed.len];
        return findTokenId(self.tokens, tag) orelse self.unklang_id;
    }

    /// Builds the exact 6-token Cohere Transcribe 2.0 decoder prompt prefix:
    /// `[▁, <|startofcontext|>, <|startoftranscript|>, <|pnc|>/<|nopnc|>, <|clean|>/<|verbatim|>, <|lang|>]`.
    pub fn buildPrompt(self: *const Tokenizer, language_opt: ?[]const u8, clean_mode: bool, pnc: bool) [6]u32 {
        return .{
            self.start_id,
            self.start_of_context_id,
            self.start_of_transcript_id,
            if (pnc) self.pnc_id else self.nopnc_id,
            if (clean_mode) self.clean_id else self.verbatim_id,
            self.resolveLanguageToken(language_opt),
        };
    }

    /// Detokenizes generated decoder token IDs into clean UTF-8 text:
    /// stops at `eos_id`, ignores `<|...|>` control tokens, replaces SentencePiece
    /// `▁` (`\xE2\x96\x81`) with ASCII space, and trims leading whitespace.
    pub fn decode(self: *const Tokenizer, gpa: Allocator, ids: []const u32) Allocator.Error![]u8 {
        var out: std.ArrayList(u8) = .empty;
        errdefer out.deinit(gpa);

        const sp_space = "\xe2\x96\x81";
        for (ids) |id| {
            if (id == self.eos_id) break;
            if (id == self.nospeech_id or id >= self.tokens.len) continue;
            const piece = self.tokens[id];
            if (piece.len >= 4 and std.mem.startsWith(u8, piece, "<|") and std.mem.endsWith(u8, piece, "|>")) {
                continue;
            }
            if (std.mem.eql(u8, piece, "<unk>") or std.mem.eql(u8, piece, "<pad>")) continue;

            var i: usize = 0;
            while (i < piece.len) {
                if (i + 3 <= piece.len and std.mem.eql(u8, piece[i .. i + 3], sp_space)) {
                    try out.append(gpa, ' ');
                    i += 3;
                } else {
                    try out.append(gpa, piece[i]);
                    i += 1;
                }
            }
        }

        const trimmed = std.mem.trim(u8, out.items, " \t\r\n");
        const final = try gpa.dupe(u8, trimmed);
        out.deinit(gpa);
        return final;
    }
};

/// Parsed & validated Cohere Transcribe 2.0 GGUF model descriptor (CPU metadata + filterbank + tokenizer).
pub const LoadedModel = struct {
    params: HyperParams,
    data_offset: u64,
    file_size: u64,
    tensors: ModelTensors,
    filterbank: mel.Filterbank,
    tokenizer: Tokenizer,

    /// Releases all CPU allocations owned by this model descriptor.
    pub fn deinit(self: *LoadedModel, gpa: Allocator) void {
        self.tensors.deinit(gpa);
        self.filterbank.deinit(gpa);
        self.tokenizer.deinit();
        self.* = undefined;
    }
};

/// Errors returned while validating or loading a Cohere Transcribe 2.0 GGUF checkpoint.
pub const Error = error{
    ArchMismatch,
    MissingMetadata,
    InvalidHyperParams,
    MissingTensor,
    TensorShapeMismatch,
    UnsupportedTensorFormat,
    MissingSpecialToken,
    IoFailed,
    OutOfMemory,
} || gguf.ParseFileError || mel.Error;

/// Opens `path`, parses and validates its GGUF v3 header, resolves all encoder/decoder
/// tensor offsets, extracts `fe.window` and `fe.mel_fb`, and initializes `Tokenizer`.
pub fn loadFile(gpa: Allocator, io: std.Io, path: []const u8) Error!LoadedModel {
    var diag: gguf.Diagnostic = .{};
    var header = try gguf.parseFile(gpa, io, std.Io.Dir.cwd(), path, &diag);
    defer header.deinit();

    const arch = header.getString("general.architecture") catch return error.MissingMetadata;
    if (!std.mem.eql(u8, arch, expected_arch)) return error.ArchMismatch;

    const params = try parseHyperParams(&header);
    var tensors = try resolveModelTensors(gpa, &header, params);
    errdefer tensors.deinit(gpa);

    const vocab_arr = header.getArray("tokenizer.ggml.tokens") catch return error.MissingMetadata;
    const vocab_strs = switch (vocab_arr) {
        .string => |s| s,
        else => return error.MissingMetadata,
    };
    var tokenizer = try Tokenizer.init(gpa, vocab_strs, params.dec_start_token_id, params.eos_token_id);
    errdefer tokenizer.deinit();

    // Load exact `fe.window` and `fe.mel_fb` float32 tensors directly from the GGUF file.
    var filterbank = try loadFilterbankFromFile(gpa, io, path, header.data_offset, params.mel_cfg, tensors.fe_window, tensors.fe_mel_fb);
    errdefer filterbank.deinit(gpa);

    return .{
        .params = params,
        .data_offset = header.data_offset,
        .file_size = header.file_size,
        .tensors = tensors,
        .filterbank = filterbank,
        .tokenizer = tokenizer,
    };
}

fn parseHyperParams(h: *const gguf.Header) Error!HyperParams {
    const vocab_size = getU32(h, "cohere_transcribe_v2.vocab_size") catch return error.MissingMetadata;
    const enc_layers = getU32(h, "cohere_transcribe_v2.encoder.n_layers") catch return error.MissingMetadata;
    const enc_d_model = getU32(h, "cohere_transcribe_v2.encoder.d_model") catch return error.MissingMetadata;
    const enc_heads = getU32(h, "cohere_transcribe_v2.encoder.n_heads") catch return error.MissingMetadata;
    const enc_head_dim = getU32(h, "cohere_transcribe_v2.encoder.head_dim") catch return error.MissingMetadata;
    const enc_ffn_dim = getU32(h, "cohere_transcribe_v2.encoder.ffn_dim") catch return error.MissingMetadata;
    const enc_conv_kernel = getU32(h, "cohere_transcribe_v2.encoder.conv_kernel") catch return error.MissingMetadata;
    const subsampling_factor = getU32(h, "cohere_transcribe_v2.encoder.subsampling_factor") catch return error.MissingMetadata;
    const subsampling_channels = getU32(h, "cohere_transcribe_v2.encoder.subsampling_channels") catch return error.MissingMetadata;
    const enc_rms_eps = getF32(h, "cohere_transcribe_v2.encoder.rms_norm_eps") catch 1e-6;
    const enc_rope_theta = getF32(h, "cohere_transcribe_v2.encoder.rope_theta") catch 10000.0;
    const ff_residual_scale = getF32(h, "cohere_transcribe_v2.encoder.ff_residual_scale") catch 0.5;
    const enc_qk_norm = getBool(h, "cohere_transcribe_v2.encoder.qk_norm") catch true;

    const dec_layers = getU32(h, "cohere_transcribe_v2.decoder.n_layers") catch return error.MissingMetadata;
    const dec_d_model = getU32(h, "cohere_transcribe_v2.decoder.d_model") catch return error.MissingMetadata;
    const dec_heads = getU32(h, "cohere_transcribe_v2.decoder.n_heads") catch return error.MissingMetadata;
    const dec_kv_heads = getU32(h, "cohere_transcribe_v2.decoder.n_kv_heads") catch return error.MissingMetadata;
    const dec_head_dim = getU32(h, "cohere_transcribe_v2.decoder.head_dim") catch return error.MissingMetadata;
    const dec_ffn_dim = getU32(h, "cohere_transcribe_v2.decoder.ffn_dim") catch return error.MissingMetadata;
    const dec_max_ctx = getU32(h, "cohere_transcribe_v2.decoder.max_ctx") catch 4096;
    const dec_rms_eps = getF32(h, "cohere_transcribe_v2.decoder.rms_norm_eps") catch 1e-6;
    const dec_rope_theta = getF32(h, "cohere_transcribe_v2.decoder.rope_theta") catch 10000.0;
    const dec_start_token_id = getU32(h, "cohere_transcribe_v2.decoder.start_token_id") catch return error.MissingMetadata;
    const dec_max_length = getU32(h, "cohere_transcribe_v2.decoder.max_length") catch 512;
    const residual_stream_scale = getF32(h, "cohere_transcribe_v2.residual_stream_scale") catch 64.0;

    const sample_rate = getU32(h, "cohere_transcribe_v2.audio.sample_rate") catch 16_000;
    const n_mels = getU32(h, "cohere_transcribe_v2.audio.n_mels") catch 128;
    const n_fft = getU32(h, "cohere_transcribe_v2.audio.n_fft") catch 512;
    const hop_length = getU32(h, "cohere_transcribe_v2.audio.hop_length") catch 160;
    const win_length = getU32(h, "cohere_transcribe_v2.audio.win_length") catch 400;
    const preemphasis = getF32(h, "cohere_transcribe_v2.audio.preemphasis") catch 0.97;
    const dither = getF32(h, "cohere_transcribe_v2.audio.dither") catch 1.0e-5;

    const bos_id = getU32(h, "tokenizer.ggml.bos_token_id") catch 4;
    const eos_id = getU32(h, "tokenizer.ggml.eos_token_id") catch 3;
    const pad_id = getU32(h, "tokenizer.ggml.padding_token_id") catch 2;
    const unk_id = getU32(h, "tokenizer.ggml.unknown_token_id") catch 0;

    if (enc_layers == 0 or dec_layers == 0 or enc_heads * enc_head_dim != enc_d_model or dec_heads * dec_head_dim != dec_d_model) {
        return error.InvalidHyperParams;
    }
    if (dec_kv_heads == 0 or (dec_heads % dec_kv_heads) != 0) return error.InvalidHyperParams;
    if (subsampling_factor != 8 or (n_mels % subsampling_factor) != 0) return error.InvalidHyperParams;

    return .{
        .vocab_size = vocab_size,
        .enc_layers = enc_layers,
        .enc_d_model = enc_d_model,
        .enc_heads = enc_heads,
        .enc_head_dim = enc_head_dim,
        .enc_ffn_dim = enc_ffn_dim,
        .enc_conv_kernel = enc_conv_kernel,
        .subsampling_factor = subsampling_factor,
        .subsampling_channels = subsampling_channels,
        .enc_rms_eps = enc_rms_eps,
        .enc_rope_theta = enc_rope_theta,
        .ff_residual_scale = ff_residual_scale,
        .enc_qk_norm = enc_qk_norm,
        .dec_layers = dec_layers,
        .dec_d_model = dec_d_model,
        .dec_heads = dec_heads,
        .dec_kv_heads = dec_kv_heads,
        .dec_head_dim = dec_head_dim,
        .dec_ffn_dim = dec_ffn_dim,
        .dec_max_ctx = dec_max_ctx,
        .dec_rms_eps = dec_rms_eps,
        .dec_rope_theta = dec_rope_theta,
        .dec_start_token_id = dec_start_token_id,
        .dec_max_length = dec_max_length,
        .residual_stream_scale = residual_stream_scale,
        .mel_cfg = .{
            .sample_rate = sample_rate,
            .n_mels = n_mels,
            .n_fft = n_fft,
            .hop_length = hop_length,
            .win_length = win_length,
            .preemphasis = preemphasis,
            .dither = dither,
        },
        .bos_token_id = bos_id,
        .eos_token_id = eos_id,
        .pad_token_id = pad_id,
        .unk_token_id = unk_id,
    };
}

fn resolveModelTensors(gpa: Allocator, h: *const gguf.Header, p: HyperParams) Error!ModelTensors {
    const enc_layers = try gpa.alloc(EncoderLayerRefs, p.enc_layers);
    errdefer gpa.free(enc_layers);
    const dec_layers = try gpa.alloc(DecoderLayerRefs, p.dec_layers);
    errdefer gpa.free(dec_layers);

    const n_bins = p.mel_cfg.nBins();
    const sc = p.subsampling_channels;
    const pre_in = sc * (p.mel_cfg.n_mels / p.subsampling_factor);
    const ed = p.enc_d_model;
    const ef = p.enc_ffn_dim;
    const dd = p.dec_d_model;
    const df = p.dec_ffn_dim;
    const dkv = p.dec_kv_heads * p.dec_head_dim;

    var name_buf: [64]u8 = undefined;
    for (0..p.enc_layers) |l| {
        enc_layers[l] = .{
            .ff1_norm = try reqF32(h, try fmtName(&name_buf, "enc.blk.{d}.ff1.norm.weight", .{l}), &.{ed}),
            .ff1_gate = try reqMatrix(h, try fmtName(&name_buf, "enc.blk.{d}.ff1.gate.weight", .{l}), ed, ef),
            .ff1_gate_bias = try reqF32(h, try fmtName(&name_buf, "enc.blk.{d}.ff1.gate.bias", .{l}), &.{ef}),
            .ff1_up = try reqMatrix(h, try fmtName(&name_buf, "enc.blk.{d}.ff1.up.weight", .{l}), ed, ef),
            .ff1_up_bias = try reqF32(h, try fmtName(&name_buf, "enc.blk.{d}.ff1.up.bias", .{l}), &.{ef}),
            .ff1_down = try reqMatrix(h, try fmtName(&name_buf, "enc.blk.{d}.ff1.down.weight", .{l}), ef, ed),
            .ff1_down_bias = try reqF32(h, try fmtName(&name_buf, "enc.blk.{d}.ff1.down.bias", .{l}), &.{ed}),

            .attn_norm = try reqF32(h, try fmtName(&name_buf, "enc.blk.{d}.attn.norm.weight", .{l}), &.{ed}),
            .attn_q = try reqMatrix(h, try fmtName(&name_buf, "enc.blk.{d}.attn.q.weight", .{l}), ed, ed),
            .attn_k = try reqMatrix(h, try fmtName(&name_buf, "enc.blk.{d}.attn.k.weight", .{l}), ed, ed),
            .attn_v = try reqMatrix(h, try fmtName(&name_buf, "enc.blk.{d}.attn.v.weight", .{l}), ed, ed),
            .attn_q_norm = try reqF32(h, try fmtName(&name_buf, "enc.blk.{d}.attn.q_norm.weight", .{l}), &.{p.enc_head_dim}),
            .attn_k_norm = try reqF32(h, try fmtName(&name_buf, "enc.blk.{d}.attn.k_norm.weight", .{l}), &.{p.enc_head_dim}),
            .attn_out = try reqMatrix(h, try fmtName(&name_buf, "enc.blk.{d}.attn.out.weight", .{l}), ed, ed),
            .attn_out_bias = try reqF32(h, try fmtName(&name_buf, "enc.blk.{d}.attn.out.bias", .{l}), &.{ed}),

            .conv_norm = try reqF32(h, try fmtName(&name_buf, "enc.blk.{d}.conv.norm.weight", .{l}), &.{ed}),
            .conv_pw1 = try reqMatrix(h, try fmtName(&name_buf, "enc.blk.{d}.conv.pw1.weight", .{l}), ed, ed * 2),
            .conv_pw1_bias = try reqF32(h, try fmtName(&name_buf, "enc.blk.{d}.conv.pw1.bias", .{l}), &.{ed * 2}),
            .conv_dw = try reqF32(h, try fmtName(&name_buf, "enc.blk.{d}.conv.dw.weight", .{l}), &.{ p.enc_conv_kernel, 1, ed }),
            .conv_dw_bias = try reqF32(h, try fmtName(&name_buf, "enc.blk.{d}.conv.dw.bias", .{l}), &.{ed}),
            .conv_bn_weight = try reqF32(h, try fmtName(&name_buf, "enc.blk.{d}.conv.bn.weight", .{l}), &.{ed}),
            .conv_bn_bias = try reqF32(h, try fmtName(&name_buf, "enc.blk.{d}.conv.bn.bias", .{l}), &.{ed}),
            .conv_bn_mean = try reqF32(h, try fmtName(&name_buf, "enc.blk.{d}.conv.bn.mean", .{l}), &.{ed}),
            .conv_bn_var = try reqF32(h, try fmtName(&name_buf, "enc.blk.{d}.conv.bn.var", .{l}), &.{ed}),
            .conv_pw2 = try reqMatrix(h, try fmtName(&name_buf, "enc.blk.{d}.conv.pw2.weight", .{l}), ed, ed),
            .conv_pw2_bias = try reqF32(h, try fmtName(&name_buf, "enc.blk.{d}.conv.pw2.bias", .{l}), &.{ed}),

            .ff2_norm = try reqF32(h, try fmtName(&name_buf, "enc.blk.{d}.ff2.norm.weight", .{l}), &.{ed}),
            .ff2_gate = try reqMatrix(h, try fmtName(&name_buf, "enc.blk.{d}.ff2.gate.weight", .{l}), ed, ef),
            .ff2_gate_bias = try reqF32(h, try fmtName(&name_buf, "enc.blk.{d}.ff2.gate.bias", .{l}), &.{ef}),
            .ff2_up = try reqMatrix(h, try fmtName(&name_buf, "enc.blk.{d}.ff2.up.weight", .{l}), ed, ef),
            .ff2_up_bias = try reqF32(h, try fmtName(&name_buf, "enc.blk.{d}.ff2.up.bias", .{l}), &.{ef}),
            .ff2_down = try reqMatrix(h, try fmtName(&name_buf, "enc.blk.{d}.ff2.down.weight", .{l}), ef, ed),
            .ff2_down_bias = try reqF32(h, try fmtName(&name_buf, "enc.blk.{d}.ff2.down.bias", .{l}), &.{ed}),
        };
    }

    for (0..p.dec_layers) |l| {
        dec_layers[l] = .{
            .attn_norm = try reqF32(h, try fmtName(&name_buf, "dec.blk.{d}.attn_norm.weight", .{l}), &.{dd}),
            .attn_q = try reqMatrix(h, try fmtName(&name_buf, "dec.blk.{d}.attn_q.weight", .{l}), dd, dd),
            .attn_k = try reqMatrix(h, try fmtName(&name_buf, "dec.blk.{d}.attn_k.weight", .{l}), dd, dkv),
            .attn_v = try reqMatrix(h, try fmtName(&name_buf, "dec.blk.{d}.attn_v.weight", .{l}), dd, dkv),
            .attn_o = try reqMatrix(h, try fmtName(&name_buf, "dec.blk.{d}.attn_o.weight", .{l}), dd, dd),
            .attn_q_norm = try reqF32(h, try fmtName(&name_buf, "dec.blk.{d}.attn_q_norm.weight", .{l}), &.{p.dec_head_dim}),
            .attn_k_norm = try reqF32(h, try fmtName(&name_buf, "dec.blk.{d}.attn_k_norm.weight", .{l}), &.{p.dec_head_dim}),

            .cross_norm = try reqF32(h, try fmtName(&name_buf, "dec.blk.{d}.cross_norm.weight", .{l}), &.{dd}),
            .cross_q = try reqMatrix(h, try fmtName(&name_buf, "dec.blk.{d}.cross_q.weight", .{l}), dd, dd),
            .cross_k = try reqMatrix(h, try fmtName(&name_buf, "dec.blk.{d}.cross_k.weight", .{l}), dd, dd),
            .cross_v = try reqMatrix(h, try fmtName(&name_buf, "dec.blk.{d}.cross_v.weight", .{l}), dd, dd),
            .cross_o = try reqMatrix(h, try fmtName(&name_buf, "dec.blk.{d}.cross_o.weight", .{l}), dd, dd),
            .cross_q_norm = try reqF32(h, try fmtName(&name_buf, "dec.blk.{d}.cross_q_norm.weight", .{l}), &.{p.dec_head_dim}),
            .cross_k_norm = try reqF32(h, try fmtName(&name_buf, "dec.blk.{d}.cross_k_norm.weight", .{l}), &.{p.dec_head_dim}),

            .ffn_norm = try reqF32(h, try fmtName(&name_buf, "dec.blk.{d}.ffn_norm.weight", .{l}), &.{dd}),
            .ffn_gate = try reqMatrix(h, try fmtName(&name_buf, "dec.blk.{d}.ffn_gate.weight", .{l}), dd, df),
            .ffn_up = try reqMatrix(h, try fmtName(&name_buf, "dec.blk.{d}.ffn_up.weight", .{l}), dd, df),
            .ffn_down = try reqMatrix(h, try fmtName(&name_buf, "dec.blk.{d}.ffn_down.weight", .{l}), df, dd),
        };
    }

    return .{
        .fe_mel_fb = try reqF32(h, "fe.mel_fb", &.{ n_bins, p.mel_cfg.n_mels }),
        .fe_window = try reqF32(h, "fe.window", &.{p.mel_cfg.win_length}),

        .pre_conv0_w = try reqF32(h, "enc.pre.conv.0.weight", &.{ 3, 3, 1, sc }),
        .pre_conv0_b = try reqF32(h, "enc.pre.conv.0.bias", &.{sc}),
        .pre_conv2_w = try reqF32(h, "enc.pre.conv.2.weight", &.{ 3, 3, 1, sc }),
        .pre_conv2_b = try reqF32(h, "enc.pre.conv.2.bias", &.{sc}),
        .pre_conv3_w = try reqF32(h, "enc.pre.conv.3.weight", &.{ 1, 1, sc, sc }),
        .pre_conv3_b = try reqF32(h, "enc.pre.conv.3.bias", &.{sc}),
        .pre_conv5_w = try reqF32(h, "enc.pre.conv.5.weight", &.{ 3, 3, 1, sc }),
        .pre_conv5_b = try reqF32(h, "enc.pre.conv.5.bias", &.{sc}),
        .pre_conv6_w = try reqF32(h, "enc.pre.conv.6.weight", &.{ 1, 1, sc, sc }),
        .pre_conv6_b = try reqF32(h, "enc.pre.conv.6.bias", &.{sc}),
        .pre_out_w = try reqMatrix(h, "enc.pre.out.weight", pre_in, ed),
        .pre_out_b = try reqF32(h, "enc.pre.out.bias", &.{ed}),

        .enc_layers = enc_layers,
        .enc_out_norm = try reqF32(h, "enc.out_norm.weight", &.{ed}),
        .enc_bridge = try reqMatrix(h, "enc.bridge.weight", ed, dd),

        .dec_emb = try reqMatrix(h, "dec.emb.weight", dd, p.vocab_size),
        .dec_layers = dec_layers,
        .dec_out_norm = try reqF32(h, "dec.out_norm.weight", &.{dd}),
    };
}

fn loadFilterbankFromFile(
    gpa: Allocator,
    io: std.Io,
    path: []const u8,
    data_offset: u64,
    cfg: mel.Config,
    win_ref: TensorRef,
    fb_ref: TensorRef,
) Error!mel.Filterbank {
    var file = std.Io.Dir.cwd().openFile(io, path, .{ .mode = .read_only }) catch return error.IoFailed;
    defer file.close(io);

    const win_bytes = try gpa.alloc(u8, @intCast(win_ref.bytes));
    defer gpa.free(win_bytes);
    const fb_bytes = try gpa.alloc(u8, @intCast(fb_ref.bytes));
    defer gpa.free(fb_bytes);

    readPositionalExact(io, &file, win_bytes, data_offset + win_ref.offset) catch return error.IoFailed;
    readPositionalExact(io, &file, fb_bytes, data_offset + fb_ref.offset) catch return error.IoFailed;

    const win_f32 = try gpa.alloc(f32, cfg.win_length);
    defer gpa.free(win_f32);
    for (win_f32, 0..) |*dst, i| {
        dst.* = @bitCast(std.mem.readInt(u32, win_bytes[i * 4 ..][0..4], .little));
    }

    const fb_len = @as(usize, cfg.n_mels) * @as(usize, cfg.nBins());
    const fb_f32 = try gpa.alloc(f32, fb_len);
    defer gpa.free(fb_f32);
    for (fb_f32, 0..) |*dst, i| {
        dst.* = @bitCast(std.mem.readInt(u32, fb_bytes[i * 4 ..][0..4], .little));
    }

    return mel.Filterbank.fromSlices(gpa, cfg, win_f32, fb_f32);
}

fn readPositionalExact(io: std.Io, file: *std.Io.File, dst: []u8, start_off: u64) error{IoFailed}!void {
    var done: usize = 0;
    while (done < dst.len) {
        const n = file.readPositionalAll(io, dst[done..], start_off + done) catch return error.IoFailed;
        if (n == 0) return error.IoFailed;
        done += n;
    }
}

fn reqF32(h: *const gguf.Header, name: []const u8, expected_dims: []const u64) Error!TensorRef {
    const t = h.findTensor(name) orelse return error.MissingTensor;
    if (t.format != .f32) return error.UnsupportedTensorFormat;
    if (t.shape.len != expected_dims.len or t.shape.len > gguf.max_dims) return error.TensorShapeMismatch;
    var dims: [gguf.max_dims]u64 = @splat(1);
    for (expected_dims, 0..) |d, i| {
        if (t.shape[i] != d) return error.TensorShapeMismatch;
        dims[i] = t.shape[i];
    }
    return .{
        .offset = t.offset,
        .bytes = t.bytes,
        .format = t.format,
        .n_dims = @intCast(t.shape.len),
        .dims = dims,
    };
}

fn reqMatrix(h: *const gguf.Header, name: []const u8, ne0: u64, ne1: u64) Error!TensorRef {
    const t = h.findTensor(name) orelse return error.MissingTensor;
    switch (t.format) {
        .f32, .f16, .q8_0, .q4_k => {},
        else => return error.UnsupportedTensorFormat,
    }
    if (t.shape.len != 2 or t.shape[0] != ne0 or t.shape[1] != ne1) return error.TensorShapeMismatch;
    return .{
        .offset = t.offset,
        .bytes = t.bytes,
        .format = t.format,
        .n_dims = 2,
        .dims = .{ t.shape[0], t.shape[1], 1, 1 },
    };
}

fn fmtName(buf: *[64]u8, comptime fmt: []const u8, args: anytype) Error![]const u8 {
    return std.mem.print(buf, fmt, args) catch return error.MissingTensor;
}

fn findTokenId(vocab: []const []const u8, needle: []const u8) ?u32 {
    for (vocab, 0..) |tok, i| {
        if (std.mem.eql(u8, tok, needle)) return @intCast(i);
    }
    return null;
}

fn getU32(h: *const gguf.Header, key: []const u8) gguf.LookupError!u32 {
    return h.getInt(u32, key);
}

fn getF32(h: *const gguf.Header, key: []const u8) gguf.LookupError!f32 {
    return @floatCast(try h.getFloat(key));
}

fn getBool(h: *const gguf.Header, key: []const u8) gguf.LookupError!bool {
    return h.getBool(key);
}

test "Tokenizer builds Cohere2 6-token prompt and detokenizes SentencePiece UTF-8" {
    const gpa = std.testing.allocator;
    const vocab = [_][]const u8{
        "<unk>",
        "<|nospeech|>",
        "<pad>",
        "<|endoftext|>",
        "<|startoftranscript|>",
        "<|pnc|>",
        "<|nopnc|>",
        "<|startofcontext|>",
        "<|unklang|>",
        "<|fr|>",
        "<|clean|>",
        "<|verbatim|>",
        "\xe2\x96\x81",
        "\xe2\x96\x81Bonjour",
        ",",
        "\xe2\x96\x81neutrino",
        "!",
    };
    var tok = try Tokenizer.init(gpa, &vocab, 12, 3);
    defer tok.deinit();

    const p_auto = tok.buildPrompt("auto", true, true);
    try std.testing.expectEqual([6]u32{ 12, 7, 4, 5, 10, 8 }, p_auto);

    const p_fr_verb = tok.buildPrompt("FR", false, false);
    try std.testing.expectEqual([6]u32{ 12, 7, 4, 6, 11, 9 }, p_fr_verb);

    const text = try tok.decode(gpa, &.{ 4, 13, 14, 15, 16, 3, 13 });
    defer gpa.free(text);
    try std.testing.expectEqualStrings("Bonjour, neutrino!", text);
}

test "loadFile validates real Cohere Transcribe 2.0 Nano Q8_0 and Q4_K GGUFs when present" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    const paths = [_][]const u8{
        "/home/vsidot/.local/share/neutrino/models/cohere-transcribe-2-nano-q8_0.gguf",
        "/home/vsidot/.local/share/neutrino/models/cohere-transcribe-2-nano-q4_k.gguf",
    };

    for (paths) |p| {
        const probe = std.Io.Dir.cwd().openFile(io, p, .{ .mode = .read_only }) catch continue;
        probe.close(io);

        var loaded = try loadFile(gpa, io, p);
        defer loaded.deinit(gpa);

        try std.testing.expectEqual(@as(u32, 24), loaded.params.enc_layers);
        try std.testing.expectEqual(@as(u32, 768), loaded.params.enc_d_model);
        try std.testing.expectEqual(@as(u32, 4), loaded.params.dec_layers);
        try std.testing.expectEqual(@as(u32, 1024), loaded.params.dec_d_model);
        try std.testing.expectEqual(@as(u32, 16384), loaded.params.vocab_size);

        const prompt_fr = loaded.tokenizer.buildPrompt("fr", true, true);
        try std.testing.expectEqual([6]u32{ 13764, 7, 4, 5, 222, 69 }, prompt_fr);
        const prompt_auto = loaded.tokenizer.buildPrompt(null, true, true);
        try std.testing.expectEqual([6]u32{ 13764, 7, 4, 5, 222, 21 }, prompt_auto);

        // Run pure-Zig mel frontend using the exact GGUF fe.window & fe.mel_fb!
        var dummy_pcm: [1600]f32 = @splat(0.0);
        dummy_pcm[800] = 0.25;
        var spec = try mel.compute(gpa, &loaded.filterbank, &dummy_pcm);
        defer spec.deinit(gpa);
        try std.testing.expectEqual(@as(u32, 128), spec.n_mels);
        try std.testing.expectEqual(@as(u32, 11), spec.n_frames);
    }
}
