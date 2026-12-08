// refdump: run llama.cpp on a fixed token list and write intermediate tensors
// and logits to disk, for neutrino's validation harness (roadmap step 2).
//
// Output format (version 1), see tools/refdump/README.md:
//   DIR/manifest.json   settings, token list, one entry per dumped tensor
//   DIR/tensors.bin     raw tensor data, ggml memory order, 64-byte aligned
//   DIR/logits.bin      F32 logits, position-major, unpadded vocabulary
//
// The eval-callback mechanism and the strided read of device tensors follow
// llama.cpp's examples/eval-callback/eval-callback.cpp and common/debug.cpp:
//
//   MIT License
//   Copyright (c) 2023-2026 The ggml authors
//   Permission is hereby granted, free of charge, to any person obtaining a
//   copy of this software and associated documentation files (the
//   "Software"), to deal in the Software without restriction, including
//   without limitation the rights to use, copy, modify, merge, publish,
//   distribute, sublicense, and/or sell copies of the Software, and to permit
//   persons to whom the Software is furnished to do so, subject to the
//   following conditions: The above copyright notice and this permission
//   notice shall be included in all copies or substantial portions of the
//   Software. THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND.

#include "build-info.h"
#include "ggml-backend.h"
#include "ggml.h"
#include "llama.h"

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cinttypes>
#include <cmath>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <set>
#include <string>
#include <sys/stat.h>
#include <vector>

namespace {

[[noreturn]] void die(const char * fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    std::fprintf(stderr, "refdump: ");
    std::vfprintf(stderr, fmt, ap);
    std::fprintf(stderr, "\n");
    va_end(ap);
    std::exit(1);
}

enum class Taps { none, layers, named, all };
enum class Mode { decode, batch };

struct Options {
    std::string model;
    std::string tokens_file;
    std::string out_dir;
    std::string backend;  // "cuda" or "cpu"
    Mode mode = Mode::decode;
    Taps taps = Taps::none;
    std::string taps_str;
    std::set<int> slots;
    bool slot_filter = false;
    uint32_t n_ctx = 0;
    int64_t logits_last = -1;  // -1: all
    bool nll = false;          // decode mode: nll.bin and the perplexity
    std::string header_sha256;
    int threads = 16;
    bool lazy = false;
    std::vector<std::string> cpu_tensors;
};

const char * usage =
    "usage: refdump --model F --tokens FILE --out DIR --backend cuda|cpu --mode decode|batch\n"
    "               --taps none|layers|named|all [--slots a,b,c] --n-ctx N --logits-last K\n"
    "               --header-sha256 HEX [--threads N] [--nll] [--lazy] [--cpu-tensor REGEX]\n";

Options parse_args(int argc, char ** argv) {
    Options o;
    auto need = [&](int & i) -> std::string {
        if (i + 1 >= argc) {
            die("missing value for %s\n%s", argv[i], usage);
        }
        return argv[++i];
    };
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--model") {
            o.model = need(i);
        } else if (a == "--tokens") {
            o.tokens_file = need(i);
        } else if (a == "--out") {
            o.out_dir = need(i);
        } else if (a == "--backend") {
            o.backend = need(i);
            if (o.backend != "cuda" && o.backend != "cpu") {
                die("--backend must be cuda or cpu");
            }
        } else if (a == "--mode") {
            const std::string m = need(i);
            if (m == "decode") {
                o.mode = Mode::decode;
            } else if (m == "batch") {
                o.mode = Mode::batch;
            } else {
                die("--mode must be decode or batch");
            }
        } else if (a == "--taps") {
            o.taps_str = need(i);
            if (o.taps_str == "none") {
                o.taps = Taps::none;
            } else if (o.taps_str == "layers") {
                o.taps = Taps::layers;
            } else if (o.taps_str == "named") {
                o.taps = Taps::named;
            } else if (o.taps_str == "all") {
                o.taps = Taps::all;
            } else {
                die("--taps must be none, layers, named or all");
            }
        } else if (a == "--slots") {
            const std::string s = need(i);
            size_t p = 0;
            while (p <= s.size()) {
                const size_t q = std::min(s.find(',', p), s.size());
                const std::string part = s.substr(p, q - p);
                if (part.empty()) {
                    die("bad --slots list '%s'", s.c_str());
                }
                o.slots.insert(std::atoi(part.c_str()));
                p = q + 1;
            }
            o.slot_filter = true;
        } else if (a == "--n-ctx") {
            o.n_ctx = (uint32_t) std::strtoul(need(i).c_str(), nullptr, 10);
        } else if (a == "--nll") {
            o.nll = true;
        } else if (a == "--logits-last") {
            o.logits_last = std::strtoll(need(i).c_str(), nullptr, 10);
        } else if (a == "--header-sha256") {
            o.header_sha256 = need(i);
        } else if (a == "--threads") {
            o.threads = std::atoi(need(i).c_str());
        } else if (a == "--lazy") {
            o.lazy = true;
        } else if (a == "--cpu-tensor") {
            o.cpu_tensors.push_back(need(i));
        } else if (a == "-h" || a == "--help") {
            std::fputs(usage, stdout);
            std::exit(0);
        } else {
            die("unknown argument '%s'\n%s", a.c_str(), usage);
        }
    }
    if (o.model.empty() || o.tokens_file.empty() || o.out_dir.empty() || o.backend.empty() || o.taps_str.empty() ||
        o.n_ctx == 0 || o.logits_last < 0 || o.header_sha256.empty()) {
        die("--model, --tokens, --out, --backend, --taps, --n-ctx, --logits-last and --header-sha256 are required\n%s",
            usage);
    }
    if (o.slot_filter && o.taps != Taps::named && o.taps != Taps::all) {
        die("--slots only applies to --taps named or all");
    }
    if (o.threads <= 0) {
        die("--threads must be positive");
    }
    return o;
}

std::vector<llama_token> read_tokens(const std::string & path) {
    std::ifstream f(path);
    if (!f) {
        die("cannot open %s", path.c_str());
    }
    std::vector<llama_token> out;
    std::string line;
    while (std::getline(f, line)) {
        if (line.empty()) {
            continue;
        }
        char * end = nullptr;
        const long v = std::strtol(line.c_str(), &end, 10);
        if (end == line.c_str() || *end != '\0' || v < 0) {
            die("bad token id '%s' in %s", line.c_str(), path.c_str());
        }
        out.push_back((llama_token) v);
    }
    if (out.empty()) {
        die("no tokens in %s", path.c_str());
    }
    return out;
}

std::string basename_of(const std::string & path) {
    const size_t p = path.find_last_of('/');
    return p == std::string::npos ? path : path.substr(p + 1);
}

std::string json_escape(const std::string & s) {
    std::string o;
    for (const unsigned char c : s) {
        if (c == '"' || c == '\\') {
            o += '\\';
            o += (char) c;
        } else if (c < 0x20) {
            char buf[8];
            std::snprintf(buf, sizeof(buf), "\\u%04x", c);
            o += buf;
        } else {
            o += (char) c;
        }
    }
    return o;
}

// One dumped tensor, as written to the manifest.
struct Entry {
    uint64_t seq;
    int32_t position;
    int64_t node;
    std::string name;
    int32_t slot;
    std::string op;
    std::string dtype;
    int64_t shape[4];
    uint64_t offset;
    uint64_t bytes;
};

// Split "<base>-<il>" (optionally followed by " (view)" and similar) into the
// base name and the cache slot; slot is -1 when there is no numeric suffix.
void parse_name(const char * full, std::string & base, int32_t & slot) {
    std::string name = full;
    const size_t paren = name.find(" (");
    if (paren != std::string::npos) {
        name = name.substr(0, paren);
    }
    slot = -1;
    base = name;
    const size_t dash = name.find_last_of('-');
    if (dash == std::string::npos || dash + 1 >= name.size()) {
        return;
    }
    for (size_t i = dash + 1; i < name.size(); ++i) {
        if (name[i] < '0' || name[i] > '9') {
            return;
        }
    }
    slot = std::atoi(name.c_str() + dash + 1);
    base = name.substr(0, dash);
}

struct Dumper {
    Taps taps = Taps::none;
    const std::set<int> * slots = nullptr;
    bool slot_filter = false;

    // Per llama_process call: the scheduler asks every node of the graph once,
    // in graph order, so the count of asks is the node index.
    int64_t node_counter = 0;
    int32_t position = 0;

    // The node we answered true for; the next ask=false call is for it.
    const ggml_tensor * pending = nullptr;
    int64_t pending_node = -1;
    std::string pending_name;
    int32_t pending_slot = -1;

    FILE * bin = nullptr;
    uint64_t offset = 0;
    uint64_t seq = 0;
    std::vector<Entry> entries;
    std::vector<uint8_t> raw;
    std::vector<uint8_t> packed;
    uint64_t n_host = 0;    // tensors that lived in a host buffer (CPU side of the scheduler)
    uint64_t n_device = 0;  // tensors read back from a device buffer

    // The token embedding row gather has no name in llama.cpp's graph
    // (llm_graph_context::build_inp_embd leaves it as node_<n>); it is the
    // GET_ROWS whose source is token_embd.weight, possibly through a scheduler
    // copy named "<backend>#token_embd.weight#<n>".
    static bool is_embd(const ggml_tensor * t) {
        return t->op == GGML_OP_GET_ROWS && t->src[0] != nullptr &&
               std::strstr(t->src[0]->name, "token_embd.weight") != nullptr &&
               std::strstr(t->src[0]->name, "per_layer_token_embd.weight") == nullptr;
    }

    bool want(const ggml_tensor * t, std::string & name, int32_t & slot) const {
        if (is_embd(t)) {
            name = "embd";
            slot = -1;
            return true;
        }
        name = t->name;
        std::string base;
        parse_name(t->name, base, slot);
        switch (taps) {
            case Taps::none:
                return false;
            case Taps::layers:
                // exact names only: "l_out-5 (view)" and the like are derived views
                return ((base == "l_out" || base == "l_last") && slot >= 0 && name.find(" (") == std::string::npos) ||
                       name == "result_norm" || name == "result_output";
            case Taps::named: {
                const bool real = !name.empty() && name.rfind("node_", 0) != 0 && name.find(" (") == std::string::npos;
                if (!real) {
                    return false;
                }
                break;
            }
            case Taps::all:
                break;
        }
        if (slot_filter && slot >= 0 && slots->count(slot) == 0) {
            return false;
        }
        return true;
    }

    bool on_eval(ggml_tensor * t, bool ask) {
        if (ask) {
            const int64_t node = node_counter++;
            std::string name;
            int32_t slot = -1;
            if (!want(t, name, slot)) {
                return false;
            }
            pending = t;
            pending_node = node;
            pending_name = name;
            pending_slot = slot;
            return true;
        }
        if (t != pending) {
            die("eval callback out of order: got %s, expected %s", t->name, pending ? pending->name : "(none)");
        }
        pending = nullptr;
        collect(t);
        // returning false here would stop the graph compute
        return true;
    }

    void collect(const ggml_tensor * t) {
        if (t->buffer == nullptr || t->data == nullptr) {
            die("tensor %s (node %" PRId64 ") has no buffer", t->name, pending_node);
        }
        const size_t span = ggml_nbytes(t);
        const size_t type_size = ggml_type_size(t->type);
        const int64_t blck = ggml_blck_size(t->type);
        const size_t out_bytes = ggml_row_size(t->type, t->ne[0]) * (size_t) (t->ne[1] * t->ne[2] * t->ne[3]);

        if (ggml_backend_buffer_is_host(t->buffer)) {
            ++n_host;
        } else {
            ++n_device;
        }
        raw.resize(span);
        if (span > 0) {
            ggml_backend_tensor_get(t, raw.data(), 0, span);
        }

        const uint8_t * src = raw.data();
        if (!ggml_is_contiguous(t)) {
            // gather a strided view into ggml memory order (ne[0] innermost)
            packed.resize(out_bytes);
            uint8_t * dst = packed.data();
            if (blck == 1) {
                for (int64_t i3 = 0; i3 < t->ne[3]; ++i3) {
                    for (int64_t i2 = 0; i2 < t->ne[2]; ++i2) {
                        for (int64_t i1 = 0; i1 < t->ne[1]; ++i1) {
                            const size_t row = i1 * t->nb[1] + i2 * t->nb[2] + i3 * t->nb[3];
                            if (t->nb[0] == type_size) {
                                std::memcpy(dst, src + row, type_size * t->ne[0]);
                                dst += type_size * t->ne[0];
                            } else {
                                for (int64_t i0 = 0; i0 < t->ne[0]; ++i0) {
                                    std::memcpy(dst, src + row + i0 * t->nb[0], type_size);
                                    dst += type_size;
                                }
                            }
                        }
                    }
                }
            } else {
                if (t->nb[0] != type_size) {
                    die("tensor %s: quantized view with nb[0] != type size", t->name);
                }
                const size_t row_bytes = ggml_row_size(t->type, t->ne[0]);
                for (int64_t i3 = 0; i3 < t->ne[3]; ++i3) {
                    for (int64_t i2 = 0; i2 < t->ne[2]; ++i2) {
                        for (int64_t i1 = 0; i1 < t->ne[1]; ++i1) {
                            std::memcpy(dst, src + i1 * t->nb[1] + i2 * t->nb[2] + i3 * t->nb[3], row_bytes);
                            dst += row_bytes;
                        }
                    }
                }
            }
            src = packed.data();
        } else if (span != out_bytes) {
            die("tensor %s: contiguous but %zu != %zu bytes", t->name, span, out_bytes);
        }

        static const uint8_t zeros[64] = {};
        const uint64_t aligned = (offset + 63) & ~uint64_t(63);
        if (aligned != offset && std::fwrite(zeros, 1, aligned - offset, bin) != aligned - offset) {
            die("write error: %s", std::strerror(errno));
        }
        offset = aligned;
        if (out_bytes > 0 && std::fwrite(src, 1, out_bytes, bin) != out_bytes) {
            die("write error: %s", std::strerror(errno));
        }

        Entry e;
        e.seq = seq++;
        e.position = position;
        e.node = pending_node;
        e.name = pending_name;
        e.slot = pending_slot;
        e.op = ggml_op_desc(t);
        e.dtype = ggml_type_name(t->type);
        for (int i = 0; i < 4; ++i) {
            e.shape[i] = t->ne[i];
        }
        e.offset = offset;
        e.bytes = out_bytes;
        entries.push_back(std::move(e));
        offset += out_bytes;
    }
};

bool eval_cb(ggml_tensor * t, bool ask, void * user_data) {
    return static_cast<Dumper *>(user_data)->on_eval(t, ask);
}

void quiet_log(ggml_log_level level, const char * text, void *) {
    // keep warnings and errors; info goes to stderr only with REFDUMP_VERBOSE
    static const bool verbose = std::getenv("REFDUMP_VERBOSE") != nullptr;
    if (verbose || level == GGML_LOG_LEVEL_WARN || level == GGML_LOG_LEVEL_ERROR ||
        (level == GGML_LOG_LEVEL_CONT && verbose)) {
        std::fputs(text, stderr);
    }
}

void write_manifest(const std::string & path, const Options & o, const std::vector<llama_token> & tokens,
                    const char * fusion, uint32_t n_ctx, int64_t first_pos, int64_t n_pos, int32_t n_vocab,
                    const std::vector<Entry> & entries) {
    FILE * f = std::fopen(path.c_str(), "wb");
    if (!f) {
        die("cannot write %s: %s", path.c_str(), std::strerror(errno));
    }
    std::fprintf(f, "{ \"format\": 1,\n");
    std::fprintf(f, "  \"model_file\": \"%s\", \"header_sha256\": \"%s\",\n", json_escape(basename_of(o.model)).c_str(),
                 json_escape(o.header_sha256).c_str());
    std::fprintf(f, "  \"llama_cpp_commit\": \"%s\", \"backend\": \"%s\", \"fusion\": %s, \"flash_attn\": true,\n",
                 json_escape(llama_commit()).c_str(), o.backend.c_str(), fusion);
    std::fprintf(f, "  \"kv_type\": \"f16\", \"n_ctx\": %u, \"mode\": \"%s\", \"taps\": \"%s\",\n", n_ctx,
                 o.mode == Mode::decode ? "decode" : "batch", o.taps_str.c_str());
    std::fprintf(f, "  \"tokens\": [");
    for (size_t i = 0; i < tokens.size(); ++i) {
        std::fprintf(f, "%s%d", i ? ", " : "", tokens[i]);
    }
    std::fprintf(f, "],\n");
    std::fprintf(f,
                 "  \"logits\": { \"file\": \"logits.bin\", \"dtype\": \"f32\", \"first_position\": %" PRId64
                 ", \"positions\": %" PRId64 ", \"vocab\": %d },\n",
                 first_pos, n_pos, n_vocab);
    std::fprintf(f, "  \"tensors\": [");
    for (size_t i = 0; i < entries.size(); ++i) {
        const Entry & e = entries[i];
        std::fprintf(f,
                     "%s\n    { \"seq\": %" PRIu64 ", \"position\": %d, \"node\": %" PRId64
                     ", \"name\": \"%s\", \"slot\": %d, \"op\": \"%s\", \"dtype\": \"%s\", \"shape\": [%" PRId64
                     ", %" PRId64 ", %" PRId64 ", %" PRId64 "], \"offset\": %" PRIu64 ", \"bytes\": %" PRIu64 " }",
                     i ? "," : "", e.seq, e.position, e.node, json_escape(e.name).c_str(), e.slot,
                     json_escape(e.op).c_str(), json_escape(e.dtype).c_str(), e.shape[0], e.shape[1], e.shape[2],
                     e.shape[3], e.offset, e.bytes);
    }
    std::fprintf(f, "%s] }\n", entries.empty() ? "" : "\n  ");
    if (std::fclose(f) != 0) {
        die("write error on %s", path.c_str());
    }
}

}  // namespace

int main(int argc, char ** argv) {
    const Options o = parse_args(argc, argv);
    const std::vector<llama_token> tokens = read_tokens(o.tokens_file);
    const int64_t n_tokens = (int64_t) tokens.size();
    // logits are kept for the last K positions; K >= n_tokens means all
    const int64_t n_keep = std::min(o.logits_last, n_tokens);
    const int64_t first_keep = n_tokens - n_keep;

    if (mkdir(o.out_dir.c_str(), 0755) != 0 && errno != EEXIST) {
        die("cannot create %s: %s", o.out_dir.c_str(), std::strerror(errno));
    }

    llama_log_set(quiet_log, nullptr);
    llama_backend_init();

    // Devices: exactly one GPU for cuda, none at all for cpu (an empty,
    // NULL-terminated list; NULL would mean "every device").
    std::vector<ggml_backend_dev_t> devices;
    if (o.backend == "cuda") {
        for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
            ggml_backend_dev_t d = ggml_backend_dev_get(i);
            if (ggml_backend_dev_type(d) == GGML_BACKEND_DEVICE_TYPE_GPU) {
                devices.push_back(d);
                break;
            }
        }
        if (devices.empty()) {
            die("no GPU device found");
        }
        std::fprintf(stderr, "refdump: device %s (%s)\n", ggml_backend_dev_name(devices[0]),
                     ggml_backend_dev_description(devices[0]));
    }
    devices.push_back(nullptr);

    std::vector<llama_model_tensor_buft_override> overrides;
    for (const auto & pat : o.cpu_tensors) {
        overrides.push_back({ pat.c_str(), ggml_backend_cpu_buffer_type() });
    }
    overrides.push_back({ nullptr, nullptr });

    llama_model_params mp = llama_model_default_params();
    mp.devices = devices.data();
    mp.tensor_buft_overrides = o.cpu_tensors.empty() ? nullptr : overrides.data();
    mp.n_gpu_layers = o.backend == "cuda" ? -1 : 0;  // -1: every layer on the GPU
    mp.split_mode = LLAMA_SPLIT_MODE_NONE;
    mp.main_gpu = 0;
    mp.load_mode = LLAMA_LOAD_MODE_MMAP;
    mp.lazy_mode = o.lazy ? LLAMA_LAZY_MODE_ON : LLAMA_LAZY_MODE_OFF;
    mp.use_extra_bufts = true;  // llama.cpp's default (CPU weight repacking)

    const auto t_load0 = std::chrono::steady_clock::now();
    llama_model * model = llama_model_load_from_file(o.model.c_str(), mp);
    if (!model) {
        die("failed to load %s", o.model.c_str());
    }

    Dumper dumper;
    dumper.taps = o.taps;
    dumper.slots = &o.slots;
    dumper.slot_filter = o.slot_filter;

    const uint32_t n_ubatch = 512;
    // REFDUMP_SINGLE_CALL=1 (batch mode, no taps): submit the whole prompt in
    // one llama_process call and let llama.cpp split it into ubatches, to check
    // that it gives the same bits as one call per ubatch.
    const bool single_call = std::getenv("REFDUMP_SINGLE_CALL") != nullptr;
    if (single_call && (o.mode != Mode::batch || o.taps != Taps::none)) {
        die("REFDUMP_SINGLE_CALL needs --mode batch --taps none");
    }
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = o.n_ctx;
    cp.n_batch = single_call ? std::max<uint32_t>(n_ubatch, (uint32_t) n_tokens) : n_ubatch;
    cp.n_ubatch = n_ubatch;
    cp.n_seq_max = 1;
    cp.n_rs_seq = 0;
    cp.n_outputs_max = 0;
    cp.n_threads = o.threads;
    cp.n_threads_batch = o.threads;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    cp.type_k = GGML_TYPE_F16;
    cp.type_v = GGML_TYPE_F16;
    cp.offload_kqv = o.backend == "cuda";
    cp.op_offload = o.backend == "cuda";
    cp.swa_full = false;  // as llama-cli/llama-server/llama-results (common_params default)
    cp.kv_unified = false;
    cp.embeddings = false;
    cp.no_perf = true;
    if (o.taps != Taps::none) {
        cp.cb_eval = eval_cb;
        cp.cb_eval_user_data = &dumper;
    }

    llama_context * ctx = llama_init_from_model(model, cp);
    if (!ctx) {
        die("failed to create the context");
    }
    const uint32_t n_ctx = llama_n_ctx(ctx);
    if (n_ctx != o.n_ctx) {
        die("context is %u, asked for %u", n_ctx, o.n_ctx);
    }
    if ((uint32_t) n_tokens > n_ctx) {
        die("%" PRId64 " tokens do not fit in n_ctx %u", n_tokens, n_ctx);
    }
    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int32_t n_vocab = llama_vocab_n_tokens(vocab);
    for (const llama_token t : tokens) {
        if (t >= n_vocab) {
            die("token %d out of the vocabulary (%d)", t, n_vocab);
        }
    }
    const double t_load =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - t_load0).count();

    const std::string bin_path = o.out_dir + "/tensors.bin";
    dumper.bin = std::fopen(bin_path.c_str(), "wb");
    if (!dumper.bin) {
        die("cannot write %s: %s", bin_path.c_str(), std::strerror(errno));
    }

    std::vector<float> logits((size_t) n_keep * (size_t) n_vocab);
    llama_batch_ext * batch = llama_batch_ext_init(ctx);
    // --nll: what the model gives the token that does come next, at every
    // position but the last. Host work inside the timed loop: not for timing.
    if (o.nll && o.mode != Mode::decode) {
        die("--nll needs --mode decode");
    }
    std::vector<float> nll;

    // decode: one token per call. batch: one call per ubatch (512 tokens),
    // which is what llama_decode does internally with a longer batch, and
    // keeps the node index of each dumped tensor relative to one graph.
    const int64_t step = o.mode == Mode::decode ? 1 : single_call ? n_tokens : (int64_t) n_ubatch;
    const auto t_run0 = std::chrono::steady_clock::now();
    for (int64_t start = 0; start < n_tokens; start += step) {
        const int64_t end = std::min(start + step, n_tokens);
        llama_batch_ext_clear(batch);
        for (int64_t i = start; i < end; ++i) {
            const int32_t idx = llama_batch_ext_add_token(batch, 0, tokens[i]);
            if (idx != i - start) {
                die("cannot add token %" PRId64 " to the batch (%d)", i, idx);
            }
            const llama_pos pos[4] = { (llama_pos) i, 0, 0, 0 };
            llama_batch_ext_set_pos(batch, idx, pos);
            // decode mode computes the logits of every token, as the engine does;
            // batch mode only those that are kept
            const bool out = o.mode == Mode::decode || i >= first_keep;
            llama_batch_ext_set_output_logits(batch, idx, out);
        }
        dumper.node_counter = 0;
        dumper.position = (int32_t) start;
        const int32_t rc = llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch);
        if (rc != 0) {
            die("llama_process failed at position %" PRId64 " (%d)", start, rc);
        }
        if (o.nll && start + 1 < n_tokens) {
            const float * row = llama_get_logits_ith(ctx, 0);
            if (!row) {
                die("no logits for position %" PRId64, start);
            }
            float top = row[0];
            for (int32_t v = 1; v < n_vocab; ++v) {
                top = std::max(top, row[v]);
            }
            double sum = 0;
            for (int32_t v = 0; v < n_vocab; ++v) {
                sum += std::exp((double) row[v] - (double) top);
            }
            nll.push_back((float) (std::log(sum) + (double) top - (double) row[tokens[start + 1]]));
        }
        for (int64_t i = std::max(start, first_keep); i < end; ++i) {
            const float * row = llama_get_logits_ith(ctx, (int32_t) (i - start));
            if (!row) {
                die("no logits for position %" PRId64, i);
            }
            std::memcpy(&logits[(size_t) (i - first_keep) * n_vocab], row, sizeof(float) * n_vocab);
        }
    }
    llama_synchronize(ctx);
    const double t_run = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_run0).count();

    if (std::fclose(dumper.bin) != 0) {
        die("write error on %s", bin_path.c_str());
    }

    if (o.nll) {
        const std::string nll_path = o.out_dir + "/nll.bin";
        FILE * nf = std::fopen(nll_path.c_str(), "wb");
        if (!nf || std::fwrite(nll.data(), sizeof(float), nll.size(), nf) != nll.size() || std::fclose(nf) != 0) {
            die("cannot write %s", nll_path.c_str());
        }
        double total = 0;
        for (float value : nll) {
            total += value;
        }
        const double mean = nll.empty() ? 0 : total / (double) nll.size();
        std::fprintf(stderr, "refdump: perplexity over %zu positions: %.4f (mean NLL %.6f)\n", nll.size(), std::exp(mean), mean);
    }

    const std::string logits_path = o.out_dir + "/logits.bin";
    FILE * lf = std::fopen(logits_path.c_str(), "wb");
    if (!lf || std::fwrite(logits.data(), sizeof(float), logits.size(), lf) != logits.size() || std::fclose(lf) != 0) {
        die("cannot write %s", logits_path.c_str());
    }

    // "fusion" describes the CUDA kernel fusion state of the observed run:
    // answering ask=true for a node runs it alone, so observing every node (or
    // GGML_CUDA_DISABLE_FUSION) means no fusion, observing some means partial.
    const char * env = std::getenv("GGML_CUDA_DISABLE_FUSION");
    const bool fusion_off = env != nullptr && std::atoi(env) != 0;
    const char * fusion = "true";
    if (fusion_off || o.taps == Taps::all) {
        fusion = "false";
    } else if (o.taps != Taps::none) {
        fusion = "\"partial\"";
    }

    write_manifest(o.out_dir + "/manifest.json", o, tokens, fusion, n_ctx, first_keep, n_keep, n_vocab,
                   dumper.entries);

    std::fprintf(stderr,
                 "refdump: %" PRId64 " tokens, %s mode, %s taps: load %.2f s, run %.3f s (%.2f tok/s); "
                 "%zu tensors (%" PRIu64 " from host buffers, %" PRIu64 " from device), %.1f MiB\n",
                 n_tokens, o.mode == Mode::decode ? "decode" : "batch", o.taps_str.c_str(), t_load, t_run,
                 (double) n_tokens / t_run, dumper.entries.size(), dumper.n_host, dumper.n_device,
                 (double) dumper.offset / (1024.0 * 1024.0));

    llama_batch_ext_free(batch);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
