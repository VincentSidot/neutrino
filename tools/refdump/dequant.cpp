// dequant: decode rows of a GGUF tensor with ggml's own to_float, as the
// bit-exact reference for neutrino's quantisation decoders (src/quant/).
// No model load, no inference, no GPU: the GGUF header is parsed with the gguf
// API (no_alloc), the rows are read with pread, and each row is decoded with
// ggml_get_type_traits(type)->to_float. See tools/refdump/README.md.
//
//   dequant --model F --tensor NAME --rows a,b,c --out PREFIX
//   dequant --synthetic nvfp4 --out PREFIX
//
// Both write PREFIX.raw (the quantised bytes of the rows, concatenated, as in
// the file) and PREFIX.f32 (the decoded values, little-endian f32, rows
// concatenated). A row is ne[0] elements; row r of a tensor with more than two
// dimensions is counted over all outer dimensions (it starts at r * ne[0]).

#include "ggml.h"
#include "gguf.h"

#include <cerrno>
#include <cinttypes>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <string>
#include <unistd.h>
#include <vector>

namespace {

[[noreturn]] void die(const char * fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    std::fprintf(stderr, "dequant: ");
    std::vfprintf(stderr, fmt, ap);
    std::fprintf(stderr, "\n");
    va_end(ap);
    std::exit(1);
}

const char * usage =
    "usage: dequant --model F --tensor NAME --rows a,b,c --out PREFIX\n"
    "       dequant --synthetic nvfp4 --out PREFIX\n";

struct Options {
    std::string model;
    std::string tensor;
    std::vector<int64_t> rows;
    std::string synthetic;
    std::string out;
};

std::vector<int64_t> parse_rows(const std::string & s) {
    std::vector<int64_t> rows;
    size_t pos = 0;
    while (pos <= s.size()) {
        size_t comma = s.find(',', pos);
        if (comma == std::string::npos) {
            comma = s.size();
        }
        const std::string item = s.substr(pos, comma - pos);
        char * end = nullptr;
        errno = 0;
        const long long v = std::strtoll(item.c_str(), &end, 10);
        if (item.empty() || errno != 0 || *end != '\0' || v < 0) {
            die("bad row index '%s'", item.c_str());
        }
        rows.push_back(v);
        pos = comma + 1;
    }
    return rows;
}

Options parse_args(int argc, char ** argv) {
    Options o;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (i + 1 >= argc) {
            die("missing value for %s\n%s", a.c_str(), usage);
        }
        const std::string v = argv[++i];
        if (a == "--model") {
            o.model = v;
        } else if (a == "--tensor") {
            o.tensor = v;
        } else if (a == "--rows") {
            o.rows = parse_rows(v);
        } else if (a == "--synthetic") {
            o.synthetic = v;
        } else if (a == "--out") {
            o.out = v;
        } else {
            die("unknown argument %s\n%s", a.c_str(), usage);
        }
    }
    if (o.out.empty()) {
        die("--out is required\n%s", usage);
    }
    const bool real = !o.model.empty() || !o.tensor.empty() || !o.rows.empty();
    if (!o.synthetic.empty()) {
        if (real) {
            die("--synthetic excludes --model/--tensor/--rows\n%s", usage);
        }
        if (o.synthetic != "nvfp4") {
            die("unknown synthetic set '%s' (only nvfp4)", o.synthetic.c_str());
        }
    } else if (o.model.empty() || o.tensor.empty() || o.rows.empty()) {
        die("--model, --tensor and --rows are required\n%s", usage);
    }
    return o;
}

void write_file(const std::string & path, const void * data, size_t n) {
    FILE * f = std::fopen(path.c_str(), "wb");
    if (!f) {
        die("cannot open %s: %s", path.c_str(), std::strerror(errno));
    }
    if (std::fwrite(data, 1, n, f) != n || std::fclose(f) != 0) {
        die("cannot write %s", path.c_str());
    }
}

// Decodes `n_rows` rows of `ne0` elements each, one to_float call per row (as
// ggml's CPU backend converts a row at a time), and writes PREFIX.raw/.f32.
void decode_and_write(ggml_type type, int64_t ne0, size_t n_rows, const std::vector<uint8_t> & raw,
                      const std::string & prefix) {
    const ggml_type_traits * traits = ggml_get_type_traits(type);
    const size_t row_bytes = ggml_row_size(type, ne0);
    if (raw.size() != n_rows * row_bytes) {
        die("internal: raw size %zu != %zu rows x %zu bytes", raw.size(), n_rows, row_bytes);
    }
    std::vector<float> out(n_rows * (size_t) ne0);
    for (size_t r = 0; r < n_rows; ++r) {
        const uint8_t * src = raw.data() + r * row_bytes;
        float * dst = out.data() + r * (size_t) ne0;
        if (type == GGML_TYPE_F32) {
            std::memcpy(dst, src, row_bytes);
        } else if (traits->to_float) {
            traits->to_float(src, dst, ne0);
        } else {
            die("ggml has no to_float for type %s", ggml_type_name(type));
        }
    }
    static_assert(sizeof(float) == 4, "f32");
    write_file(prefix + ".raw", raw.data(), raw.size());
    write_file(prefix + ".f32", out.data(), out.size() * sizeof(float));
    std::fprintf(stderr, "dequant: %s: %zu rows x %" PRId64 " elems, %zu raw bytes -> %s.raw, %s.f32\n",
                 ggml_type_name(type), n_rows, ne0, raw.size(), prefix.c_str(), prefix.c_str());
}

void run_real(const Options & o) {
    gguf_init_params params = { /*no_alloc =*/ true, /*ctx =*/ nullptr };
    gguf_context * g = gguf_init_from_file(o.model.c_str(), params);
    if (!g) {
        die("cannot parse GGUF %s", o.model.c_str());
    }
    const int64_t id = gguf_find_tensor(g, o.tensor.c_str());
    if (id < 0) {
        die("tensor %s not found", o.tensor.c_str());
    }
    const ggml_type type = gguf_get_tensor_type(g, id);
    const int64_t * ne = gguf_get_tensor_ne(g, id);
    int64_t n_rows_total = 1;
    for (int d = 1; d < GGML_MAX_DIMS; ++d) {
        n_rows_total *= ne[d];
    }
    const size_t row_bytes = ggml_row_size(type, ne[0]);
    if (row_bytes * (size_t) n_rows_total != gguf_get_tensor_size(g, id)) {
        die("tensor %s: %" PRId64 " rows x %zu bytes != tensor size %zu", o.tensor.c_str(), n_rows_total, row_bytes,
            gguf_get_tensor_size(g, id));
    }
    const uint64_t base = gguf_get_data_offset(g) + gguf_get_tensor_offset(g, id);
    std::fprintf(stderr, "dequant: %s %s ne=[%" PRId64 ", %" PRId64 ", %" PRId64 ", %" PRId64 "] rows=%" PRId64
                 " row_bytes=%zu file_offset=%" PRIu64 "\n",
                 o.tensor.c_str(), ggml_type_name(type), ne[0], ne[1], ne[2], ne[3], n_rows_total, row_bytes, base);

    const int fd = open(o.model.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) {
        die("cannot open %s: %s", o.model.c_str(), std::strerror(errno));
    }
    std::vector<uint8_t> raw(o.rows.size() * row_bytes);
    for (size_t i = 0; i < o.rows.size(); ++i) {
        const int64_t r = o.rows[i];
        if (r >= n_rows_total) {
            die("row %" PRId64 " out of range (tensor has %" PRId64 " rows)", r, n_rows_total);
        }
        uint8_t * dst = raw.data() + i * row_bytes;
        size_t done = 0;
        while (done < row_bytes) {
            const off_t at = (off_t) (base + (uint64_t) r * row_bytes + done);
            const ssize_t n = pread(fd, dst + done, row_bytes - done, at);
            if (n <= 0) {
                die("pread of row %" PRId64 " failed: %s", r, n == 0 ? "end of file" : std::strerror(errno));
            }
            done += (size_t) n;
        }
    }
    close(fd);
    decode_and_write(type, ne[0], o.rows.size(), raw, o.out);
    gguf_free(g);
}

// 64 NVFP4 blocks covering every scale byte once. Block b holds scale bytes
// 4b..4b+3; in each 16-element sub-block, element j carries code j: byte j
// (j < 8) holds code j in its low nibble and code j+8 in its high nibble, since
// element j is the low nibble of byte j and element j+8 its high nibble.
void run_synthetic_nvfp4(const Options & o) {
    const ggml_type type = GGML_TYPE_NVFP4;
    const size_t block_bytes = ggml_type_size(type);
    const int64_t block_elems = ggml_blck_size(type);
    if (block_bytes != 36 || block_elems != 64) {
        die("unexpected NVFP4 geometry: %zu bytes / %" PRId64 " elems", block_bytes, block_elems);
    }
    const size_t n_blocks = 64;
    std::vector<uint8_t> raw(n_blocks * block_bytes);
    for (size_t b = 0; b < n_blocks; ++b) {
        uint8_t * blk = raw.data() + b * block_bytes;
        for (int s = 0; s < 4; ++s) {
            blk[s] = (uint8_t) (4 * b + s);
            for (int j = 0; j < 8; ++j) {
                blk[4 + 8 * s + j] = (uint8_t) (j | ((j + 8) << 4));
            }
        }
    }
    // One "row" of 4096 elements (64 blocks).
    decode_and_write(type, (int64_t) n_blocks * block_elems, 1, raw, o.out);
}

}  // namespace

int main(int argc, char ** argv) {
    const Options o = parse_args(argc, argv);
    if (!o.synthetic.empty()) {
        run_synthetic_nvfp4(o);
    } else {
        run_real(o);
    }
    return 0;
}
