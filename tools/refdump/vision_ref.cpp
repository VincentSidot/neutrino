// Dump reference Qwen4 vision embeddings and end-to-end multimodal logits from llama.cpp (libmtmd + libllama).
// Usage: vision_ref <model.gguf> <mmproj.gguf> <image_path> <out_dir> [prompt]

#include "llama.h"
#include "mtmd.h"
#include "mtmd-helper.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

static void write_bin(const std::string & path, const void * data, size_t nbytes) {
    std::ofstream f(path, std::ios::binary);
    if (!f) {
        std::fprintf(stderr, "failed to open %s\n", path.c_str());
        std::exit(1);
    }
    f.write(reinterpret_cast<const char *>(data), static_cast<std::streamsize>(nbytes));
}

int main(int argc, char ** argv) {
    if (argc < 5) {
        std::fprintf(stderr, "usage: %s <model.gguf> <mmproj.gguf> <image_path> <out_dir> [prompt]\n", argv[0]);
        return 1;
    }
    const char * model_path  = argv[1];
    const char * mmproj_path = argv[2];
    const char * image_path  = argv[3];
    const std::string out_dir = argv[4];
    const std::string user_text = (argc >= 6) ? argv[5] : "Describe this image in one short sentence.";

    llama_backend_init();

    llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = 999;
    llama_model * model = llama_model_load_from_file(model_path, mparams);
    if (!model) { std::fprintf(stderr, "model load failed\n"); return 1; }

    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx = 2048;
    cparams.n_batch = 512;
    cparams.n_ubatch = 512;
    llama_context * lctx = llama_init_from_model(model, cparams);
    if (!lctx) { std::fprintf(stderr, "ctx init failed\n"); return 1; }

    mtmd_context_params vparams = mtmd_context_params_default();
    vparams.use_gpu = true;
    vparams.warmup = false;
    vparams.n_threads = 8;
    mtmd_context * mctx = mtmd_init_from_file(mmproj_path, model, vparams);
    if (!mctx) { std::fprintf(stderr, "mtmd init failed\n"); return 1; }

    auto bm_wrap = mtmd_helper_bitmap_init_from_file(mctx, image_path, false, mtmd_helper_init_opt_default());
    if (!bm_wrap.bitmap) { std::fprintf(stderr, "bitmap load failed\n"); return 1; }

    // Dump decoded RGB pixels from stb_image so we can cross-check our pure-Zig decoder too.
    const uint32_t img_w = mtmd_bitmap_get_nx(bm_wrap.bitmap);
    const uint32_t img_h = mtmd_bitmap_get_ny(bm_wrap.bitmap);
    write_bin(out_dir + "/rgb.bin", mtmd_bitmap_get_data(bm_wrap.bitmap), (size_t)img_w * img_h * 3);

    // Format exact Qwen4 chat prompt with image marker.
    const std::string prompt =
        std::string("<|im_start|>user\n") + mtmd_get_marker(mctx) + user_text +
        "<|im_end|>\n<|im_start|>assistant\n<think>\n";

    mtmd_input_text inp_text = {};
    inp_text.text = prompt.c_str();
    inp_text.text_len = prompt.size();
    inp_text.add_special = false;
    inp_text.parse_special = true;

    const mtmd_bitmap * bms[1] = { bm_wrap.bitmap };
    mtmd_input_chunks * chunks = mtmd_input_chunks_init();
    if (mtmd_tokenize(mctx, chunks, &inp_text, bms, 1) != 0) {
        std::fprintf(stderr, "mtmd_tokenize failed\n");
        return 1;
    }

    const int n_embd = llama_model_n_embd_inp(model);
    const size_t n_chunks = mtmd_input_chunks_size(chunks);
    std::fprintf(stderr, "n_chunks=%zu n_embd=%d img=%ux%u\n", n_chunks, n_embd, img_w, img_h);

    std::vector<int32_t> flat_tokens;
    size_t img_tok_offset = 0;
    size_t img_nx = 0, img_ny = 0;
    llama_pos n_past = 0;

    for (size_t ci = 0; ci < n_chunks; ci++) {
        const mtmd_input_chunk * ch = mtmd_input_chunks_get(chunks, ci);
        auto ctype = mtmd_input_chunk_get_type(ch);
        const bool is_last = (ci + 1 == n_chunks);
        if (ctype == MTMD_INPUT_CHUNK_TYPE_TEXT) {
            size_t nt = 0;
            const llama_token * toks = mtmd_input_chunk_get_tokens_text(ch, &nt);
            for (size_t k = 0; k < nt; k++) flat_tokens.push_back(toks[k]);
            if (mtmd_helper_eval_chunk_single(mctx, lctx, ch, n_past, 0, 512, is_last, &n_past) != 0) {
                std::fprintf(stderr, "eval text chunk failed\n");
                return 1;
            }
        } else if (ctype == MTMD_INPUT_CHUNK_TYPE_IMAGE) {
            const mtmd_image_tokens * itoks = mtmd_input_chunk_get_tokens_image(ch);
            img_tok_offset = flat_tokens.size();
            img_nx = mtmd_image_tokens_get_nx(itoks);
            img_ny = mtmd_image_tokens_get_ny(itoks);
            const size_t nt = mtmd_image_tokens_get_n_tokens(itoks);
            for (size_t k = 0; k < nt; k++) flat_tokens.push_back(248056);

            if (mtmd_encode_chunk(mctx, ch) != 0) {
                std::fprintf(stderr, "mtmd_encode_chunk failed\n");
                return 1;
            }
            const float * embd = mtmd_get_output_embd(mctx);
            write_bin(out_dir + "/vision_embd.f32", embd, nt * (size_t)n_embd * sizeof(float));

            if (mtmd_helper_decode_image_chunk(mctx, lctx, ch, const_cast<float *>(embd), n_past, 0, 512, &n_past, nullptr, nullptr) != 0) {
                std::fprintf(stderr, "decode image chunk failed\n");
                return 1;
            }
        }
    }

    const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
    const float * logits = llama_get_logits_ith(lctx, -1);
    write_bin(out_dir + "/logits.f32", logits, (size_t)n_vocab * sizeof(float));
    write_bin(out_dir + "/tokens.i32", flat_tokens.data(), flat_tokens.size() * sizeof(int32_t));

    // Also greedily decode 16 tokens to verify multi-step M-RoPE decode!
    std::vector<int32_t> gen_tokens;
    const float * cur_logits = logits;
    llama_batch batch = llama_batch_init(1, 0, 1);
    for (int step = 0; step < 16; step++) {
        int32_t best = 0;
        float best_v = cur_logits[0];
        for (int v = 1; v < n_vocab; v++) {
            if (cur_logits[v] > best_v) { best_v = cur_logits[v]; best = v; }
        }
        gen_tokens.push_back(best);
        batch.n_tokens = 1;
        batch.token[0] = best;
        batch.pos[0] = n_past++;
        batch.n_seq_id[0] = 1;
        batch.seq_id[0][0] = 0;
        batch.logits[0] = 1;
        if (llama_decode(lctx, batch) != 0) break;
        cur_logits = llama_get_logits_ith(lctx, 0);
    }
    llama_batch_free(batch);
    write_bin(out_dir + "/gen.i32", gen_tokens.data(), gen_tokens.size() * sizeof(int32_t));

    // Write meta.txt
    {
        std::ofstream mf(out_dir + "/meta.txt");
        mf << "img_w=" << img_w << "\n"
           << "img_h=" << img_h << "\n"
           << "nx=" << img_nx << "\n"
           << "ny=" << img_ny << "\n"
           << "img_tok_offset=" << img_tok_offset << "\n"
           << "n_prompt_tokens=" << flat_tokens.size() << "\n"
           << "n_past_after_prompt=" << (n_past - (int)gen_tokens.size()) << "\n"
           << "n_vocab=" << n_vocab << "\n";
    }
    std::fprintf(stderr, "dumped vision_embd (%zux%zu=%zu x %d), logits (%d), 16 gen tokens to %s\n",
                 img_nx, img_ny, img_nx * img_ny, n_embd, n_vocab, out_dir.c_str());

    mtmd_input_chunks_free(chunks);
    mtmd_bitmap_free(bm_wrap.bitmap);
    mtmd_free(mctx);
    llama_free(lctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
