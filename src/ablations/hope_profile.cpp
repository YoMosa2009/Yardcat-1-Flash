
#include "llama.h"
#include "ggml.h"
#include "ggml-backend.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <string>
#include <vector>
#include <fstream>
#include <unordered_map>

struct LayerCache {
    std::vector<int32_t> topk;    // [k * n_tok]
    std::vector<float>   weights; // [k * n_tok]
    int k = 0;
    int n_tok = 0;
    bool has_topk = false;
    bool has_weights = false;
};

struct HopeState {
    int n_layers = 45;
    int n_experts = 288;
    // F[layer][i * n_experts + j] = sum_t (w_i * w_j * dot(E_i(x_t), E_j(x_t)))
    std::vector<std::vector<double>> F;
    std::vector<std::vector<double>> freq;
    std::vector<LayerCache> cur;
    int64_t total_tokens = 0;

    void init(int nl, int ne) {
        n_layers = nl;
        n_experts = ne;
        F.assign(nl, std::vector<double>((size_t)ne * ne, 0.0));
        freq.assign(nl, std::vector<double>(ne, 0.0));
        cur.resize(nl);
    }
};

static bool parse_layer_name(const char * name, const char * prefix, int & il) {
    size_t plen = std::strlen(prefix);
    if (std::strncmp(name, prefix, plen) != 0) return false;
    if (name[plen] != '-') return false;
    il = std::atoi(name + plen + 1);
    return true;
}

static bool hope_eval_cb(struct ggml_tensor * t, bool ask, void * user_data) {
    HopeState * st = (HopeState *)user_data;
    const char * name = ggml_get_name(t);
    int il = -1;
    bool is_topk = parse_layer_name(name, "ffn_moe_topk", il);
    bool is_wt   = !is_topk && parse_layer_name(name, "ffn_moe_weights_scaled", il);
    bool is_down = !is_topk && !is_wt && parse_layer_name(name, "ffn_moe_down", il);

    if (!is_topk && !is_wt && !is_down) return false;
    if (il < 0 || il >= st->n_layers) return false;
    if (ask) return true; // request post-execution callback for these 3 tensors only!

    LayerCache & lc = st->cur[il];
    if (is_topk) {
        size_t n = ggml_nelements(t);
        lc.topk.resize(n);
        ggml_backend_tensor_get(t, lc.topk.data(), 0, n * sizeof(int32_t));
        lc.k = (int)t->ne[0];
        lc.n_tok = (int)t->ne[1];
        lc.has_topk = true;
    } else if (is_wt) {
        size_t n = ggml_nelements(t);
        lc.weights.resize(n);
        ggml_backend_tensor_get(t, lc.weights.data(), 0, n * sizeof(float));
        lc.has_weights = true;
    } else if (is_down && lc.has_topk && lc.has_weights) {
        // ffn_moe_down shape: [n_embd, k, n_tok] F32
        const int n_embd = (int)t->ne[0];
        const int k      = (int)t->ne[1];
        const int n_tok  = (int)t->ne[2];
        if (k != lc.k || n_tok != lc.n_tok || t->type != GGML_TYPE_F32) {
            lc.has_topk = lc.has_weights = false;
            return true;
        }
        std::vector<float> down((size_t)n_embd * k * n_tok);
        ggml_backend_tensor_get(t, down.data(), 0, down.size() * sizeof(float));

        auto & Fl = st->F[il];
        auto & fr = st->freq[il];
        const int ne = st->n_experts;

        #pragma omp parallel for schedule(static)
        for (int tok = 0; tok < n_tok; ++tok) {
            const int32_t * ids = lc.topk.data() + (size_t)tok * k;
            const float   * wts = lc.weights.data() + (size_t)tok * k;
            const float   * base = down.data() + (size_t)tok * k * n_embd;

            // Compute symmetric k x k Gram matrix of weighted expert outputs for this token
            double G[16][16];
            for (int a = 0; a < k; ++a) {
                const float * va = base + (size_t)a * n_embd;
                double wa = (double)wts[a];
                for (int b = a; b < k; ++b) {
                    const float * vb = base + (size_t)b * n_embd;
                    double dot = 0.0;
                    for (int d = 0; d < n_embd; ++d) dot += (double)va[d] * (double)vb[d];
                    double val = wa * (double)wts[b] * dot;
                    G[a][b] = val;
                    G[b][a] = val;
                }
            }
            #pragma omp critical
            {
                for (int a = 0; a < k; ++a) {
                    int ea = ids[a];
                    if (ea < 0 || ea >= ne) continue;
                    fr[ea] += 1.0;
                    for (int b = 0; b < k; ++b) {
                        int eb = ids[b];
                        if (eb < 0 || eb >= ne) continue;
                        Fl[(size_t)ea * ne + eb] += G[a][b];
                    }
                }
            }
        }
        lc.has_topk = lc.has_weights = false;
    }
    return true;
}

int main(int argc, char ** argv) {
    if (argc < 4) {
        fprintf(stderr, "Usage: %s <model.gguf> <calib.txt> <out_prefix> [max_tokens=32768] [chunk=512]\n", argv[0]);
        return 1;
    }
    std::string model_path = argv[1];
    std::string calib_path = argv[2];
    std::string out_prefix = argv[3];
    int max_tokens = argc > 4 ? std::atoi(argv[4]) : 32768;
    int chunk      = argc > 5 ? std::atoi(argv[5]) : 512;

    llama_backend_init();

    // Load model with routed experts on CPU + brainstem on GPU!
    llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = 999;
    // Pin routed experts to CPU so 102 GiB UD-Q2_K_XL fits in 80 GB VRAM + 167 GB RAM cleanly!
    static llama_model_tensor_buft_override overrides[2];
    overrides[0].pattern = "\\.ffn_(gate|up|down)_exps\\.";
    overrides[0].buft    = ggml_backend_cpu_buffer_type();
    overrides[1].pattern = nullptr;
    overrides[1].buft    = nullptr;
    mparams.tensor_buft_overrides = overrides;

    llama_model * model = llama_model_load_from_file(model_path.c_str(), mparams);
    if (!model) { fprintf(stderr, "Failed to load model\n"); return 1; }

    int n_layers = llama_model_n_layer(model);
    int n_experts = 288;
    HopeState state;
    state.init(n_layers, n_experts);

    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx = chunk + 64;
    cparams.n_batch = chunk;
    cparams.n_ubatch = chunk;
    cparams.n_threads = 12;
    cparams.n_threads_batch = 12;
    cparams.cb_eval = hope_eval_cb;
    cparams.cb_eval_user_data = &state;

    llama_context * ctx = llama_init_from_model(model, cparams);
    if (!ctx) { fprintf(stderr, "Failed to create ctx\n"); return 1; }

    // Read & tokenize calibration file
    std::ifstream fin(calib_path, std::ios::binary);
    std::string text((std::istreambuf_iterator<char>(fin)), std::istreambuf_iterator<char>());
    const llama_vocab * vocab = llama_model_get_vocab(model);
    std::vector<llama_token> toks(text.size() + 16);
    int n_tok = llama_tokenize(vocab, text.c_str(), (int)text.size(), toks.data(), (int)toks.size(), true, true);
    if (n_tok < 0) {
        toks.resize(-n_tok);
        n_tok = llama_tokenize(vocab, text.c_str(), (int)text.size(), toks.data(), (int)toks.size(), true, true);
    }
    toks.resize(std::min(n_tok, max_tokens));
    printf("HOPE Profiler: loaded %d layers, profiling %zu tokens in chunks of %d...\n", n_layers, toks.size(), chunk);
    fflush(stdout);

    for (size_t pos = 0; pos < toks.size(); pos += chunk) {
        int cur_n = (int)std::min((size_t)chunk, toks.size() - pos);
        llama_memory_clear(llama_get_memory(ctx), true);
        llama_batch batch = llama_batch_get_one(toks.data() + pos, cur_n);
        if (llama_decode(ctx, batch) != 0) {
            fprintf(stderr, "llama_decode failed at pos=%zu\n", pos);
            return 1;
        }
        state.total_tokens += cur_n;
        printf("  Profiled %lld / %zu tokens (%.1f%%)\n", (long long)state.total_tokens, toks.size(), 100.0 * state.total_tokens / toks.size());
        fflush(stdout);
    }

    // Save raw float64 binary: F [n_layers, 288, 288] and freq [n_layers, 288]
    {
        std::ofstream fF(out_prefix + "_F.bin", std::ios::binary);
        for (int l = 0; l < n_layers; ++l)
            fF.write((const char *)state.F[l].data(), state.F[l].size() * sizeof(double));
        std::ofstream fR(out_prefix + "_freq.bin", std::ios::binary);
        for (int l = 0; l < n_layers; ++l)
            fR.write((const char *)state.freq[l].data(), state.freq[l].size() * sizeof(double));
    }
    printf("HOPE Profiling COMPLETE! Saved %s_F.bin and %s_freq.bin (%lld tokens)\n", out_prefix.c_str(), out_prefix.c_str(), (long long)state.total_tokens);

    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
