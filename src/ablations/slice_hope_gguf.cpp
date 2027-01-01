
#include "ggml.h"
#include "gguf.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <string>
#include <vector>
#include <fstream>
#include <sstream>
#include <unordered_map>
#include <stdexcept>

static void write_zeros(std::ofstream & f, size_t n) {
    static const char z[4096] = {0};
    while (n > 0) {
        size_t chunk = n < sizeof(z) ? n : sizeof(z);
        f.write(z, chunk);
        n -= chunk;
    }
}

static bool parse_blk_layer(const std::string & name, int & layer, std::string & suffix) {
    if (name.rfind("blk.", 0) != 0) return false;
    size_t dot = name.find('.', 4);
    if (dot == std::string::npos) return false;
    layer = std::stoi(name.substr(4, dot - 4));
    suffix = name.substr(dot + 1);
    return true;
}

// Mask file format (simple text): each line "<layer> <id0> <id1> ... <id_{K-1}>"
static std::unordered_map<int, std::vector<int>> load_masks(const std::string & path, int & keep_k) {
    std::unordered_map<int, std::vector<int>> m;
    std::ifstream fin(path);
    if (!fin) throw std::runtime_error("Cannot open mask file: " + path);
    std::string line;
    keep_k = -1;
    while (std::getline(fin, line)) {
        if (line.empty()) continue;
        std::istringstream iss(line);
        int layer = -1;
        iss >> layer;
        std::vector<int> ids;
        int x;
        while (iss >> x) ids.push_back(x);
        if (keep_k < 0) keep_k = (int)ids.size();
        m[layer] = std::move(ids);
    }
    return m;
}

int main(int argc, char ** argv) {
    if (argc < 4) {
        fprintf(stderr, "Usage: %s <in_shard.gguf> <masks.txt> <out_shard.gguf>\n", argv[0]);
        return 1;
    }
    std::string in_path  = argv[1];
    std::string msk_path = argv[2];
    std::string out_path = argv[3];

    int keep_k = 0;
    auto masks = load_masks(msk_path, keep_k);
    printf("Loaded HOPE masks for %zu layers (keep_k=%d)\n", masks.size(), keep_k);

    struct ggml_context * ctx_in_ggml = nullptr;
    struct gguf_init_params params = { /*no_alloc=*/ true, /*ctx=*/ &ctx_in_ggml };
    struct gguf_context * ctx_in = gguf_init_from_file(in_path.c_str(), params);
    if (!ctx_in) { fprintf(stderr, "Failed to open %s\n", in_path.c_str()); return 1; }

    const size_t n_tensors = (size_t)gguf_get_n_tensors(ctx_in);
    const size_t in_data_off = gguf_get_data_offset(ctx_in);

    struct gguf_context * ctx_out = gguf_init_empty();
    gguf_set_kv(ctx_out, ctx_in);
    if (gguf_find_key(ctx_out, "glm5-next.expert_count") >= 0) {
        gguf_set_val_u32(ctx_out, "glm5-next.expert_count", (uint32_t)keep_k);
    }
    if (gguf_find_key(ctx_out, "general.name") >= 0) {
        std::string gname = "YardCat-1-Flash-" + std::to_string(keep_k) + "E-HOPE-UD-Q2_K_XL";
        gguf_set_val_str(ctx_out, "general.name", gname.c_str());
    }

    struct ggml_init_params p_out = { ggml_tensor_overhead() * (n_tensors + 16), nullptr, true };
    struct ggml_context * ctx_out_ggml = ggml_init(p_out);

    struct Job {
        std::string name;
        int mode; // 0=copy, 1=slice_ne2 (exps), 2=slice_ne1 (gate_inp), 3=slice_ne0 (exp_probs_b)
        int layer;
        size_t in_off;
        size_t in_bytes;
        size_t out_bytes;
        int orig_e;
    };
    std::vector<Job> jobs;
    jobs.reserve(n_tensors);

    int n_sliced = 0;
    for (size_t i = 0; i < n_tensors; ++i) {
        const char * tname = gguf_get_tensor_name(ctx_in, i);
        struct ggml_tensor * tin = ggml_get_tensor(ctx_in_ggml, tname);
        size_t toff = in_data_off + gguf_get_tensor_offset(ctx_in, i);
        size_t tbytes = ggml_nbytes(tin);

        int layer = -1;
        std::string suf;
        int mode = 0;
        int orig_e = 0;
        int64_t new_ne[4] = { tin->ne[0], tin->ne[1], tin->ne[2], tin->ne[3] };

        if (parse_blk_layer(tname, layer, suf) && masks.count(layer)) {
            if (suf == "ffn_gate_exps.weight" || suf == "ffn_up_exps.weight" || suf == "ffn_down_exps.weight") {
                mode = 1; orig_e = (int)tin->ne[2]; new_ne[2] = keep_k;
            } else if (suf == "ffn_gate_inp.weight") {
                mode = 2; orig_e = (int)tin->ne[1]; new_ne[1] = keep_k;
            } else if (suf == "exp_probs_b.bias") {
                mode = 3; orig_e = (int)tin->ne[0]; new_ne[0] = keep_k;
            }
        }

        struct ggml_tensor * tout = ggml_new_tensor(ctx_out_ggml, tin->type, GGML_MAX_DIMS, new_ne);
        ggml_set_name(tout, tname);
        gguf_add_tensor(ctx_out, tout);
        if (mode != 0) n_sliced++;

        jobs.push_back({ tname, mode, layer, toff, tbytes, ggml_nbytes(tout), orig_e });
    }

    std::ifstream fin(in_path, std::ios::binary);
    std::ofstream fout(out_path, std::ios::binary);
    fout.exceptions(std::ofstream::failbit);

    size_t meta_size = gguf_get_meta_size(ctx_out);
    write_zeros(fout, meta_size);

    std::vector<char> buf(64 * 1024 * 1024);
    for (const auto & jb : jobs) {
        if (jb.mode == 0) {
            fin.seekg((std::streamoff)jb.in_off);
            size_t rem = jb.in_bytes;
            while (rem > 0) {
                size_t ch = rem < buf.size() ? rem : buf.size();
                fin.read(buf.data(), (std::streamsize)ch);
                fout.write(buf.data(), (std::streamsize)ch);
                rem -= ch;
            }
        } else {
            if (jb.in_bytes % (size_t)jb.orig_e != 0) {
                throw std::runtime_error("Non-divisible expert tensor: " + jb.name);
            }
            size_t slice_b = jb.in_bytes / (size_t)jb.orig_e;
            if (buf.size() < slice_b) buf.resize(slice_b);
            const auto & keep_ids = masks.at(jb.layer);
            for (int eid : keep_ids) {
                fin.seekg((std::streamoff)(jb.in_off + (size_t)eid * slice_b));
                fin.read(buf.data(), (std::streamsize)slice_b);
                fout.write(buf.data(), (std::streamsize)slice_b);
            }
        }
        size_t pad = GGML_PAD(jb.out_bytes, GGUF_DEFAULT_ALIGNMENT) - jb.out_bytes;
        if (pad > 0) write_zeros(fout, pad);
    }

    // Write final metadata header at offset 0
    std::vector<uint8_t> mdata(meta_size);
    gguf_get_meta_data(ctx_out, mdata.data());
    fout.seekp(0);
    fout.write((const char *)mdata.data(), (std::streamsize)mdata.size());
    fout.close();

    printf("Sliced %s -> %s (%zu tensors, %d sliced bit-exact to %dE)\n",
           in_path.c_str(), out_path.c_str(), n_tensors, n_sliced, keep_k);

    ggml_free(ctx_out_ggml);
    gguf_free(ctx_out);
    ggml_free(ctx_in_ggml);
    gguf_free(ctx_in);
    return 0;
}
