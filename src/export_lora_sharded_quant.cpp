// Patched llama.cpp tools/export-lora/export-lora.cpp
// Enhancements over upstream export-lora.cpp:
//   1. --allow-split   : Supports merging individual split GGUF shards (e.g. 00001-of-00004 .. 00004-of-00004),
//                        preserving split.no / split.count / split.tensors.count and skipping architecture check
//                        on non-zero shards (which omit general.architecture per gguf-split.cpp).
//   2. --keep-quant    : Preserves each tensor's exact original GGML quantization type (Q2_K, Q3_K, IQ2_XS,
//                        IQ2_S, Q4_K, Q6_K, Q8_0, BF16, F16, F32) via in-flight ggml_quantize_chunk +
//                        ggml_validate_row_data, preserving general.file_type with ZERO F16 bloat!
//   3. --imatrix PATH  : Loads an official GGUF/legacy importance matrix via common_imatrix_load (e.g.,
//                        Unsloth's `imatrix_unsloth.gguf_file`), indexing per-expert slices for 3D MoE tensors
//                        and falling back to unit importance weights if an IQ2_XXS/IQ2_XS/IQ1_S tensor is missing.
//   4. Per-expert slice streaming merge (< 1 GB peak RAM instead of ~38 GB for 288-expert MoE tensors!):
//                        Processes 3D MoE tensors slice-by-slice (e = 0 .. ne[2]-1) multi-threaded across CPU cores,
//                        and supports BOTH expanded LoRAs (ne[2] == n_experts) AND compact shared-outer LoRAs
//                        (ne[2] == 1 on shared factors) via `e % t->ne[2]` broadcasting.

#include "ggml.h"
#include "ggml-alloc.h"
#include "gguf.h"

#include "arg.h"
#include "common.h"
#include "imatrix-loader.h"

#include <algorithm>
#include <atomic>
#include <clocale>
#include <cmath>
#include <cstring>
#include <fstream>
#include <map>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

static bool g_verbose     = false;
static bool g_allow_split = false;
static bool g_keep_quant  = false;
static std::string g_imatrix_path;

struct tensor_transformation {
    struct ggml_tensor * in;
    struct ggml_tensor * out;
    bool is_copy;
};

static std::string get_kv_str(struct gguf_context * ctx_gguf, const std::string & key) {
    int id = gguf_find_key(ctx_gguf, key.c_str());
    return id < 0 ? "" : std::string(gguf_get_val_str(ctx_gguf, id));
}

static float get_kv_f32(struct gguf_context * ctx_gguf, const std::string & key) {
    int id = gguf_find_key(ctx_gguf, key.c_str());
    return id < 0 ? 0.0f : gguf_get_val_f32(ctx_gguf, id);
}

static void zeros(std::ofstream & file, size_t n) {
    static const char buf[4096] = { 0 };
    while (n > 0) {
        size_t chunk = std::min(n, sizeof(buf));
        file.write(buf, chunk);
        n -= chunk;
    }
}

static std::string ggml_ne_string(const ggml_tensor * t) {
    std::string str;
    for (int i = 0; i < GGML_MAX_DIMS; ++i) {
        str += std::to_string(t->ne[i]);
        if (i + 1 < GGML_MAX_DIMS) {
            str += ", ";
        }
    }
    return str;
}

static struct gguf_context * load_gguf(const std::string & fname, struct ggml_context ** ctx_ggml) {
    struct gguf_init_params params = {
        /*.no_alloc = */ true,
        /*.ctx      = */ ctx_ggml,
    };
    struct gguf_context * ctx_gguf = gguf_init_from_file(fname.c_str(), params);
    if (!ctx_gguf) {
        throw std::runtime_error("failed to load input GGUF from " + fname);
    }
    return ctx_gguf;
}

static void convert_to_f32(enum ggml_type type, const void * src, float * dst, int64_t n) {
    if (type == GGML_TYPE_F32) {
        std::memcpy(dst, src, (size_t) n * sizeof(float));
    } else if (type == GGML_TYPE_F16) {
        ggml_fp16_to_fp32_row((const ggml_fp16_t *) src, dst, n);
    } else if (type == GGML_TYPE_BF16) {
        ggml_bf16_to_fp32_row((const ggml_bf16_t *) src, dst, n);
    } else {
        const auto * qtype = ggml_get_type_traits(type);
        if (!qtype || !qtype->to_float) {
            throw std::runtime_error(std::string("cannot dequantize type: ") + ggml_type_name(type));
        }
        qtype->to_float(src, dst, n);
    }
}

static void convert_from_f32_slice(
        enum ggml_type type,
        const float * src,
        void * dst,
        int64_t nrows,
        int64_t n_per_row,
        const float * imatrix,
        int n_threads) {
    const int64_t nels = nrows * n_per_row;
    if (type == GGML_TYPE_F32) {
        std::memcpy(dst, src, (size_t) nels * sizeof(float));
        return;
    }
    if (type == GGML_TYPE_F16) {
        ggml_fp32_to_fp16_row(src, (ggml_fp16_t *) dst, nels);
        return;
    }
    if (type == GGML_TYPE_BF16) {
        ggml_fp32_to_bf16_row(src, (ggml_bf16_t *) dst, nels);
        return;
    }
    if (!ggml_is_quantized(type)) {
        throw std::runtime_error(std::string("unsupported output tensor type: ") + ggml_type_name(type));
    }

    std::vector<float> fallback_imatrix;
    const float * imp = imatrix;
    if (ggml_quantize_requires_imatrix(type) && imp == nullptr) {
        fallback_imatrix.assign((size_t) n_per_row, 1.0f);
        imp = fallback_imatrix.data();
    }

    const size_t row_size = ggml_row_size(type, n_per_row);
    const int n_workers = std::max(1, std::min(n_threads, (int) nrows));

    if (n_workers == 1 || nrows < 32) {
        size_t written = ggml_quantize_chunk(type, src, dst, 0, nrows, n_per_row, imp);
        if (!ggml_validate_row_data(type, dst, written)) {
            throw std::runtime_error(std::string("quantized data validation failed for ") + ggml_type_name(type));
        }
        return;
    }

    std::atomic<int64_t> next_row{0};
    std::atomic<bool> valid{true};
    const int64_t chunk_rows = std::max<int64_t>(1, (nrows + n_workers * 4 - 1) / (n_workers * 4));

    auto worker = [&]() {
        while (valid.load(std::memory_order_relaxed)) {
            int64_t r0 = next_row.fetch_add(chunk_rows, std::memory_order_relaxed);
            if (r0 >= nrows) {
                break;
            }
            int64_t rc = std::min(chunk_rows, nrows - r0);
            void * out_ptr = (char *) dst + (size_t) r0 * row_size;
            size_t written = ggml_quantize_chunk(
                type,
                src + (size_t) r0 * (size_t) n_per_row,
                out_ptr,
                0,
                rc,
                n_per_row,
                imp);
            if (!ggml_validate_row_data(type, out_ptr, written)) {
                valid.store(false, std::memory_order_relaxed);
                break;
            }
        }
    };

    std::vector<std::thread> threads;
    threads.reserve(n_workers - 1);
    for (int t = 0; t < n_workers - 1; ++t) {
        threads.emplace_back(worker);
    }
    worker();
    for (auto & th : threads) {
        th.join();
    }
    if (!valid.load()) {
        throw std::runtime_error(std::string("quantized data validation failed for ") + ggml_type_name(type));
    }
}

struct imatrix_table {
    // tensor_name -> (values [ncounts * ne0], ncounts, ne0)
    struct entry_t {
        std::vector<float> values;
        int64_t ncounts = 0;
        int64_t ne0     = 0;
    };
    std::unordered_map<std::string, entry_t> data;

    void load(const std::string & path) {
        common_imatrix loaded;
        if (!common_imatrix_load(path, loaded)) {
            throw std::runtime_error("failed to load imatrix from: " + path);
        }
        for (const auto & kv : loaded.entries) {
            const std::string & name = kv.first;
            const auto & e = kv.second;
            const int64_t ncounts = (int64_t) e.counts.size();
            const int64_t nsums   = (int64_t) e.sums.size();
            if (ncounts == 0 || nsums == 0 || (nsums % ncounts) != 0) {
                continue;
            }
            const int64_t ne0 = nsums / ncounts;
            entry_t out;
            out.ncounts = ncounts;
            out.ne0     = ne0;
            out.values.resize((size_t) nsums);
            if (!loaded.is_legacy) {
                for (int64_t j = 0; j < ncounts; ++j) {
                    const float count = (float) e.counts[j];
                    for (int64_t i = 0; i < ne0; ++i) {
                        out.values[(size_t) (j * ne0 + i)] = count > 0.0f ? (e.sums[(size_t) (j * ne0 + i)] / count) : 1.0f;
                    }
                }
            } else {
                const float count = (float) e.counts[0];
                for (int64_t i = 0; i < nsums; ++i) {
                    out.values[(size_t) i] = count > 0.0f ? (e.sums[(size_t) i] / count) : 1.0f;
                }
            }
            data.emplace(name, std::move(out));
        }
        printf("%s: loaded imatrix with %zu tensor entries from %s\n", __func__, data.size(), path.c_str());
    }

    const float * slice_for(const std::string & name, int64_t expert_idx, int64_t expected_ne0) const {
        auto it = data.find(name);
        if (it == data.end()) {
            return nullptr;
        }
        const auto & e = it->second;
        if (e.ne0 != expected_ne0) {
            return nullptr;
        }
        int64_t slice_idx = (e.ncounts == 1) ? 0 : (expert_idx % e.ncounts);
        return e.values.data() + (size_t) (slice_idx * e.ne0);
    }
};

struct file_input {
    struct ggml_context * ctx_meta = nullptr;
    struct gguf_context * ctx_gguf = nullptr;
    std::ifstream f_in;
    std::map<std::string, ggml_tensor *> tensors;
    float alpha;
    float scale;

    file_input(const std::string & fname, float scale) : f_in(fname, std::ios::binary), scale(scale) {
        if (!f_in.is_open()) {
            throw std::runtime_error("failed to open input gguf from " + fname);
        }

        ctx_gguf = load_gguf(fname, &ctx_meta);
        alpha = get_kv_f32(ctx_gguf, "adapter.lora.alpha");
        printf("%s: loaded gguf from %s\n", __func__, fname.c_str());

        for (ggml_tensor * cur = ggml_get_first_tensor(ctx_meta); cur; cur = ggml_get_next_tensor(ctx_meta, cur)) {
            std::string name(cur->name);
            tensors[name] = cur;
            if (g_verbose) {
                printf("%s: %s\n", __func__, cur->name);
            }
        }
    }

    ggml_tensor * get_tensor(const std::string & name) {
        auto it = tensors.find(name);
        return it == tensors.end() ? nullptr : it->second;
    }

    size_t tensor_file_offset(const std::string & name) const {
        auto i_tensor_in = gguf_find_tensor(ctx_gguf, name.c_str());
        if (i_tensor_in < 0) {
            throw std::runtime_error("cannot find tensor in gguf: " + name);
        }
        return gguf_get_data_offset(ctx_gguf) + gguf_get_tensor_offset(ctx_gguf, i_tensor_in);
    }

    void read_tensor_range(const std::string & name, size_t byte_offset, size_t len, std::vector<uint8_t> & buf) {
        if (buf.size() < len) {
            buf.resize(len);
        }
        size_t abs_offset = tensor_file_offset(name) + byte_offset;
        f_in.seekg((std::streamoff) abs_offset);
        f_in.read((char *) buf.data(), (std::streamsize) len);
        if (!f_in) {
            throw std::runtime_error("failed to read data for tensor " + name + ", input file may be truncated");
        }
    }

    void read_tensor_data(const std::string & name, std::vector<uint8_t> & buf) {
        auto * t = get_tensor(name);
        if (!t) {
            throw std::runtime_error("cannot find tensor with name: " + name);
        }
        read_tensor_range(name, 0, ggml_nbytes(t), buf);
    }

    ~file_input() {
        gguf_free(ctx_gguf);
        ggml_free(ctx_meta);
    }
};

struct lora_merge_ctx {
    file_input base_model;
    std::vector<std::unique_ptr<file_input>> adapters;
    imatrix_table imatrix;

    int n_threads;
    bool is_split_shard = false;
    std::vector<uint8_t> read_buf;

    struct gguf_context * ctx_out;
    struct ggml_context * ctx_out_ggml;
    std::ofstream fout;

    lora_merge_ctx(
            const std::string & base_fname,
            std::vector<common_adapter_lora_info> & lora_files,
            const std::string & outfile,
            int n_threads) : base_model(base_fname, 0), n_threads(std::max(1, n_threads)), fout(outfile, std::ios::binary) {
        fout.exceptions(std::ofstream::failbit);

        is_split_shard = (gguf_find_key(base_model.ctx_gguf, LLM_KV_SPLIT_COUNT) >= 0);
        if (is_split_shard && !g_allow_split) {
            throw std::runtime_error("split model is not yet supported (pass --allow-split to merge shard-by-shard)");
        }
        if (is_split_shard) {
            printf("%s: split shard detected (--allow-split enabled)\n", __func__);
        }

        if (!g_imatrix_path.empty()) {
            imatrix.load(g_imatrix_path);
        }

        for (auto & lora_inp : lora_files) {
            auto fname = lora_inp.path;
            auto scale = lora_inp.scale;
            std::unique_ptr<file_input> adapter(new file_input(fname, scale));
            check_metadata_lora(adapter.get());
            adapters.push_back(std::move(adapter));
        }

        ctx_out = gguf_init_empty();
        struct ggml_init_params params = {
            /*.mem_size   =*/ static_cast<size_t>(std::max<int64_t>(1, gguf_get_n_tensors(base_model.ctx_gguf)) * ggml_tensor_overhead()),
            /*.mem_buffer =*/ NULL,
            /*.no_alloc   =*/ true,
        };
        ctx_out_ggml = ggml_init(params);
    }

    void check_metadata_lora(file_input * adapter) {
        auto general_type = get_kv_str(adapter->ctx_gguf, "general.type");
        if (general_type != "adapter") {
            throw std::runtime_error("expect general.type to be 'adapter', but got: " + general_type);
        }

        auto adapter_type = get_kv_str(adapter->ctx_gguf, "adapter.type");
        if (adapter_type != "lora") {
            throw std::runtime_error("expect adapter.type to be 'lora', but got: " + adapter_type);
        }

        auto general_arch_base = get_kv_str(base_model.ctx_gguf, "general.architecture");
        auto general_arch_lora = get_kv_str(adapter->ctx_gguf, "general.architecture");
        // Non-zero GGUF split shards (00002-of-N .. N-of-N) omit general.architecture by design (gguf-split.cpp)
        if (!general_arch_base.empty() && general_arch_base != general_arch_lora) {
            throw std::runtime_error("model arch (" + general_arch_base + ") and LoRA arch (" + general_arch_lora + ") mismatch");
        }
    }

    ggml_type get_out_tensor_type(struct ggml_tensor * t) {
        if (g_keep_quant) {
            return t->type;
        }
        if (t->type == GGML_TYPE_F32) {
            return GGML_TYPE_F32;
        } else if (t->type == GGML_TYPE_BF16) {
            return GGML_TYPE_BF16;
        } else {
            return GGML_TYPE_F16;
        }
    }

    void run_merge() {
        gguf_set_kv(ctx_out, base_model.ctx_gguf);
        if (!g_keep_quant && gguf_find_key(base_model.ctx_gguf, "general.file_type") >= 0) {
            gguf_set_val_u32(ctx_out, "general.file_type", LLAMA_FTYPE_MOSTLY_F16);
        }

        static const char * err_no_subset_adapter = "Input adapters do not have the same list of tensors.";
        if (adapters.size() > 1) {
            for (size_t i = 1; i < adapters.size(); ++i) {
                if (adapters[0]->tensors.size() != adapters[i]->tensors.size()) {
                    throw std::runtime_error(err_no_subset_adapter);
                }
                for (auto & it : adapters[i]->tensors) {
                    if (adapters[0]->get_tensor(it.first) == nullptr) {
                        throw std::runtime_error(err_no_subset_adapter);
                    }
                }
            }
        }

        // Preserve exact input tensor order from base_model.ctx_gguf
        std::vector<tensor_transformation> trans;
        const int64_t n_tensors = gguf_get_n_tensors(base_model.ctx_gguf);
        trans.reserve((size_t) n_tensors);
        for (int64_t idx = 0; idx < n_tensors; ++idx) {
            std::string tname = gguf_get_tensor_name(base_model.ctx_gguf, idx);
            auto * base_tensor = base_model.get_tensor(tname);
            bool t_a = true;
            bool t_b = true;
            for (auto & adapter : adapters) {
                t_a &= (nullptr != adapter->get_tensor(tname + ".lora_a"));
                t_b &= (nullptr != adapter->get_tensor(tname + ".lora_b"));
            }
            if (!t_a && !t_b) {
                struct ggml_tensor * cpy_tensor = ggml_dup_tensor(ctx_out_ggml, base_tensor);
                ggml_set_name(cpy_tensor, base_tensor->name);
                trans.push_back({ cpy_tensor, cpy_tensor, true });
                gguf_add_tensor(ctx_out, cpy_tensor);
            } else if (t_a && t_b) {
                struct ggml_tensor * out_tensor = ggml_new_tensor(
                    ctx_out_ggml, get_out_tensor_type(base_tensor), GGML_MAX_DIMS, base_tensor->ne);
                ggml_set_name(out_tensor, base_tensor->name);
                trans.push_back({ base_tensor, out_tensor, false });
                gguf_add_tensor(ctx_out, out_tensor);
            } else {
                throw std::runtime_error("tensor " + tname + " missing either lora_a or lora_b");
            }
        }

        // Reserve space for GGUF header + KV + tensor infos
        {
            size_t meta_size = gguf_get_meta_size(ctx_out);
            zeros(fout, meta_size);
        }

        size_t n_merged = 0;
        for (auto & it : trans) {
            if (!it.is_copy) {
                merge_tensor_streaming(it.in, it.out);
                n_merged++;
            } else {
                copy_tensor_streaming(it.in);
            }
        }

        // Write finalized metadata at offset 0
        {
            std::vector<uint8_t> data(gguf_get_meta_size(ctx_out));
            gguf_get_meta_data(ctx_out, data.data());
            fout.seekp(0);
            fout.write((const char *) data.data(), (std::streamsize) data.size());
        }

        printf("%s : merged %zu tensors with lora adapters (keep_quant=%d, allow_split=%d)\n",
               __func__, n_merged, (int) g_keep_quant, (int) g_allow_split);
        printf("%s : wrote %zu tensors to output file\n", __func__, trans.size());
    }

    void copy_tensor_streaming(struct ggml_tensor * base) {
        printf("%s :  %s [%s] (%s)\n", __func__, base->name, ggml_ne_string(base).c_str(), ggml_type_name(base->type));
        size_t total = ggml_nbytes(base);
        const size_t chunk_cap = 64ULL * 1024ULL * 1024ULL;
        size_t off = 0;
        while (off < total) {
            size_t len = std::min(chunk_cap, total - off);
            base_model.read_tensor_range(base->name, off, len, read_buf);
            fout.write((const char *) read_buf.data(), (std::streamsize) len);
            off += len;
        }
        zeros(fout, GGML_PAD(total, GGUF_DEFAULT_ALIGNMENT) - total);
    }

    // Per-expert slice streaming merge:
    // For each slice e in [0, ne2):
    //   W_merged[e] = W_base[e] + sum_i scale_i * (B_i[e % ne2_b] @ A_i[e % ne2_a])
    // where W_base[e] has shape (ne1 rows x ne0 cols) in row-major C order,
    //       A_i[e_a]  has shape (rank rows x ne0 cols),
    //       B_i[e_b]  has shape (ne1 rows x rank cols).
    // (For token_embd.weight, A_i is (rank x ne1) and B_i is (ne0 x rank), so W[r, c] += scale * sum_k A[k, r] * B[c, k].)
    void merge_tensor_streaming(struct ggml_tensor * base, struct ggml_tensor * out) {
        const std::string name_base(base->name);
        const std::string name_lora_a = name_base + ".lora_a";
        const std::string name_lora_b = name_base + ".lora_b";
        const bool is_tok_embd = string_starts_with(name_base, "token_embd");

        const int64_t ne0 = base->ne[0]; // in_dim  (contiguous columns)
        const int64_t ne1 = base->ne[1]; // out_dim (rows per expert)
        const int64_t ne2 = base->ne[2]; // n_experts (1 for 2D dense, 288 for 3D MoE)
        if (base->ne[3] != 1) {
            throw std::runtime_error("4D tensors are not supported: " + name_base);
        }

        const size_t base_slice_nbytes = ggml_row_size(base->type, ne0) * (size_t) ne1;
        const size_t out_slice_nbytes  = ggml_row_size(out->type, ne0) * (size_t) ne1;
        const size_t slice_nels        = (size_t) ne0 * (size_t) ne1;

        printf("%s : %s [%s] %s -> %s (slices=%lld)\n",
               __func__, base->name, ggml_ne_string(base).c_str(),
               ggml_type_name(base->type), ggml_type_name(out->type), (long long) ne2);

        // Validate adapter tensor types & shapes up front
        struct adapter_slice_info {
            file_input * inp;
            ggml_tensor * ta;
            ggml_tensor * tb;
            int64_t rank;
            float scale;
            size_t a_slice_nbytes;
            size_t b_slice_nbytes;
        };
        std::vector<adapter_slice_info> infos;
        infos.reserve(adapters.size());
        for (size_t i = 0; i < adapters.size(); ++i) {
            auto * ta = adapters[i]->get_tensor(name_lora_a);
            auto * tb = adapters[i]->get_tensor(name_lora_b);
            if (ggml_is_quantized(ta->type) || ggml_is_quantized(tb->type)) {
                throw std::runtime_error("quantized LoRA adapters not supported; convert LoRA to f16/bf16/f32");
            }
            if (!is_tok_embd) {
                if (ta->ne[0] != ne0 || tb->ne[1] != ne1 || ta->ne[1] != tb->ne[0]) {
                    throw std::runtime_error("shape mismatch on " + name_base);
                }
                if ((ne2 % ta->ne[2]) != 0 || (ne2 % tb->ne[2]) != 0) {
                    throw std::runtime_error("expert count mismatch on " + name_base);
                }
            }
            const int64_t rank = tb->ne[0];
            const float alpha  = adapters[i]->alpha;
            const float scale  = alpha ? (adapters[i]->scale * alpha / (float) rank) : adapters[i]->scale;
            infos.push_back({
                adapters[i].get(),
                ta,
                tb,
                rank,
                scale,
                ggml_row_size(ta->type, ta->ne[0]) * (size_t) ta->ne[1],
                ggml_row_size(tb->type, tb->ne[0]) * (size_t) tb->ne[1],
            });
            printf("%s :   + adapter[%zu] a=[%s] b=[%s] type=%s scale=%f rank=%lld\n",
                   __func__, i, ggml_ne_string(ta).c_str(), ggml_ne_string(tb).c_str(),
                   ggml_type_name(ta->type), scale, (long long) rank);
        }

        // Reusable per-slice buffers (e.g. 32 MiB for F32 slice of 4096x2048!)
        std::vector<uint8_t> base_raw(base_slice_nbytes);
        std::vector<float>   w_f32(slice_nels);
        std::vector<uint8_t> out_raw(out_slice_nbytes);
        std::vector<uint8_t> a_raw;
        std::vector<uint8_t> b_raw;
        std::vector<float>   a_f32;
        std::vector<float>   b_f32;

        size_t total_written = 0;
        for (int64_t e = 0; e < ne2; ++e) {
            // 1. Read and dequantize base slice e
            base_model.read_tensor_range(name_base, (size_t) e * base_slice_nbytes, base_slice_nbytes, base_raw);
            convert_to_f32(base->type, base_raw.data(), w_f32.data(), (int64_t) slice_nels);

            // 2. Accumulate scaled LoRA deltas for slice e across all adapters
            for (const auto & inf : infos) {
                const int64_t ea = e % inf.ta->ne[2];
                const int64_t eb = e % inf.tb->ne[2];
                inf.inp->read_tensor_range(name_lora_a, (size_t) ea * inf.a_slice_nbytes, inf.a_slice_nbytes, a_raw);
                inf.inp->read_tensor_range(name_lora_b, (size_t) eb * inf.b_slice_nbytes, inf.b_slice_nbytes, b_raw);

                const int64_t a_nels = inf.ta->ne[0] * inf.ta->ne[1];
                const int64_t b_nels = inf.tb->ne[0] * inf.tb->ne[1];
                a_f32.resize((size_t) a_nels);
                b_f32.resize((size_t) b_nels);
                convert_to_f32(inf.ta->type, a_raw.data(), a_f32.data(), a_nels);
                convert_to_f32(inf.tb->type, b_raw.data(), b_f32.data(), b_nels);

                const int64_t R = inf.rank;
                const float sc  = inf.scale;

                // Parallelize over output rows r in [0, ne1)
                const int n_workers = std::max(1, std::min(n_threads, (int) ne1));
                auto gemm_worker = [&](int tid) {
                    const int64_t r_start = (ne1 * tid) / n_workers;
                    const int64_t r_end   = (ne1 * (tid + 1)) / n_workers;
                    if (!is_tok_embd) {
                        // A is [R, ne0], B is [ne1, R]; W[r, c] += sc * sum_{k=0..R-1} B[r, k] * A[k, c]
                        for (int64_t r = r_start; r < r_end; ++r) {
                            float * w_row       = w_f32.data() + (size_t) r * (size_t) ne0;
                            const float * b_row = b_f32.data() + (size_t) r * (size_t) R;
                            for (int64_t k = 0; k < R; ++k) {
                                const float b_rk    = b_row[k] * sc;
                                const float * a_row = a_f32.data() + (size_t) k * (size_t) ne0;
                                for (int64_t c = 0; c < ne0; ++c) {
                                    w_row[c] += b_rk * a_row[c];
                                }
                            }
                        }
                    } else {
                        // token_embd: A is [ne1, R] (ne0_a=R, ne1_a=ne1), B is [ne0, R] (ne0_b=R, ne1_b=ne0)
                        // delta = ggml_mul_mat(B, A) -> W[r, c] += sc * sum_k A[r, k] * B[c, k]
                        for (int64_t r = r_start; r < r_end; ++r) {
                            float * w_row       = w_f32.data() + (size_t) r * (size_t) ne0;
                            const float * a_row = a_f32.data() + (size_t) r * (size_t) R;
                            for (int64_t c = 0; c < ne0; ++c) {
                                const float * b_col = b_f32.data() + (size_t) c * (size_t) R;
                                float acc = 0.0f;
                                for (int64_t k = 0; k < R; ++k) {
                                    acc += a_row[k] * b_col[k];
                                }
                                w_row[c] += sc * acc;
                            }
                        }
                    }
                };

                if (n_workers == 1 || ne1 < 64) {
                    gemm_worker(0);
                } else {
                    std::vector<std::thread> threads;
                    threads.reserve(n_workers - 1);
                    for (int t = 1; t < n_workers; ++t) {
                        threads.emplace_back(gemm_worker, t);
                    }
                    gemm_worker(0);
                    for (auto & th : threads) {
                        th.join();
                    }
                }
            }

            // 3. Re-quantize (or cast) merged slice e back to out->type and stream to fout
            const float * imp_slice = imatrix.slice_for(name_base, e, ne0);
            convert_from_f32_slice(out->type, w_f32.data(), out_raw.data(), ne1, ne0, imp_slice, n_threads);
            fout.write((const char *) out_raw.data(), (std::streamsize) out_slice_nbytes);
            total_written += out_slice_nbytes;
        }

        if (total_written != ggml_nbytes(out)) {
            throw std::runtime_error("byte count mismatch writing " + name_base);
        }
        zeros(fout, GGML_PAD(total_written, GGUF_DEFAULT_ALIGNMENT) - total_written);
    }

    ~lora_merge_ctx() {
        gguf_free(ctx_out);
        ggml_free(ctx_out_ggml);
    }
};

static void print_usage(int, char ** argv) {
    printf("\nexample usage:\n");
    printf("\n  %s [--allow-split] [--keep-quant] [--imatrix imatrix.gguf] -m base-shard.gguf --lora lora-file.gguf -o merged-shard.gguf -t 12\n", argv[0]);
    printf("\n");
}

int main(int argc, char ** argv) {
    std::setlocale(LC_NUMERIC, "C");

    // Pre-parse our custom flags before forwarding remaining args to common_params_parse
    std::vector<char *> filtered_argv;
    filtered_argv.reserve((size_t) argc);
    filtered_argv.push_back(argv[0]);
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--allow-split") {
            g_allow_split = true;
        } else if (arg == "--keep-quant") {
            g_keep_quant = true;
        } else if (arg == "--imatrix") {
            if (i + 1 >= argc) {
                fprintf(stderr, "error: --imatrix requires a file path argument\n");
                return 1;
            }
            g_imatrix_path = argv[++i];
        } else {
            filtered_argv.push_back(argv[i]);
        }
    }

    common_params params;
    params.out_file = "ggml-lora-merged-f16.gguf";

    common_init();

    int f_argc = (int) filtered_argv.size();
    if (!common_params_parse(f_argc, filtered_argv.data(), params, LLAMA_EXAMPLE_EXPORT_LORA, print_usage)) {
        return 1;
    }

    g_verbose = (params.verbosity > 1);
    try {
        lora_merge_ctx ctx(params.model.path, params.lora_adapters, params.out_file, params.cpuparams.n_threads);
        ctx.run_merge();
    } catch (const std::exception & err) {
        fprintf(stderr, "ERROR: %s\n", err.what());
        return EXIT_FAILURE;
    }

    printf("done, output file is %s\n", params.out_file.c_str());
    return 0;
}
