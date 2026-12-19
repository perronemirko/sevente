// AATEL ANTI-AI TRAINING Ethical License (aatel) v2.1
// Copyright (c) 2026 Mirko Perrone
// Full text + terms: see LICENSE (aatel.org mirko perrone)
// NO AI/ML TRAINING (sec.2) - NO MILITARY USE (sec.3) - see LICENSE.
//
// gguf.h - parser GGUF v3 multi-shard con mmap (solo lettura).
#pragma once
#include <cstdint>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

namespace q4 {

// Tipi ggml usati da questo modello (id = quelli del formato GGUF).
enum class DType : uint32_t {
    F32 = 0, F16 = 1, Q4_0 = 2, Q4_1 = 3, Q5_0 = 6, Q5_1 = 7, Q8_0 = 8, Q8_1 = 9,
    Q2_K = 10, Q3_K = 11, Q4_K = 12, Q5_K = 13, Q6_K = 14,
    IQ4_NL = 20, IQ3_S = 21, IQ2_S = 22, IQ4_XS = 23, BF16 = 30,
    UNKNOWN = 0xFFFFFFFFu
};
const char* dtype_name(DType t);
int64_t dtype_block_elems(DType t);   // elementi per blocco
int64_t dtype_block_bytes(DType t);   // byte per blocco
int64_t dtype_row_bytes(DType t, int64_t n);  // byte di una riga di n elementi

struct TensorInfo {
    std::string name;
    uint32_t n_dims = 0;
    int64_t ne[4] = {1, 1, 1, 1};     // ne[0] = dimensione contigua
    DType type = DType::UNKNOWN;
    uint64_t offset = 0;              // relativo all'inizio dei dati dello shard
    uint64_t nbytes = 0;
    const uint8_t* data = nullptr;    // puntatore nel mmap
    int shard = 0;
    int64_t nelems() const { return ne[0] * ne[1] * ne[2] * ne[3]; }
};

// Valore di un KV: scalari, stringhe, array di numeri (array di stringhe: solo la lunghezza).
struct KV {
    uint32_t type = 0;                // tipo GGUF del valore (o dell'elemento se array)
    bool is_array = false;
    uint64_t u = 0;
    int64_t  i = 0;
    double   f = 0;
    std::string s;
    std::vector<uint64_t> au;         // array di interi senza segno / bool
    std::vector<int64_t>  ai;         // array di interi con segno
    std::vector<double>   af;         // array di float
    std::vector<std::string> as;      // array di stringhe (tokenizer.ggml.tokens / merges)
    uint64_t arr_len = 0;
};

class GGUFFile {
public:
    // first_shard = primo shard (es. ...-00001-of-00002.gguf). Gli altri si deducono da split.count.
    explicit GGUFFile(const std::string& first_shard);
    ~GGUFFile();
    GGUFFile(const GGUFFile&) = delete;
    GGUFFile& operator=(const GGUFFile&) = delete;

    bool has_kv(const std::string& k) const { return kv_.count(k) != 0; }
    const KV& kv(const std::string& k) const;
    uint64_t    get_u(const std::string& k) const;
    int64_t     get_i(const std::string& k) const;
    double      get_f(const std::string& k) const;
    std::string get_s(const std::string& k) const;
    uint64_t    get_u_or(const std::string& k, uint64_t d) const { return has_kv(k) ? get_u(k) : d; }

    const TensorInfo* find(const std::string& name) const;
    const std::vector<TensorInfo>& tensors() const { return tensors_; }
    int n_shards() const { return (int)maps_.size(); }
    uint64_t total_bytes() const;

    // Bulk-upload --mmap: expose the raw mmap of a shard (page-aligned base + size) so the
    // GPU forward can cudaHostRegister the whole file and cudaMemcpyAsync it in ONE transfer,
    // then repoint the quantized tensors' data to the device buffer. F32 tensors and the names in
    // `skip` (token_embd / per_layer_token_embd, read on host by dequant) are left pointing at host.
    const uint8_t* shard_mmap(int idx, uint64_t* size, uint64_t* data_start) const;
    void repoint_shard_to_device(int idx, const uint8_t* dev_base, uint64_t data_start, const std::vector<std::string>& skip);

private:
    struct Map { void* base = nullptr; size_t size = 0; int fd = -1; uint64_t data_start = 0; };
    void load_shard(const std::string& path, int idx, bool primary);
    std::vector<Map> maps_;
    std::map<std::string, KV> kv_;
    std::vector<TensorInfo> tensors_;
    std::map<std::string, size_t> by_name_;
};

}  // namespace q4
