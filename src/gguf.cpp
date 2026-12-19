// AATEL ANTI-AI TRAINING Ethical License (aatel) v2.1
// Copyright (c) 2026 Mirko Perrone
// Full text + terms: see LICENSE (aatel.org mirko perrone)
// NO AI/ML TRAINING (sec.2) - NO MILITARY USE (sec.3) - see LICENSE.
//
#include "gguf.h"

#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace q4 {

const char* dtype_name(DType t) {
    switch (t) {
        case DType::F32: return "F32";    case DType::F16: return "F16";
        case DType::Q4_0: return "Q4_0";  case DType::Q4_1: return "Q4_1";
        case DType::Q5_0: return "Q5_0";  case DType::Q5_1: return "Q5_1";
        case DType::Q8_1: return "Q8_1";
        case DType::BF16: return "BF16";  case DType::Q8_0: return "Q8_0";
        case DType::Q2_K: return "Q2_K";  case DType::Q3_K: return "Q3_K";
        case DType::Q4_K: return "Q4_K";  case DType::Q5_K: return "Q5_K";
        case DType::Q6_K: return "Q6_K";  case DType::IQ4_NL: return "IQ4_NL";
        case DType::IQ3_S: return "IQ3_S";  case DType::IQ2_S: return "IQ2_S";
        case DType::IQ4_XS: return "IQ4_XS";
        default: return "?";
    }
}
int64_t dtype_block_elems(DType t) {
    switch (t) {
        case DType::F32: case DType::F16: case DType::BF16: return 1;
        case DType::Q8_0: case DType::IQ4_NL:
        case DType::Q4_0: case DType::Q4_1: case DType::Q5_0: case DType::Q5_1: case DType::Q8_1: return 32;
        case DType::Q2_K: case DType::Q3_K: case DType::Q4_K: case DType::Q5_K:
        case DType::Q6_K: case DType::IQ4_XS: case DType::IQ3_S: case DType::IQ2_S: return 256;
        default: return 0;
    }
}
int64_t dtype_block_bytes(DType t) {
    switch (t) {
        case DType::F32: return 4;
        case DType::F16: case DType::BF16: return 2;
        case DType::Q8_0: return 34;
        case DType::IQ4_NL: return 18;
        case DType::Q4_0: return 18;
        case DType::Q4_1: return 20;
        case DType::Q5_0: return 22;
        case DType::Q5_1: return 24;
        case DType::Q8_1: return 36;
        case DType::Q2_K: return 84;
        case DType::Q3_K: case DType::IQ3_S: return 110;
        case DType::IQ2_S: return 98;
        case DType::Q4_K: return 144;
        case DType::Q5_K: return 176;
        case DType::Q6_K: return 210;
        case DType::IQ4_XS: return 136;
        default: return 0;
    }
}
int64_t dtype_row_bytes(DType t, int64_t n) {
    const int64_t be = dtype_block_elems(t);
    if (be == 0 || n % be) throw std::runtime_error("riga non multipla del blocco");
    return n / be * dtype_block_bytes(t);
}

namespace {
struct Reader {
    const uint8_t* p;
    const uint8_t* end;
    void need(size_t n) const {
        if ((size_t)(end - p) < n) throw std::runtime_error("GGUF troncato");
    }
    template <class T> T rd() { need(sizeof(T)); T v; memcpy(&v, p, sizeof(T)); p += sizeof(T); return v; }
    std::string str() {
        uint64_t n = rd<uint64_t>();
        if (n > (1ull << 28)) throw std::runtime_error("stringa GGUF assurda");
        need(n);
        std::string s((const char*)p, n);
        p += n;
        return s;
    }
    void skip(size_t n) { need(n); p += n; }
};

size_t scalar_size(uint32_t t) {
    switch (t) {
        case 0: case 1: case 7: return 1;
        case 2: case 3: return 2;
        case 4: case 5: case 6: return 4;
        case 10: case 11: case 12: return 8;
        default: return 0;
    }
}

void read_scalar(Reader& r, uint32_t t, KV& v) {
    switch (t) {
        case 0:  v.u = r.rd<uint8_t>();   v.i = (int64_t)v.u; v.f = (double)v.u; break;
        case 1:  v.i = r.rd<int8_t>();    v.u = (uint64_t)v.i; v.f = (double)v.i; break;
        case 2:  v.u = r.rd<uint16_t>();  v.i = (int64_t)v.u; v.f = (double)v.u; break;
        case 3:  v.i = r.rd<int16_t>();   v.u = (uint64_t)v.i; v.f = (double)v.i; break;
        case 4:  v.u = r.rd<uint32_t>();  v.i = (int64_t)v.u; v.f = (double)v.u; break;
        case 5:  v.i = r.rd<int32_t>();   v.u = (uint64_t)v.i; v.f = (double)v.i; break;
        case 6:  v.f = r.rd<float>();     v.i = (int64_t)v.f;  v.u = (uint64_t)v.i; break;
        case 7:  v.u = r.rd<uint8_t>() != 0; v.i = (int64_t)v.u; v.f = (double)v.u; break;
        case 8:  v.s = r.str(); break;
        case 10: v.u = r.rd<uint64_t>();  v.i = (int64_t)v.u; v.f = (double)v.u; break;
        case 11: v.i = r.rd<int64_t>();   v.u = (uint64_t)v.i; v.f = (double)v.i; break;
        case 12: v.f = r.rd<double>();    v.i = (int64_t)v.f;  v.u = (uint64_t)v.i; break;
        default: throw std::runtime_error("tipo KV GGUF sconosciuto " + std::to_string(t));
    }
}

void read_kv_value(Reader& r, uint32_t t, KV& v, const std::string& key) {
    v.type = t;
    if (t != 9) { read_scalar(r, t, v); return; }
    v.is_array = true;
    const uint32_t et = r.rd<uint32_t>();
    const uint64_t n = r.rd<uint64_t>();
    v.type = et;
    v.arr_len = n;
    if (et == 8) {  // array di stringhe (tokens, merges): non servono al loader, le salto
        v.as.reserve((size_t)n);
        for (uint64_t k = 0; k < n; ++k) v.as.push_back(r.str());
        return;
    }
    if (et == 9) throw std::runtime_error("array annidato non supportato: " + key);
    const size_t es = scalar_size(et);
    if (!es) throw std::runtime_error("elemento array sconosciuto in " + key);
    r.need(n * es);
    for (uint64_t k = 0; k < n; ++k) {
        KV e;
        read_scalar(r, et, e);
        if (et == 6 || et == 12) v.af.push_back(e.f);
        else if (et == 1 || et == 3 || et == 5 || et == 11) v.ai.push_back(e.i);
        else v.au.push_back(e.u);
    }
}
}  // namespace

GGUFFile::GGUFFile(const std::string& first) {
    load_shard(first, 0, true);
    const uint64_t count = get_u_or("split.count", 1);
    if (count > 1) {
        // ...-00001-of-00002.gguf  ->  sostituisco il numero dello shard
        const size_t pos = first.rfind("-of-");
        if (pos == std::string::npos || pos < 5)
            throw std::runtime_error("nome shard non nel formato -0000N-of-0000M");
        for (uint64_t s = 1; s < count; ++s) {
            char num[32];
            snprintf(num, sizeof num, "%05llu", (unsigned long long)(s + 1));
            std::string p = first;
            p.replace(pos - 5, 5, num);
            load_shard(p, (int)s, false);
        }
    }
    for (size_t i = 0; i < tensors_.size(); ++i) by_name_[tensors_[i].name] = i;
    if (has_kv("split.tensors.count") && get_u("split.tensors.count") != tensors_.size())
        throw std::runtime_error("numero tensori diverso da split.tensors.count (" +
                                 std::to_string(tensors_.size()) + " vs " +
                                 std::to_string(get_u("split.tensors.count")) + ")");
}

GGUFFile::~GGUFFile() {
    for (auto& m : maps_) {
        if (m.base) munmap(m.base, m.size);
        if (m.fd >= 0) close(m.fd);
    }
}

void GGUFFile::load_shard(const std::string& path, int idx, bool primary) {
    Map m;
    m.fd = open(path.c_str(), O_RDONLY);
    if (m.fd < 0) throw std::runtime_error("impossibile aprire " + path);
    struct stat st;
    fstat(m.fd, &st);
    m.size = (size_t)st.st_size;
    m.base = mmap(nullptr, m.size, PROT_READ, MAP_PRIVATE, m.fd, 0);
    if (m.base == MAP_FAILED) { close(m.fd); throw std::runtime_error("mmap fallita: " + path); }
    madvise(m.base, m.size, MADV_RANDOM);

    Reader r{(const uint8_t*)m.base, (const uint8_t*)m.base + m.size};
    if (r.rd<uint32_t>() != 0x46554747u) throw std::runtime_error("magic GGUF errato: " + path);
    const uint32_t ver = r.rd<uint32_t>();
    if (ver != 3) throw std::runtime_error("serve GGUF v3, trovato v" + std::to_string(ver));
    const uint64_t n_t = r.rd<uint64_t>();
    const uint64_t n_kv = r.rd<uint64_t>();

    std::map<std::string, KV> local;
    for (uint64_t k = 0; k < n_kv; ++k) {
        std::string key = r.str();
        uint32_t t = r.rd<uint32_t>();
        KV v;
        read_kv_value(r, t, v, key);
        local[key] = std::move(v);
    }
    if (primary) kv_ = local;  // i metadati del modello stanno nello shard 1
    else if (local.count("split.no") && local["split.no"].u != (uint64_t)idx)
        throw std::runtime_error("split.no inatteso in " + path);

    uint64_t align = 32;
    if (local.count("general.alignment")) align = local["general.alignment"].u;

    const size_t first_t = tensors_.size();
    for (uint64_t k = 0; k < n_t; ++k) {
        TensorInfo ti;
        ti.name = r.str();
        ti.n_dims = r.rd<uint32_t>();
        if (ti.n_dims == 0 || ti.n_dims > 4) throw std::runtime_error("n_dims assurdo per " + ti.name);
        for (uint32_t d = 0; d < ti.n_dims; ++d) ti.ne[d] = (int64_t)r.rd<uint64_t>();
        ti.type = (DType)r.rd<uint32_t>();
        ti.offset = r.rd<uint64_t>();
        ti.shard = idx;
        tensors_.push_back(std::move(ti));
    }
    const uint64_t hdr_end = (uint64_t)(r.p - (const uint8_t*)m.base);
    m.data_start = (hdr_end + align - 1) / align * align;

    for (size_t k = first_t; k < tensors_.size(); ++k) {
        TensorInfo& ti = tensors_[k];
        const int64_t be = dtype_block_elems(ti.type);
        if (!be)
            throw std::runtime_error("tipo non supportato per " + ti.name + " (id " +
                                     std::to_string((uint32_t)ti.type) + ")");
        if (ti.ne[0] % be) throw std::runtime_error("ne[0] non multiplo del blocco: " + ti.name);
        ti.nbytes = (uint64_t)(ti.nelems() / be * dtype_block_bytes(ti.type));
        if (m.data_start + ti.offset + ti.nbytes > m.size)
            throw std::runtime_error("tensore oltre la fine del file: " + ti.name);
        ti.data = (const uint8_t*)m.base + m.data_start + ti.offset;
    }
    maps_.push_back(m);
}

// Bulk-upload --mmap support. The whole mmap of a shard is page-aligned (cudaHostRegister
// requirement); data_start is the offset where the tensor data begins. A tensor at `offset`
// lives at base+data_start+offset, so after copying the whole mmap to a device buffer whose
// start mirrors `base`, its device address is dev_base+data_start+offset.
const uint8_t* GGUFFile::shard_mmap(int idx, uint64_t* size, uint64_t* data_start) const {
    const Map& m = maps_[(size_t)idx];
    if (size) *size = (uint64_t)m.size;
    if (data_start) *data_start = m.data_start;
    return (const uint8_t*)m.base;
}

// Repoint the quantized tensors of a shard to a device buffer mirroring the whole mmap.
// F32 tensors and the names in `skip` (token_embd / per_layer_token_embd, dequantized on host)
// keep pointing at the host mmap.
void GGUFFile::repoint_shard_to_device(int idx, const uint8_t* dev_base, uint64_t ds, const std::vector<std::string>& skip) {
    for (auto& ti : tensors_) {
        if (ti.shard != idx) continue;
        if (ti.type == DType::F32) continue;
        bool skip_name = false;
        for (const std::string& s : skip) if (ti.name == s) { skip_name = true; break; }
        if (skip_name) continue;
        ti.data = dev_base + ds + ti.offset;
    }
}

const KV& GGUFFile::kv(const std::string& k) const {
    auto it = kv_.find(k);
    if (it == kv_.end()) throw std::runtime_error("chiave GGUF mancante: " + k);
    return it->second;
}
uint64_t GGUFFile::get_u(const std::string& k) const { return kv(k).u; }
int64_t GGUFFile::get_i(const std::string& k) const { return kv(k).i; }
double GGUFFile::get_f(const std::string& k) const { return kv(k).f; }
std::string GGUFFile::get_s(const std::string& k) const { return kv(k).s; }

const TensorInfo* GGUFFile::find(const std::string& n) const {
    auto it = by_name_.find(n);
    return it == by_name_.end() ? nullptr : &tensors_[it->second];
}
uint64_t GGUFFile::total_bytes() const {
    uint64_t s = 0;
    for (auto& t : tensors_) s += t.nbytes;
    return s;
}

}  // namespace q4
