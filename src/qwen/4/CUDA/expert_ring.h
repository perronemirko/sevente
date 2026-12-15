// AATEL ANTI-AI TRAINING Ethical License (aatel) v2.1
// Copyright (c) 2026 Mirko Perrone
// Full text + terms: see LICENSE (aatel.org mirko perrone)
// NO AI/ML TRAINING (sec.2) - NO MILITARY USE (sec.3) - see LICENSE.
//
// expert_ring.h - Expert streaming ring buffer per prefill batch.
// Gestisce expert non resident in VRAM: DMA pinned RAM -> device slot.
// Port da Strata (ring 384-1024 slot, byte budget).
#pragma once
#include <atomic>
#include <vector>
#include <cstdint>
#include <algorithm>
#include <cstring>

// Forward declarations per evitare conflitti con cuda_emu.h nel build emulator.
// Le definizioni complete sono in cuda_runtime.h (incluso dai file .cu).
#ifdef Q4_CUDA_EMU
// Mock CUDA types e API per emulatore CPU
typedef int cudaError_t;
typedef void* cudaEvent_t;
typedef void* cudaStream_t;
#define cudaSuccess 0
#define cudaHostAllocDefault 0
#define cudaEventBlockingSync 0
#define cudaMemcpyHostToDevice 0
inline cudaError_t cudaHostAlloc(uint8_t** ptr, size_t size, unsigned) { *ptr = (uint8_t*)malloc(size); return cudaSuccess; }
inline cudaError_t cudaMalloc(uint8_t** ptr, size_t size) { *ptr = (uint8_t*)malloc(size); return cudaSuccess; }
inline cudaError_t cudaEventCreateWithFlags(cudaEvent_t* e, unsigned) { *e = (void*)1; return cudaSuccess; }
inline cudaError_t cudaEventSynchronize(cudaEvent_t) { return cudaSuccess; }
inline cudaError_t cudaEventRecord(cudaEvent_t, cudaStream_t) { return cudaSuccess; }
inline cudaError_t cudaEventDestroy(cudaEvent_t) { return cudaSuccess; }
inline cudaError_t cudaFreeHost(void* p) { free(p); return cudaSuccess; }
inline cudaError_t cudaFree(void* p) { free(p); return cudaSuccess; }
inline cudaError_t cudaMemcpy(void* d, const void* s, size_t n, int) { memcpy(d, s, n); return cudaSuccess; }
inline cudaError_t cudaMemcpyAsync(void* d, const void* s, size_t n, int, cudaStream_t) { memcpy(d, s, n); return cudaSuccess; }
inline cudaError_t cudaMemGetInfo(size_t* f, size_t* t) { *f = *t = (size_t)64 << 30; return cudaSuccess; }
#else
#include <cuda_runtime.h>
#endif

namespace q4 {

// Ring buffer per expert streaming.
// Slot: host pinned RAM (source) + device VRAM (destination).
// Expert non resident: stream_expert() copia da host a device.
struct ExpertRing {
    // Configurazione
    int ring_slots = 0;           // numero slot (384 default, cap 1024)
    size_t slot_bytes = 0;        // byte per slot (expert_bytes del layer)
    uint64_t budget_bytes = 0;    // budget VRAM per ring (512MB default)
    
    // Host pinned RAM (DMA source)
    std::vector<uint8_t*> host_slots;  // [ring_slots] puntatori a host pinned
    
    // Device VRAM (DMA destination)
    std::vector<uint8_t*> dev_slots;   // [ring_slots] puntatori a VRAM
    
    // Ring state (atomic per thread-safe)
    std::atomic<int> head{0};          // prossimo slot da riempire
    std::atomic<int> tail{0};          // prossimo slot da liberare
    
    // CUDA events per sincronizzazione
    std::vector<cudaEvent_t> events;   // [ring_slots] event per slot
    
    // Expert mapping: [ring_slots] expert ID in questo slot
    std::vector<int> expert_id;
    
    // Layer mapping: [ring_slots] layer ID (per multi-layer)
    std::vector<int> layer_id;
    
    // Frequency tracking per LRU eviction: [ring_slots] contatore accessi
    std::vector<uint32_t> access_count;
    
    // Expert -> slot mapping (per lookup veloce): [n_experts * n_layers] slot index, -1 se non in ring
    std::vector<int> expert_slot_map;
    int n_experts = 0;
    int n_layers = 0;
    
    // Inizializza ring.
    // slots: numero slot (0 = auto da budget)
    // bytes: byte per slot (expert_bytes del layer)
    // budget: budget VRAM in bytes (default 512MB)
    // n_experts: numero esperti per layer (per mapping expert->slot)
    // n_layers: numero layer (per mapping expert->slot)
    bool init(int slots, size_t bytes, uint64_t budget = 512ULL << 20, int n_experts_ = 0, int n_layers_ = 0) {
        slot_bytes = bytes;
        budget_bytes = budget;
        n_experts = n_experts_;
        n_layers = n_layers_;

        // VRAM check: lo ring allocate 'ring_slots' device slot di 'budget' byte.
        // Querye realmente free VRAM and clamppa lo budget, less headroom for
        // KV cache, CUDA graph e scratch. Without quest OOM crash cudaMalloc.
        {
            const uint64_t headroom_mb = 256ULL;
            size_t vram_free = 0, vram_total = 0;
            cudaError_t verr = cudaMemGetInfo(&vram_free, &vram_total);
            if (verr == cudaSuccess && vram_free > 0) {
                uint64_t headroom = headroom_mb << 20;
                uint64_t usable = (vram_free > headroom) ? (uint64_t)(vram_free - headroom) : 0;
                if (budget > usable) {
                    budget = usable;
                    budget_bytes = budget;
                    fprintf(stderr,
                        "[ring] VRAM check: free=%llu MB, clamp budget a %llu MB "
                        "(headroom %llu MB, total %llu MB)\n",
                        (unsigned long long)(vram_free >> 20),
                        (unsigned long long)(budget >> 20),
                        (unsigned long long)headroom_mb,
                        (unsigned long long)(vram_total >> 20));
                }
            }
        }
        
        // Auto slots da budget se slots == 0
        if (slots <= 0) {
            slots = (int)(budget / bytes);
            slots = std::min(slots, 1024);  // cap a 1024 (Strata max)
            slots = std::max(slots, 16);    // floor a 16
        } else {
            // Se slots è specificato esplicitamente, respecta comunque il budget
            // per evitare OOM: limita slots al budget disponibile
            int max_slots_by_budget = (int)(budget / bytes);
            if (slots > max_slots_by_budget) {
                slots = max_slots_by_budget;
            }
        }
        ring_slots = slots;
        
        host_slots.resize(ring_slots, nullptr);
        dev_slots.resize(ring_slots, nullptr);
        events.resize(ring_slots, nullptr);
        expert_id.resize(ring_slots, -1);
        layer_id.resize(ring_slots, -1);
        access_count.resize(ring_slots, 0);
        
        // Expert -> slot mapping: [n_experts * n_layers] slot index, -1 se non in ring
        if (n_experts > 0 && n_layers > 0) {
            expert_slot_map.assign(n_experts * n_layers, -1);
        }
        
        // Alloca host pinned RAM + device VRAM + events (graceful degradation:
        // if allocation fails at slot i, keep the i slots that succeeded).
        int allocated = 0;
        for (int i = 0; i < ring_slots; ++i) {
            // Host pinned RAM (cudaHostAlloc con cudaHostAllocDefault)
            cudaError_t err = cudaHostAlloc(&host_slots[i], bytes, cudaHostAllocDefault);
            if (err != cudaSuccess) {
                host_slots[i] = nullptr;
                break;
            }
            
            // Device VRAM
            err = cudaMalloc(&dev_slots[i], bytes);
            if (err != cudaSuccess) {
                cudaFreeHost(host_slots[i]);
                host_slots[i] = nullptr;
                break;
            }
            
            // Event per sincronizzazione (blocking sync)
            err = cudaEventCreateWithFlags(&events[i], cudaEventBlockingSync);
            if (err != cudaSuccess) {
                cudaFree(dev_slots[i]);
                dev_slots[i] = nullptr;
                cudaFreeHost(host_slots[i]);
                host_slots[i] = nullptr;
                break;
            }
            
            allocated = i + 1;
        }
        
        if (allocated < 16) {
            // Too few slots: cleanup and fail
            cleanup();
            return false;
        }
        
        if (allocated < ring_slots) {
            // Trim to allocated count
            ring_slots = allocated;
            host_slots.resize(ring_slots);
            dev_slots.resize(ring_slots);
            events.resize(ring_slots);
            expert_id.resize(ring_slots, -1);
            layer_id.resize(ring_slots, -1);
            access_count.resize(ring_slots, 0);
            fprintf(stderr, "[ring] degraded: only %d slot allocated (requested %d)\n",
                    ring_slots, (int)(budget_bytes / bytes));
        }
        
        return true;
    }
    
    // Ottieni slot per expert (lo streamma se non presente).
    // eid: expert ID
    // lid: layer ID
    // data: puntatore a dati expert in host (GGUF tensor data)
    // stream: CUDA stream
    // Ritorna: slot usato, o -1 se ring pieno e non può essere liberato
    int get_or_stream(int eid, int lid, const uint8_t* data, cudaStream_t stream) {
        // Check se expert già in ring
        int slot = find_expert(eid, lid);
        if (slot >= 0) {
            // Aggiorna contatore accessi
            access_count[slot]++;
            return slot;
        }
        
        // Expert non in ring: streamma
        slot = stream_expert(eid, lid, data, stream);
        if (slot >= 0) {
            // Aggiorna mapping
            if (n_experts > 0 && n_layers > 0 && eid >= 0 && eid < n_experts && lid >= 0 && lid < n_layers) {
                int old_slot = expert_slot_map[eid * n_layers + lid];
                if (old_slot >= 0) {
                    // Expert era in un altro slot: decrementa contatore vecchio slot
                    access_count[old_slot] = std::max(0u, access_count[old_slot] - 1);
                }
                expert_slot_map[eid * n_layers + lid] = slot;
            }
            access_count[slot] = 1;
        }
        return slot;
    }
    
    // Aggiorna contatore accessi (chiamato quando expert viene usato)
    void update_access(int slot) {
        if (slot >= 0 && slot < ring_slots) {
            access_count[slot]++;
        }
    }
    
    // Trova slot con minor accesso (LRU eviction)
    int find_lru_slot() const {
        int min_slot = -1;
        uint32_t min_count = UINT32_MAX;
        for (int i = 0; i < ring_slots; ++i) {
            if (expert_id[i] == -1) continue;  // slot libero
            if (access_count[i] < min_count) {
                min_count = access_count[i];
                min_slot = i;
            }
        }
        return min_slot;
    }
    
    // Libera risorse.
    void cleanup() {
        for (int i = 0; i < ring_slots; ++i) {
            if (host_slots[i]) {
                cudaFreeHost(host_slots[i]);
                host_slots[i] = nullptr;
            }
            if (dev_slots[i]) {
                cudaFree(dev_slots[i]);
                dev_slots[i] = nullptr;
            }
            if (events[i]) {
                cudaEventDestroy(events[i]);
                events[i] = nullptr;
            }
        }
        host_slots.clear();
        dev_slots.clear();
        events.clear();
        expert_id.clear();
        layer_id.clear();
        access_count.clear();
        expert_slot_map.clear();
        ring_slots = 0;
        n_experts = 0;
        n_layers = 0;
    }
    
    ~ExpertRing() {
        cleanup();
    }
    
    // Stream expert da host pinned a device slot.
    // eid: expert ID
    // lid: layer ID
    // data: puntatore a dati expert in host (GGUF tensor data)
    // stream: CUDA stream
    // Ritorna: slot usato, o -1 se ring pieno
    int stream_expert(int eid, int lid, const uint8_t* data, cudaStream_t stream) {
        int h = head.load(std::memory_order_acquire);
        int t = tail.load(std::memory_order_acquire);
        
        // Ring pieno: attendi che tail si liberi
        if ((h + 1) % ring_slots == t) {
            // Attendi event dello slot in tail
            cudaEventSynchronize(events[t]);
            // Ricarica tail
            t = tail.load(std::memory_order_acquire);
        }
        
        // Copia expert da host (GGUF data) a host pinned slot
        cudaMemcpy(host_slots[h], data, slot_bytes, cudaMemcpyHostToDevice);
        
        // DMA async da host pinned a device slot
        cudaMemcpyAsync(dev_slots[h], host_slots[h], slot_bytes, cudaMemcpyHostToDevice, stream);
        
        // Record event
        cudaEventRecord(events[h], stream);
        
        // Aggiorna mapping
        expert_id[h] = eid;
        layer_id[h] = lid;
        
        // Avanza head
        head.store((h + 1) % ring_slots, std::memory_order_release);
        
        return h;
    }
    
    // Attendi che expert in slot sia pronto su device.
    void wait_expert(int slot) {
        if (slot >= 0 && slot < ring_slots) {
            cudaEventSynchronize(events[slot]);
        }
    }
    
    // Libera slot (chiamare dopo uso expert).
    void release_slot(int slot) {
        if (slot >= 0 && slot < ring_slots) {
            expert_id[slot] = -1;
            layer_id[slot] = -1;
            // Avanza tail
            int t = tail.load(std::memory_order_acquire);
            if (t == slot) {
                tail.store((t + 1) % ring_slots, std::memory_order_release);
            }
        }
    }
    
    // Check se expert è nel ring.
    // Ritorna: slot se trovato, -1 se non trovato
    int find_expert(int eid, int lid) const {
        for (int i = 0; i < ring_slots; ++i) {
            if (expert_id[i] == eid && layer_id[i] == lid) {
                return i;
            }
        }
        return -1;
    }
    
    // Statistiche ring.
    struct Stats {
        int used_slots;      // slot usati
        int free_slots;      // slot liberi
        double utilization;  // % utilizzo
    };
    
    Stats stats() const {
        int h = head.load(std::memory_order_acquire);
        int t = tail.load(std::memory_order_acquire);
        int used = (h - t + ring_slots) % ring_slots;
        Stats s;
        s.used_slots = used;
        s.free_slots = ring_slots - used;
        s.utilization = 100.0 * used / ring_slots;
        return s;
    }
};

// Helper: calcola ring slots da budget e expert bytes.
inline int calc_ring_slots(uint64_t budget_bytes, size_t expert_bytes) {
    if (expert_bytes == 0) return 0;
    int slots = (int)(budget_bytes / expert_bytes);
    slots = std::min(slots, 1024);  // cap a 1024
    slots = std::max(slots, 16);    // floor a 16
    return slots;
}

}  // namespace q4