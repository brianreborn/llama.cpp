#include "sm11_iface.h"
#include "sm11_align.h"
#include "sm11_internal.h"
#include "sm11_nvso.h"

#include "ggml-impl.h"
#include "ggml-backend-impl.h"
#define GGML_COMMON_DECL_CPP
#include "ggml-common.h"

#include <algorithm>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <strings.h>
#include <fcntl.h>
#include <time.h>
#include <unistd.h>
#include <vector>

#if defined(__FreeBSD__)
#include <sys/mman.h>
#endif

namespace {

double now_ms() {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double) ts.tv_sec * 1000.0 + (double) ts.tv_nsec * 1e-6;
}

bool env_bool(const char * name, bool def) {
    const char * v = getenv(name);
    if (!v || !*v) return def;
    return strcmp(v, "0") != 0 && strcasecmp(v, "false") != 0 &&
           strcasecmp(v, "no") != 0 && strcasecmp(v, "off") != 0;
}

int env_int(const char * name, int def) {
    const char * v = getenv(name);
    if (!v || !*v) return def;
    char * end = nullptr;
    long x = strtol(v, &end, 10);
    if (end == v) return def;
    return (int) x;
}

} // namespace


struct sm11_hvvram_state {
    sm11_cuda_api *         cu = nullptr;
    unsigned long long      arena = 0;
    unsigned long long      ahead = 0;
    unsigned long long      accum = 0;
    unsigned long long      scratch_f32 = 0;
    size_t                  arena_bytes = 0;
    size_t                  ahead_bytes = 0;
    size_t                  scratch_bytes = 0;
    uintptr_t               ahead_host = 0;
    size_t                  ahead_nbytes = 0;
    bool                    enable = true;
    bool                    prefetch = true;
    bool                    timing_pad = false;
    int                     timing_pad_us = 0;
    bool                    stats = false;
    bool                    predict_pin = false;
    int                     predict_spans = 4;

    uint64_t blocks_staged = 0;
    uint64_t bytes_staged  = 0;
    uint64_t prefetch_ops  = 0;
    uint64_t resident_hits = 0;
    uint64_t ahead_ops     = 0;
    uint64_t ahead_hits    = 0;
    uint64_t predict_holds = 0;
    uint64_t predict_reuses = 0;
    double   stall_ms      = 0;

    struct resident_span {
        uintptr_t host = 0;
        size_t nbytes = 0;
        unsigned long long gpu = 0;
    };
    std::vector<resident_span> resident;
    size_t cache_budget = 0;
    size_t cache_used = 0;

    struct predict_hold {
        uintptr_t host = 0;
        size_t nbytes = 0;
        int tile_id = 0;
    };
    std::vector<predict_hold> holds;

    ~sm11_hvvram_state() {
        for (predict_hold & h : holds) {
            if (h.tile_id > 0) sm11_nvso_tile_unpin((uint32_t) h.tile_id);
        }
        holds.clear();
        if (stats) {
            fprintf(stderr,
                    "ggml-sm11 pager: blocks_staged=%llu bytes_staged=%llu prefetch_ops=%llu "
                    "resident_hits=%llu cache_used=%zu stall_ms=%.2f ahead_ops=%llu ahead_hits=%llu "
                    "predict_holds=%llu predict_reuses=%llu\n",
                    (unsigned long long) blocks_staged, (unsigned long long) bytes_staged,
                    (unsigned long long) prefetch_ops, (unsigned long long) resident_hits,
                    cache_used, stall_ms,
                    (unsigned long long) ahead_ops, (unsigned long long) ahead_hits,
                    (unsigned long long) predict_holds, (unsigned long long) predict_reuses);
        }
        if (cu) {
            for (resident_span & s : resident) {
                if (s.gpu) cu->cuMemFree(s.gpu);
            }
            resident.clear();
            if (scratch_f32) cu->cuMemFree(scratch_f32);
            if (accum) cu->cuMemFree(accum);
            if (ahead) cu->cuMemFree(ahead);
            if (arena) cu->cuMemFree(arena);
        }
    }
};

sm11_hvvram_state * sm11_hvvram_create(sm11_cuda_api * cu) {
    if (!cu || !cu->cuMemAlloc) return nullptr;
    auto * p = new sm11_hvvram_state();
    p->cu = cu;
    p->enable   = env_bool("SM11_HVVVRAM", true);
    p->prefetch = env_bool("SM11_PAGER_PREFETCH", true);
    p->timing_pad = env_bool("SM11_PAGER_TIMING_PAD", false);
    p->timing_pad_us = env_int("SM11_PAGER_TIMING_PAD_US", 0);
    p->stats = env_bool("SM11_PAGER_STATS", env_bool("GGML_SM11_PAGER_STATS", false));
    p->predict_pin = env_bool("SM11_PREDICT_PIN", false);
    p->predict_spans = env_int("SM11_PREDICT_SPANS", 4);
    if (p->predict_spans < 0) p->predict_spans = 0;
    if (p->predict_spans > 16) p->predict_spans = 16;

    p->scratch_bytes = sm11_dual_align_up(QK_K * sizeof(float));
    const int cache_mib = env_int("SM11_HVVVRAM_CACHE_MIB", 64);
    p->cache_budget = (size_t) std::max(0, cache_mib) * 1024u * 1024u;
    const int ahead_mib = env_int("SM11_STREAM_AHEAD_MIB", 16);
    if (ahead_mib > 0) {
        p->ahead_bytes = sm11_dual_align_up((size_t) ahead_mib * 1024u * 1024u);
    }

    const char * arena_env = getenv("SM11_ARENA_MIB");
    const bool arena_explicit = arena_env && *arena_env;
    const bool from_free = env_bool("SM11_ARENA_FROM_FREE", false) && !arena_explicit;
    int arena_mib = env_int("SM11_ARENA_MIB", 192);
    if (arena_mib < 1) arena_mib = 1;
    p->arena_bytes = sm11_dual_align_up((size_t) arena_mib * 1024u * 1024u);

    if (!p->enable) return p;

    auto alloc_ahead_and_scratch = [&]() -> bool {
        // One predicted MUL_MAT weight. LFM3 FFN tensors are ~10.3 MiB; 16 MiB covers them.
        // Alloc failure leaves stream-ahead as host WILLNEED only.
        if (p->ahead_bytes > 0) {
            if (cu->cuMemAlloc(&p->ahead, p->ahead_bytes) != 0) {
                p->ahead = 0;
                p->ahead_bytes = 0;
            }
        }
        if (cu->cuMemAlloc(&p->accum, sizeof(float)) != 0 ||
            cu->cuMemAlloc(&p->scratch_f32, p->scratch_bytes) != 0) {
            fprintf(stderr, "ggml-sm11 pager: cuMemAlloc scratch failed\n");
            return false;
        }
        float z = 0.f;
        cu->cuMemcpyHtoD(p->accum, &z, sizeof(z));
        return true;
    };

    // The free-VRAM window is measured after the ahead slot and pager scratch,
    // and it still leaves the resident-cache budget plus SM11_VRAM_RESERVE_MIB.
    // An explicit SM11_ARENA_MIB wins. The sizer stays off unless requested.
    if (from_free) {
        if (!alloc_ahead_and_scratch()) {
            delete p;
            return nullptr;
        }
        size_t free_b = 0, total_b = 0;
        const int reserve_mib = std::max(0, env_int("SM11_VRAM_RESERVE_MIB", 16));
        const size_t reserve = (size_t) reserve_mib * 1024u * 1024u;
        size_t window = 0;
        if (cu->cuMemGetInfo && cu->cuMemGetInfo(&free_b, &total_b) == 0 && free_b > reserve) {
            const size_t avail = free_b - reserve;
            window = avail > p->cache_budget ? avail - p->cache_budget : avail;
        } else {
            // Query miss: G84 cannot take the 192 MiB library default.
            window = 32u * 1024u * 1024u;
        }
        const size_t align = sm11_dual_align();
        window = align ? (window / align) * align : window;
        if (window < align) {
            fprintf(stderr, "ggml-sm11 pager: free-VRAM window too small (free=%zu reserve=%zu cache=%zu)\n",
                    free_b, reserve, p->cache_budget);
            delete p;
            return nullptr;
        }
        p->arena_bytes = window;
        if (p->stats) {
            fprintf(stderr, "ggml-sm11 pager: arena %zu bytes from free VRAM %zu\n",
                    p->arena_bytes, free_b);
        }
    }

    if (cu->cuMemAlloc(&p->arena, p->arena_bytes) != 0) {
        fprintf(stderr, "ggml-sm11 pager: cuMemAlloc arena failed\n");
        delete p;
        return nullptr;
    }
    if (!from_free && !alloc_ahead_and_scratch()) {
        delete p;
        return nullptr;
    }
    return p;
}

void sm11_hvvram_destroy(sm11_hvvram_state * p) {
    delete p;
}

bool sm11_buffer_is_hvvram(const ggml_backend_buffer * buffer) {
    if (!buffer || !buffer->buft || !buffer->context) return false;
    const char * n = buffer->buft->iface.get_name ? buffer->buft->iface.get_name(buffer->buft) : nullptr;
    if (!n || strcmp(n, "SM11") != 0) return false;
    auto * bctx = static_cast<const sm11_buffer_ctx *>(buffer->context);
    return bctx->host_backed;
}

bool sm11_tensor_on_host(const ggml_tensor * t) {
    if (!t || !t->buffer || !t->buffer->buft) return true;
    if (sm11_buffer_is_hvvram(t->buffer)) return true;
    if (t->buffer->buft->iface.is_host) {
        return t->buffer->buft->iface.is_host(t->buffer->buft);
    }
    return false;
}

bool sm11_tensor_on_sm11_device(const ggml_tensor * t) {
    if (!t || !t->buffer || !t->buffer->buft) return false;
    const char * n = t->buffer->buft->iface.get_name(t->buffer->buft);
    return n && strcmp(n, "SM11") == 0;
}

static void advise_range(const void * ptr, size_t len, int advice) {
    if (!ptr || len == 0) return;
#if defined(__FreeBSD__) || defined(MADV_SEQUENTIAL) || defined(MADV_WILLNEED)
    const uintptr_t addr = (uintptr_t) ptr;
    const uintptr_t page = addr & ~(uintptr_t) 4095;
    const size_t span = len + (size_t) (addr - page);
    madvise(reinterpret_cast<void *>(page), span, advice);
#else
    (void) advice;
#endif
}

static void advise_sequential(const void * ptr, size_t len) {
#if defined(MADV_SEQUENTIAL)
    advise_range(ptr, len, MADV_SEQUENTIAL);
#else
    (void) ptr;
    (void) len;
#endif
}

static void prefetch_host(const void * ptr, size_t len) {
    const char * c = (const char *) ptr;
    for (size_t i = 0; i < len; i += 4096) {
        __builtin_prefetch(c + i, 0, 1);
    }
}

static bool sm11_hvvram_predict_covers(sm11_hvvram_state * p, const void * host, size_t nbytes) {
    if (!p || !p->predict_pin || !host || nbytes == 0) return false;
    const uintptr_t h0 = (uintptr_t) host;
    const uintptr_t h1 = h0 + nbytes;
    for (const auto & hold : p->holds) {
        if (h0 >= hold.host && h1 <= hold.host + hold.nbytes) return true;
    }
    return false;
}

bool sm11_hvvram_stage_block(sm11_hvvram_state * p,
                             const void * host_src,
                             size_t nbytes,
                             unsigned long long gpu_dst,
                             const void * prefetch_next,
                             size_t prefetch_nbytes) {
    if (!p || !p->cu || !p->enable) return false;
    const double t0 = now_ms();
    if (nbytes > p->arena_bytes) {
        fprintf(stderr, "ggml-sm11 pager: block %zu > arena %zu\n", nbytes, p->arena_bytes);
        return false;
    }
    /* Pin OS-pager pages, account the tile, then CUDA H2D. nvso does not move bytes.
     * A predict hold that already covers this span stays wired until that span's copy ends. */
    int tile_id = 0;
    const bool held = sm11_hvvram_predict_covers(p, host_src, nbytes);
    if (held) {
        p->predict_reuses++;
    } else if (nbytes <= 0xffffffffu) {
        tile_id = sm11_nvso_tile_pin((uint64_t) (uintptr_t) host_src, (uint32_t) nbytes, gpu_dst);
    }
    if (nbytes <= 0xffffffffu) {
        (void) sm11_nvso_post_h2d((uint64_t) (uintptr_t) host_src, gpu_dst, (uint32_t) nbytes);
    }
    if (p->cu->cuMemcpyHtoD(gpu_dst, host_src, nbytes) != 0) {
        if (tile_id > 0) sm11_nvso_tile_unpin((uint32_t) tile_id);
        return false;
    }
    if (tile_id > 0) sm11_nvso_tile_unpin((uint32_t) tile_id);
  p->blocks_staged++;
    p->bytes_staged += nbytes;
    double elapsed = now_ms() - t0;
    p->stall_ms += elapsed;

    if (p->timing_pad && p->timing_pad_us > 0) {
        const double pad_ms = (double) p->timing_pad_us / 1000.0;
        while (elapsed < pad_ms) {
            struct timespec sl = { 0, 100000 };
            nanosleep(&sl, nullptr);
            elapsed = now_ms() - t0;
        }
    }

    if (p->prefetch && prefetch_next && prefetch_nbytes) {
        prefetch_host(prefetch_next, prefetch_nbytes);
        p->prefetch_ops++;
    }
    return true;
}

// exposed to mul_mat TU
bool sm11_hvvram_reset_accum(sm11_hvvram_state * p) {
    if (!p || !p->cu) return false;
    float z = 0.f;
    return p->cu->cuMemcpyHtoD(p->accum, &z, sizeof(z)) == 0;
}

static unsigned long long resident_lookup(sm11_hvvram_state * p, const void * host, size_t nbytes, bool count) {
    if (!p || !p->enable || !host || nbytes == 0) return 0;
    const uintptr_t h = (uintptr_t) host;
    for (const auto & s : p->resident) {
        if (h >= s.host && h + nbytes <= s.host + s.nbytes) {
            if (count) p->resident_hits++;
            return s.gpu + (unsigned long long) (h - s.host);
        }
    }
    return 0;
}

unsigned long long sm11_hvvram_resident_find(sm11_hvvram_state * p, const void * host, size_t nbytes) {
    return resident_lookup(p, host, nbytes, true);
}

bool sm11_hvvram_resident_has(sm11_hvvram_state * p, const void * host, size_t nbytes) {
    return resident_lookup(p, host, nbytes, false) != 0;
}

unsigned long long sm11_hvvram_resident(sm11_hvvram_state * p, const void * host, size_t nbytes) {
    if (!p || !p->cu || !p->enable || !host || nbytes == 0) return 0;
    const unsigned long long hit = sm11_hvvram_resident_find(p, host, nbytes);
    if (hit) return hit;
    const size_t aligned = sm11_dual_align_up(nbytes);
    if (p->cache_budget == 0 || p->cache_used + aligned > p->cache_budget) return 0;
    unsigned long long gpu = 0;
    if (p->cu->cuMemAlloc(&gpu, aligned) != 0) return 0;
    if (!sm11_hvvram_stage_block(p, host, nbytes, gpu, nullptr, 0)) {
        p->cu->cuMemFree(gpu);
        return 0;
    }
    p->resident.push_back({ (uintptr_t) host, nbytes, gpu });
    p->cache_used += aligned;
    return gpu;
}

void sm11_hvvram_drop_resident(sm11_hvvram_state * p, const void * host, size_t nbytes) {
    if (!p || !host || nbytes == 0) return;
    const uintptr_t h0 = (uintptr_t) host;
    const uintptr_t h1 = h0 + nbytes;
    if (p->ahead_host && h0 < p->ahead_host + p->ahead_nbytes && p->ahead_host < h1) {
        p->ahead_host = 0;
        p->ahead_nbytes = 0;
    }
    for (size_t i = 0; i < p->resident.size(); ) {
        const auto & s = p->resident[i];
        const uintptr_t s1 = s.host + s.nbytes;
        if (h0 < s1 && s.host < h1) {
            if (p->cu && s.gpu) p->cu->cuMemFree(s.gpu);
            const size_t aligned = sm11_dual_align_up(s.nbytes);
            if (p->cache_used >= aligned) p->cache_used -= aligned;
            else p->cache_used = 0;
            p->resident.erase(p->resident.begin() + (long) i);
        } else {
            ++i;
        }
    }
}

unsigned long long sm11_hvvram_arena(sm11_hvvram_state * p) { return p ? p->arena : 0; }
unsigned long long sm11_hvvram_accum(sm11_hvvram_state * p) { return p ? p->accum : 0; }
unsigned long long sm11_hvvram_scratch_f32(sm11_hvvram_state * p) { return p ? p->scratch_f32 : 0; }
size_t sm11_hvvram_arena_bytes(sm11_hvvram_state * p) { return p ? p->arena_bytes : 0; }
size_t sm11_hvvram_cache_bytes(sm11_hvvram_state * p) { return p ? p->cache_used : 0; }

void sm11_hvvram_note_weight_stream(const void * base, size_t nbytes) {
    advise_sequential(base, nbytes);
}

void sm11_hvvram_willneed(const void * host, size_t nbytes) {
#if defined(MADV_WILLNEED)
    advise_range(host, nbytes, MADV_WILLNEED);
#endif
    if (!host || nbytes == 0) return;
    const char * c = (const char *) host;
    for (size_t i = 0; i < nbytes; i += 4096) {
        __builtin_prefetch(c + i, 0, 1);
    }
}

unsigned long long sm11_hvvram_ahead(sm11_hvvram_state * p) { return p ? p->ahead : 0; }
size_t sm11_hvvram_ahead_bytes(sm11_hvvram_state * p) { return p ? p->ahead_bytes : 0; }

bool sm11_hvvram_ahead_holds(sm11_hvvram_state * p, const void * host, size_t nbytes) {
    if (!p || !host || nbytes == 0 || !p->ahead || p->ahead_host == 0) return false;
    return p->ahead_host == (uintptr_t) host && p->ahead_nbytes == nbytes;
}

bool sm11_hvvram_ahead_hit(sm11_hvvram_state * p, const void * host, size_t nbytes) {
    if (!sm11_hvvram_ahead_holds(p, host, nbytes)) return false;
    p->ahead_hits++;
    return true;
}

bool sm11_hvvram_stage_ahead(sm11_hvvram_state * p, const void * host, size_t nbytes) {
    if (!p || !host || nbytes == 0 || !p->ahead || nbytes > p->ahead_bytes) return false;
    if (p->ahead_host == (uintptr_t) host && p->ahead_nbytes == nbytes) return true;
    sm11_hvvram_willneed(host, nbytes);
    if (!sm11_hvvram_stage_block(p, host, nbytes, p->ahead, nullptr, 0)) {
        p->ahead_host = 0;
        p->ahead_nbytes = 0;
        return false;
    }
    p->ahead_host = (uintptr_t) host;
    p->ahead_nbytes = nbytes;
    p->ahead_ops++;
    return true;
}

void sm11_hvvram_ahead_clear(sm11_hvvram_state * p) {
    if (!p) return;
    p->ahead_host = 0;
    p->ahead_nbytes = 0;
}

static constexpr size_t k_predict_tile_max = 64u * 1024u * 1024u;

bool sm11_hvvram_predict_hold(sm11_hvvram_state * p, const void * host, size_t nbytes) {
    if (!p || !p->predict_pin || !p->enable || !host || nbytes == 0) return false;
    if (nbytes > k_predict_tile_max || nbytes > 0xffffffffu) return false;
    if (sm11_hvvram_predict_covers(p, host, nbytes)) return true;
    if ((int) p->holds.size() >= p->predict_spans) return false;
    sm11_hvvram_willneed(host, nbytes);
    const int tile_id = sm11_nvso_tile_pin((uint64_t) (uintptr_t) host, (uint32_t) nbytes, 0);
    if (tile_id < 0) return false;
    p->holds.push_back({ (uintptr_t) host, nbytes, tile_id });
    p->predict_holds++;
    return true;
}

void sm11_hvvram_predict_release(sm11_hvvram_state * p, const void * host, size_t nbytes) {
    if (!p || !host || nbytes == 0) return;
    const uintptr_t h = (uintptr_t) host;
    for (size_t i = 0; i < p->holds.size(); ) {
        const auto & hold = p->holds[i];
        if (hold.host == h && hold.nbytes == nbytes) {
            if (hold.tile_id > 0) sm11_nvso_tile_unpin((uint32_t) hold.tile_id);
            p->holds.erase(p->holds.begin() + (long) i);
        } else {
            ++i;
        }
    }
}

void sm11_hvvram_predict_release_all(sm11_hvvram_state * p) {
    if (!p) return;
    for (auto & hold : p->holds) {
        if (hold.tile_id > 0) sm11_nvso_tile_unpin((uint32_t) hold.tile_id);
    }
    p->holds.clear();
}

void sm11_hvvram_predict_window(sm11_hvvram_state * p,
                                const void * const * hosts,
                                const size_t * nbytes,
                                int n) {
    if (!p || !p->predict_pin) return;
    if (n < 0) n = 0;
    if (n > p->predict_spans) n = p->predict_spans;
    for (size_t i = 0; i < p->holds.size(); ) {
        bool keep = false;
        for (int j = 0; j < n; ++j) {
            if (hosts && nbytes && hosts[j] &&
                p->holds[i].host == (uintptr_t) hosts[j] &&
                p->holds[i].nbytes == nbytes[j]) {
                keep = true;
                break;
            }
        }
        if (keep) {
            ++i;
        } else {
            if (p->holds[i].tile_id > 0) sm11_nvso_tile_unpin((uint32_t) p->holds[i].tile_id);
            p->holds.erase(p->holds.begin() + (long) i);
        }
    }
    for (int j = 0; j < n; ++j) {
        if (!hosts || !nbytes || !hosts[j] || nbytes[j] == 0) continue;
        (void) sm11_hvvram_predict_hold(p, hosts[j], nbytes[j]);
    }
}