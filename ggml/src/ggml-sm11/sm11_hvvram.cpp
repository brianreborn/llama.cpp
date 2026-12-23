#include "sm11_iface.h"
#include "sm11_align.h"
#include "sm11_nvso.h"

#include "ggml-impl.h"
#include "ggml-backend-impl.h"
#define GGML_COMMON_DECL_CPP
#include "ggml-common.h"

#include <algorithm>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <strings.h>
#include <fcntl.h>
#include <time.h>
#include <unistd.h>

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
    return strcmp(v, "0") != 0 && strcasecmp(v, "false") != 0 && strcasecmp(v, "no") != 0;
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
    unsigned long long      accum = 0;
    unsigned long long      scratch_f32 = 0;
    size_t                  arena_bytes = 0;
    size_t                  scratch_bytes = 0;
    bool                    enable = true;
    bool                    prefetch = true;
    bool                    timing_pad = false;
    int                     timing_pad_us = 0;
    bool                    stats = false;

    uint64_t blocks_staged = 0;
    uint64_t bytes_staged  = 0;
    uint64_t prefetch_ops  = 0;
    double   stall_ms      = 0;

    ~sm11_hvvram_state() {
        if (stats) {
            fprintf(stderr,
                    "ggml-sm11 pager: blocks_staged=%llu bytes_staged=%llu prefetch_ops=%llu stall_ms=%.2f\n",
                    (unsigned long long) blocks_staged, (unsigned long long) bytes_staged,
                    (unsigned long long) prefetch_ops, stall_ms);
        }
        if (cu) {
            if (scratch_f32) cu->cuMemFree(scratch_f32);
            if (accum) cu->cuMemFree(accum);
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

    const int arena_mib = env_int("SM11_ARENA_MIB", 192);
    p->arena_bytes = sm11_dual_align_up((size_t) std::max(1, arena_mib) * 1024u * 1024u);
    p->scratch_bytes = sm11_dual_align_up(QK_K * sizeof(float));

    if (!p->enable) return p;

    if (cu->cuMemAlloc(&p->arena, p->arena_bytes) != 0) {
        fprintf(stderr, "ggml-sm11 pager: cuMemAlloc arena failed\n");
        delete p;
        return nullptr;
    }
    if (cu->cuMemAlloc(&p->accum, sizeof(float)) != 0 ||
        cu->cuMemAlloc(&p->scratch_f32, p->scratch_bytes) != 0) {
        fprintf(stderr, "ggml-sm11 pager: cuMemAlloc scratch failed\n");
        delete p;
        return nullptr;
    }
    float z = 0.f;
    cu->cuMemcpyHtoD(p->accum, &z, sizeof(z));
    return p;
}

void sm11_hvvram_destroy(sm11_hvvram_state * p) {
    delete p;
}

bool sm11_tensor_on_host(const ggml_tensor * t) {
    if (!t || !t->buffer || !t->buffer->buft) return true;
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

static void advise_sequential(const void * ptr, size_t len) {
    (void) len;
    if (!ptr) return;
    // mmap advice requires the mapping base; callers pass tensor base when known.
#if defined(MADV_SEQUENTIAL)
    madvise(const_cast<void *>(ptr), len, MADV_SEQUENTIAL);
#endif
}

static void prefetch_host(const void * ptr, size_t len) {
    const char * c = (const char *) ptr;
    for (size_t i = 0; i < len; i += 4096) {
        __builtin_prefetch(c + i, 0, 1);
    }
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
    /* Pin OS-pager pages, account the tile, then CUDA H2D. nvso does not move bytes. */
    int tile_id = 0;
    if (nbytes <= 0xffffffffu) {
        tile_id = sm11_nvso_tile_pin((uint64_t) (uintptr_t) host_src, (uint32_t) nbytes, gpu_dst);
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

unsigned long long sm11_hvvram_arena(sm11_hvvram_state * p) { return p ? p->arena : 0; }
unsigned long long sm11_hvvram_accum(sm11_hvvram_state * p) { return p ? p->accum : 0; }
unsigned long long sm11_hvvram_scratch_f32(sm11_hvvram_state * p) { return p ? p->scratch_f32 : 0; }
size_t sm11_hvvram_arena_bytes(sm11_hvvram_state * p) { return p ? p->arena_bytes : 0; }

void sm11_hvvram_note_weight_stream(const void * base, size_t nbytes) {
    advise_sequential(base, nbytes);
}