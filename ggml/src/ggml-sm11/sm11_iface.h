#pragma once

#include "ggml.h"
#include "ggml-backend.h"

#include <cstddef>
#include <cstdint>

struct sm11_cuda_api {
    int (* cuMemcpyHtoD)(unsigned long long, const void *, size_t);
    int (* cuMemcpyDtoH)(void *, unsigned long long, size_t);
    int (* cuMemAlloc)(unsigned long long *, size_t);
    int (* cuMemFree)(unsigned long long);
};
struct sm11_kernel_table;

struct sm11_exec_ctx {
    sm11_cuda_api *    cu;
    sm11_kernel_table *kernels;
    void *             fev;
    bool               ready;
    struct sm11_hvvram_state * pager;
};

struct sm11_hvvram_state;

sm11_hvvram_state * sm11_hvvram_create(sm11_cuda_api * cu);
void sm11_hvvram_destroy(sm11_hvvram_state * p);

bool sm11_tensor_on_host(const ggml_tensor * t);
bool sm11_tensor_on_sm11_device(const ggml_tensor * t);
bool sm11_buffer_is_hvvram(const ggml_backend_buffer * buffer);

bool sm11_hvvram_stage_block(sm11_hvvram_state * p,
                             const void * host_src,
                             size_t nbytes,
                             unsigned long long gpu_dst,
                             const void * prefetch_next,
                             size_t prefetch_nbytes);
// Keep a touched host span resident on the GPU. Unused pages/rows stay unmapped.
unsigned long long sm11_hvvram_resident(sm11_hvvram_state * p, const void * host, size_t nbytes);
// Same lookup as resident(), but never allocates or copies. Counts a hit.
unsigned long long sm11_hvvram_resident_find(sm11_hvvram_state * p, const void * host, size_t nbytes);
// True when the span is already cached. Does not count a hit.
bool sm11_hvvram_resident_has(sm11_hvvram_state * p, const void * host, size_t nbytes);
void sm11_hvvram_drop_resident(sm11_hvvram_state * p, const void * host, size_t nbytes);
unsigned long long sm11_hvvram_arena(sm11_hvvram_state * p);
size_t sm11_hvvram_arena_bytes(sm11_hvvram_state * p);
size_t sm11_hvvram_cache_bytes(sm11_hvvram_state * p);
void sm11_hvvram_note_weight_stream(const void * base, size_t nbytes);
// Page-align and request the next host weight span before the op that needs it.
void sm11_hvvram_willneed(const void * host, size_t nbytes);
unsigned long long sm11_hvvram_ahead(sm11_hvvram_state * p);
size_t sm11_hvvram_ahead_bytes(sm11_hvvram_state * p);
// True when the ahead buffer already holds this host span. Does not count a hit.
bool sm11_hvvram_ahead_holds(sm11_hvvram_state * p, const void * host, size_t nbytes);
// Same as ahead_holds, and counts a compute hit.
bool sm11_hvvram_ahead_hit(sm11_hvvram_state * p, const void * host, size_t nbytes);
// Stage one predicted host weight into the ahead buffer. Replaces any previous span.
bool sm11_hvvram_stage_ahead(sm11_hvvram_state * p, const void * host, size_t nbytes);
void sm11_hvvram_ahead_clear(sm11_hvvram_state * p);

bool sm11_mul_mat_dispatch(sm11_exec_ctx * ctx, ggml_tensor * dst);

bool sm11_supports_mul_mat_type(enum ggml_type wtype, int64_t k, int64_t n2, int64_t n3);