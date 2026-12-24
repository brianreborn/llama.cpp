#pragma once

#include "ggml.h"
#include "ggml-backend-impl.h"

#ifdef __cplusplus

struct CUfunction_rec;
typedef CUfunction_rec * CUfunction;

struct sm11_cuda_driver;
struct sm11_kernels;
struct sm11_hvvram_pager;

struct sm11_context {
    sm11_cuda_driver * cu = nullptr;
    void *             dev   = nullptr; // CUdevice stored as void*
    void *             ctx   = nullptr;
    void *             mod   = nullptr;
    void *             fev   = nullptr;
    sm11_kernels *     k     = nullptr;
    sm11_hvvram_pager * pager = nullptr;
    int                cc_major = 0;
    int                cc_minor = 0;
    char               dev_name[128] = {};
    bool               ready = false;

    bool init_device(int device_idx);
    bool fence();
    bool launch(CUfunction fn, unsigned gx, unsigned gy, unsigned bx, void ** args);
};

struct sm11_buffer_ctx {
    void * sctx = nullptr;
    unsigned long long ptr = 0;
    void * host = nullptr;
    size_t size = 0;
    bool host_backed = false;
    void * map = nullptr;
    size_t map_size = 0;
    size_t n_guard = 0;
    size_t * guard_off = nullptr;
    size_t * guard_len = nullptr;
};

bool sm11_tensor_on_sm11_device(const ggml_tensor * t);
bool sm11_tensor_on_host(const ggml_tensor * t);
bool sm11_buffer_is_hvvram(const ggml_backend_buffer * buffer);

#endif