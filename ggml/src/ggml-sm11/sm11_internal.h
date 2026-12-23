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

bool sm11_tensor_on_sm11_device(const ggml_tensor * t);
bool sm11_tensor_on_host(const ggml_tensor * t);

bool sm11_supports_op_impl(const ggml_tensor * op);
bool sm11_dispatch_mul_mat(sm11_context * sctx, ggml_tensor * node);
bool sm11_dispatch_node(sm11_context * sctx, ggml_tensor * node);

#endif