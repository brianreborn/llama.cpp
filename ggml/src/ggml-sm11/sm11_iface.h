#pragma once

#include "ggml.h"

#include <cstddef>
#include <cstdint>

// CUDA driver types (opaque) — defined in ggml-sm11.cpp
struct sm11_cuda_api;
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

bool sm11_mul_mat_dispatch(sm11_exec_ctx * ctx, ggml_tensor * dst);

bool sm11_supports_mul_mat_type(enum ggml_type wtype, int64_t k, int64_t n2, int64_t n3);