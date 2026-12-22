// ggml-sm11: Full GGML backend for legacy NVIDIA GPUs (G84 / GeForce 8600 GT, sm_11, CUDA 6.5 / nvidia-340).
// Uses the CUDA Driver API via dlopen + pure PTX 4.1 kernels (kernels_sm11.ptx), with a bounded
// 5000 ms event fence matching familia/gpu-legacy/sm11_shim.c.

#include "ggml-sm11.h"
#include "ggml-backend-impl.h"
#include "ggml-impl.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <sched.h>
#include <string>
#include <time.h>

namespace {

typedef int                CUresult;
typedef int                CUdevice;
typedef void *             CUcontext;
typedef void *             CUmodule;
typedef void *             CUfunction;
typedef void *             CUevent;
typedef unsigned long long CUdeviceptr;

static constexpr CUresult CUDA_SUCCESS         = 0;
static constexpr CUresult CUDA_ERROR_NOT_READY = 600;
static constexpr unsigned CU_EVENT_DISABLE_TIMING = 2;
static constexpr double   SM11_FENCE_TIMEOUT_MS   = 5000.0;

static double sm11_time_ms() {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1e-6;
}

struct cuda_driver_api {
    void * handle = nullptr;

    CUresult (*cuInit)(unsigned) = nullptr;
    CUresult (*cuDeviceGetCount)(int *) = nullptr;
    CUresult (*cuDeviceGet)(CUdevice *, int) = nullptr;
    CUresult (*cuDeviceGetName)(char *, int, CUdevice) = nullptr;
    CUresult (*cuDeviceComputeCapability)(int *, int *, CUdevice) = nullptr;
    CUresult (*cuCtxCreate)(CUcontext *, unsigned, CUdevice) = nullptr;
    CUresult (*cuCtxDestroy)(CUcontext) = nullptr;
    CUresult (*cuCtxSynchronize)(void) = nullptr;
    CUresult (*cuModuleLoadDataEx)(CUmodule *, const void *, unsigned, int *, void **) = nullptr;
    CUresult (*cuModuleUnload)(CUmodule) = nullptr;
    CUresult (*cuModuleGetFunction)(CUfunction *, CUmodule, const char *) = nullptr;
    CUresult (*cuMemAlloc)(CUdeviceptr *, size_t) = nullptr;
    CUresult (*cuMemFree)(CUdeviceptr) = nullptr;
    CUresult (*cuMemGetInfo)(size_t *, size_t *) = nullptr;
    CUresult (*cuMemsetD8)(CUdeviceptr, unsigned char, size_t) = nullptr;
    CUresult (*cuMemcpyHtoD)(CUdeviceptr, const void *, size_t) = nullptr;
    CUresult (*cuMemcpyDtoH)(void *, CUdeviceptr, size_t) = nullptr;
    CUresult (*cuMemcpyDtoD)(CUdeviceptr, CUdeviceptr, size_t) = nullptr;
    CUresult (*cuLaunchKernel)(CUfunction, unsigned, unsigned, unsigned,
                               unsigned, unsigned, unsigned,
                               unsigned, void *, void **, void **) = nullptr;
    CUresult (*cuEventCreate)(CUevent *, unsigned) = nullptr;
    CUresult (*cuEventDestroy)(CUevent) = nullptr;
    CUresult (*cuEventRecord)(CUevent, void *) = nullptr;
    CUresult (*cuEventQuery)(CUevent) = nullptr;

    bool load_library() {
        if (handle) return true;
        const char * env_lib = getenv("SM11_LIBCUDA");
        // Try a few common paths for libcuda
        const char * candidates[] = {
            env_lib,
            "libcuda.so.1",
            "libcuda.so",
            "/usr/local/lib/libcuda.so.1",
            "/usr/local/lib/libcuda.so",
            "/compat/linux/usr/lib/libcuda.so.1",
            "/compat/linux/usr/lib/libcuda.so",
            "/usr/lib/libcuda.so.1",
        };
        for (const char * path : candidates) {
            if (!path || !*path) continue;
            handle = dlopen(path, RTLD_LAZY);
            if (handle) break;
        }
        if (!handle) return false;

        #define SM11_SYM(field, sym) \
            field = reinterpret_cast<decltype(field)>(dlsym(handle, sym)); \
            if (!field) { fprintf(stderr, "ggml-sm11: missing CUDA symbol %s\n", sym); dlclose(handle); handle = nullptr; return false; }

        SM11_SYM(cuInit,                    "cuInit");
        SM11_SYM(cuDeviceGetCount,          "cuDeviceGetCount");
        SM11_SYM(cuDeviceGet,               "cuDeviceGet");
        SM11_SYM(cuDeviceGetName,           "cuDeviceGetName");
        SM11_SYM(cuDeviceComputeCapability, "cuDeviceComputeCapability");
        SM11_SYM(cuCtxCreate,               "cuCtxCreate_v2");
        SM11_SYM(cuCtxDestroy,              "cuCtxDestroy_v2");
        SM11_SYM(cuCtxSynchronize,          "cuCtxSynchronize");
        SM11_SYM(cuModuleLoadDataEx,        "cuModuleLoadDataEx");
        SM11_SYM(cuModuleUnload,            "cuModuleUnload");
        SM11_SYM(cuModuleGetFunction,       "cuModuleGetFunction");
        SM11_SYM(cuMemAlloc,                "cuMemAlloc_v2");
        SM11_SYM(cuMemFree,                 "cuMemFree_v2");
        SM11_SYM(cuMemGetInfo,              "cuMemGetInfo_v2");
        SM11_SYM(cuMemsetD8,                "cuMemsetD8_v2");
        SM11_SYM(cuMemcpyHtoD,              "cuMemcpyHtoD_v2");
        SM11_SYM(cuMemcpyDtoH,              "cuMemcpyDtoH_v2");
        SM11_SYM(cuMemcpyDtoD,              "cuMemcpyDtoD_v2");
        SM11_SYM(cuLaunchKernel,            "cuLaunchKernel");
        #undef SM11_SYM

        // Optional event API for bounded fence
        cuEventCreate  = reinterpret_cast<decltype(cuEventCreate)>(dlsym(handle, "cuEventCreate"));
        cuEventDestroy = reinterpret_cast<decltype(cuEventDestroy)>(dlsym(handle, "cuEventDestroy_v2"));
        cuEventRecord  = reinterpret_cast<decltype(cuEventRecord)>(dlsym(handle, "cuEventRecord"));
        cuEventQuery   = reinterpret_cast<decltype(cuEventQuery)>(dlsym(handle, "cuEventQuery"));
        return true;
    }
};

struct sm11_kernels {
    CUfunction cpy_f32        = nullptr;
    CUfunction add_f32        = nullptr;
    CUfunction mul_f32        = nullptr;
    CUfunction scale_f32      = nullptr;
    CUfunction silu_f32       = nullptr;
    CUfunction gelu_f32       = nullptr;
    CUfunction relu_f32       = nullptr;
    CUfunction clamp_f32      = nullptr;
    CUfunction rms_norm_f32   = nullptr;
    CUfunction norm_f32       = nullptr;
    CUfunction soft_max_f32   = nullptr;
    CUfunction get_rows_f32   = nullptr;
    CUfunction rope_f32       = nullptr;
    CUfunction mul_mat_f32    = nullptr;
    CUfunction mul_mat_q4_0   = nullptr;
    CUfunction mul_mat_q8_0   = nullptr;
};

struct sm11_context {
    cuda_driver_api cu;
    CUdevice        dev   = 0;
    CUcontext       ctx   = nullptr;
    CUmodule        mod   = nullptr;
    CUevent         fev   = nullptr;
    sm11_kernels    k;
    int             cc_major = 0;
    int             cc_minor = 0;
    char            dev_name[128] = {0};
    bool            ready = false;

    bool init_device(int device_idx) {
        if (ready) return true;
        if (!cu.load_library()) return false;
        if (cu.cuInit(0) != CUDA_SUCCESS) return false;
        int n_devs = 0;
        if (cu.cuDeviceGetCount(&n_devs) != CUDA_SUCCESS || device_idx < 0 || device_idx >= n_devs) return false;
        if (cu.cuDeviceGet(&dev, device_idx) != CUDA_SUCCESS) return false;
        cu.cuDeviceGetName(dev_name, sizeof(dev_name), dev);
        cu.cuDeviceComputeCapability(&cc_major, &cc_minor, dev);
        if (cu.cuCtxCreate(&ctx, 0, dev) != CUDA_SUCCESS) return false;

        std::string ptx = load_ptx();
        if (ptx.empty()) {
            fprintf(stderr, "ggml-sm11: kernels_sm11.ptx not found (set SM11_PTX)\n");
            return false;
        }
        if (cu.cuModuleLoadDataEx(&mod, ptx.c_str(), 0, nullptr, nullptr) != CUDA_SUCCESS) {
            fprintf(stderr, "ggml-sm11: cuModuleLoadDataEx failed for sm_%d%d\n", cc_major, cc_minor);
            return false;
        }

        #define SM11_KERN(field, name) \
            if (cu.cuModuleGetFunction(&k.field, mod, name) != CUDA_SUCCESS) { \
                fprintf(stderr, "ggml-sm11: missing PTX kernel %s\n", name); \
                return false; \
            }
        SM11_KERN(cpy_f32,      "sm11_cpy_f32");
        SM11_KERN(add_f32,      "sm11_add_f32");
        SM11_KERN(mul_f32,      "sm11_mul_f32");
        SM11_KERN(scale_f32,    "sm11_scale_f32");
        SM11_KERN(silu_f32,     "sm11_silu_f32");
        SM11_KERN(gelu_f32,     "sm11_gelu_f32");
        SM11_KERN(relu_f32,     "sm11_relu_f32");
        SM11_KERN(clamp_f32,    "sm11_clamp_f32");
        SM11_KERN(rms_norm_f32, "sm11_rms_norm_f32");
        SM11_KERN(norm_f32,     "sm11_norm_f32");
        SM11_KERN(soft_max_f32, "sm11_soft_max_f32");
        SM11_KERN(get_rows_f32, "sm11_get_rows_f32");
        SM11_KERN(rope_f32,     "sm11_rope_f32");
        SM11_KERN(mul_mat_f32,  "sm11_mul_mat_f32");
        SM11_KERN(mul_mat_q4_0, "sm11_mul_mat_q4_0");
        SM11_KERN(mul_mat_q8_0, "sm11_mul_mat_q8_0");
        #undef SM11_KERN

        if (cu.cuEventCreate && cu.cuEventRecord && cu.cuEventQuery) {
            if (cu.cuEventCreate(&fev, CU_EVENT_DISABLE_TIMING) != CUDA_SUCCESS) {
                fev = nullptr;
            }
        }
        ready = true;
        fprintf(stderr, "ggml-sm11: initialized %s (sm_%d%d), 16 primitives loaded\n",
                dev_name, cc_major, cc_minor);
        return true;
    }

    ~sm11_context() {
        if (fev && cu.cuEventDestroy) cu.cuEventDestroy(fev);
        if (mod && cu.cuModuleUnload) cu.cuModuleUnload(mod);
        if (ctx && cu.cuCtxDestroy) cu.cuCtxDestroy(ctx);
    }

    bool fence() {
        if (!ready) return false;
        if (!fev) return cu.cuCtxSynchronize() == CUDA_SUCCESS;
        if (cu.cuEventRecord(fev, nullptr) != CUDA_SUCCESS) {
            ready = false;
            return false;
        }
        double deadline = sm11_time_ms() + SM11_FENCE_TIMEOUT_MS;
        CUresult r;
        while ((r = cu.cuEventQuery(fev)) == CUDA_ERROR_NOT_READY) {
            if (sm11_time_ms() >= deadline) {
                fprintf(stderr, "ggml-sm11: event fence timed out after %.0f ms; disabling GPU path\n",
                        SM11_FENCE_TIMEOUT_MS);
                ready = false;
                return false;
            }
            sched_yield();
        }
        if (r != CUDA_SUCCESS) {
            ready = false;
            return false;
        }
        return true;
    }

    bool launch(CUfunction fn, unsigned gx, unsigned gy, unsigned bx, void ** args) {
        if (!ready || !fn) return false;
        CUresult r = cu.cuLaunchKernel(fn, gx, gy, 1, bx, 1, 1, 0, nullptr, args, nullptr);
        if (r != CUDA_SUCCESS) {
            fprintf(stderr, "ggml-sm11: cuLaunchKernel failed (%d)\n", r);
            return false;
        }
        return true;
    }

private:
    static std::string load_ptx() {
        const char * env_ptx = getenv("SM11_PTX");
        const char * candidates[] = {
            env_ptx,
            "kernels_sm11.ptx",
            "ggml/src/ggml-sm11/kernels_sm11.ptx",
            "/usr/home/green/repos/llama.cpp/ggml/src/ggml-sm11/kernels_sm11.ptx",
        };
        for (const char * p : candidates) {
            if (!p || !*p) continue;
            FILE * f = fopen(p, "rb");
            if (!f) continue;
            fseek(f, 0, SEEK_END);
            long sz = ftell(f);
            fseek(f, 0, SEEK_SET);
            if (sz <= 0) { fclose(f); continue; }
            std::string buf(static_cast<size_t>(sz), '\0');
            if (fread(&buf[0], 1, static_cast<size_t>(sz), f) == static_cast<size_t>(sz)) {
                fclose(f);
                return buf;
            }
            fclose(f);
        }
        return {};
    }
};

struct sm11_buffer_ctx {
    sm11_context * sctx = nullptr;
    CUdeviceptr    ptr  = 0;
    size_t         size = 0;
};

static void sm11_buffer_free(ggml_backend_buffer_t buffer) {
    auto * bctx = static_cast<sm11_buffer_ctx *>(buffer->context);
    if (bctx && bctx->sctx && bctx->ptr) {
        bctx->sctx->cu.cuMemFree(bctx->ptr);
    }
    delete bctx;
}

static void * sm11_buffer_get_base(ggml_backend_buffer_t buffer) {
    auto * bctx = static_cast<sm11_buffer_ctx *>(buffer->context);
    return bctx ? reinterpret_cast<void *>(bctx->ptr) : nullptr;
}

static void sm11_buffer_memset_tensor(ggml_backend_buffer_t buffer, ggml_tensor * tensor, uint8_t value, size_t offset, size_t size) {
    auto * bctx = static_cast<sm11_buffer_ctx *>(buffer->context);
    if (!bctx || !bctx->sctx || !bctx->sctx->ready) return;
    CUdeviceptr dst = reinterpret_cast<CUdeviceptr>(tensor->data) + offset;
    bctx->sctx->cu.cuMemsetD8(dst, value, size);
}

static void sm11_buffer_set_tensor(ggml_backend_buffer_t buffer, ggml_tensor * tensor, const void * data, size_t offset, size_t size) {
    auto * bctx = static_cast<sm11_buffer_ctx *>(buffer->context);
    if (!bctx || !bctx->sctx || !bctx->sctx->ready) return;
    CUdeviceptr dst = reinterpret_cast<CUdeviceptr>(tensor->data) + offset;
    bctx->sctx->cu.cuMemcpyHtoD(dst, data, size);
}

static void sm11_buffer_get_tensor(ggml_backend_buffer_t buffer, const ggml_tensor * tensor, void * data, size_t offset, size_t size) {
    auto * bctx = static_cast<sm11_buffer_ctx *>(buffer->context);
    if (!bctx || !bctx->sctx || !bctx->sctx->ready) return;
    bctx->sctx->fence();
    CUdeviceptr src = reinterpret_cast<CUdeviceptr>(tensor->data) + offset;
    bctx->sctx->cu.cuMemcpyDtoH(data, src, size);
}

static bool sm11_buffer_cpy_tensor(ggml_backend_buffer_t buffer, const ggml_tensor * src, ggml_tensor * dst) {
    auto * bctx = static_cast<sm11_buffer_ctx *>(buffer->context);
    if (!bctx || !bctx->sctx || !bctx->sctx->ready) return false;
    if (src->buffer && src->buffer->buft == buffer->buft) {
        size_t nbytes = ggml_nbytes(src);
        CUdeviceptr s = reinterpret_cast<CUdeviceptr>(src->data);
        CUdeviceptr d = reinterpret_cast<CUdeviceptr>(dst->data);
        return bctx->sctx->cu.cuMemcpyDtoD(d, s, nbytes) == CUDA_SUCCESS;
    }
    return false;
}

static void sm11_buffer_clear(ggml_backend_buffer_t buffer, uint8_t value) {
    auto * bctx = static_cast<sm11_buffer_ctx *>(buffer->context);
    if (!bctx || !bctx->sctx || !bctx->sctx->ready || !bctx->ptr) return;
    bctx->sctx->cu.cuMemsetD8(bctx->ptr, value, bctx->size);
}

static struct ggml_backend_buffer_i g_sm11_buffer_i = {
    /* .free_buffer   = */ sm11_buffer_free,
    /* .get_base      = */ sm11_buffer_get_base,
    /* .init_tensor   = */ nullptr,
    /* .memset_tensor = */ sm11_buffer_memset_tensor,
    /* .set_tensor    = */ sm11_buffer_set_tensor,
    /* .get_tensor    = */ sm11_buffer_get_tensor,
    /* .set_tensor_2d = */ nullptr,
    /* .get_tensor_2d = */ nullptr,
    /* .cpy_tensor    = */ sm11_buffer_cpy_tensor,
    /* .clear         = */ sm11_buffer_clear,
    /* .reset         = */ nullptr,
};

static const char * sm11_buft_get_name(ggml_backend_buffer_type_t) {
    return "SM11";
}

static ggml_backend_buffer_t sm11_buft_alloc_buffer(ggml_backend_buffer_type_t buft, size_t size) {
    auto * sctx = static_cast<sm11_context *>(buft->context);
    if (!sctx || !sctx->ready) return nullptr;
    CUdeviceptr ptr = 0;
    if (size > 0 && sctx->cu.cuMemAlloc(&ptr, size) != CUDA_SUCCESS) {
        return nullptr;
    }
    auto * bctx = new sm11_buffer_ctx{sctx, ptr, size};
    return ggml_backend_buffer_init(buft, g_sm11_buffer_i, bctx, size);
}

static size_t sm11_buft_get_alignment(ggml_backend_buffer_type_t) {
    return 256;
}

static size_t sm11_buft_get_max_size(ggml_backend_buffer_type_t buft) {
    auto * sctx = static_cast<sm11_context *>(buft->context);
    if (!sctx || !sctx->ready) return 0;
    size_t free_b = 0, total_b = 0;
    if (sctx->cu.cuMemGetInfo(&free_b, &total_b) == CUDA_SUCCESS) {
        return total_b;
    }
    return 256ULL * 1024 * 1024;
}

static struct ggml_backend_buffer_type_i g_sm11_buft_i = {
    /* .get_name         = */ sm11_buft_get_name,
    /* .alloc_buffer     = */ sm11_buft_alloc_buffer,
    /* .alloc_buffer_n   = */ nullptr,
    /* .get_alignment    = */ sm11_buft_get_alignment,
    /* .get_max_size     = */ sm11_buft_get_max_size,
    /* .get_alloc_size   = */ nullptr,
    /* .get_alloc_size_n = */ nullptr,
    /* .is_host          = */ nullptr,
};

static bool sm11_supports_op_impl(const ggml_tensor * op) {
    switch (op->op) {
        case GGML_OP_NONE:
        case GGML_OP_RESHAPE:
        case GGML_OP_VIEW:
        case GGML_OP_PERMUTE:
        case GGML_OP_TRANSPOSE:
            return true;
        case GGML_OP_CPY:
        case GGML_OP_CONT:
            return op->src[0]->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32;
        case GGML_OP_ADD:
        case GGML_OP_MUL:
            return op->src[0]->type == GGML_TYPE_F32 &&
                   op->src[1]->type == GGML_TYPE_F32 &&
                   op->type == GGML_TYPE_F32 &&
                   ggml_is_contiguous(op->src[0]) && ggml_is_contiguous(op->src[1]);
        case GGML_OP_SCALE:
        case GGML_OP_CLAMP:
            return op->src[0]->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32 &&
                   ggml_is_contiguous(op->src[0]);
        case GGML_OP_UNARY: {
            if (op->src[0]->type != GGML_TYPE_F32 || op->type != GGML_TYPE_F32 ||
                !ggml_is_contiguous(op->src[0])) return false;
            auto uop = ggml_get_unary_op(op);
            return uop == GGML_UNARY_OP_SILU || uop == GGML_UNARY_OP_GELU || uop == GGML_UNARY_OP_RELU;
        }
        case GGML_OP_RMS_NORM:
        case GGML_OP_NORM:
            return op->src[0]->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32 &&
                   ggml_is_contiguous(op->src[0]);
        case GGML_OP_SOFT_MAX:
            return op->src[0]->type == GGML_TYPE_F32 && op->src[1] == nullptr &&
                   op->type == GGML_TYPE_F32 && ggml_is_contiguous(op->src[0]);
        case GGML_OP_GET_ROWS:
            return op->src[0]->type == GGML_TYPE_F32 && op->src[1]->type == GGML_TYPE_I32 &&
                   op->type == GGML_TYPE_F32 && ggml_is_contiguous(op->src[0]);
        case GGML_OP_ROPE:
            return op->src[0]->type == GGML_TYPE_F32 && op->src[1]->type == GGML_TYPE_I32 &&
                   op->src[2] == nullptr && op->type == GGML_TYPE_F32 &&
                   ggml_is_contiguous(op->src[0]);
        case GGML_OP_MUL_MAT: {
            const ggml_tensor * a = op->src[0];
            const ggml_tensor * b = op->src[1];
            if (b->type != GGML_TYPE_F32 || op->type != GGML_TYPE_F32) return false;
            if (a->ne[2] != 1 || a->ne[3] != 1 || b->ne[2] != 1 || b->ne[3] != 1) return false;
            if (!ggml_is_contiguous(a) || !ggml_is_contiguous(b)) return false;
            if (a->type == GGML_TYPE_F32) return true;
            if ((a->type == GGML_TYPE_Q4_0 || a->type == GGML_TYPE_Q8_0) && (a->ne[0] % 32 == 0)) return true;
            return false;
        }
        default:
            return false;
    }
}

static bool sm11_dispatch_node(sm11_context * sctx, ggml_tensor * node) {
    CUdeviceptr dst = reinterpret_cast<CUdeviceptr>(node->data);
    switch (node->op) {
        case GGML_OP_NONE:
        case GGML_OP_RESHAPE:
        case GGML_OP_VIEW:
        case GGML_OP_PERMUTE:
        case GGML_OP_TRANSPOSE:
            return true;

        case GGML_OP_CPY:
        case GGML_OP_CONT: {
            CUdeviceptr src = reinterpret_cast<CUdeviceptr>(node->src[0]->data);
            unsigned n = static_cast<unsigned>(ggml_nelements(node));
            unsigned gx = (n + 255) / 256;
            void * args[] = { &dst, &src, &n };
            return sctx->launch(sctx->k.cpy_f32, gx, 1, 256, args);
        }
        case GGML_OP_ADD:
        case GGML_OP_MUL: {
            CUdeviceptr a = reinterpret_cast<CUdeviceptr>(node->src[0]->data);
            CUdeviceptr b = reinterpret_cast<CUdeviceptr>(node->src[1]->data);
            unsigned n  = static_cast<unsigned>(ggml_nelements(node));
            unsigned nb = static_cast<unsigned>(ggml_nelements(node->src[1]));
            unsigned gx = (n + 255) / 256;
            void * args[] = { &dst, &a, &b, &n, &nb };
            CUfunction fn = (node->op == GGML_OP_ADD) ? sctx->k.add_f32 : sctx->k.mul_f32;
            return sctx->launch(fn, gx, 1, 256, args);
        }
        case GGML_OP_SCALE: {
            CUdeviceptr src = reinterpret_cast<CUdeviceptr>(node->src[0]->data);
            float s = 1.0f;
            memcpy(&s, node->op_params, sizeof(float));
            unsigned n = static_cast<unsigned>(ggml_nelements(node));
            unsigned gx = (n + 255) / 256;
            void * args[] = { &dst, &src, &s, &n };
            return sctx->launch(sctx->k.scale_f32, gx, 1, 256, args);
        }
        case GGML_OP_CLAMP: {
            CUdeviceptr src = reinterpret_cast<CUdeviceptr>(node->src[0]->data);
            float lo = 0.0f, hi = 0.0f;
            memcpy(&lo, static_cast<const char *>(static_cast<const void *>(node->op_params)), sizeof(float));
            memcpy(&hi, static_cast<const char *>(static_cast<const void *>(node->op_params)) + sizeof(float), sizeof(float));
            unsigned n = static_cast<unsigned>(ggml_nelements(node));
            unsigned gx = (n + 255) / 256;
            void * args[] = { &dst, &src, &lo, &hi, &n };
            return sctx->launch(sctx->k.clamp_f32, gx, 1, 256, args);
        }
        case GGML_OP_UNARY: {
            CUdeviceptr src = reinterpret_cast<CUdeviceptr>(node->src[0]->data);
            unsigned n = static_cast<unsigned>(ggml_nelements(node));
            unsigned gx = (n + 255) / 256;
            void * args[] = { &dst, &src, &n };
            auto uop = ggml_get_unary_op(node);
            CUfunction fn = (uop == GGML_UNARY_OP_SILU) ? sctx->k.silu_f32 :
                            (uop == GGML_UNARY_OP_GELU) ? sctx->k.gelu_f32 :
                                                          sctx->k.relu_f32;
            return sctx->launch(fn, gx, 1, 256, args);
        }
        case GGML_OP_RMS_NORM:
        case GGML_OP_NORM: {
            CUdeviceptr src = reinterpret_cast<CUdeviceptr>(node->src[0]->data);
            unsigned ncols = static_cast<unsigned>(node->src[0]->ne[0]);
            unsigned nrows = static_cast<unsigned>(ggml_nrows(node->src[0]));
            float eps = 1e-5f;
            memcpy(&eps, node->op_params, sizeof(float));
            void * args[] = { &dst, &src, &ncols, &nrows, &eps };
            CUfunction fn = (node->op == GGML_OP_RMS_NORM) ? sctx->k.rms_norm_f32 : sctx->k.norm_f32;
            return sctx->launch(fn, nrows, 1, 128, args);
        }
        case GGML_OP_SOFT_MAX: {
            CUdeviceptr src = reinterpret_cast<CUdeviceptr>(node->src[0]->data);
            unsigned ncols = static_cast<unsigned>(node->src[0]->ne[0]);
            unsigned nrows = static_cast<unsigned>(ggml_nrows(node->src[0]));
            float scale = 1.0f;
            memcpy(&scale, node->op_params, sizeof(float));
            void * args[] = { &dst, &src, &ncols, &nrows, &scale };
            return sctx->launch(sctx->k.soft_max_f32, nrows, 1, 128, args);
        }
        case GGML_OP_GET_ROWS: {
            CUdeviceptr src = reinterpret_cast<CUdeviceptr>(node->src[0]->data);
            CUdeviceptr idx = reinterpret_cast<CUdeviceptr>(node->src[1]->data);
            unsigned ncols = static_cast<unsigned>(node->src[0]->ne[0]);
            unsigned nrows = static_cast<unsigned>(ggml_nelements(node->src[1]));
            void * args[] = { &dst, &src, &idx, &ncols, &nrows };
            return sctx->launch(sctx->k.get_rows_f32, nrows, 1, 128, args);
        }
        case GGML_OP_ROPE: {
            CUdeviceptr src = reinterpret_cast<CUdeviceptr>(node->src[0]->data);
            CUdeviceptr pos = reinterpret_cast<CUdeviceptr>(node->src[1]->data);
            unsigned n_dims = static_cast<unsigned>(node->op_params[1]);
            unsigned ne0 = static_cast<unsigned>(node->src[0]->ne[0]);
            unsigned ne1 = static_cast<unsigned>(node->src[0]->ne[1]);
            unsigned ne2 = static_cast<unsigned>(node->src[0]->ne[2]);
            float freq_base = 10000.0f, freq_scale = 1.0f;
            memcpy(&freq_base,  &node->op_params[5], sizeof(float));
            memcpy(&freq_scale, &node->op_params[6], sizeof(float));
            unsigned bx = (ne0 / 2 + 31) & ~31u;
            if (bx < 32) bx = 32;
            if (bx > 256) bx = 256;
            void * args[] = { &dst, &src, &pos, &n_dims, &ne0, &ne1, &ne2, &freq_base, &freq_scale };
            return sctx->launch(sctx->k.rope_f32, ne1, ne2, bx, args);
        }
        case GGML_OP_MUL_MAT: {
            CUdeviceptr w = reinterpret_cast<CUdeviceptr>(node->src[0]->data);
            CUdeviceptr x = reinterpret_cast<CUdeviceptr>(node->src[1]->data);
            unsigned k = static_cast<unsigned>(node->src[0]->ne[0]);
            unsigned m = static_cast<unsigned>(node->src[0]->ne[1]);
            unsigned n = static_cast<unsigned>(node->src[1]->ne[1]);
            void * args[] = { &dst, &w, &x, &k, &m, &n };
            CUfunction fn = (node->src[0]->type == GGML_TYPE_F32)  ? sctx->k.mul_mat_f32 :
                            (node->src[0]->type == GGML_TYPE_Q4_0) ? sctx->k.mul_mat_q4_0 :
                                                                     sctx->k.mul_mat_q8_0;
            return sctx->launch(fn, m, n, 128, args);
        }
        default:
            return false;
    }
}

static const char * sm11_backend_get_name(ggml_backend_t) {
    return "SM11";
}

static void sm11_backend_free(ggml_backend_t backend) {
    delete backend;
}

static void sm11_backend_synchronize(ggml_backend_t backend) {
    auto * sctx = static_cast<sm11_context *>(backend->context);
    if (sctx) sctx->fence();
}

static enum ggml_status sm11_backend_graph_compute(ggml_backend_t backend, ggml_cgraph * cgraph) {
    auto * sctx = static_cast<sm11_context *>(backend->context);
    if (!sctx || !sctx->ready) return GGML_STATUS_FAILED;
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        if (!sm11_dispatch_node(sctx, cgraph->nodes[i])) {
            return GGML_STATUS_FAILED;
        }
    }
    return sctx->fence() ? GGML_STATUS_SUCCESS : GGML_STATUS_FAILED;
}

static struct ggml_backend_i g_sm11_backend_i = {
    /* .get_name            = */ sm11_backend_get_name,
    /* .free                = */ sm11_backend_free,
    /* .set_tensor_async    = */ nullptr,
    /* .get_tensor_async    = */ nullptr,
    /* .set_tensor_2d_async = */ nullptr,
    /* .get_tensor_2d_async = */ nullptr,
    /* .cpy_tensor_async    = */ nullptr,
    /* .synchronize         = */ sm11_backend_synchronize,
    /* .graph_plan_create   = */ nullptr,
    /* .graph_plan_free     = */ nullptr,
    /* .graph_plan_update   = */ nullptr,
    /* .graph_plan_compute  = */ nullptr,
    /* .graph_compute       = */ sm11_backend_graph_compute,
    /* .event_record        = */ nullptr,
    /* .event_wait          = */ nullptr,
    /* .graph_optimize      = */ nullptr,
};

static ggml_guid_t sm11_backend_guid() {
    static ggml_guid guid = {
        0x86, 0x00, 0x67, 0x00, 0x11, 0x00, 0x65, 0x00,
        0x53, 0x4d, 0x31, 0x31, 0x47, 0x38, 0x34, 0x01
    };
    return &guid;
}

static sm11_context              g_sctx;
static ggml_backend_buffer_type  g_sm11_buft = { g_sm11_buft_i, nullptr, &g_sctx };
static ggml_backend_device       g_sm11_dev;
static ggml_backend_reg          g_sm11_reg;

static const char * sm11_dev_get_name(ggml_backend_dev_t) {
    return "SM11";
}

static const char * sm11_dev_get_description(ggml_backend_dev_t) {
    return g_sctx.dev_name[0] ? g_sctx.dev_name : "NVIDIA GeForce 8600 GT (sm_11 / CUDA 6.5 PTX)";
}

static void sm11_dev_get_memory(ggml_backend_dev_t, size_t * free_mem, size_t * total_mem) {
    if (g_sctx.ready && g_sctx.cu.cuMemGetInfo(free_mem, total_mem) == CUDA_SUCCESS) return;
    if (free_mem)  *free_mem  = 0;
    if (total_mem) *total_mem = 0;
}

static enum ggml_backend_dev_type sm11_dev_get_type(ggml_backend_dev_t) {
    return GGML_BACKEND_DEVICE_TYPE_GPU;
}

static void sm11_dev_get_props(ggml_backend_dev_t dev, ggml_backend_dev_props * props) {
    props->name        = sm11_dev_get_name(dev);
    props->description = sm11_dev_get_description(dev);
    sm11_dev_get_memory(dev, &props->memory_free, &props->memory_total);
    props->type        = GGML_BACKEND_DEVICE_TYPE_GPU;
    props->device_id   = nullptr;
    props->caps        = { false, false, false, false, false };
}

static ggml_backend_t sm11_dev_init_backend(ggml_backend_dev_t dev, const char *) {
    if (!g_sctx.init_device(0)) return nullptr;
    auto * backend = new ggml_backend;
    backend->guid    = sm11_backend_guid();
    backend->iface   = g_sm11_backend_i;
    backend->device  = dev;
    backend->context = &g_sctx;
    return backend;
}

static ggml_backend_buffer_type_t sm11_dev_get_buffer_type(ggml_backend_dev_t) {
    g_sm11_buft.device = &g_sm11_dev;
    return &g_sm11_buft;
}

static bool sm11_dev_supports_op(ggml_backend_dev_t, const ggml_tensor * op) {
    return sm11_supports_op_impl(op);
}

static bool sm11_dev_supports_buft(ggml_backend_dev_t, ggml_backend_buffer_type_t buft) {
    return buft == &g_sm11_buft;
}

static struct ggml_backend_device_i g_sm11_dev_i = {
    /* .get_name             = */ sm11_dev_get_name,
    /* .get_description      = */ sm11_dev_get_description,
    /* .get_memory           = */ sm11_dev_get_memory,
    /* .get_type             = */ sm11_dev_get_type,
    /* .get_props            = */ sm11_dev_get_props,
    /* .init_backend         = */ sm11_dev_init_backend,
    /* .get_buffer_type      = */ sm11_dev_get_buffer_type,
    /* .get_host_buffer_type = */ nullptr,
    /* .buffer_from_host_ptr = */ nullptr,
    /* .supports_op          = */ sm11_dev_supports_op,
    /* .supports_buft        = */ sm11_dev_supports_buft,
    /* .offload_op           = */ nullptr,
    /* .event_new            = */ nullptr,
    /* .event_free           = */ nullptr,
    /* .event_synchronize    = */ nullptr,
};

static const char * sm11_reg_get_name(ggml_backend_reg_t) {
    return "SM11";
}

static size_t sm11_reg_get_device_count(ggml_backend_reg_t) {
    return g_sctx.init_device(0) ? 1 : 0;
}

static ggml_backend_dev_t sm11_reg_get_device(ggml_backend_reg_t, size_t index) {
    if (index != 0 || !g_sctx.init_device(0)) return nullptr;
    return &g_sm11_dev;
}

static struct ggml_backend_reg_i g_sm11_reg_i = {
    /* .get_name         = */ sm11_reg_get_name,
    /* .get_device_count = */ sm11_reg_get_device_count,
    /* .get_device       = */ sm11_reg_get_device,
    /* .get_proc_address = */ nullptr,
};

} // namespace

ggml_backend_reg_t ggml_backend_sm11_reg(void) {
    g_sm11_dev.iface   = g_sm11_dev_i;
    g_sm11_dev.reg     = &g_sm11_reg;
    g_sm11_dev.context = &g_sctx;

    g_sm11_reg.api_version = GGML_BACKEND_API_VERSION;
    g_sm11_reg.iface       = g_sm11_reg_i;
    g_sm11_reg.context     = &g_sctx;
    return &g_sm11_reg;
}

ggml_backend_t ggml_backend_sm11_init(int device) {
    if (device != 0) return nullptr;
    ggml_backend_sm11_reg();
    return sm11_dev_init_backend(&g_sm11_dev, nullptr);
}

bool ggml_backend_is_sm11(ggml_backend_t backend) {
    return backend && ggml_guid_matches(backend->guid, sm11_backend_guid());
}

int ggml_backend_sm11_get_device_count(void) {
    return g_sctx.init_device(0) ? 1 : 0;
}

void ggml_backend_sm11_get_device_description(int device, char * description, size_t description_size) {
    if (!description || description_size == 0) return;
    if (device != 0) { description[0] = '\0'; return; }
    snprintf(description, description_size, "%s", sm11_dev_get_description(&g_sm11_dev));
}

static int ggml_backend_sm11_score(void) {
    return g_sctx.init_device(0) ? 1 : 0;
}

GGML_BACKEND_DL_IMPL(ggml_backend_sm11_reg)
GGML_BACKEND_DL_SCORE_IMPL(ggml_backend_sm11_score)
