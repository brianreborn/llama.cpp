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
#include <fcntl.h>
#include <sched.h>
#include <string>
#include <vector>
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>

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
        const char * candidates[] = {
            env_lib,
            "libcuda.so.1",
            "libcuda.so",
            "/usr/local/lib/libcuda.so.1",
            "/usr/local/lib/libcuda.so",
            "/compat/linux/usr/lib/libcuda.so.1",
            "/compat/linux/usr/lib/libcuda.so",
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

    CUdeviceptr scratch = 0;
    size_t scratch_cap = 0;
    size_t scratch_used = 0;

    void scratch_reset() { scratch_used = 0; }

    bool ensure_scratch() {
        if (scratch) return true;
        size_t free_b = 0, total_b = 0;
        if (cu.cuMemGetInfo(&free_b, &total_b) != CUDA_SUCCESS) return false;
        size_t want = free_b > (32u << 20) ? free_b - (16u << 20) : free_b / 2;
        if (want > (128u << 20)) want = 128u << 20;
        while (want >= (4u << 20)) {
            if (cu.cuMemAlloc(&scratch, want) == CUDA_SUCCESS) {
                scratch_cap = want;
                fprintf(stderr, "ggml-sm11: VRAM scratch %zu MiB of %zu MiB\n",
                        want >> 20, total_b >> 20);
                return true;
            }
            want /= 2;
        }
        return false;
    }

    CUdeviceptr stage_in(const void * host, size_t nbytes) {
        if (!ensure_scratch()) return 0;
        size_t align = (scratch_used + 255u) & ~size_t{255};
        if (nbytes && align + nbytes > scratch_cap) return 0;
        if (nbytes && cu.cuMemcpyHtoD(scratch + align, host, nbytes) != CUDA_SUCCESS) return 0;
        scratch_used = align + nbytes;
        return scratch + align;
    }

    CUdeviceptr stage_out(size_t nbytes) {
        if (!ensure_scratch()) return 0;
        size_t align = (scratch_used + 255u) & ~size_t{255};
        if (align + nbytes > scratch_cap) return 0;
        scratch_used = align + nbytes;
        return scratch + align;
    }

    ~sm11_context() {
        if (scratch && cu.cuMemFree) cu.cuMemFree(scratch);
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
                fprintf(stderr, "ggml-sm11: event fence timed out after %.0f ms; falling back to cuCtxSynchronize\n",
                        SM11_FENCE_TIMEOUT_MS);
                return cu.cuCtxSynchronize() == CUDA_SUCCESS;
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
        Dl_info so;
        std::string beside;
        if (dladdr(reinterpret_cast<const void *>(&ggml_backend_sm11_reg), &so) && so.dli_fname) {
            beside = so.dli_fname;
            auto slash = beside.find_last_of('/');
            if (slash != std::string::npos) beside.resize(slash + 1);
            beside += "kernels_sm11.ptx";
        }
        const char * candidates[] = {
            env_ptx,
            beside.empty() ? nullptr : beside.c_str(),
            "kernels_sm11.ptx",
            "ggml/src/ggml-sm11/kernels_sm11.ptx",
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
    void *         host = nullptr; // DRAM, or a vnode-backed MAP_SHARED file
    size_t         size = 0;
    bool           owned = false;
    bool           vnode = false;
    int            fd = -1;
};

static void sm11_buffer_free(ggml_backend_buffer_t buffer) {
    auto * bctx = static_cast<sm11_buffer_ctx *>(buffer->context);
    if (bctx && bctx->owned && bctx->host) {
        if (bctx->vnode) {
            munmap(bctx->host, bctx->size);
            if (bctx->fd >= 0) close(bctx->fd);
        } else {
            free(bctx->host);
        }
    }
    delete bctx;
}

static void * sm11_buffer_get_base(ggml_backend_buffer_t buffer) {
    auto * bctx = static_cast<sm11_buffer_ctx *>(buffer->context);
    return bctx ? bctx->host : nullptr;
}

static void sm11_buffer_memset_tensor(ggml_backend_buffer_t buffer, ggml_tensor * tensor, uint8_t value, size_t offset, size_t size) {
    (void) buffer;
    if (!tensor->data || !size) return;
    memset(static_cast<char *>(tensor->data) + offset, value, size);
}

static void sm11_buffer_set_tensor(ggml_backend_buffer_t buffer, ggml_tensor * tensor, const void * data, size_t offset, size_t size) {
    (void) buffer;
    if (!tensor->data || !data || !size) return;
    memcpy(static_cast<char *>(tensor->data) + offset, data, size);
}

static void sm11_buffer_get_tensor(ggml_backend_buffer_t buffer, const ggml_tensor * tensor, void * data, size_t offset, size_t size) {
    (void) buffer;
    if (!tensor->data || !data || !size) return;
    memcpy(data, static_cast<const char *>(tensor->data) + offset, size);
}

static bool sm11_buffer_cpy_tensor(ggml_backend_buffer_t buffer, const ggml_tensor * src, ggml_tensor * dst) {
    (void) buffer;
    if (!src->data || !dst->data) return false;
    if (src->buffer && src->buffer->buft == dst->buffer->buft) {
        memcpy(dst->data, src->data, ggml_nbytes(src));
        return true;
    }
    return false;
}

static void sm11_buffer_clear(ggml_backend_buffer_t buffer, uint8_t value) {
    auto * bctx = static_cast<sm11_buffer_ctx *>(buffer->context);
    if (!bctx || !bctx->host || !bctx->size) return;
    memset(bctx->host, value, bctx->size);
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

static void * sm11_host_alloc(size_t size, bool * vnode, int * fd) {
    *vnode = false;
    *fd = -1;
    if (size == 0) return nullptr;
    // Weights that do not fit in the 255 MiB G84 window live in a vnode.
    // The kernel pages that file against DRAM. The VRAM scratch then pages
    // the active tile against DRAM.
    const char * dir = getenv("SM11_PAGE_DIR");
    bool use_vnode = dir || size >= (32u << 20);
    if (use_vnode) {
        char path[512];
        if (dir && *dir) {
            snprintf(path, sizeof(path), "%s/sm11-page-XXXXXX", dir);
        } else {
            snprintf(path, sizeof(path), "/tmp/sm11-page-XXXXXX");
        }
        int f = mkstemp(path);
        if (f >= 0) {
            unlink(path);
            if (ftruncate(f, static_cast<off_t>(size)) == 0) {
                void * p = mmap(nullptr, size, PROT_READ | PROT_WRITE, MAP_SHARED, f, 0);
                if (p != MAP_FAILED) {
                    *vnode = true;
                    *fd = f;
                    return p;
                }
            }
            close(f);
        }
    }
    void * p = nullptr;
    if (posix_memalign(&p, 256, size) != 0) return nullptr;
    return p;
}

static ggml_backend_buffer_t sm11_buft_alloc_buffer(ggml_backend_buffer_type_t buft, size_t size) {
    auto * sctx = static_cast<sm11_context *>(buft->context);
    if (!sctx || !sctx->init_device(0)) return nullptr;
    bool vnode = false;
    int fd = -1;
    void * host = size ? sm11_host_alloc(size, &vnode, &fd) : nullptr;
    if (size && !host) return nullptr;
    auto * bctx = new sm11_buffer_ctx{sctx, host, size, true, vnode, fd};
    return ggml_backend_buffer_init(buft, g_sm11_buffer_i, bctx, size);
}

static size_t sm11_buft_get_alignment(ggml_backend_buffer_type_t) {
    return 256;
}

static size_t sm11_buft_get_max_size(ggml_backend_buffer_type_t buft) {
    auto * sctx = static_cast<sm11_context *>(buft->context);
    if (!sctx || !sctx->init_device(0)) return 0;
    // Logical buffer is DRAM/vnode, not the 255 MiB VRAM window.
    return 64ull << 30;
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

static size_t sm11_row_bytes(ggml_type type, unsigned k) {
    if (type == GGML_TYPE_F32) return (size_t) k * sizeof(float);
    if (type == GGML_TYPE_Q4_0) return (size_t) (k / 32) * 18;
    if (type == GGML_TYPE_Q8_0) return (size_t) (k / 32) * 34;
    return 0;
}

static bool sm11_mul_mat_paged(sm11_context * sctx, ggml_tensor * node) {
    const ggml_tensor * w = node->src[0];
    const ggml_tensor * x = node->src[1];
    unsigned k = static_cast<unsigned>(w->ne[0]);
    unsigned m = static_cast<unsigned>(w->ne[1]);
    unsigned n = static_cast<unsigned>(x->ne[1]);
    size_t rb = sm11_row_bytes(w->type, k);
    if (!rb || !node->data || !w->data || !x->data) return false;
    size_t x_bytes = (size_t) n * k * sizeof(float);
    size_t y_bytes = (size_t) n * m * sizeof(float);
    size_t w_bytes = rb * m;
    if (!sctx->ensure_scratch()) return false;

    auto launch_tile = [&](unsigned row0, unsigned rows, CUdeviceptr dw, CUdeviceptr dx, CUdeviceptr dy) -> bool {
        unsigned mt = rows;
        void * args[] = { &dy, &dw, &dx, &k, &mt, &n };
        CUfunction fn = (w->type == GGML_TYPE_F32)  ? sctx->k.mul_mat_f32 :
                        (w->type == GGML_TYPE_Q4_0) ? sctx->k.mul_mat_q4_0 :
                                                      sctx->k.mul_mat_q8_0;
        return sctx->launch(fn, rows, n, 128, args);
    };

    if (w_bytes + x_bytes + y_bytes <= sctx->scratch_cap) {
        sctx->scratch_reset();
        CUdeviceptr dw = sctx->stage_in(w->data, w_bytes);
        CUdeviceptr dx = sctx->stage_in(x->data, x_bytes);
        CUdeviceptr dy = sctx->stage_out(y_bytes);
        if (!dw || !dx || !dy) return false;
        if (!launch_tile(0, m, dw, dx, dy)) return false;
        if (!sctx->fence()) return false;
        return sctx->cu.cuMemcpyDtoH(node->data, dy, y_bytes) == CUDA_SUCCESS;
    }

    // Page weight rows through the scratch. X stays staged. Y tiles are packed
    // by the kernel as [n, rows] and scattered back into host [n, m].
    if (x_bytes + rb + (size_t) n * sizeof(float) > sctx->scratch_cap) return false;
    sctx->scratch_reset();
    CUdeviceptr dx = sctx->stage_in(x->data, x_bytes);
    if (!dx) return false;
    size_t x_mark = sctx->scratch_used;
    std::vector<float> tile;
    auto * yhost = static_cast<float *>(node->data);
    auto * whost = static_cast<const char *>(w->data);
    unsigned row = 0;
    while (row < m) {
        size_t room = sctx->scratch_cap - x_mark;
        unsigned rows = static_cast<unsigned>(room / (rb + (size_t) n * sizeof(float)));
        if (rows == 0) return false;
        if (rows > m - row) rows = m - row;
        sctx->scratch_used = x_mark;
        CUdeviceptr dw = sctx->stage_in(whost + (size_t) row * rb, rb * rows);
        CUdeviceptr dy = sctx->stage_out((size_t) rows * n * sizeof(float));
        if (!dw || !dy) return false;
        if (!launch_tile(row, rows, dw, dx, dy)) return false;
        if (!sctx->fence()) return false;
        tile.resize((size_t) rows * n);
        if (sctx->cu.cuMemcpyDtoH(tile.data(), dy, tile.size() * sizeof(float)) != CUDA_SUCCESS) return false;
        for (unsigned b = 0; b < n; ++b) {
            memcpy(yhost + (size_t) b * m + row, tile.data() + (size_t) b * rows, rows * sizeof(float));
        }
        row += rows;
    }
    return true;
}

static bool sm11_stage_and_dispatch(sm11_context * sctx, ggml_tensor * node) {
    if (node->op == GGML_OP_MUL_MAT) return sm11_mul_mat_paged(sctx, node);
    if (node->op == GGML_OP_NONE || node->op == GGML_OP_RESHAPE || node->op == GGML_OP_VIEW ||
        node->op == GGML_OP_PERMUTE || node->op == GGML_OP_TRANSPOSE) {
        return true;
    }
    if (!sm11_supports_op_impl(node)) return false;
    size_t need = ggml_nbytes(node);
    for (int i = 0; i < GGML_MAX_SRC && node->src[i]; ++i) need += ggml_nbytes(node->src[i]);
    if (!sctx->ensure_scratch() || need > sctx->scratch_cap) return false;
    sctx->scratch_reset();
    ggml_tensor local = *node;
    ggml_tensor src_local[GGML_MAX_SRC];
    for (int i = 0; i < GGML_MAX_SRC; ++i) {
        if (!node->src[i]) { local.src[i] = nullptr; continue; }
        src_local[i] = *node->src[i];
        size_t nb = ggml_nbytes(node->src[i]);
        CUdeviceptr d = nb ? sctx->stage_in(node->src[i]->data, nb) : 0;
        if (nb && !d) return false;
        src_local[i].data = reinterpret_cast<void *>(d);
        local.src[i] = &src_local[i];
    }
    size_t nb_dst = ggml_nbytes(node);
    CUdeviceptr dst = nb_dst ? sctx->stage_out(nb_dst) : 0;
    if (nb_dst && !dst) return false;
    local.data = reinterpret_cast<void *>(dst);
    if (!sm11_dispatch_node(sctx, &local)) return false;
    if (!sctx->fence()) return false;
    if (nb_dst && sctx->cu.cuMemcpyDtoH(node->data, dst, nb_dst) != CUDA_SUCCESS) return false;
    return true;
}

static enum ggml_status sm11_backend_graph_compute(ggml_backend_t backend, ggml_cgraph * cgraph) {
    auto * sctx = static_cast<sm11_context *>(backend->context);
    if (!sctx || !sctx->ready) return GGML_STATUS_FAILED;
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        if (!sm11_stage_and_dispatch(sctx, cgraph->nodes[i])) {
            return GGML_STATUS_FAILED;
        }
    }
    return GGML_STATUS_SUCCESS;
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


static ggml_backend_buffer_t sm11_dev_buffer_from_host_ptr(ggml_backend_dev_t dev, void * ptr, size_t size, size_t max_tensor_size) {
    (void) max_tensor_size;
    auto * sctx = static_cast<sm11_context *>(dev->context);
    if (!sctx || !ptr || !sctx->init_device(0)) return nullptr;
    auto * bctx = new sm11_buffer_ctx{sctx, ptr, size, false, false, -1};
    g_sm11_buft.device = dev;
    return ggml_backend_buffer_init(&g_sm11_buft, g_sm11_buffer_i, bctx, size);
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
    /* .buffer_from_host_ptr = */ sm11_dev_buffer_from_host_ptr,
    /* .supports_op          = */ sm11_dev_supports_op,
    /* .supports_buft        = */ sm11_dev_supports_buft,
    /* .offload_op           = */ sm11_dev_supports_op,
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
