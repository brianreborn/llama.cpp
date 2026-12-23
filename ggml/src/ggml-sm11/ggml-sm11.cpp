// ggml-sm11: Full GGML backend for legacy NVIDIA GPUs (G84 / GeForce 8600 GT, sm_11, CUDA 6.5 / nvidia-340).
// Uses the CUDA Driver API via dlopen + pure PTX 4.1 kernels (kernels_sm11.ptx), with a bounded
// 5000 ms event fence matching familia/gpu-legacy/sm11_shim.c.

#include "ggml-sm11.h"
#include "ggml-backend-impl.h"
#include "ggml-impl.h"
#include "sm11_align.h"
#include "sm11_host.h"
#include "sm11_iface.h"
#include "sm11_nvso.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <sched.h>
#include <string>
#include <time.h>
#include <unistd.h>
#include <vector>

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
    CUfunction sub_f32        = nullptr;
    CUfunction sigmoid_f32    = nullptr;
    CUfunction ssm_conv_f32   = nullptr;
    CUfunction soft_max_mask_f32 = nullptr;
    CUfunction dequant_q4_K   = nullptr;
    CUfunction mul_mat_q4_K   = nullptr;
    CUfunction rope_neox_f32  = nullptr;
    CUfunction add_bcast_f32  = nullptr;
    CUfunction mul_bcast_f32  = nullptr;
    CUfunction f16_to_f32     = nullptr;
    CUfunction flash_attn_ext_f32 = nullptr;
    CUfunction flash_kq_tile_f32 = nullptr;
    CUfunction flash_online_update_f32 = nullptr;
    CUfunction flash_softmax_step_f32 = nullptr;
    CUfunction flash_online_update_dev_f32 = nullptr;
    CUfunction flash_scale_from_l_f32 = nullptr;
    CUfunction dequant_q5_K   = nullptr;
    CUfunction dequant_q6_K   = nullptr;
    CUfunction cpy_strided_f32 = nullptr;
    CUfunction concat_f32     = nullptr;
    CUfunction pad_f32        = nullptr;
};

struct sm11_context {
    cuda_driver_api cu;
    CUdevice        dev   = 0;
    CUcontext       ctx   = nullptr;
    CUmodule        mod   = nullptr;
    CUevent         fev   = nullptr;
    sm11_kernels    k;
    sm11_hvvram_state * pager = nullptr;
    CUdeviceptr     scratch = 0;
    size_t          scratch_bytes = 0;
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
        SM11_KERN(sub_f32,      "sm11_sub_f32");
        SM11_KERN(sigmoid_f32,  "sm11_sigmoid_f32");
        SM11_KERN(ssm_conv_f32, "sm11_ssm_conv_f32");
        SM11_KERN(soft_max_mask_f32, "sm11_soft_max_mask_f32");
        SM11_KERN(dequant_q4_K, "sm11_dequant_q4_K");
        SM11_KERN(mul_mat_q4_K, "sm11_mul_mat_q4_K");
        SM11_KERN(rope_neox_f32, "sm11_rope_neox_f32");
        SM11_KERN(add_bcast_f32, "sm11_add_bcast_f32");
        SM11_KERN(mul_bcast_f32, "sm11_mul_bcast_f32");
        SM11_KERN(f16_to_f32,   "sm11_f16_to_f32");
        SM11_KERN(flash_attn_ext_f32, "sm11_flash_attn_ext_f32");
        SM11_KERN(flash_kq_tile_f32, "sm11_flash_kq_tile_f32");
        SM11_KERN(flash_online_update_f32, "sm11_flash_online_update_f32");
        SM11_KERN(flash_softmax_step_f32, "sm11_flash_softmax_step_f32");
        SM11_KERN(flash_online_update_dev_f32, "sm11_flash_online_update_dev_f32");
        SM11_KERN(flash_scale_from_l_f32, "sm11_flash_scale_from_l_f32");
        SM11_KERN(dequant_q5_K, "sm11_dequant_q5_K");
        SM11_KERN(dequant_q6_K, "sm11_dequant_q6_K");
        SM11_KERN(cpy_strided_f32, "sm11_cpy_strided_f32");
        SM11_KERN(concat_f32, "sm11_concat_f32");
        SM11_KERN(pad_f32, "sm11_pad_f32");
        #undef SM11_KERN

        if (cu.cuEventCreate && cu.cuEventRecord && cu.cuEventQuery) {
            if (cu.cuEventCreate(&fev, CU_EVENT_DISABLE_TIMING) != CUDA_SUCCESS) {
                fev = nullptr;
            }
        }
        scratch_bytes = sm11_dual_align_up(8u * 1024u * 1024u);
        if (cu.cuMemAlloc(&scratch, scratch_bytes) != CUDA_SUCCESS) {
            scratch = 0;
            scratch_bytes = 0;
        }
        {
            static sm11_cuda_api api;
            api.cuMemcpyHtoD = reinterpret_cast<int (*)(unsigned long long, const void *, size_t)>(cu.cuMemcpyHtoD);
            api.cuMemcpyDtoH = reinterpret_cast<int (*)(void *, unsigned long long, size_t)>(cu.cuMemcpyDtoH);
            api.cuMemAlloc   = reinterpret_cast<int (*)(unsigned long long *, size_t)>(cu.cuMemAlloc);
            api.cuMemFree    = reinterpret_cast<int (*)(unsigned long long)>(cu.cuMemFree);
            pager = sm11_hvvram_create(&api);
        }
        ready = true;
        fprintf(stderr, "ggml-sm11: initialized %s (sm_%d%d), extra+flash kernels loaded, dual_align=%zu cache_line=%d\n",
                dev_name, cc_major, cc_minor, sm11_dual_align(), SM11_CACHE_LINE_SIZE);
        return true;
    }

    ~sm11_context() {
        sm11_hvvram_destroy(pager);
        pager = nullptr;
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
        return launch3(fn, gx, gy, 1, bx, args);
    }

    bool launch3(CUfunction fn, unsigned gx, unsigned gy, unsigned gz, unsigned bx, void ** args) {
        if (!ready || !fn) return false;
        CUresult r = cu.cuLaunchKernel(fn, gx, gy, gz, bx, 1, 1, 0, nullptr, args, nullptr);
        if (r != CUDA_SUCCESS) {
            fprintf(stderr, "ggml-sm11: cuLaunchKernel failed (%d)\n", r);
            return false;
        }
        return true;
    }

private:
    static std::string read_file(const char * p) {
        if (!p || !*p) return {};
        FILE * f = fopen(p, "rb");
        if (!f) return {};
        fseek(f, 0, SEEK_END);
        long sz = ftell(f);
        fseek(f, 0, SEEK_SET);
        if (sz <= 0) { fclose(f); return {}; }
        std::string buf(static_cast<size_t>(sz), '\0');
        bool ok = fread(&buf[0], 1, static_cast<size_t>(sz), f) == static_cast<size_t>(sz);
        fclose(f);
        return ok ? buf : std::string();
    }

    static std::string dir_of(const char * p) {
        std::string s(p);
        auto n = s.find_last_of("/\\");
        return n == std::string::npos ? std::string(".") : s.substr(0, n);
    }

    static std::string load_ptx() {
        const char * env_ptx = getenv("SM11_PTX");
        const char * candidates[] = {
            env_ptx,
            "kernels_sm11.ptx",
            "ggml/src/ggml-sm11/kernels_sm11.ptx",
            "/usr/home/green/brianreborn/familia-0.6.0/src/familia/code-bootstraps-llama.cpp/llama.cpp/ggml/src/ggml-sm11/kernels_sm11.ptx",
            "/usr/home/green/repos/llama.cpp/ggml/src/ggml-sm11/kernels_sm11.ptx",
        };
        for (const char * p : candidates) {
            std::string base = read_file(p);
            if (base.empty()) continue;
            std::string dir = dir_of(p);
            std::string extra = read_file((dir + "/kernels_sm11_extra.ptx").c_str());
            std::string fattn = read_file((dir + "/kernels_sm11_fattn.ptx").c_str());
            std::string kquant = read_file((dir + "/kernels_sm11_kquant.ptx").c_str());
            if (extra.empty()) extra = read_file("kernels_sm11_extra.ptx");
            if (fattn.empty()) fattn = read_file("kernels_sm11_fattn.ptx");
            if (kquant.empty()) kquant = read_file("kernels_sm11_kquant.ptx");
            if (fattn.empty()) {
                fattn = read_file("/usr/home/green/brianreborn/familia-0.6.0/src/familia/code-bootstraps-llama.cpp/llama.cpp/ggml/src/ggml-sm11/kernels_sm11_fattn.ptx");
            }
            if (kquant.empty()) {
                kquant = read_file("/usr/home/green/brianreborn/familia-0.6.0/src/familia/code-bootstraps-llama.cpp/llama.cpp/ggml/src/ggml-sm11/kernels_sm11_kquant.ptx");
            }
            if (extra.empty()) {
                extra = read_file("/usr/home/green/brianreborn/familia-0.6.0/src/familia/code-bootstraps-llama.cpp/llama.cpp/ggml/src/ggml-sm11/kernels_sm11_extra.ptx");
            }
            base += "\n";
            base += extra;
            base += "\n";
            base += fattn;
            base += "\n";
            base += kquant;
            return base;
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
    size = sm11_dual_align_up(size);
    if (size > 0 && sctx->cu.cuMemAlloc(&ptr, size) != CUDA_SUCCESS) {
        return nullptr;
    }
    auto * bctx = new sm11_buffer_ctx{sctx, ptr, size};
    return ggml_backend_buffer_init(buft, g_sm11_buffer_i, bctx, size);
}

static size_t sm11_buft_get_alignment(ggml_backend_buffer_type_t) {
    return sm11_dual_align();
}

static size_t sm11_buft_get_alloc_size(ggml_backend_buffer_type_t, const ggml_tensor * tensor) {
    return sm11_dual_align_up(ggml_nbytes(tensor));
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
    /* .get_alloc_size   = */ sm11_buft_get_alloc_size,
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
        case GGML_OP_DUP:
            return op->src[0]->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32;
        case GGML_OP_CONCAT:
            return op->src[0] && op->src[1] &&
                   op->src[0]->type == GGML_TYPE_F32 &&
                   op->src[1]->type == GGML_TYPE_F32 &&
                   op->type == GGML_TYPE_F32;
        case GGML_OP_PAD:
            return op->src[0]->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32;
        case GGML_OP_ADD:
        case GGML_OP_MUL:
        case GGML_OP_SUB:
            return op->src[0]->type == GGML_TYPE_F32 &&
                   op->src[1]->type == GGML_TYPE_F32 &&
                   op->type == GGML_TYPE_F32 &&
                   ggml_is_contiguous(op->src[0]);
        case GGML_OP_SCALE:
        case GGML_OP_CLAMP:
            return op->src[0]->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32 &&
                   ggml_is_contiguous(op->src[0]);
        case GGML_OP_UNARY: {
            if (op->src[0]->type != GGML_TYPE_F32 || op->type != GGML_TYPE_F32 ||
                !ggml_is_contiguous(op->src[0])) return false;
            auto uop = ggml_get_unary_op(op);
            return uop == GGML_UNARY_OP_SILU || uop == GGML_UNARY_OP_GELU ||
                   uop == GGML_UNARY_OP_RELU || uop == GGML_UNARY_OP_SIGMOID;
        }
        case GGML_OP_RMS_NORM:
        case GGML_OP_NORM:
            return op->src[0]->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32 &&
                   ggml_is_contiguous(op->src[0]);
        case GGML_OP_SOFT_MAX:
            return op->src[0]->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32 &&
                   ggml_is_contiguous(op->src[0]) &&
                   (op->src[1] == nullptr || op->src[1]->type == GGML_TYPE_F32 ||
                    op->src[1]->type == GGML_TYPE_F16);
        case GGML_OP_SSM_CONV:
            return op->src[0]->type == GGML_TYPE_F32 && op->src[1]->type == GGML_TYPE_F32 &&
                   op->type == GGML_TYPE_F32;
        case GGML_OP_FLASH_ATTN_EXT:
            return op->src[0] && op->src[0]->type == GGML_TYPE_F32 &&
                   op->src[1] && (op->src[1]->type == GGML_TYPE_F32 || op->src[1]->type == GGML_TYPE_F16) &&
                   op->src[2] && (op->src[2]->type == GGML_TYPE_F32 || op->src[2]->type == GGML_TYPE_F16) &&
                   op->type == GGML_TYPE_F32 &&
                   op->src[0]->ne[0] <= 128 && op->src[2]->ne[0] <= 128;
        case GGML_OP_GET_ROWS:
            if (op->src[1]->type != GGML_TYPE_I32 || op->type != GGML_TYPE_F32) return false;
            if (op->src[0]->type == GGML_TYPE_F32) return ggml_is_contiguous(op->src[0]);
            return (op->src[0]->type == GGML_TYPE_Q4_K ||
                    op->src[0]->type == GGML_TYPE_Q5_K ||
                    op->src[0]->type == GGML_TYPE_Q6_K) &&
                   (op->src[0]->ne[0] % 256 == 0);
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
            if ((a->type == GGML_TYPE_Q4_K || a->type == GGML_TYPE_Q5_K ||
                 a->type == GGML_TYPE_Q6_K) && (a->ne[0] % 256 == 0)) return true;
            return false;
        }
        default:
            return false;
    }
}

static bool sm11_upload_tensor(sm11_context * sctx, const ggml_tensor * t,
                              CUdeviceptr * out, bool * owned) {
    *owned = false;
    if (!t || !t->data) { *out = 0; return true; }
    if (!sm11_tensor_on_host(t)) {
        *out = reinterpret_cast<CUdeviceptr>(t->data);
        return true;
    }
    size_t nb = sm11_dual_align_up(ggml_nbytes(t));
    if (sctx->cu.cuMemAlloc(out, nb) != CUDA_SUCCESS) return false;
    *owned = true;
    return sctx->cu.cuMemcpyHtoD(*out, t->data, ggml_nbytes(t)) == CUDA_SUCCESS;
}

static bool sm11_is_kquant(enum ggml_type t) {
    return t == GGML_TYPE_Q4_K || t == GGML_TYPE_Q5_K || t == GGML_TYPE_Q6_K;
}

static CUfunction sm11_kquant_dequant(sm11_context * sctx, enum ggml_type t) {
    if (t == GGML_TYPE_Q5_K) return sctx->k.dequant_q5_K;
    if (t == GGML_TYPE_Q6_K) return sctx->k.dequant_q6_K;
    return sctx->k.dequant_q4_K;
}

static bool sm11_dispatch_dev(sm11_context * sctx, ggml_tensor * node);

static bool sm11_dispatch_node(sm11_context * sctx, ggml_tensor * node) {
    if (node->op == GGML_OP_MUL_MAT || node->op == GGML_OP_FLASH_ATTN_EXT ||
        node->op == GGML_OP_GET_ROWS ||
        node->op == GGML_OP_NONE || node->op == GGML_OP_RESHAPE ||
        node->op == GGML_OP_VIEW || node->op == GGML_OP_PERMUTE ||
        node->op == GGML_OP_TRANSPOSE) {
        return sm11_dispatch_dev(sctx, node);
    }
    CUdeviceptr tmp_src[GGML_MAX_SRC] = {};
    bool owned_src[GGML_MAX_SRC] = {};
    void * saved_src[GGML_MAX_SRC] = {};
    void * saved_dst = node->data;
    CUdeviceptr tmp_dst = 0;
    bool owned_dst = false;
    bool ok = true;
    for (int i = 0; i < GGML_MAX_SRC && ok; ++i) {
        saved_src[i] = node->src[i] ? node->src[i]->data : nullptr;
        if (!node->src[i] || !node->src[i]->data || !sm11_tensor_on_host(node->src[i])) continue;
        ok = sm11_upload_tensor(sctx, node->src[i], &tmp_src[i], &owned_src[i]);
        if (ok) node->src[i]->data = reinterpret_cast<void *>(tmp_src[i]);
    }
    if (ok && node->data && sm11_tensor_on_host(node)) {
        ok = sctx->cu.cuMemAlloc(&tmp_dst, sm11_dual_align_up(ggml_nbytes(node))) == CUDA_SUCCESS;
        owned_dst = ok;
        if (ok) node->data = reinterpret_cast<void *>(tmp_dst);
    }
    if (ok) ok = sm11_dispatch_dev(sctx, node);
    if (ok && owned_dst) {
        ok = sctx->fence() &&
             sctx->cu.cuMemcpyDtoH(saved_dst, tmp_dst, ggml_nbytes(node)) == CUDA_SUCCESS;
    }
    node->data = saved_dst;
    if (owned_dst) sctx->cu.cuMemFree(tmp_dst);
    for (int i = 0; i < GGML_MAX_SRC; ++i) {
        if (node->src[i]) node->src[i]->data = saved_src[i];
        if (owned_src[i]) sctx->cu.cuMemFree(tmp_src[i]);
    }
    return ok;
}

static bool sm11_dispatch_dev(sm11_context * sctx, ggml_tensor * node) {
    CUdeviceptr dst = reinterpret_cast<CUdeviceptr>(node->data);
    switch (node->op) {
        case GGML_OP_NONE:
        case GGML_OP_RESHAPE:
        case GGML_OP_VIEW:
        case GGML_OP_PERMUTE:
        case GGML_OP_TRANSPOSE:
            return true;

        case GGML_OP_DUP:
        case GGML_OP_CPY:
        case GGML_OP_CONT: {
            const ggml_tensor * src0 = node->src[0];
            CUdeviceptr src = reinterpret_cast<CUdeviceptr>(src0->data);
            unsigned n = static_cast<unsigned>(ggml_nelements(node));
            unsigned gx = (n + 255) / 256;
            if (ggml_is_contiguous(src0) && ggml_is_contiguous(node)) {
                void * args[] = { &dst, &src, &n };
                return sctx->launch(sctx->k.cpy_f32, gx, 1, 256, args);
            }
            unsigned ne0 = (unsigned) src0->ne[0], ne1 = (unsigned) src0->ne[1];
            unsigned ne2 = (unsigned) src0->ne[2], ne3 = (unsigned) src0->ne[3];
            uint64_t nb0 = src0->nb[0], nb1 = src0->nb[1], nb2 = src0->nb[2], nb3 = src0->nb[3];
            void * args[] = { &dst, &src, &ne0, &ne1, &ne2, &ne3, &nb0, &nb1, &nb2, &nb3, &n };
            return sctx->launch(sctx->k.cpy_strided_f32, gx, 1, 256, args);
        }
        case GGML_OP_CONCAT: {
            const ggml_tensor * a = node->src[0];
            const ggml_tensor * b = node->src[1];
            CUdeviceptr sa = reinterpret_cast<CUdeviceptr>(a->data);
            CUdeviceptr sb = reinterpret_cast<CUdeviceptr>(b->data);
            unsigned n = (unsigned) ggml_nelements(node);
            unsigned gx = (n + 255) / 256;
            unsigned ne0 = (unsigned) node->ne[0], ne1 = (unsigned) node->ne[1];
            unsigned ne2 = (unsigned) node->ne[2], ne3 = (unsigned) node->ne[3];
            int32_t dim = node->op_params[0];
            unsigned udim = (unsigned) dim;
            unsigned a0 = (unsigned) a->ne[0], a1 = (unsigned) a->ne[1];
            unsigned a2 = (unsigned) a->ne[2], a3 = (unsigned) a->ne[3];
            uint64_t a_nb0 = a->nb[0], a_nb1 = a->nb[1], a_nb2 = a->nb[2], a_nb3 = a->nb[3];
            uint64_t b_nb0 = b->nb[0], b_nb1 = b->nb[1], b_nb2 = b->nb[2], b_nb3 = b->nb[3];
            void * args[] = {
                &dst, &sa, &sb, &ne0, &ne1, &ne2, &ne3, &udim,
                &a0, &a1, &a2, &a3,
                &a_nb0, &a_nb1, &a_nb2, &a_nb3,
                &b_nb0, &b_nb1, &b_nb2, &b_nb3, &n
            };
            return sctx->launch(sctx->k.concat_f32, gx, 1, 256, args);
        }
        case GGML_OP_PAD: {
            const ggml_tensor * src0 = node->src[0];
            if (node->op_params[8]) return false;
            CUdeviceptr src = reinterpret_cast<CUdeviceptr>(src0->data);
            unsigned n = (unsigned) ggml_nelements(node);
            unsigned gx = (n + 255) / 256;
            unsigned ne0 = (unsigned) node->ne[0], ne1 = (unsigned) node->ne[1];
            unsigned ne2 = (unsigned) node->ne[2], ne3 = (unsigned) node->ne[3];
            unsigned ne00 = (unsigned) src0->ne[0], ne01 = (unsigned) src0->ne[1];
            unsigned ne02 = (unsigned) src0->ne[2], ne03 = (unsigned) src0->ne[3];
            unsigned lp0 = (unsigned) node->op_params[0], lp1 = (unsigned) node->op_params[2];
            unsigned lp2 = (unsigned) node->op_params[4], lp3 = (unsigned) node->op_params[6];
            uint64_t nb0 = src0->nb[0], nb1 = src0->nb[1], nb2 = src0->nb[2], nb3 = src0->nb[3];
            void * args[] = {
                &dst, &src, &ne0, &ne1, &ne2, &ne3,
                &ne00, &ne01, &ne02, &ne03,
                &lp0, &lp1, &lp2, &lp3,
                &nb0, &nb1, &nb2, &nb3, &n
            };
            return sctx->launch(sctx->k.pad_f32, gx, 1, 256, args);
        }
        case GGML_OP_ADD:
        case GGML_OP_MUL:
        case GGML_OP_SUB: {
            CUdeviceptr a = reinterpret_cast<CUdeviceptr>(node->src[0]->data);
            CUdeviceptr b = reinterpret_cast<CUdeviceptr>(node->src[1]->data);
            unsigned n  = static_cast<unsigned>(ggml_nelements(node));
            unsigned gx = (n + 255) / 256;
            const bool same = ggml_nelements(node->src[0]) == ggml_nelements(node->src[1]);
            if (node->op == GGML_OP_SUB) {
                unsigned nb = static_cast<unsigned>(ggml_nelements(node->src[1]));
                void * args[] = { &dst, &a, &b, &n, &nb };
                return sctx->launch(sctx->k.sub_f32, gx, 1, 256, args);
            }
            if (same && ggml_is_contiguous(node->src[1])) {
                unsigned nb = static_cast<unsigned>(ggml_nelements(node->src[1]));
                void * args[] = { &dst, &a, &b, &n, &nb };
                CUfunction fn = (node->op == GGML_OP_ADD) ? sctx->k.add_f32 : sctx->k.mul_f32;
                return sctx->launch(fn, gx, 1, 256, args);
            }
            unsigned ne0 = (unsigned) node->ne[0], ne1 = (unsigned) node->ne[1];
            unsigned ne2 = (unsigned) node->ne[2], ne3 = (unsigned) node->ne[3];
            unsigned nb0 = (unsigned) node->src[1]->ne[0], nb1 = (unsigned) node->src[1]->ne[1];
            unsigned nb2 = (unsigned) node->src[1]->ne[2], nb3 = (unsigned) node->src[1]->ne[3];
            void * args[] = { &dst, &a, &b, &ne0, &ne1, &ne2, &ne3, &nb0, &nb1, &nb2, &nb3 };
            CUfunction fn = (node->op == GGML_OP_ADD) ? sctx->k.add_bcast_f32 : sctx->k.mul_bcast_f32;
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
                            (uop == GGML_UNARY_OP_SIGMOID) ? sctx->k.sigmoid_f32 :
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
            if (node->src[1] && node->src[1]->type == GGML_TYPE_F32) {
                CUdeviceptr mask = reinterpret_cast<CUdeviceptr>(node->src[1]->data);
                void * args[] = { &dst, &src, &mask, &ncols, &nrows, &scale };
                return sctx->launch(sctx->k.soft_max_mask_f32, nrows, 1, 128, args);
            }
            if (node->src[1] && node->src[1]->type == GGML_TYPE_F16) {
                if (!sctx->scratch) return false;
                unsigned mn = (unsigned) ggml_nelements(node->src[1]);
                size_t need = sm11_dual_align_up((size_t) mn * sizeof(float));
                if (need > sctx->scratch_bytes) return false;
                CUdeviceptr msrc = reinterpret_cast<CUdeviceptr>(node->src[1]->data);
                CUdeviceptr mask = sctx->scratch;
                void * cargs[] = { &mask, &msrc, &mn };
                if (!sctx->launch(sctx->k.f16_to_f32, (mn + 255) / 256, 1, 256, cargs)) return false;
                void * args[] = { &dst, &src, &mask, &ncols, &nrows, &scale };
                return sctx->launch(sctx->k.soft_max_mask_f32, nrows, 1, 128, args);
            }
            void * args[] = { &dst, &src, &ncols, &nrows, &scale };
            return sctx->launch(sctx->k.soft_max_f32, nrows, 1, 128, args);
        }
        case GGML_OP_SSM_CONV: {
            CUdeviceptr sx = reinterpret_cast<CUdeviceptr>(node->src[0]->data);
            CUdeviceptr c  = reinterpret_cast<CUdeviceptr>(node->src[1]->data);
            unsigned nc  = (unsigned) node->src[1]->ne[0];
            unsigned ncs = (unsigned) node->src[0]->ne[0];
            unsigned nr  = (unsigned) node->src[0]->ne[1];
            unsigned nt  = (unsigned) node->ne[1];
            unsigned ns  = (unsigned) node->ne[2];
            unsigned n   = nr * nt * ns;
            unsigned gx  = (n + 255) / 256;
            void * args[] = { &dst, &sx, &c, &nc, &ncs, &nr, &nt, &ns };
            return sctx->launch(sctx->k.ssm_conv_f32, gx, 1, 256, args);
        }
        case GGML_OP_GET_ROWS: {
            const ggml_tensor * wt = node->src[0];
            const ggml_tensor * it = node->src[1];
            unsigned ncols = static_cast<unsigned>(wt->ne[0]);
            unsigned nrows = static_cast<unsigned>(ggml_nelements(it));
            CUdeviceptr idx = 0;
            bool idx_owned = false;
            if (!sm11_upload_tensor(sctx, it, &idx, &idx_owned)) return false;
            if (wt->type == GGML_TYPE_F32 && !sm11_tensor_on_host(wt) &&
                !sm11_tensor_on_host(node)) {
                CUdeviceptr src = reinterpret_cast<CUdeviceptr>(wt->data);
                void * args[] = { &dst, &src, &idx, &ncols, &nrows };
                bool ok = sctx->launch(sctx->k.get_rows_f32, nrows, 1, 128, args);
                if (idx_owned) sctx->cu.cuMemFree(idx);
                return ok;
            }
            std::vector<int32_t> ids(nrows);
            if (sctx->cu.cuMemcpyDtoH(ids.data(), idx, nrows * sizeof(int32_t)) != CUDA_SUCCESS) {
                if (idx_owned) sctx->cu.cuMemFree(idx);
                return false;
            }
            if (idx_owned) sctx->cu.cuMemFree(idx);
            const size_t row_w = ggml_row_size(wt->type, wt->ne[0]);
            const size_t row_f = (size_t) ncols * sizeof(float);
            CUdeviceptr ddev = dst;
            bool d_owned = false;
            if (sm11_tensor_on_host(node)) {
                if (sctx->cu.cuMemAlloc(&ddev, sm11_dual_align_up(ggml_nbytes(node))) != CUDA_SUCCESS) return false;
                d_owned = true;
            }
            bool ok = true;
            for (unsigned r = 0; ok && r < nrows; ++r) {
                int32_t id = ids[r];
                if (id < 0 || id >= wt->ne[1]) { ok = false; break; }
                const void * host_row = (const char *) wt->data + (size_t) id * row_w;
                CUdeviceptr qrow = 0;
                bool q_owned = false;
                if (sm11_tensor_on_host(wt)) {
                    if (!sctx->pager) { ok = false; break; }
                    unsigned long long arena = sm11_hvvram_arena(sctx->pager);
                    if (!sm11_hvvram_stage_block(sctx->pager, host_row, row_w, arena, nullptr, 0)) {
                        ok = false;
                        break;
                    }
                    qrow = arena;
                } else {
                    qrow = reinterpret_cast<CUdeviceptr>(wt->data) + (CUdeviceptr) ((size_t) id * row_w);
                }
                CUdeviceptr drow = ddev + (CUdeviceptr) ((size_t) r * row_f);
                if (wt->type == GGML_TYPE_F32) {
                    ok = sctx->cu.cuMemcpyDtoD(drow, qrow, row_f) == CUDA_SUCCESS;
                } else {
                    if (!sctx->scratch || sm11_dual_align_up(row_f) > sctx->scratch_bytes) { ok = false; break; }
                    unsigned nel = ncols;
                    void * dargs[] = { &drow, &qrow, &nel };
                    unsigned gx = (nel + 255) / 256;
                    ok = sctx->launch(sm11_kquant_dequant(sctx, wt->type), gx, 1, 256, dargs);
                }
                (void) q_owned;
            }
            if (ok && d_owned) {
                ok = sctx->fence() &&
                     sctx->cu.cuMemcpyDtoH(node->data, ddev, ggml_nbytes(node)) == CUDA_SUCCESS;
            }
            if (d_owned) sctx->cu.cuMemFree(ddev);
            return ok;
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
            const int mode = node->op_params[2];
            void * args[] = { &dst, &src, &pos, &n_dims, &ne0, &ne1, &ne2, &freq_base, &freq_scale };
            CUfunction fn = (mode & GGML_ROPE_TYPE_NEOX) ? sctx->k.rope_neox_f32 : sctx->k.rope_f32;
            if (mode & GGML_ROPE_TYPE_NEOX) {
                bx = (ne0 + 31) & ~31u;
                if (bx < 32) bx = 32;
                if (bx > 256) bx = 256;
            }
            return sctx->launch(fn, ne1, ne2, bx, args);
        }
        case GGML_OP_MUL_MAT: {
            const ggml_tensor * wt = node->src[0];
            const ggml_tensor * xt = node->src[1];
            unsigned k = static_cast<unsigned>(wt->ne[0]);
            unsigned m = static_cast<unsigned>(wt->ne[1]);
            unsigned n = static_cast<unsigned>(xt->ne[1]);
            const bool w_host = sm11_tensor_on_host(wt);
            const bool x_host = sm11_tensor_on_host(xt);
            const bool d_host = sm11_tensor_on_host(node);
            const size_t q4k_f32 = (size_t) k * (size_t) m * sizeof(float);
            const bool q4k_fits = !sm11_is_kquant(wt->type) ||
                                  sm11_dual_align_up(q4k_f32) <= sctx->scratch_bytes;
            if (!w_host && !x_host && !d_host && q4k_fits) {
                CUdeviceptr w = reinterpret_cast<CUdeviceptr>(wt->data);
                CUdeviceptr x = reinterpret_cast<CUdeviceptr>(xt->data);
                if (sm11_is_kquant(wt->type)) {
                    if (!sctx->scratch) return false;
                    unsigned nel = k * m;
                    CUdeviceptr srcq = w;
                    void * dargs[] = { &sctx->scratch, &srcq, &nel };
                    unsigned gx = (nel + 255) / 256;
                    if (!sctx->launch(sm11_kquant_dequant(sctx, wt->type), gx, 1, 256, dargs)) return false;
                    CUdeviceptr wf = sctx->scratch;
                    void * args[] = { &dst, &wf, &x, &k, &m, &n };
                    return sctx->launch(sctx->k.mul_mat_f32, m, n, 128, args);
                }
                void * args[] = { &dst, &w, &x, &k, &m, &n };
                CUfunction fn = (wt->type == GGML_TYPE_F32)  ? sctx->k.mul_mat_f32 :
                                (wt->type == GGML_TYPE_Q4_0) ? sctx->k.mul_mat_q4_0 :
                                                               sctx->k.mul_mat_q8_0;
                return sctx->launch(fn, m, n, 128, args);
            }
            /* Host weights or oversized Q4_K: tile through the HVVRAM arena. */
            if (!sctx->pager || !sctx->scratch) return false;
            unsigned long long arena = sm11_hvvram_arena(sctx->pager);
            size_t arena_bytes = sm11_hvvram_arena_bytes(sctx->pager);
            if (!arena || arena_bytes == 0) return false;
            sm11_hvvram_note_weight_stream(wt->data, ggml_nbytes(wt));

            CUdeviceptr xdev = 0;
            bool x_owned = false;
            size_t xbytes = ggml_nbytes(xt);
            if (x_host) {
                if (sctx->cu.cuMemAlloc(&xdev, sm11_dual_align_up(xbytes)) != CUDA_SUCCESS) return false;
                x_owned = true;
                if (sctx->cu.cuMemcpyHtoD(xdev, xt->data, xbytes) != CUDA_SUCCESS) {
                    sctx->cu.cuMemFree(xdev);
                    return false;
                }
            } else {
                xdev = reinterpret_cast<CUdeviceptr>(xt->data);
            }

            CUdeviceptr ddev = dst;
            bool d_owned = false;
            size_t dbytes = ggml_nbytes(node);
            if (d_host) {
                if (sctx->cu.cuMemAlloc(&ddev, sm11_dual_align_up(dbytes)) != CUDA_SUCCESS) {
                    if (x_owned) sctx->cu.cuMemFree(xdev);
                    return false;
                }
                d_owned = true;
            }

            const size_t row_w = ggml_row_size(wt->type, wt->ne[0]);
            const size_t row_f32 = (size_t) k * sizeof(float);
            unsigned rows_q = row_w ? (unsigned) (arena_bytes / row_w) : 1;
            if (rows_q < 1) rows_q = 1;
            unsigned rows_f = row_f32 ? (unsigned) (sctx->scratch_bytes / row_f32) : 1;
            if (rows_f < 1) rows_f = 1;
            unsigned tile_rows = rows_q < rows_f ? rows_q : rows_f;
            if (tile_rows > m) tile_rows = m;

            CUdeviceptr tile_out = 0;
            bool tile_owned = false;
            if (n > 1) {
                size_t tout = sm11_dual_align_up((size_t) tile_rows * (size_t) n * sizeof(float));
                if (sctx->cu.cuMemAlloc(&tile_out, tout) != CUDA_SUCCESS) {
                    if (d_owned) sctx->cu.cuMemFree(ddev);
                    if (x_owned) sctx->cu.cuMemFree(xdev);
                    return false;
                }
                tile_owned = true;
            }

            bool ok = true;
            for (unsigned r0 = 0; ok && r0 < m; r0 += tile_rows) {
                unsigned nr = m - r0 < tile_rows ? m - r0 : tile_rows;
                const void * host_tile = (const char *) wt->data + (size_t) r0 * row_w;
                CUdeviceptr wtile = arena;
                if (w_host) {
                    const void * next = (r0 + nr < m)
                        ? (const char *) wt->data + (size_t) (r0 + nr) * row_w : nullptr;
                    size_t next_b = next ? (size_t) nr * row_w : 0;
                    if (!sm11_hvvram_stage_block(sctx->pager, host_tile, (size_t) nr * row_w,
                                                 arena, next, next_b)) {
                        ok = false;
                        break;
                    }
                } else {
                    wtile = reinterpret_cast<CUdeviceptr>(wt->data) + (CUdeviceptr) ((size_t) r0 * row_w);
                }
                CUdeviceptr drows = (n == 1)
                    ? ddev + (CUdeviceptr) ((size_t) r0 * sizeof(float))
                    : tile_out;
                if (sm11_is_kquant(wt->type)) {
                    unsigned nel = k * nr;
                    void * dargs[] = { &sctx->scratch, &wtile, &nel };
                    unsigned gx = (nel + 255) / 256;
                    if (!sctx->launch(sm11_kquant_dequant(sctx, wt->type), gx, 1, 256, dargs)) { ok = false; break; }
                    CUdeviceptr wf = sctx->scratch;
                    void * args[] = { &drows, &wf, &xdev, &k, &nr, &n };
                    if (!sctx->launch(sctx->k.mul_mat_f32, nr, n, 128, args)) { ok = false; break; }
                } else {
                    void * args[] = { &drows, &wtile, &xdev, &k, &nr, &n };
                    CUfunction fn = (wt->type == GGML_TYPE_F32)  ? sctx->k.mul_mat_f32 :
                                    (wt->type == GGML_TYPE_Q4_0) ? sctx->k.mul_mat_q4_0 :
                                                                   sctx->k.mul_mat_q8_0;
                    if (!sctx->launch(fn, nr, n, 128, args)) { ok = false; break; }
                }
                if (n > 1) {
                    for (unsigned j = 0; j < n; ++j) {
                        CUdeviceptr srcp = tile_out + (CUdeviceptr) ((size_t) j * nr * sizeof(float));
                        CUdeviceptr dstp = ddev + (CUdeviceptr) (((size_t) j * m + r0) * sizeof(float));
                        if (sctx->cu.cuMemcpyDtoD(dstp, srcp, (size_t) nr * sizeof(float)) != CUDA_SUCCESS) {
                            ok = false;
                            break;
                        }
                    }
                }
            }
            if (tile_owned) sctx->cu.cuMemFree(tile_out);
            if (ok && d_owned) {
                ok = sctx->cu.cuMemcpyDtoH(node->data, ddev, dbytes) == CUDA_SUCCESS;
            }
            if (d_owned) sctx->cu.cuMemFree(ddev);
            if (x_owned) sctx->cu.cuMemFree(xdev);
            return ok;
        }
        case GGML_OP_FLASH_ATTN_EXT: {
            const ggml_tensor * q = node->src[0];
            const ggml_tensor * k = node->src[1];
            const ggml_tensor * v = node->src[2];
            const ggml_tensor * mask = node->src[3];
            CUdeviceptr qd = 0, kd = 0, vd = 0, md = 0;
            bool q_own = false, k_own = false, v_own = false, m_own = false, d_own = false;
            if (!sm11_upload_tensor(sctx, q, &qd, &q_own) ||
                !sm11_upload_tensor(sctx, k, &kd, &k_own) ||
                !sm11_upload_tensor(sctx, v, &vd, &v_own) ||
                !sm11_upload_tensor(sctx, mask, &md, &m_own)) {
                if (q_own) sctx->cu.cuMemFree(qd);
                if (k_own) sctx->cu.cuMemFree(kd);
                if (v_own) sctx->cu.cuMemFree(vd);
                if (m_own) sctx->cu.cuMemFree(md);
                return false;
            }
            if (sm11_tensor_on_host(node)) {
                if (sctx->cu.cuMemAlloc(&dst, sm11_dual_align_up(ggml_nbytes(node))) != CUDA_SUCCESS) {
                    if (q_own) sctx->cu.cuMemFree(qd);
                    if (k_own) sctx->cu.cuMemFree(kd);
                    if (v_own) sctx->cu.cuMemFree(vd);
                    if (m_own) sctx->cu.cuMemFree(md);
                    return false;
                }
                d_own = true;
            }
            auto flash_cleanup = [&](bool ok) -> bool {
                if (ok && d_own) {
                    ok = sctx->cu.cuMemcpyDtoH(node->data, dst, ggml_nbytes(node)) == CUDA_SUCCESS;
                }
                if (d_own) sctx->cu.cuMemFree(dst);
                if (q_own) sctx->cu.cuMemFree(qd);
                if (k_own) sctx->cu.cuMemFree(kd);
                if (v_own) sctx->cu.cuMemFree(vd);
                if (m_own) sctx->cu.cuMemFree(md);
                return ok;
            };
            unsigned DK = (unsigned) q->ne[0];
            unsigned DV = (unsigned) v->ne[0];
            unsigned nq = (unsigned) q->ne[1];
            unsigned nk = (unsigned) k->ne[1];
            unsigned nh = (unsigned) q->ne[2];
            unsigned nhkv = (unsigned) k->ne[2];
            unsigned nb = (unsigned) q->ne[3];
            float scale = 1.0f, max_bias = 0.0f, logit_softcap = 0.0f;
            memcpy(&scale, node->op_params, sizeof(float));
            memcpy(&max_bias, node->op_params + 1, sizeof(float));
            memcpy(&logit_softcap, node->op_params + 2, sizeof(float));
            (void) max_bias;
            (void) logit_softcap;
            unsigned k_f16 = k->type == GGML_TYPE_F16 ? 1u : 0u;
            unsigned v_f16 = v->type == GGML_TYPE_F16 ? 1u : 0u;
            uint64_t qnb1 = q->nb[1], qnb2 = q->nb[2], qnb3 = q->nb[3];
            uint64_t knb1 = k->nb[1], knb2 = k->nb[2], knb3 = k->nb[3];
            uint64_t vnb1 = v->nb[1], vnb2 = v->nb[2], vnb3 = v->nb[3];
            uint64_t dnb1 = node->nb[1], dnb2 = node->nb[2], dnb3 = node->nb[3];
            uint64_t mnb1 = mask ? mask->nb[1] : 0, mnb2 = mask ? mask->nb[2] : 0, mnb3 = mask ? mask->nb[3] : 0;
            unsigned mne2 = mask ? (unsigned) mask->ne[2] : 1u;
            void * args[] = {
                &dst, &qd, &kd, &vd, &md,
                &DK, &DV, &nq, &nk, &nh, &nhkv, &nb, &scale, &k_f16, &v_f16,
                &qnb1, &qnb2, &qnb3, &knb1, &knb2, &knb3, &vnb1, &vnb2, &vnb3,
                &dnb1, &dnb2, &dnb3, &mnb1, &mnb2, &mnb3, &mne2
            };
            if (sctx->launch3(sctx->k.flash_attn_ext_f32, nq, nh, nb, 128, args)) {
                return flash_cleanup(true);
            }
            // Roundabout: convert one K/V row at a time, score with the tile kernel,
            // then online-update the accumulator with existing SM11 ops.
            if (!sctx->scratch || DK > 128 || DV > 128) return flash_cleanup(false);
            CUdeviceptr krow = sctx->scratch;
            CUdeviceptr vrow = sctx->scratch + sm11_dual_align_up(128 * sizeof(float));
            CUdeviceptr acc  = sctx->scratch + 2 * sm11_dual_align_up(128 * sizeof(float));
            CUdeviceptr scv  = sctx->scratch + 3 * sm11_dual_align_up(128 * sizeof(float));
            CUdeviceptr mdev = sctx->scratch + 4 * sm11_dual_align_up(128 * sizeof(float));
            CUdeviceptr ldev = mdev + 16;
            CUdeviceptr adev = mdev + 32;
            CUdeviceptr pdev = mdev + 48;
            unsigned mask_f16 = (mask && mask->type == GGML_TYPE_F16) ? 1u : 0u;
            for (unsigned ib = 0; ib < nb; ++ib) {
                for (unsigned ih = 0; ih < nh; ++ih) {
                    unsigned gqa = nhkv ? (nh / nhkv) : 1;
                    if (gqa == 0) gqa = 1;
                    unsigned kvh = ih / gqa;
                    for (unsigned iq = 0; iq < nq; ++iq) {
                        CUdeviceptr qrow = qd + iq * qnb1 + ih * qnb2 + ib * qnb3;
                        float m0 = -1e30f, l0 = 0.f;
                        sctx->cu.cuMemcpyHtoD(mdev, &m0, sizeof(float));
                        sctx->cu.cuMemcpyHtoD(ldev, &l0, sizeof(float));
                        sctx->cu.cuMemsetD8(acc, 0, DV * sizeof(float));
                        for (unsigned ik = 0; ik < nk; ++ik) {
                            CUdeviceptr ksrc = kd + ik * knb1 + kvh * knb2 + ib * knb3;
                            CUdeviceptr vsrc = vd + ik * vnb1 + kvh * vnb2 + ib * vnb3;
                            if (k_f16) {
                                unsigned nDK = DK;
                                void * cargs[] = { &krow, &ksrc, &nDK };
                                if (!sctx->launch(sctx->k.f16_to_f32, (DK + 255) / 256, 1, 256, cargs)) return flash_cleanup(false);
                            } else {
                                sctx->cu.cuMemcpyDtoD(krow, ksrc, DK * sizeof(float));
                            }
                            if (v_f16) {
                                unsigned nDV = DV;
                                void * cargs[] = { &vrow, &vsrc, &nDV };
                                if (!sctx->launch(sctx->k.f16_to_f32, (DV + 255) / 256, 1, 256, cargs)) return flash_cleanup(false);
                            } else {
                                sctx->cu.cuMemcpyDtoD(vrow, vsrc, DV * sizeof(float));
                            }
                            unsigned t0 = 0, tile = 1, nkk = 1;
                            void * kqargs[] = { &scv, &qrow, &krow, &DK, &t0, &tile, &nkk, &scale, &knb1 };
                            uint64_t packed = (uint64_t) DK * 4u;
                            kqargs[8] = &packed;
                            if (!sctx->launch(sctx->k.flash_kq_tile_f32, 1, 1, 128, kqargs)) return flash_cleanup(false);
                            CUdeviceptr mp = 0;
                            if (mask) {
                                mp = md + ik * mask->nb[0] + iq * mask->nb[1] +
                                     (ih % (mask->ne[2] ? mask->ne[2] : 1)) * mask->nb[2] + ib * mask->nb[3];
                            }
                            void * sargs[] = { &scv, &mp, &mdev, &ldev, &adev, &pdev, &mask_f16 };
                            if (!sctx->launch(sctx->k.flash_softmax_step_f32, 1, 1, 1, sargs)) return flash_cleanup(false);
                            void * uargs[] = { &acc, &vrow, &DV, &adev, &pdev };
                            if (!sctx->launch(sctx->k.flash_online_update_dev_f32, 1, 1, 128, uargs)) return flash_cleanup(false);
                        }
                        void * zargs[] = { &acc, &ldev, &DV };
                        if (!sctx->launch(sctx->k.flash_scale_from_l_f32, 1, 1, 128, zargs)) return flash_cleanup(false);
                        CUdeviceptr drow = dst + ih * dnb1 + iq * dnb2 + ib * dnb3;
                        sctx->cu.cuMemcpyDtoD(drow, acc, DV * sizeof(float));
                    }
                }
            }
            return flash_cleanup(true);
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

static sm11_context * g_fallback_sctx = nullptr;

static int sm11_fallback_dtoh(void * dst, unsigned long long src, size_t n) {
    return g_fallback_sctx ? g_fallback_sctx->cu.cuMemcpyDtoH(dst, src, n) : -1;
}

static int sm11_fallback_htod(unsigned long long dst, const void * src, size_t n) {
    return g_fallback_sctx ? g_fallback_sctx->cu.cuMemcpyHtoD(dst, src, n) : -1;
}

static enum ggml_status sm11_backend_graph_compute(ggml_backend_t backend, ggml_cgraph * cgraph) {
    auto * sctx = static_cast<sm11_context *>(backend->context);
    if (!sctx || !sctx->ready) return GGML_STATUS_FAILED;
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        ggml_tensor * node = cgraph->nodes[i];
        if (sm11_dispatch_node(sctx, node)) continue;
        if (!sctx->fence()) return GGML_STATUS_FAILED;
        g_fallback_sctx = sctx;
        const bool dst_dev = node->data && sm11_tensor_on_sm11_device(node);
        const bool s0_dev = node->src[0] && sm11_tensor_on_sm11_device(node->src[0]);
        const bool s1_dev = node->src[1] && sm11_tensor_on_sm11_device(node->src[1]);
        if (!sm11_host_fallback(node, dst_dev, s0_dev, s1_dev, sm11_fallback_dtoh, sm11_fallback_htod)) {
            fprintf(stderr, "ggml-sm11: unsupported op %s and host fallback failed\n",
                    ggml_op_name(node->op));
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

static ggml_backend_buffer_type g_sm11_host_buft;

static const char * sm11_host_buft_get_name(ggml_backend_buffer_type_t) {
    return "SM11_Host";
}

static void sm11_host_buffer_free(ggml_backend_buffer_t buffer) {
    free(buffer->context);
}

static ggml_backend_buffer_t sm11_host_buft_alloc_buffer(ggml_backend_buffer_type_t buft, size_t size) {
    size = sm11_dual_align_up(size);
    void * ptr = nullptr;
    if (posix_memalign(&ptr, sm11_dual_align(), size ? size : sm11_dual_align()) != 0) {
        return nullptr;
    }
    memset(ptr, 0, size);
    ggml_backend_buffer_t buffer = ggml_backend_cpu_buffer_from_ptr(ptr, size);
    if (!buffer) {
        free(ptr);
        return nullptr;
    }
    buffer->buft = buft;
    buffer->iface.free_buffer = sm11_host_buffer_free;
    buffer->context = ptr;
    return buffer;
}

static size_t sm11_host_buft_get_alignment(ggml_backend_buffer_type_t) {
    return sm11_dual_align();
}

static bool sm11_host_buft_is_host(ggml_backend_buffer_type_t) {
    return true;
}

static struct ggml_backend_buffer_type_i g_sm11_host_buft_i = {
    /* .get_name         = */ sm11_host_buft_get_name,
    /* .alloc_buffer     = */ sm11_host_buft_alloc_buffer,
    /* .alloc_buffer_n   = */ nullptr,
    /* .get_alignment    = */ sm11_host_buft_get_alignment,
    /* .get_max_size     = */ nullptr,
    /* .get_alloc_size   = */ sm11_buft_get_alloc_size,
    /* .get_alloc_size_n = */ nullptr,
    /* .is_host          = */ sm11_host_buft_is_host,
};

static ggml_backend_buffer_type_t sm11_dev_get_host_buffer_type(ggml_backend_dev_t) {
    g_sm11_host_buft.iface = g_sm11_host_buft_i;
    g_sm11_host_buft.device = &g_sm11_dev;
    return &g_sm11_host_buft;
}

static bool sm11_dev_supports_buft(ggml_backend_dev_t, ggml_backend_buffer_type_t buft) {
    if (buft == &g_sm11_buft || buft == &g_sm11_host_buft) return true;
    if (buft && buft->iface.is_host && buft->iface.is_host(buft)) return true;
    return false;
}

static bool sm11_dev_offload_op(ggml_backend_dev_t, const ggml_tensor * op) {
    return sm11_supports_op_impl(op);
}

static struct ggml_backend_device_i g_sm11_dev_i = {
    /* .get_name             = */ sm11_dev_get_name,
    /* .get_description      = */ sm11_dev_get_description,
    /* .get_memory           = */ sm11_dev_get_memory,
    /* .get_type             = */ sm11_dev_get_type,
    /* .get_props            = */ sm11_dev_get_props,
    /* .init_backend         = */ sm11_dev_init_backend,
    /* .get_buffer_type      = */ sm11_dev_get_buffer_type,
    /* .get_host_buffer_type = */ sm11_dev_get_host_buffer_type,
    /* .buffer_from_host_ptr = */ nullptr,
    /* .supports_op          = */ sm11_dev_supports_op,
    /* .supports_buft        = */ sm11_dev_supports_buft,
    /* .offload_op           = */ sm11_dev_offload_op,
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
