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
#include "sm11_internal.h"
#include "sm11_risky.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <sched.h>
#include <string>
#include <unordered_map>
#include <vector>
#include <time.h>
#include <unistd.h>
#include <vector>
#include <sys/mman.h>
#include <strings.h>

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

// GGML_SM11_PROFILE=1: fence after every SM11 node and accumulate wall time per opcode.
// Buffer get/set/cpy are timed separately so scheduler split copies show up in the dump.
static bool sm11_profile_on() {
    static int on = -1;
    if (on < 0) {
        const char * e = getenv("GGML_SM11_PROFILE");
        on = (e && e[0] && e[0] != '0') ? 1 : 0;
    }
    return on == 1;
}

struct sm11_xfer_slot {
    long long n = 0;
    long long bytes = 0;
    double ms = 0;
};
static sm11_xfer_slot g_sm11_xfer_h2d;
static sm11_xfer_slot g_sm11_xfer_d2h;
static sm11_xfer_slot g_sm11_xfer_d2d;
static sm11_xfer_slot g_sm11_xfer_host;
static sm11_xfer_slot g_sm11_stage_h2d;
static sm11_xfer_slot g_sm11_stage_d2h;
static long long g_sm11_stage_resident = 0;

static void sm11_xfer_account(sm11_xfer_slot & slot, size_t bytes, double t0) {
    if (!sm11_profile_on()) return;
    slot.n += 1;
    slot.bytes += (long long) bytes;
    slot.ms += sm11_time_ms() - t0;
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
    CUresult (*cuMemsetD16)(CUdeviceptr, unsigned short, size_t) = nullptr;
    CUresult (*cuMemsetD32)(CUdeviceptr, unsigned int, size_t) = nullptr;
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
        cuMemsetD16 = reinterpret_cast<decltype(cuMemsetD16)>(dlsym(handle, "cuMemsetD16_v2"));
        cuMemsetD32 = reinterpret_cast<decltype(cuMemsetD32)>(dlsym(handle, "cuMemsetD32_v2"));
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
    CUfunction softplus_f32   = nullptr;
    CUfunction sigmoid_f32    = nullptr;
    CUfunction ssm_conv_f32   = nullptr;
    CUfunction soft_max_mask_f32 = nullptr;
    CUfunction dequant_q4_K   = nullptr;
    CUfunction mul_mat_q4_K   = nullptr;
    CUfunction mul_mat_q5_K   = nullptr;
    CUfunction mul_mat_q6_K   = nullptr;
    CUfunction rope_neox_f32  = nullptr;
    CUfunction add_bcast_f32  = nullptr;
    CUfunction mul_bcast_f32  = nullptr;
    CUfunction sub_bcast_f32  = nullptr;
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
    // Ping-pong staging for ephemeral activations (shortconv bx, SSM_CONV I/O).
    CUdeviceptr     stage_a = 0;
    CUdeviceptr     stage_b = 0;
    CUdeviceptr     stage_d = 0;
    size_t          stage_a_cap = 0;
    size_t          stage_b_cap = 0;
    size_t          stage_d_cap = 0;
    int             stage_next = 0;
    int             cc_major = 0;
    int             cc_minor = 0;
    char            dev_name[128] = {0};
    bool            ready = false;
    // Set after kernels/memcpy to device; cleared by fence(). Avoids double event polls when
    // ggml_backend_synchronize() already drained the GPU before buffer get_tensor.
    bool            gpu_pending = false;

    bool init_device(int device_idx) {
        if (ready) return true;
        if (!cu.load_library()) return false;
        if (cu.cuInit(0) != CUDA_SUCCESS) return false;
        int n_devs = 0;
        if (cu.cuDeviceGetCount(&n_devs) != CUDA_SUCCESS || device_idx < 0 || device_idx >= n_devs) return false;
        if (cu.cuDeviceGet(&dev, device_idx) != CUDA_SUCCESS) return false;
        cu.cuDeviceGetName(dev_name, sizeof(dev_name), dev);
        cu.cuDeviceComputeCapability(&cc_major, &cc_minor, dev);
        unsigned ctx_flags = 0;
        if (const char * ef = getenv("SM11_CTX_FLAGS")) {
            ctx_flags = (unsigned) strtoul(ef, nullptr, 0);
        } else {
            ctx_flags = 4u; // CU_CTX_SCHED_BLOCKING_SYNC (sm11_shim / nvidia-340 on G84)
        }
        if (cu.cuCtxCreate(&ctx, ctx_flags, dev) != CUDA_SUCCESS) {
            fprintf(stderr, "ggml-sm11: cuCtxCreate failed (try SM11_CTX_FLAGS=4 under nv-sglrun)\n");
            return false;
        }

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
        // Older PTX bundles can still use the host fallback.
        if (cu.cuModuleGetFunction(&k.softplus_f32, mod, "sm11_softplus_f32") != CUDA_SUCCESS) {
            k.softplus_f32 = nullptr;
        }
        SM11_KERN(sigmoid_f32,  "sm11_sigmoid_f32");
        SM11_KERN(ssm_conv_f32, "sm11_ssm_conv_f32");
        SM11_KERN(soft_max_mask_f32, "sm11_soft_max_mask_f32");
        SM11_KERN(dequant_q4_K, "sm11_dequant_q4_K");
        SM11_KERN(mul_mat_q4_K, "sm11_mul_mat_q4_K");
        SM11_KERN(mul_mat_q5_K, "sm11_mul_mat_q5_K");
        SM11_KERN(mul_mat_q6_K, "sm11_mul_mat_q6_K");
        SM11_KERN(rope_neox_f32, "sm11_rope_neox_f32");
        SM11_KERN(add_bcast_f32, "sm11_add_bcast_f32");
        SM11_KERN(mul_bcast_f32, "sm11_mul_bcast_f32");
        SM11_KERN(sub_bcast_f32, "sm11_sub_bcast_f32");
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
            api.cuMemGetInfo = reinterpret_cast<int (*)(size_t *, size_t *)>(cu.cuMemGetInfo);
            pager = sm11_hvvram_create(&api);
        }
        ready = true;
        fprintf(stderr, "ggml-sm11: initialized %s (sm_%d%d), extra+flash kernels loaded, dual_align=%zu cache_line=%d\n",
                dev_name, cc_major, cc_minor, sm11_dual_align(), SM11_CACHE_LINE_SIZE);
        return true;
    }

    ~sm11_context() {
        sm11_hvvram_destroy(pager);
        if (cu.cuMemFree) {
            if (stage_pool) cu.cuMemFree(stage_pool);
            for (const auto & kv : stage_overflow) cu.cuMemFree(kv.first);
        }
        pager = nullptr;
        if (stage_a && cu.cuMemFree) cu.cuMemFree(stage_a);
        if (stage_b && cu.cuMemFree) cu.cuMemFree(stage_b);
        if (stage_d && cu.cuMemFree) cu.cuMemFree(stage_d);
        if (scratch && cu.cuMemFree) cu.cuMemFree(scratch);
        if (fev && cu.cuEventDestroy) cu.cuEventDestroy(fev);
        if (mod && cu.cuModuleUnload) cu.cuModuleUnload(mod);
        if (ctx && cu.cuCtxDestroy) cu.cuCtxDestroy(ctx);
    }


    enum sm11_stage_state { STAGE_FREE, STAGE_ACTIVE, STAGE_PENDING };
    struct sm11_stage_block {
        size_t offset;
        size_t size;
        sm11_stage_state state;
    };
    struct sm11_overflow_block {
        size_t size;
        sm11_stage_state state;
    };
    CUdeviceptr stage_pool = 0;
    size_t stage_pool_size = 0;
    bool stage_pool_tried = false;
    std::vector<sm11_stage_block> stage_blocks;
    std::unordered_map<CUdeviceptr, sm11_overflow_block> stage_overflow;

    static bool fence_batching() {
        static const bool on = [] {
            const char * e = getenv("SM11_FENCE_BATCH");
            return !(e && e[0] == '0');
        }();
        return on;
    }

    void mark_gpu_pending() { gpu_pending = true; }

    void stage_coalesce() {
        size_t n = 0;
        for (size_t i = 0; i < stage_blocks.size(); ++i) {
            if (n > 0 && stage_blocks[n - 1].state == STAGE_FREE &&
                stage_blocks[i].state == STAGE_FREE) {
                stage_blocks[n - 1].size += stage_blocks[i].size;
            } else {
                stage_blocks[n++] = stage_blocks[i];
            }
        }
        stage_blocks.resize(n);
    }

    void stage_complete() {
        gpu_pending = false;
        bool changed = false;
        for (auto & b : stage_blocks) {
            if (b.state == STAGE_PENDING) {
                b.state = STAGE_FREE;
                changed = true;
            }
        }
        if (changed) stage_coalesce();
        for (auto & kv : stage_overflow) {
            if (kv.second.state == STAGE_PENDING) kv.second.state = STAGE_FREE;
        }
    }

    CUdeviceptr stage_take(size_t size) {
        for (size_t i = 0; i < stage_blocks.size(); ++i) {
            if (stage_blocks[i].state != STAGE_FREE || stage_blocks[i].size < size) continue;
            const size_t off = stage_blocks[i].offset;
            if (stage_blocks[i].size > size) {
                sm11_stage_block rest{stage_blocks[i].offset + size, stage_blocks[i].size - size, STAGE_FREE};
                stage_blocks[i].size = size;
                stage_blocks.insert(stage_blocks.begin() + i + 1, rest);
            }
            stage_blocks[i].state = STAGE_ACTIVE;
            return stage_pool + off;
        }
        return 0;
    }

    bool stage_pool_has_space(size_t size) {
        if (!stage_pool || size > stage_pool_size) return false;
        for (const auto & b : stage_blocks) {
            if (b.state == STAGE_FREE && b.size >= size) return true;
        }
        return false;
    }

    void stage_trim_idle() {
        if (!ready) return;
        bool overflow_free = false;
        for (const auto & kv : stage_overflow) {
            if (kv.second.state != STAGE_ACTIVE) overflow_free = true;
        }
        if (!stage_pool && !overflow_free) return;
        if (!fence()) return;
        for (auto it = stage_overflow.begin(); it != stage_overflow.end();) {
            if (it->second.state == STAGE_FREE) {
                cu.cuMemFree(it->first);
                it = stage_overflow.erase(it);
            } else ++it;
        }
        if (stage_pool && stage_blocks.size() == 1 && stage_blocks[0].state == STAGE_FREE) {
            cu.cuMemFree(stage_pool);
            stage_pool = 0;
            stage_pool_size = 0;
            stage_blocks.clear();
            stage_pool_tried = false;
        }
    }

    CUresult stage_alloc(CUdeviceptr * out, size_t nbytes) {
        const size_t align = sm11_dual_align();
        if (nbytes > SIZE_MAX - align) return 2;
        const size_t size = sm11_align_up(nbytes ? nbytes : 1, align);
        static const size_t requested = []() -> size_t {
            const char * e = getenv("SM11_STAGING_POOL_MIB");
            if (!e || !*e) return 16u * 1024u * 1024u;
            char * end = nullptr;
            unsigned long v = strtoul(e, &end, 10);
            if (end == e || *end || v > 64) return 16u * 1024u * 1024u;
            return (size_t) v * 1024u * 1024u;
        }();

        if (!stage_pool_tried && requested) {
            stage_pool_tried = true;
            for (size_t cap = requested; cap >= 1024u * 1024u; cap /= 2) {
                size_t free_b = 0, total_b = 0;
                if (cu.cuMemGetInfo(&free_b, &total_b) == CUDA_SUCCESS &&
                    (free_b < cap || free_b - cap < 8u * 1024u * 1024u)) continue;
                if (cu.cuMemAlloc(&stage_pool, cap) == CUDA_SUCCESS) {
                    stage_pool_size = cap;
                    stage_blocks.push_back({0, cap, STAGE_FREE});
                    break;
                }
                stage_pool = 0;
            }
        }

        if (!requested) return cu.cuMemAlloc(out, nbytes);

        CUdeviceptr p = stage_take(size);
        if (p) { *out = p; return CUDA_SUCCESS; }

        auto take_overflow = [&]() -> bool {
            CUdeviceptr best = 0;
            size_t best_size = SIZE_MAX;
            for (const auto & kv : stage_overflow) {
                if (kv.second.state == STAGE_FREE && kv.second.size >= size &&
                    kv.second.size <= size * 2 && kv.second.size < best_size) {
                    best = kv.first;
                    best_size = kv.second.size;
                }
            }
            if (!best) return false;
            stage_overflow[best].state = STAGE_ACTIVE;
            *out = best;
            return true;
        };
        if (take_overflow()) return CUDA_SUCCESS;

        bool pending = false;
        if (size <= stage_pool_size) {
            for (const auto & b : stage_blocks) pending = pending || b.state == STAGE_PENDING;
        }
        for (const auto & kv : stage_overflow) pending = pending || kv.second.state == STAGE_PENDING;
        if (pending && ready) {
            if (!fence()) return 2;
            p = stage_take(size);
            if (p) { *out = p; return CUDA_SUCCESS; }
            if (take_overflow()) return CUDA_SUCCESS;
        }

        CUresult r = cu.cuMemAlloc(out, size);
        if (r != CUDA_SUCCESS && ready) {
            // Reclaim cached overflow before giving up; the primary pool may still be in use.
            if (!fence()) return r;
            for (auto it = stage_overflow.begin(); it != stage_overflow.end();) {
                if (it->second.state == STAGE_FREE) {
                    cu.cuMemFree(it->first);
                    it = stage_overflow.erase(it);
                } else ++it;
            }
            r = cu.cuMemAlloc(out, size);
        }
        if (r == CUDA_SUCCESS) stage_overflow[*out] = {size, STAGE_ACTIVE};
        return r;
    }

    CUresult stage_free(CUdeviceptr p) {
        if (!p) return CUDA_SUCCESS;
        if (stage_pool && p >= stage_pool && p < stage_pool + stage_pool_size) {
            const size_t off = (size_t) (p - stage_pool);
            auto it = std::lower_bound(stage_blocks.begin(), stage_blocks.end(), off,
                [](const sm11_stage_block & b, size_t o) { return b.offset < o; });
            if (it != stage_blocks.end() && it->offset == off && it->state == STAGE_ACTIVE) {
                if (gpu_pending || !ready) {
                    it->state = STAGE_PENDING;
                } else {
                    it->state = STAGE_FREE;
                    stage_coalesce();
                }
                return CUDA_SUCCESS;
            }
            return CUDA_SUCCESS;
        }
        auto it = stage_overflow.find(p);
        if (it == stage_overflow.end()) return cu.cuMemFree(p);
        if (gpu_pending || !ready) {
            it->second.state = STAGE_PENDING;
        } else {
            it->second.state = STAGE_FREE;
        }
        size_t cached = 0;
        for (const auto & kv : stage_overflow) {
            if (kv.second.state != STAGE_ACTIVE) cached += kv.second.size;
        }
        if (cached > 16u * 1024u * 1024u && ready && fence()) {
            for (auto jt = stage_overflow.begin(); jt != stage_overflow.end();) {
                if (jt->second.state == STAGE_FREE) {
                    cu.cuMemFree(jt->first);
                    jt = stage_overflow.erase(jt);
                } else ++jt;
            }
        }
        return CUDA_SUCCESS;
    }

    bool read_device(void * dst, CUdeviceptr src, size_t nbytes) {
        if (!ready) return false;
        if (nbytes == 0) return fence();
        if (!fence_batching()) {
            return fence() && cu.cuMemcpyDtoH(dst, src, nbytes) == CUDA_SUCCESS;
        }
        // A synchronous default-stream read completes before returning to the host.
        if (cu.cuMemcpyDtoH(dst, src, nbytes) != CUDA_SUCCESS) return false;
        stage_complete();
        return true;
    }

    bool fence() {
        if (!ready) return false;
        if (sm11_risky_fence_coalesce() && fence_batching() && !gpu_pending) return true;
        if (!fev) {
            if (cu.cuCtxSynchronize() != CUDA_SUCCESS) return false;
            stage_complete();
            return true;
        }
        if (cu.cuEventRecord(fev, nullptr) != CUDA_SUCCESS) {
            ready = false;
            return false;
        }
        CUresult r = cu.cuEventQuery(fev);
        if (r == CUDA_ERROR_NOT_READY) {
            const double deadline = sm11_time_ms() + SM11_FENCE_TIMEOUT_MS;
            unsigned polls = 0;
            do {
                if (sm11_time_ms() >= deadline) {
                    fprintf(stderr, "ggml-sm11: event fence timed out after %.0f ms; disabling GPU path\n",
                            SM11_FENCE_TIMEOUT_MS);
                    ready = false;
                    return false;
                }
                if (!fence_batching()) {
                    sched_yield();
                } else if (polls < 8) {
#if defined(__i386__) || defined(__x86_64__)
                    __builtin_ia32_pause();
#endif
                } else {
                    const long delay = polls < 12 ? 10000L : polls < 20 ? 25000L : 50000L;
                    struct timespec ts { 0, delay };
                    nanosleep(&ts, nullptr);
                }
                ++polls;
            } while ((r = cu.cuEventQuery(fev)) == CUDA_ERROR_NOT_READY);
        }
        if (r != CUDA_SUCCESS) {
            ready = false;
            return false;
        }
        stage_complete();
        return true;
    }

    // cuMemcpyDtoH is synchronous on the default stream, so it drains prior GPU work.
    bool memcpy_dtoh(void * dst, CUdeviceptr src, size_t nbytes) {
        if (nbytes == 0) return true;
        if (!dst || !cu.cuMemcpyDtoH) return false;
        return read_device(dst, src, nbytes);
    }

    bool launch(CUfunction fn, unsigned gx, unsigned gy, unsigned bx, void ** args) {
        return launch3(fn, gx, gy, 1, bx, args);
    }

    bool launch3(CUfunction fn, unsigned gx, unsigned gy, unsigned gz, unsigned bx, void ** args) {
        if (!ready || !fn) return false;
        // sm_11 grid dimensions are 16-bit; kernels grid-stride over the capped launch.
        if (gx == 0) gx = 1;
        if (gy == 0) gy = 1;
        if (gz == 0) gz = 1;
        if (gx > 65535u) gx = 65535u;
        if (gy > 65535u) gy = 65535u;
        if (gz > 65535u) gz = 65535u;
        // G84 blocks hold at most 512 threads; kernels grid-stride over the block.
        if (bx == 0) bx = 1;
        if (bx > 512u) bx = 512u;
        mark_gpu_pending();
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

static bool sm11_debug_range_ok(const char * what, const void * base, size_t usable, const void * ptr, size_t nbytes);
static ggml_backend_buffer_t sm11_alloc_host_backed(ggml_backend_buffer_type_t buft, sm11_context * sctx, size_t size);
static bool sm11_tensor_data_on_device(const ggml_tensor * t);

struct sm11_context;
static sm11_context * g_fallback_sctx = nullptr;
static int sm11_fallback_dtoh(void * dst, unsigned long long src, size_t n);
static int sm11_fallback_htod(unsigned long long dst, const void * src, size_t n);

static sm11_buffer_ctx * sm11_bctx(ggml_backend_buffer_t buffer) {
    return buffer ? static_cast<sm11_buffer_ctx *>(buffer->context) : nullptr;
}

static sm11_context * sm11_bctx_sctx(sm11_buffer_ctx * bctx) {
    return bctx ? static_cast<sm11_context *>(bctx->sctx) : nullptr;
}

static void sm11_buffer_free(ggml_backend_buffer_t buffer) {
    auto * bctx = static_cast<sm11_buffer_ctx *>(buffer->context);
    auto * sctx = sm11_bctx_sctx(bctx);
    if (bctx) {
        if (bctx->host_backed) {
            if (sctx && sctx->pager && bctx->host) {
                sm11_hvvram_drop_resident(sctx->pager, bctx->host, bctx->size);
            }
            void * map = bctx->map ? bctx->map : bctx->host;
            size_t map_size = bctx->map_size ? bctx->map_size : bctx->size;
            if (map && map != MAP_FAILED) munmap(map, map_size);
            delete[] bctx->guard_off;
            delete[] bctx->guard_len;
        } else if (sctx && bctx->ptr) {
            sctx->cu.cuMemFree(bctx->ptr);
        }
    }
    delete bctx;
}

static void * sm11_buffer_get_base(ggml_backend_buffer_t buffer) {
    auto * bctx = static_cast<sm11_buffer_ctx *>(buffer->context);
    if (!bctx) return nullptr;
    if (bctx->host_backed) return bctx->host;
    return reinterpret_cast<void *>(bctx->ptr);
}

static void sm11_hvvram_drop_tensor(sm11_buffer_ctx * bctx, const ggml_tensor * tensor, size_t offset, size_t size) {
    auto * sctx = sm11_bctx_sctx(bctx);
    if (!bctx || !bctx->host_backed || !sctx || !sctx->pager || !tensor || !tensor->data) return;
    sm11_hvvram_drop_resident(sctx->pager, (const char *) tensor->data + offset, size);
}

static void sm11_buffer_memset_tensor(ggml_backend_buffer_t buffer, ggml_tensor * tensor, uint8_t value, size_t offset, size_t size) {
    auto * bctx = static_cast<sm11_buffer_ctx *>(buffer->context);
    auto * sctx = sm11_bctx_sctx(bctx);
    if (!bctx || !sctx || !sctx->ready) return;
    if (!sm11_debug_range_ok("memset", ggml_backend_buffer_get_base(buffer), buffer->size,
                             (char *) tensor->data + offset, size)) return;
    if (bctx->host_backed) {
        memset((char *) tensor->data + offset, value, size);
        sm11_hvvram_drop_tensor(bctx, tensor, offset, size);
        return;
    }
    CUdeviceptr dst = reinterpret_cast<CUdeviceptr>(tensor->data) + offset;
    sctx->mark_gpu_pending();
    sctx->cu.cuMemsetD8(dst, value, size);
}

static void sm11_buffer_set_tensor(ggml_backend_buffer_t buffer, ggml_tensor * tensor, const void * data, size_t offset, size_t size) {
    auto * bctx = static_cast<sm11_buffer_ctx *>(buffer->context);
    auto * sctx = sm11_bctx_sctx(bctx);
    if (!bctx || !sctx || !sctx->ready) return;
    if (!sm11_debug_range_ok("set_tensor", ggml_backend_buffer_get_base(buffer), buffer->size,
                             (char *) tensor->data + offset, size)) return;
    const double t0 = sm11_profile_on() ? sm11_time_ms() : 0;
    if (bctx->host_backed) {
        memcpy((char *) tensor->data + offset, data, size);
        sm11_hvvram_drop_tensor(bctx, tensor, offset, size);
        sm11_xfer_account(g_sm11_xfer_host, size, t0);
        return;
    }
    CUdeviceptr dst = reinterpret_cast<CUdeviceptr>(tensor->data) + offset;
    if (sctx->cu.cuMemcpyHtoD(dst, data, size) == CUDA_SUCCESS) {
        sctx->mark_gpu_pending();
        sm11_xfer_account(g_sm11_xfer_h2d, size, t0);
    }
}

static void sm11_buffer_get_tensor(ggml_backend_buffer_t buffer, const ggml_tensor * tensor, void * data, size_t offset, size_t size) {
    auto * bctx = static_cast<sm11_buffer_ctx *>(buffer->context);
    auto * sctx = sm11_bctx_sctx(bctx);
    if (!bctx || !sctx || !sctx->ready) return;
    if (!sm11_debug_range_ok("get_tensor", ggml_backend_buffer_get_base(buffer), buffer->size,
                             (const char *) tensor->data + offset, size)) return;
    const double t0 = sm11_profile_on() ? sm11_time_ms() : 0;
    if (bctx->host_backed) {
        memcpy(data, (const char *) tensor->data + offset, size);
        sm11_xfer_account(g_sm11_xfer_host, size, t0);
        return;
    }
    // Synchronous DtoH drains the default stream; a separate event fence only adds a poll.
    CUdeviceptr src = reinterpret_cast<CUdeviceptr>(tensor->data) + offset;
    if (sctx->memcpy_dtoh(data, src, size)) {
        sm11_xfer_account(g_sm11_xfer_d2h, size, t0);
    }
}

static void sm11_buffer_get_tensor_n(ggml_backend_buffer_t buffer, const ggml_tensor * const * tensors,
                                     void * const * data, const size_t * offsets, const size_t * sizes,
                                     size_t n_tensors) {
    auto * bctx = static_cast<sm11_buffer_ctx *>(buffer->context);
    auto * sctx = sm11_bctx_sctx(bctx);
    if (!bctx || !sctx || !sctx->ready) return;
    if (!sm11_risky_get_tensor_n()) {
        for (size_t i = 0; i < n_tensors; ++i) {
            sm11_buffer_get_tensor(buffer, tensors[i], data[i], offsets[i], sizes[i]);
        }
        return;
    }
    if (bctx->host_backed) {
        for (size_t i = 0; i < n_tensors; ++i) {
            sm11_buffer_get_tensor(buffer, tensors[i], data[i], offsets[i], sizes[i]);
        }
        return;
    }
    const double t0 = sm11_profile_on() ? sm11_time_ms() : 0;
    for (size_t i = 0; i < n_tensors; ++i) {
        const ggml_tensor * tensor = tensors[i];
        size_t size = sizes[i];
        if (!tensor || size == 0) continue;
        if (!sm11_debug_range_ok("get_tensor_n", ggml_backend_buffer_get_base(buffer), buffer->size,
                                 (const char *) tensor->data + offsets[i], size)) {
            continue;
        }
        CUdeviceptr src = reinterpret_cast<CUdeviceptr>(tensor->data) + offsets[i];
        if (sctx->memcpy_dtoh(data[i], src, size)) {
            sm11_xfer_account(g_sm11_xfer_d2h, size, t0);
        }
    }
}

static bool sm11_buffer_cpy_tensor(ggml_backend_buffer_t buffer, const ggml_tensor * src, ggml_tensor * dst) {
    auto * bctx = static_cast<sm11_buffer_ctx *>(buffer->context);
    auto * sctx = sm11_bctx_sctx(bctx);
    if (!bctx || !sctx || !sctx->ready) return false;
    if (src->buffer && src->buffer->buft == buffer->buft) {
        size_t nbytes = ggml_nbytes(src);
        auto * sctx_src = src->buffer ? static_cast<sm11_buffer_ctx *>(src->buffer->context) : nullptr;
        const bool src_host = sctx_src && sctx_src->host_backed;
        const bool dst_host = bctx->host_backed;
        const double t0 = sm11_profile_on() ? sm11_time_ms() : 0;
        if (src_host && dst_host) {
            memcpy(dst->data, src->data, nbytes);
            sm11_hvvram_drop_tensor(bctx, dst, 0, nbytes);
            sm11_xfer_account(g_sm11_xfer_host, nbytes, t0);
            return true;
        }
        if (src_host && !dst_host) {
            bool ok = sctx->cu.cuMemcpyHtoD(reinterpret_cast<CUdeviceptr>(dst->data), src->data, nbytes) == CUDA_SUCCESS;
            if (ok) sm11_xfer_account(g_sm11_xfer_h2d, nbytes, t0);
            return ok;
        }
        if (!src_host && dst_host) {
            bool ok = sctx->memcpy_dtoh(dst->data, reinterpret_cast<CUdeviceptr>(src->data), nbytes);
            if (ok) {
                sm11_hvvram_drop_tensor(bctx, dst, 0, nbytes);
                sm11_xfer_account(g_sm11_xfer_d2h, nbytes, t0);
            }
            return ok;
        }
        CUdeviceptr s = reinterpret_cast<CUdeviceptr>(src->data);
        CUdeviceptr d = reinterpret_cast<CUdeviceptr>(dst->data);
        sctx->mark_gpu_pending();
        const bool ok = sctx->cu.cuMemcpyDtoD(d, s, nbytes) == CUDA_SUCCESS;
        if (ok) sm11_xfer_account(g_sm11_xfer_d2d, nbytes, t0);
        return ok;
    }
    return false;
}

static void sm11_buffer_clear(ggml_backend_buffer_t buffer, uint8_t value) {
    auto * bctx = static_cast<sm11_buffer_ctx *>(buffer->context);
    auto * sctx = sm11_bctx_sctx(bctx);
    if (!bctx || !sctx || !sctx->ready) return;
    if (bctx->host_backed) {
        if (bctx->host) {
            if (!bctx->n_guard) {
                memset(bctx->host, value, bctx->size);
            } else {
                size_t cursor = 0;
                for (size_t i = 0; i < bctx->n_guard; ++i) {
                    if (bctx->guard_off[i] > cursor) {
                        memset((char *) bctx->host + cursor, value, bctx->guard_off[i] - cursor);
                    }
                    cursor = bctx->guard_off[i] + bctx->guard_len[i];
                }
                if (cursor < bctx->size) {
                    memset((char *) bctx->host + cursor, value, bctx->size - cursor);
                }
            }
        }
        if (sctx->pager && bctx->host) sm11_hvvram_drop_resident(sctx->pager, bctx->host, bctx->size);
        return;
    }
    if (!bctx->ptr) return;
    sctx->mark_gpu_pending();
    sctx->cu.cuMemsetD8(bctx->ptr, value, bctx->size);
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
    /* .set_tensor_n  = */ nullptr,
#if GGML_SM11_RISKY_GET_TENSOR_N
    /* .get_tensor_n  = */ sm11_buffer_get_tensor_n,
#else
    /* .get_tensor_n  = */ nullptr,
#endif
    /* .cpy_tensor_n  = */ nullptr,
};

static const char * sm11_buft_get_name(ggml_backend_buffer_type_t) {
    return "SM11";
}

static bool sm11_hvvram_enabled() {
    const char * v = getenv("SM11_HVVVRAM");
    if (!v || !*v) return true;
    return strcmp(v, "0") != 0 && strcasecmp(v, "false") != 0 && strcasecmp(v, "no") != 0;
}

static const char * sm11_hvvram_map_mode() {
    const char * v = getenv("SM11_HVVVRAM_MAP");
    return (v && *v) ? v : "hybrid";
}

static bool sm11_map_force_host() {
    const char * m = sm11_hvvram_map_mode();
    return strcasecmp(m, "host") == 0 || strcasecmp(m, "hvvram") == 0;
}

static bool sm11_map_force_device() {
    return strcasecmp(sm11_hvvram_map_mode(), "device") == 0;
}

static size_t sm11_vram_reserve_bytes() {
    const char * v = getenv("SM11_VRAM_RESERVE_MIB");
    int mib = 16;
    if (v && *v) mib = atoi(v);
    if (mib < 0) mib = 0;
    return (size_t) mib * 1024u * 1024u;
}

static bool sm11_device_fits(sm11_context * sctx, size_t size) {
    if (!sctx || sm11_map_force_host()) return false;
    size_t free_b = 0, total_b = 0;
    if (sctx->cu.cuMemGetInfo(&free_b, &total_b) != CUDA_SUCCESS) return false;
    const size_t reserve = sm11_vram_reserve_bytes();
    return size + reserve <= free_b;
}

#ifndef NDEBUG
static constexpr bool sm11_debug_guards_enabled = true;
#else
static constexpr bool sm11_debug_guards_enabled = false;
#endif

static size_t sm11_page_size() {
    static size_t page = 0;
    if (!page) {
        const long v = sysconf(_SC_PAGESIZE);
        page = v > 0 ? (size_t) v : 4096u;
    }
    return page;
}

static size_t sm11_guard_page_bytes() {
    return sm11_debug_guards_enabled ? sm11_page_size() : 0;
}

static size_t sm11_guard_row_bytes(const ggml_tensor * t) {
    if (!sm11_debug_guards_enabled || !t) return 0;
    const size_t row = t->nb[1] ? (size_t) t->nb[1] : ggml_row_size(t->type, t->ne[0] > 0 ? t->ne[0] : 1);
    const size_t page = sm11_page_size();
    const size_t span = row > page ? row : page;
    return sm11_align_up(span, page);
}

static size_t sm11_accounted_tensor_bytes(const ggml_tensor * t, size_t align) {
    size_t nb = sm11_align_up(ggml_nbytes(t), align);
    if (sm11_debug_guards_enabled) nb += sm11_guard_row_bytes(t);
    return nb;
}

static size_t sm11_accounted_buffer_bytes(size_t usable) {
    if (!sm11_debug_guards_enabled) return usable;
    return usable + 2 * sm11_guard_page_bytes();
}

static bool sm11_debug_range_ok(const char * what, const void * base, size_t usable, const void * ptr, size_t nbytes) {
    if (!sm11_debug_guards_enabled) return true;
    if (!base || !ptr) {
        fprintf(stderr, "ggml-sm11 guard: %s missing pointer\n", what);
        return false;
    }
    const uintptr_t b = reinterpret_cast<uintptr_t>(base);
    const uintptr_t p = reinterpret_cast<uintptr_t>(ptr);
    if (p < b || nbytes > usable || p + nbytes < p || p + nbytes > b + usable) {
        fprintf(stderr, "ggml-sm11 guard: %s overrun ptr=%p nbytes=%zu base=%p usable=%zu\n",
                what, ptr, nbytes, base, usable);
        return false;
    }
    return true;
}

static bool sm11_map_host_guarded(size_t usable, void ** map_out, size_t * map_size_out, void ** base_out) {
    const size_t guard = sm11_guard_page_bytes();
    const size_t body = usable ? usable : sm11_dual_align();
    const size_t map_size = guard + body + guard;
    void * map = mmap(nullptr, map_size, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
    if (map == MAP_FAILED) return false;
    if (guard) {
        if (mprotect(map, guard, PROT_NONE) != 0 ||
            mprotect((char *) map + guard + body, guard, PROT_NONE) != 0) {
            munmap(map, map_size);
            return false;
        }
    }
    *map_out = map;
    *map_size_out = map_size;
    *base_out = (char *) map + guard;
    return true;
}

static ggml_backend_buffer_t sm11_alloc_host_backed_tensors(ggml_backend_buffer_type_t buft, sm11_context * sctx,
                                                           ggml_tensor ** group, int n_group) {
    const size_t align = sm11_dual_align();
    size_t span = 0;
    int n_live = 0;
    for (int i = 0; i < n_group; ++i) {
        ggml_tensor * t = group[i];
        if (!t || t->data || t->view_src) continue;
        span += sm11_align_up(ggml_nbytes(t), align);
        if (sm11_debug_guards_enabled) {
            span = sm11_align_up(span, sm11_page_size());
            span += sm11_guard_row_bytes(t);
        }
        ++n_live;
    }
    ggml_backend_buffer_t buffer = sm11_alloc_host_backed(buft, sctx, span ? span : sm11_dual_align());
    if (!buffer) return nullptr;
    auto * bctx = static_cast<sm11_buffer_ctx *>(buffer->context);
    if (sm11_debug_guards_enabled && n_live > 0) {
        bctx->guard_off = new size_t[n_live];
        bctx->guard_len = new size_t[n_live];
    }
    size_t offset = 0;
    for (int i = 0; i < n_group; ++i) {
        ggml_tensor * t = group[i];
        if (!t || t->data || t->view_src) continue;
        const size_t nb = sm11_align_up(ggml_nbytes(t), align);
        if (ggml_backend_tensor_alloc(buffer, t, (char *) bctx->host + offset) != GGML_STATUS_SUCCESS) {
            ggml_backend_buffer_free(buffer);
            return nullptr;
        }
        offset += nb;
        if (sm11_debug_guards_enabled) {
            offset = sm11_align_up(offset, sm11_page_size());
            const size_t glen = sm11_guard_row_bytes(t);
            if (mprotect((char *) bctx->host + offset, glen, PROT_NONE) != 0) {
                ggml_backend_buffer_free(buffer);
                return nullptr;
            }
            bctx->guard_off[bctx->n_guard] = offset;
            bctx->guard_len[bctx->n_guard] = glen;
            ++bctx->n_guard;
            offset += glen;
        }
    }
    return buffer;
}

static ggml_backend_buffer_t sm11_alloc_host_backed(ggml_backend_buffer_type_t buft, sm11_context * sctx, size_t size) {
    const size_t usable = size ? size : sm11_dual_align();
    void * map = nullptr;
    size_t map_size = 0;
    void * host = nullptr;
    if (!sm11_map_host_guarded(usable, &map, &map_size, &host)) return nullptr;
    auto * bctx = new sm11_buffer_ctx{sctx, 0, host, usable, true, map, map_size, 0, nullptr, nullptr};
    fprintf(stderr, "ggml-sm11 hvvram: host-backed buffer %zu bytes (unused pages stay off GPU)%s\n",
            usable, sm11_debug_guards_enabled ? ", debug guard pages unallocated" : "");
    return ggml_backend_buffer_init(buft, g_sm11_buffer_i, bctx, usable);
}

static ggml_backend_buffer_t sm11_alloc_device(ggml_backend_buffer_type_t buft, sm11_context * sctx, size_t size) {
    CUdeviceptr ptr = 0;
    if (size != 0 && sctx->cu.cuMemAlloc(&ptr, size) != CUDA_SUCCESS) {
        sctx->stage_trim_idle();
        if (sctx->cu.cuMemAlloc(&ptr, size) != CUDA_SUCCESS) return nullptr;
    }
    auto * bctx = new sm11_buffer_ctx{sctx, ptr, nullptr, size, false, nullptr, 0, 0, nullptr, nullptr};
    return ggml_backend_buffer_init(buft, g_sm11_buffer_i, bctx, size);
}

static ggml_backend_buffer_t sm11_buft_alloc_buffer(ggml_backend_buffer_type_t buft, size_t size) {
    auto * sctx = static_cast<sm11_context *>(buft->context);
    if (!sctx || !sctx->ready) return nullptr;
    size = sm11_dual_align_up(size);
    // Size-only alloc has no tensor list, so the whole buffer takes one mapping.
    // Hybrid: device when it fits free VRAM after reserve; otherwise host-back.
    // DEBUG accounts unallocated guard pages in the fit check; the mapping itself stays usable-sized on device.
    const size_t accounted = sm11_accounted_buffer_bytes(size);
    const bool try_device = !sm11_hvvram_enabled() || sm11_map_force_device() || sm11_device_fits(sctx, accounted);
    if (try_device) {
        ggml_backend_buffer_t buffer = sm11_alloc_device(buft, sctx, size);
        if (buffer) return buffer;
        if (sm11_map_force_device() || !sm11_hvvram_enabled()) return nullptr;
    }
    if (sm11_hvvram_enabled() && !sm11_map_force_device()) {
        return sm11_alloc_host_backed(buft, sctx, size);
    }
    return nullptr;
}

static size_t sm11_buft_get_alignment(ggml_backend_buffer_type_t) {
    return sm11_dual_align();
}

static size_t sm11_buft_get_alloc_size(ggml_backend_buffer_type_t, const ggml_tensor * tensor) {
    // Report logical tensor bytes; dual_align_up applies only in sm11_buft_alloc_buffer
    // so ggml_backend_buft_get_alloc_size() does not trip [TAG_ALLOC_SIZE_EXPAND] on F32 KV.
    (void) tensor;
    return ggml_nbytes(tensor);
}

static size_t sm11_buft_get_max_size(ggml_backend_buffer_type_t buft) {
    auto * sctx = static_cast<sm11_context *>(buft->context);
    if (!sctx || !sctx->ready) return 0;
    // Hybrid HVVRAM may host-back overflow, so a single buffer is not capped at VRAM.
    if (sm11_hvvram_enabled() && !sm11_map_force_device()) return SIZE_MAX;
    size_t free_b = 0, total_b = 0;
    if (sctx->cu.cuMemGetInfo(&free_b, &total_b) == CUDA_SUCCESS) {
        return total_b;
    }
    return 256ULL * 1024 * 1024;
}

static bool sm11_tensor_sparse_rows(const ggml_tensor * t) {
    if (!t) return false;
    // Tall row tables are GET_ROWS candidates: unused rows need not stay GPU-resident.
    return t->ne[1] >= 32768 && ggml_nbytes(t) >= 1024u * 1024u;
}

static ggml_backend_buffer_t sm11_buft_alloc_buffer_n(ggml_backend_buffer_type_t buft,
                                                     ggml_tensor ** tensors, int n_tensors) {
    auto * sctx = static_cast<sm11_context *>(buft->context);
    if (!sctx || !sctx->ready || !tensors || n_tensors <= 0) return nullptr;
    if (!sm11_hvvram_enabled() || sm11_map_force_device() || sm11_map_force_host()) {
        size_t total = 0;
        const size_t align = sm11_dual_align();
        for (int i = 0; i < n_tensors; ++i) {
            ggml_tensor * t = tensors[i];
            if (t && t->data == nullptr && t->view_src == nullptr) {
                total += sm11_align_up(ggml_nbytes(t), align);
            }
        }
        ggml_backend_buffer_t buffer = nullptr;
        if (sm11_debug_guards_enabled && sm11_map_force_host()) {
            buffer = sm11_alloc_host_backed_tensors(buft, sctx, tensors, n_tensors);
            if (!buffer) return nullptr;
            for (int i = 0; i < n_tensors; ++i) {
                ggml_tensor * t = tensors[i];
                if (t && t->view_src && t->buffer == nullptr) ggml_backend_view_init(t);
            }
            return buffer;
        }
        buffer = sm11_buft_alloc_buffer(buft, total);
        if (!buffer) return nullptr;
        ggml_tallocr tallocr = ggml_tallocr_new(buffer);
        for (int i = 0; i < n_tensors; ++i) {
            ggml_tensor * t = tensors[i];
            if (!t) continue;
            if (t->data == nullptr) {
                if (t->view_src == nullptr) {
                    if (ggml_tallocr_alloc(&tallocr, t) != GGML_STATUS_SUCCESS) {
                        ggml_backend_buffer_free(buffer);
                        return nullptr;
                    }
                } else if (t->buffer == nullptr) {
                    ggml_backend_view_init(t);
                }
            }
        }
        return buffer;
    }

    size_t free_b = 0, total_b = 0;
    sctx->cu.cuMemGetInfo(&free_b, &total_b);
    size_t device_budget = 0;
    const size_t reserve = sm11_vram_reserve_bytes();
    if (free_b > reserve) device_budget = free_b - reserve;

    const size_t align = sm11_dual_align();
    size_t set_bytes = 0;
    for (int i = 0; i < n_tensors; ++i) {
        ggml_tensor * t = tensors[i];
        if (!t || t->data || t->view_src) continue;
        set_bytes += sm11_accounted_tensor_bytes(t, align);
    }
    // If the whole set fits, every tensor may stay on device, including tall tables.
    // If it does not fit, tall unused-row tables go host first so MUL_MAT weights
    // can still occupy remaining VRAM; leftover overflow also host-backs.
    const bool set_overflows = set_bytes > device_budget;

    std::vector<ggml_tensor *> device_ts;
    std::vector<ggml_tensor *> host_ts;
    std::vector<ggml_tensor *> rest_ts;
    size_t device_bytes = 0, host_bytes = 0;
    for (int i = 0; i < n_tensors; ++i) {
        ggml_tensor * t = tensors[i];
        if (!t || t->data || t->view_src) continue;
        const size_t nb = sm11_align_up(ggml_nbytes(t), align);
        if (set_overflows && sm11_tensor_sparse_rows(t)) {
            host_ts.push_back(t);
            host_bytes += nb;
        } else {
            rest_ts.push_back(t);
        }
    }
    size_t device_accounted = sm11_debug_guards_enabled ? sm11_guard_page_bytes() : 0;
    size_t host_accounted = sm11_debug_guards_enabled ? sm11_guard_page_bytes() : 0;
    for (ggml_tensor * t : host_ts) {
        host_accounted += sm11_accounted_tensor_bytes(t, align);
    }
    for (ggml_tensor * t : rest_ts) {
        const size_t nb = sm11_align_up(ggml_nbytes(t), align);
        const size_t accounted = sm11_accounted_tensor_bytes(t, align);
        if (device_accounted + accounted > device_budget) {
            host_ts.push_back(t);
            host_bytes += nb;
            host_accounted += accounted;
        } else {
            device_ts.push_back(t);
            device_bytes += nb;
            device_accounted += accounted;
        }
    }
    if (sm11_debug_guards_enabled) {
        if (!device_ts.empty()) device_accounted += sm11_guard_page_bytes();
        if (!host_ts.empty()) host_accounted += sm11_guard_page_bytes();
    }

    std::vector<ggml_backend_buffer_t> parts;
    auto alloc_group = [&](std::vector<ggml_tensor *> & group, size_t bytes, bool host) -> bool {
        if (group.empty()) return true;
        ggml_backend_buffer_t buffer = nullptr;
        if (host) {
            if (sm11_debug_guards_enabled) {
                buffer = sm11_alloc_host_backed_tensors(buft, sctx, group.data(), (int) group.size());
                if (!buffer) return false;
                parts.push_back(buffer);
                return true;
            }
            buffer = sm11_alloc_host_backed(buft, sctx, sm11_dual_align_up(bytes));
        } else {
            buffer = sm11_alloc_device(buft, sctx, sm11_dual_align_up(bytes));
            if (!buffer) {
                // Device mapping missed; keep the set alive on HVVRAM.
                if (sm11_debug_guards_enabled) {
                    buffer = sm11_alloc_host_backed_tensors(buft, sctx, group.data(), (int) group.size());
                    if (!buffer) return false;
                    parts.push_back(buffer);
                    return true;
                }
                buffer = sm11_alloc_host_backed(buft, sctx, sm11_dual_align_up(bytes));
            }
        }
        if (!buffer) return false;
        ggml_tallocr tallocr = ggml_tallocr_new(buffer);
        for (ggml_tensor * t : group) {
            if (ggml_tallocr_alloc(&tallocr, t) != GGML_STATUS_SUCCESS) {
                ggml_backend_buffer_free(buffer);
                return false;
            }
        }
        parts.push_back(buffer);
        return true;
    };
    if (!alloc_group(device_ts, device_bytes, false) || !alloc_group(host_ts, host_bytes, true)) {
        for (ggml_backend_buffer_t b : parts) ggml_backend_buffer_free(b);
        return nullptr;
    }
    for (int i = 0; i < n_tensors; ++i) {
        ggml_tensor * t = tensors[i];
        if (t && t->view_src && t->buffer == nullptr) ggml_backend_view_init(t);
    }
    if (parts.empty()) return sm11_buft_alloc_buffer(buft, 0);
    if (parts.size() == 1) return parts[0];
    fprintf(stderr, "ggml-sm11 hvvram: hybrid map device=%zu host=%zu bytes accounted_device=%zu accounted_host=%zu\n",
            device_bytes, host_bytes, device_accounted, host_accounted);
    return ggml_backend_multi_buffer_alloc_buffer(parts.data(), parts.size());
}

static struct ggml_backend_buffer_type_i g_sm11_buft_i = {
    /* .get_name         = */ sm11_buft_get_name,
    /* .alloc_buffer     = */ sm11_buft_alloc_buffer,
    /* .alloc_buffer_n   = */ sm11_buft_alloc_buffer_n,
    /* .get_alignment    = */ sm11_buft_get_alignment,
    /* .get_max_size     = */ sm11_buft_get_max_size,
    /* .get_alloc_size   = */ sm11_buft_get_alloc_size,
    /* .get_alloc_size_n = */ nullptr,
    /* .is_host          = */ nullptr,
};

static void sm11_parse_op_env_list(const char * list, bool out[GGML_OP_COUNT]) {
    if (!list || !list[0]) return;
    std::string s = list;
    size_t pos = 0;
    while (pos <= s.size()) {
        size_t comma = s.find(',', pos);
        if (comma == std::string::npos) comma = s.size();
        std::string name = s.substr(pos, comma - pos);
        for (int o = 0; o < GGML_OP_COUNT; ++o) {
            if (name == ggml_op_name((enum ggml_op) o)) out[o] = true;
        }
        pos = comma + 1;
    }
}

static bool sm11_conv_locality_op(const ggml_tensor * op);

extern "C" bool sm11_supports_op_layout(const struct ggml_tensor * op) {
    if (!op) return false;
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
            if (!op->src[0] || ggml_nelements(op->src[0]) != ggml_nelements(op)) return false;
            if (op->src[0]->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32) return true;
            return op->op == GGML_OP_CPY &&
                   ggml_is_contiguous(op->src[0]) && ggml_is_contiguous(op) &&
                   ((op->src[0]->type == GGML_TYPE_I32 && op->type == GGML_TYPE_F32) ||
                    (op->src[0]->type == GGML_TYPE_F16 && op->type == GGML_TYPE_F32) ||
                    (op->src[0]->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F16));
        case GGML_OP_CONCAT:
            return op->src[0] && op->src[1] &&
                   op->src[0]->type == GGML_TYPE_F32 &&
                   op->src[1]->type == GGML_TYPE_F32 &&
                   op->type == GGML_TYPE_F32 &&
                   ggml_is_contiguous(op);
        case GGML_OP_PAD:
            return op->src[0] &&
                   op->src[0]->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32 &&
                   ggml_is_contiguous(op) && !op->op_params[8];
        case GGML_OP_FILL:
            return ggml_is_contiguous(op) &&
                   (op->type == GGML_TYPE_F32 || op->type == GGML_TYPE_F16);
        case GGML_OP_SET_ROWS: {
            if (!op->src[0] || !op->src[1]) return false;
            if (op->src[1]->type != GGML_TYPE_I32 && op->src[1]->type != GGML_TYPE_I64) return false;
            if (op->type == GGML_TYPE_F32 && op->src[0]->type == GGML_TYPE_F32) return true;
            if (op->type == GGML_TYPE_F16 &&
                (op->src[0]->type == GGML_TYPE_F16 || op->src[0]->type == GGML_TYPE_F32)) {
                return true;
            }
            return false;
        }
        case GGML_OP_ADD:
        case GGML_OP_MUL:
        case GGML_OP_SUB:
            return op->src[0] && op->src[1] &&
                   op->src[0]->type == GGML_TYPE_F32 &&
                   op->src[1]->type == GGML_TYPE_F32 &&
                   op->type == GGML_TYPE_F32 &&
                   ggml_is_contiguous(op) &&
                   ggml_is_contiguous(op->src[0]) &&
                   ggml_is_contiguous(op->src[1]) &&
                   ggml_can_repeat(op->src[1], op->src[0]);
        case GGML_OP_SCALE:
        case GGML_OP_CLAMP:
            return op->src[0] &&
                   op->src[0]->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32 &&
                   ggml_is_contiguous(op) &&
                   ggml_is_contiguous(op->src[0]);
        case GGML_OP_UNARY: {
            if (!op->src[0] || op->src[0]->type != GGML_TYPE_F32 || op->type != GGML_TYPE_F32 ||
                !ggml_is_contiguous(op) || !ggml_is_contiguous(op->src[0])) return false;
            auto uop = ggml_get_unary_op(op);
            return uop == GGML_UNARY_OP_SILU || uop == GGML_UNARY_OP_GELU ||
                   uop == GGML_UNARY_OP_RELU || uop == GGML_UNARY_OP_SIGMOID ||
                   uop == GGML_UNARY_OP_SOFTPLUS || uop == GGML_UNARY_OP_TANH;
        }
        case GGML_OP_RMS_NORM:
        case GGML_OP_NORM:
            return op->src[0] &&
                   op->src[0]->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32 &&
                   ggml_is_contiguous(op) &&
                   ggml_is_contiguous(op->src[0]);
        case GGML_OP_SOFT_MAX: {
            if (!op->src[0] || op->src[0]->type != GGML_TYPE_F32 || op->type != GGML_TYPE_F32 ||
                !ggml_is_contiguous(op->src[0]) || !ggml_is_contiguous(op)) {
                return false;
            }
            if (op->src[1]) {
                if (op->src[1]->type != GGML_TYPE_F32 && op->src[1]->type != GGML_TYPE_F16) return false;
                if (!ggml_is_contiguous(op->src[1])) return false;
                if (op->src[1]->ne[0] != op->src[0]->ne[0]) return false;
                if (op->src[1]->ne[1] < op->src[0]->ne[1]) return false;
                if (op->src[0]->ne[2] % op->src[1]->ne[2] != 0) return false;
                if (op->src[0]->ne[3] % op->src[1]->ne[3] != 0) return false;
            }
            if (op->src[2]) {
                if (op->src[2]->type != GGML_TYPE_F32 || !ggml_is_contiguous(op->src[2])) return false;
                if (op->src[2]->ne[0] != op->src[0]->ne[2]) return false;
                // Unmasked softmax kernel has no sink path.
                if (!op->src[1]) return false;
            }
            return true;
        }
        case GGML_OP_SSM_CONV:
            return op->src[0] && op->src[1] &&
                   op->src[0]->type == GGML_TYPE_F32 && op->src[1]->type == GGML_TYPE_F32 &&
                   op->type == GGML_TYPE_F32 &&
                   ggml_is_contiguous(op) &&
                   ggml_is_contiguous(op->src[0]) &&
                   ggml_is_contiguous(op->src[1]);
        case GGML_OP_FLASH_ATTN_EXT: {
            if (!op->src[0] || op->src[0]->type != GGML_TYPE_F32) return false;
            if (!op->src[1] || (op->src[1]->type != GGML_TYPE_F32 && op->src[1]->type != GGML_TYPE_F16)) return false;
            if (!op->src[2] || (op->src[2]->type != GGML_TYPE_F32 && op->src[2]->type != GGML_TYPE_F16)) return false;
            if (op->type != GGML_TYPE_F32) return false;
            if (op->src[0]->ne[0] > 128 || op->src[2]->ne[0] > 128) return false;
            if (op->src[3]) {
                if (op->src[3]->type != GGML_TYPE_F16 && op->src[3]->type != GGML_TYPE_F32) return false;
                if (!ggml_is_contiguous(op->src[3])) return false;
            }
            if (op->src[4]) return false; // sinks not in the fused kernel
            float max_bias = 0.0f, logit_softcap = 0.0f;
            memcpy(&max_bias, (const float *) op->op_params + 1, sizeof(float));
            memcpy(&logit_softcap, (const float *) op->op_params + 2, sizeof(float));
            return max_bias == 0.0f && logit_softcap == 0.0f;
        }
        case GGML_OP_GET_ROWS:
            if (!op->src[0] || !op->src[1] || op->src[1]->type != GGML_TYPE_I32 || op->type != GGML_TYPE_F32) return false;
            if (!ggml_is_contiguous(op) || !ggml_is_contiguous(op->src[1])) return false;
            if (op->src[0]->type == GGML_TYPE_F32) return ggml_is_contiguous(op->src[0]);
            return (op->src[0]->type == GGML_TYPE_Q4_K ||
                    op->src[0]->type == GGML_TYPE_Q5_K ||
                    op->src[0]->type == GGML_TYPE_Q6_K) &&
                   ggml_is_contiguous(op->src[0]) &&
                   (op->src[0]->ne[0] % 256 == 0);
        case GGML_OP_ROPE: {
            if (!op->src[0] || !op->src[1]) return false;
            if (op->src[0]->type != GGML_TYPE_F32 || op->src[1]->type != GGML_TYPE_I32) return false;
            if (op->src[2] && (op->src[2]->type != GGML_TYPE_F32 || !ggml_is_contiguous(op->src[2]))) return false;
            if (op->type != GGML_TYPE_F32 || !ggml_is_contiguous(op) || !ggml_is_contiguous(op->src[0])) return false;
            if (!ggml_is_contiguous(op->src[1])) return false;
            // CPU RoPE reads pos[i2]. The kernel indexes the position tensor the same way.
            if (ggml_nelements(op->src[1]) < op->src[0]->ne[2]) return false;
            const int mode = op->op_params[2];
            if (mode != GGML_ROPE_TYPE_NORMAL && mode != GGML_ROPE_TYPE_NEOX) return false;
            float ext_factor = 0.0f;
            memcpy(&ext_factor, (const float *) op->op_params + 7, sizeof(float));
            if (ext_factor != 0.0f) return false; // YaRN interpolation is not in the kernel
            const int n_dims = op->op_params[1];
            const int n_offs = op->op_params[15];
            if (n_dims <= 0 || (n_dims % 2) != 0) return false;
            if (n_offs < 0 || (n_offs % 2) != 0) return false;
            if (n_offs + n_dims > op->src[0]->ne[0]) return false;
            if (op->src[2] && op->src[2]->ne[0] < n_dims / 2) return false;
            return true;
        }
        case GGML_OP_REPEAT:
            return op->src[0] && op->src[0]->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32 &&
                   ggml_is_contiguous(op) && ggml_is_contiguous(op->src[0]);
        case GGML_OP_TOP_K:
            return op->src[0] && op->src[0]->type == GGML_TYPE_F32 && op->type == GGML_TYPE_I32 &&
                   ggml_is_contiguous(op) && ggml_is_contiguous(op->src[0]) &&
                   op->ne[0] > 0 && op->ne[0] <= op->src[0]->ne[0];
        case GGML_OP_MUL_MAT: {
            // G84 MUL_MAT is far slower than the CPU backend. Leave MUL_MAT on CPU unless
            // SM11_GPU_MULMAT=1 asks for the SM11 kernels.
            static int gpu_mm = -1;
            if (gpu_mm < 0) {
                const char * e = getenv("SM11_GPU_MULMAT");
                gpu_mm = (e && e[0] && e[0] != '0') ? 1 : 0;
            }
            if (!gpu_mm) return false;
            const ggml_tensor * a = op->src[0];
            const ggml_tensor * b = op->src[1];
            if (!a || !b) return false;
            if (b->type != GGML_TYPE_F32 || op->type != GGML_TYPE_F32) return false;
            if (a->ne[2] != 1 || a->ne[3] != 1 || b->ne[2] != 1 || b->ne[3] != 1) return false;
            if (!ggml_is_contiguous(op) || !ggml_is_contiguous(a) || !ggml_is_contiguous(b)) return false;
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

static bool sm11_supports_op_impl(const ggml_tensor * op) {
    if (!op) return false;
    // SM11_CPU_OPS=ALL or a comma-separated list of ggml op names keeps those ops on CPU.
    // SM11_GPU_OPS=1 enables every SM11 kernel that passes the checks below.
    // SM11_GPU_OPS=GET_ROWS,ROPE (comma names, not digits) enables only those ops on SM11;
    // everything else stays on the CPU backend (weights may still live on SM11 buffers).
    {
        static int parsed = 0;
        static bool cpu_all = false;
        static bool cpu_ops[GGML_OP_COUNT] = {};
        static bool gpu_whitelist[GGML_OP_COUNT] = {};
        static bool gpu_whitelist_mode = false;
        if (!parsed) {
            parsed = 1;
            const char * e = getenv("SM11_CPU_OPS");
            const char * gpu = getenv("SM11_GPU_OPS");
            bool gpu_enable_all = false;
            if (gpu && gpu[0] && gpu[0] != '0') {
                if (strcmp(gpu, "1") == 0 || strcasecmp(gpu, "ALL") == 0) {
                    gpu_enable_all = true;
                } else {
                    bool has_alpha = false;
                    for (const char * p = gpu; *p; ++p) {
                        if ((*p >= 'A' && *p <= 'Z') || (*p >= 'a' && *p <= 'z') || *p == '_') {
                            has_alpha = true;
                            break;
                        }
                    }
                    if (has_alpha || strchr(gpu, ',')) {
                        gpu_whitelist_mode = true;
                        cpu_all = true;
                        sm11_parse_op_env_list(gpu, gpu_whitelist);
                    } else {
                        gpu_enable_all = true;
                    }
                }
            }
            if (!gpu_enable_all && !gpu_whitelist_mode && !(e && e[0])) cpu_all = true;
            if (e && e[0]) {
                if (strcmp(e, "ALL") == 0) cpu_all = true;
                sm11_parse_op_env_list(e, cpu_ops);
            }
        }
        // Recurrent and KV state live on SM11 buffers. CPY/CONT/DUP of those
        // tensors cannot move to the CPU backend, same as GET_ROWS/SET_ROWS/FILL.
        const bool mandatory_gpu = op && (op->op == GGML_OP_GET_ROWS || op->op == GGML_OP_SET_ROWS ||
                                        op->op == GGML_OP_FILL || op->op == GGML_OP_CPY ||
                                        op->op == GGML_OP_CONT || op->op == GGML_OP_DUP);
        const bool conv_place = sm11_conv_locality_op(op);
        const bool whitelisted_gpu = mandatory_gpu || conv_place ||
                                     (gpu_whitelist_mode && op && gpu_whitelist[op->op]);
        if (!whitelisted_gpu && (cpu_all || (op && cpu_ops[op->op]))) {
            // Layout ops always pass through (buffer-only, no compute).
            // SET_ROWS, FILL, and cache copies target SM11-buffered state whose
            // buffer is not accessible to the CPU backend, so SM11 must always
            // claim support.
            if (op->op != GGML_OP_NONE && op->op != GGML_OP_RESHAPE && op->op != GGML_OP_VIEW &&
                op->op != GGML_OP_PERMUTE && op->op != GGML_OP_TRANSPOSE &&
                op->op != GGML_OP_SET_ROWS && op->op != GGML_OP_FILL &&
                op->op != GGML_OP_GET_ROWS && op->op != GGML_OP_CPY &&
                op->op != GGML_OP_CONT && op->op != GGML_OP_DUP) {
                return false;
            }
        }
    }
    return sm11_supports_op_layout(op);
}

static bool sm11_stage_slot(sm11_context * sctx, size_t nbytes, CUdeviceptr * out) {
    if (!sctx || nbytes == 0) {
        *out = 0;
        return true;
    }
    const size_t nb = sm11_dual_align_up(nbytes);
    const int idx = sctx->stage_next++ & 1;
    CUdeviceptr * slot = idx ? &sctx->stage_b : &sctx->stage_a;
    size_t * cap = idx ? &sctx->stage_b_cap : &sctx->stage_a_cap;
    if (*cap < nb) {
        if (*slot && sctx->cu.cuMemFree) sctx->cu.cuMemFree(*slot);
        *slot = 0;
        *cap = 0;
        if (sctx->cu.cuMemAlloc(slot, nb) != CUDA_SUCCESS) return false;
        *cap = nb;
    }
    *out = *slot;
    return true;
}

static bool sm11_stage_htod(sm11_context * sctx, const void * host, size_t nbytes, CUdeviceptr * out) {
    *out = 0;
    if (!host || nbytes == 0) return true;
    if (!sm11_stage_slot(sctx, nbytes, out)) return false;
    if (sctx->cu.cuMemcpyHtoD(*out, host, nbytes) != CUDA_SUCCESS) return false;
    sctx->mark_gpu_pending();
    return true;
}

// Destination staging is a third slot so SSM_CONV src uploads cannot overwrite bx.
static bool sm11_stage_dst(sm11_context * sctx, size_t nbytes, CUdeviceptr * out) {
    *out = 0;
    if (!sctx || nbytes == 0) return true;
    const size_t nb = sm11_dual_align_up(nbytes);
    if (sctx->stage_d_cap < nb) {
        if (sctx->stage_d && sctx->cu.cuMemFree) sctx->cu.cuMemFree(sctx->stage_d);
        sctx->stage_d = 0;
        sctx->stage_d_cap = 0;
        if (sctx->cu.cuMemAlloc(&sctx->stage_d, nb) != CUDA_SUCCESS) return false;
        sctx->stage_d_cap = nb;
    }
    *out = sctx->stage_d;
    return true;
}

// G84 SSM_CONV loses to the i5-4570 once activations bounce through the card.
// Host execution is the default for host-backed shortconv; SM11_SSM_CONV_HOST=0
// restores the GPU kernel for a bisect.
static bool sm11_ssm_conv_host_on() {
    static int on = -1;
    if (on < 0) {
        const char * e = getenv("SM11_SSM_CONV_HOST");
        on = (e && e[0] == '0') ? 0 : 1;
    }
    return on == 1;
}

static bool sm11_env_is_one(const char * name) {
    const char * e = getenv(name);
    return e && e[0] == '1' && e[1] == '\0';
}

// Host flags run CPU-matching kernels through sm11_host_fallback and skip PTX.
static bool sm11_rope_host_on() {
    static int on = -1;
    if (on < 0) on = sm11_env_is_one("SM11_ROPE_HOST") ? 1 : 0;
    return on == 1;
}

static bool sm11_rms_host_on() {
    static int on = -1;
    if (on < 0) on = sm11_env_is_one("SM11_RMS_HOST") ? 1 : 0;
    return on == 1;
}

static bool sm11_norm_host_on() {
    static int on = -1;
    if (on < 0) on = sm11_env_is_one("SM11_NORM_HOST") ? 1 : 0;
    return on == 1;
}

static bool sm11_softmax_host_on() {
    static int on = -1;
    if (on < 0) on = sm11_env_is_one("SM11_SOFTMAX_HOST") ? 1 : 0;
    return on == 1;
}

static bool sm11_ssm_conv_host(ggml_tensor * node) {
    const ggml_tensor * sx = node->src[0];
    const ggml_tensor * cw = node->src[1];
    if (!sx || !cw || !sx->data || !cw->data || !node->data) return false;
    if (sx->type != GGML_TYPE_F32 || cw->type != GGML_TYPE_F32 || node->type != GGML_TYPE_F32) return false;
    if (sx->nb[0] != sizeof(float) || cw->nb[0] != sizeof(float) || node->nb[0] != sizeof(float)) return false;
    // CPU SSM_CONV requires packed conv rows; a strided view must not take this path.
    if (sx->nb[1] != (size_t) sx->ne[0] * sizeof(float)) return false;
    const int nc  = (int) cw->ne[0];
    const int nr  = (int) sx->ne[1];
    const int n_t = (int) node->ne[1];
    const int n_s = (int) node->ne[2];
    if (nc <= 0 || n_t < 0 || nr <= 0) return false;
    for (int i3 = 0; i3 < n_s; ++i3) {
        for (int i2 = 0; i2 < n_t; ++i2) {
            for (int i1 = 0; i1 < nr; ++i1) {
                const float * s = (const float *) ((const char *) sx->data +
                    (size_t) i1 * sx->nb[1] + (size_t) i2 * sx->nb[0] + (size_t) i3 * sx->nb[2]);
                const float * c = (const float *) ((const char *) cw->data + (size_t) i1 * cw->nb[1]);
                float sum = 0.f;
                for (int i0 = 0; i0 < nc; ++i0) sum += s[i0] * c[i0];
                float * out = (float *) ((char *) node->data +
                    (size_t) i1 * node->nb[0] + (size_t) i2 * node->nb[1] + (size_t) i3 * node->nb[2]);
                *out = sum;
            }
        }
    }
    return true;
}

static bool sm11_shortconv_place_on() {
    static int on = -1;
    if (on < 0) {
        const char * e = getenv("SM11_SHORTCONV_PLACE");
        on = (e && e[0] == '0') ? 0 : 1;
    }
    return on == 1;
}

// CONCAT/PAD/CONT on the named .conv. island. Default off: COPY=1 recovered
// 5/6 after the PARAM resident-cache fix, then dropped coding median 16.53 → 13.46.
static bool sm11_shortconv_copy_on() {
    static int on = -1;
    if (on < 0) {
        const char * e = getenv("SM11_SHORTCONV_COPY");
        on = (e && e[0] == '1') ? 1 : 0;
    }
    return on == 1;
}

static bool sm11_conv_locality_op(const ggml_tensor * op) {
    if (!sm11_shortconv_place_on() || !op || !op->name[0]) return false;
    if (!strstr(op->name, ".conv.")) return false;
    switch (op->op) {
        case GGML_OP_SSM_CONV:
            return true;
        case GGML_OP_CONCAT:
        case GGML_OP_PAD:
        case GGML_OP_CONT:
        case GGML_OP_CPY:
        case GGML_OP_DUP:
            return sm11_shortconv_copy_on();
        default:
            return false;
    }
}

static bool sm11_tensor_leaf_weights(const ggml_tensor * t) {
    if (!t || !t->buffer) return false;
    if (ggml_backend_buffer_get_usage(t->buffer) != GGML_BACKEND_BUFFER_USAGE_WEIGHTS) {
        return false;
    }
    // Training PARAM tensors are not inference mmap weights.
    return (t->flags & GGML_TENSOR_FLAG_PARAM) == 0;
}

static bool sm11_tensor_immutable_weight(const ggml_tensor * t) {
    if (!t || (t->flags & GGML_TENSOR_FLAG_INPUT)) return false;
    const ggml_tensor * cur = t;
    for (int guard = 0; cur && guard < 24; ++guard) {
        if (cur->op == GGML_OP_NONE) {
            // OP_NONE leaves on compute buffers include recurrent conv state; only WEIGHTS buffers are cacheable.
            return sm11_tensor_leaf_weights(cur);
        }
        switch (cur->op) {
            case GGML_OP_VIEW:
            case GGML_OP_RESHAPE:
            case GGML_OP_CONT:
            case GGML_OP_TRANSPOSE:
            case GGML_OP_PERMUTE:
                cur = cur->src[0];
                break;
            default:
                return false;
        }
    }
    return false;
}

// Live LFM3 shortconv keeps activations on SM11_Host, conv weights and the
// destination on the SM11 device. Copying those small spans and running the
// CPU kernel beat the G84 H2D + kernel path when the weight copy is cached.
static bool sm11_ssm_conv_gather_f32(sm11_context * sctx, const ggml_tensor * t, std::vector<float> & out) {
    if (!sctx || !t || !t->data || t->type != GGML_TYPE_F32 || t->nb[0] != sizeof(float)) return false;
    const size_t n = (size_t) ggml_nelements(t);
    out.resize(n);
    const bool dev = sm11_tensor_data_on_device(t);
    if (ggml_is_contiguous(t)) {
        if (!dev) {
            memcpy(out.data(), t->data, n * sizeof(float));
            return true;
        }
        return sctx->memcpy_dtoh(out.data(), reinterpret_cast<CUdeviceptr>(t->data), n * sizeof(float));
    }
    if (dev) return false;
    size_t k = 0;
    for (int64_t i3 = 0; i3 < t->ne[3]; ++i3) {
        for (int64_t i2 = 0; i2 < t->ne[2]; ++i2) {
            for (int64_t i1 = 0; i1 < t->ne[1]; ++i1) {
                const char * row = (const char *) t->data + i1 * t->nb[1] + i2 * t->nb[2] + i3 * t->nb[3];
                memcpy(out.data() + k, row, (size_t) t->ne[0] * sizeof(float));
                k += (size_t) t->ne[0];
            }
        }
    }
    return k == n;
}

static bool sm11_ssm_conv_mixed(sm11_context * sctx, ggml_tensor * node) {
    const ggml_tensor * sx = node ? node->src[0] : nullptr;
    const ggml_tensor * cw = node ? node->src[1] : nullptr;
    if (!sctx || !node || !sx || !cw || !sx->data || !cw->data || !node->data) return false;
    if (sx->type != GGML_TYPE_F32 || cw->type != GGML_TYPE_F32 || node->type != GGML_TYPE_F32) return false;
    if (sx->nb[0] != sizeof(float) || cw->nb[0] != sizeof(float) || node->nb[0] != sizeof(float)) return false;

    const bool sx_host = !sm11_tensor_data_on_device(sx);
    const bool cw_host = !sm11_tensor_data_on_device(cw);
    const bool dst_host = !sm11_tensor_data_on_device(node);
    if (sx_host && cw_host && dst_host &&
        sx->nb[1] == (size_t) sx->ne[0] * sizeof(float)) {
        return sm11_ssm_conv_host(node);
    }

    std::vector<float> sx_store, cw_store, dst_store;
    const float * sx_h = nullptr;
    const float * cw_h = nullptr;
    if (sx_host && ggml_is_contiguous(sx)) {
        sx_h = (const float *) sx->data;
    } else if (!sm11_ssm_conv_gather_f32(sctx, sx, sx_store)) {
        return false;
    } else {
        sx_h = sx_store.data();
    }

    if (cw_host && ggml_is_contiguous(cw)) {
        cw_h = (const float *) cw->data;
    } else if (sm11_tensor_immutable_weight(cw) && sm11_tensor_data_on_device(cw) && ggml_is_contiguous(cw)) {
        static std::unordered_map<const void *, std::vector<float>> cache;
        std::vector<float> & slot = cache[cw->data];
        const size_t n = (size_t) ggml_nelements(cw);
        if (slot.size() != n) {
            slot.resize(n);
            if (!sctx->memcpy_dtoh(slot.data(), reinterpret_cast<CUdeviceptr>(cw->data), n * sizeof(float))) {
                cache.erase(cw->data);
                return false;
            }
        }
        cw_h = slot.data();
    } else if (!sm11_ssm_conv_gather_f32(sctx, cw, cw_store)) {
        return false;
    } else {
        cw_h = cw_store.data();
    }

    const int nc  = (int) cw->ne[0];
    const int ncs = (int) sx->ne[0];
    const int nr  = (int) sx->ne[1];
    const int n_t = (int) node->ne[1];
    const int n_s = (int) node->ne[2];
    if (nc <= 0 || ncs < nc || nr <= 0 || n_t < 0 || n_s < 0) return false;
    const size_t dst_n = (size_t) ggml_nelements(node);
    float * dst_h = nullptr;
    if (dst_host && ggml_is_contiguous(node)) {
        dst_h = (float *) node->data;
    } else {
        dst_store.resize(dst_n);
        dst_h = dst_store.data();
    }
    for (int i3 = 0; i3 < n_s; ++i3) {
        for (int i2 = 0; i2 < n_t; ++i2) {
            for (int i1 = 0; i1 < nr; ++i1) {
                const float * s = sx_h + ((i3 * nr + i1) * ncs + i2);
                const float * c = cw_h + i1 * nc;
                float sum = 0.f;
                for (int i0 = 0; i0 < nc; ++i0) sum += s[i0] * c[i0];
                dst_h[(i3 * n_t + i2) * nr + i1] = sum;
            }
        }
    }
    if (dst_h == node->data) return true;
    if (dst_host) {
        size_t k = 0;
        for (int64_t i3 = 0; i3 < node->ne[3]; ++i3) {
            for (int64_t i2 = 0; i2 < node->ne[2]; ++i2) {
                for (int64_t i1 = 0; i1 < node->ne[1]; ++i1) {
                    char * row = (char *) node->data + i1 * node->nb[1] + i2 * node->nb[2] + i3 * node->nb[3];
                    memcpy(row, dst_h + k, (size_t) node->ne[0] * sizeof(float));
                    k += (size_t) node->ne[0];
                }
            }
        }
        return k == dst_n;
    }
    if (!ggml_is_contiguous(node)) return false;
    return sctx->cu.cuMemcpyHtoD(reinterpret_cast<CUdeviceptr>(node->data), dst_h, dst_n * sizeof(float)) == CUDA_SUCCESS;
}

static bool sm11_upload_tensor(sm11_context * sctx, const ggml_tensor * t,
                              CUdeviceptr * out, bool * owned) {
    *owned = false;
    if (!t || !t->data) { *out = 0; return true; }
    if (!sm11_tensor_on_host(t)) {
        *out = reinterpret_cast<CUdeviceptr>(t->data);
        return true;
    }
    const size_t nbytes = ggml_nbytes(t);
    if (nbytes == 0) {
        *out = 0;
        return true;
    }
    // Immutable weights (including views into mmap weights) may use the resident cache.
    const bool leaf_weight = sm11_tensor_immutable_weight(t);
    if (sctx->pager && leaf_weight) {
        unsigned long long resident = sm11_hvvram_resident(sctx->pager, t->data, nbytes);
        if (resident) {
            if (sm11_profile_on()) g_sm11_stage_resident += 1;
            *out = resident;
            return true;
        }
    }
    if (leaf_weight) {
        const double t0 = sm11_profile_on() ? sm11_time_ms() : 0;
        size_t nb = sm11_dual_align_up(nbytes);
        CUdeviceptr dev = 0;
        if (sctx->stage_alloc(&dev, nb) != CUDA_SUCCESS) {
            fprintf(stderr, "ggml-sm11: weight upload alloc failed %s nbytes=%zu\n", t->name, nbytes);
            return false;
        }
        *owned = true;
        if (sctx->cu.cuMemcpyHtoD(dev, t->data, nbytes) != CUDA_SUCCESS) {
            fprintf(stderr, "ggml-sm11: weight upload htod failed %s nbytes=%zu\n", t->name, nbytes);
            sctx->stage_free(dev);
            *owned = false;
            return false;
        }
        sctx->mark_gpu_pending();
        sm11_xfer_account(g_sm11_stage_h2d, nbytes, t0);
        *out = dev;
        return true;
    }
    // Mutable activations reuse a pair of device staging buffers (avoid cuMemAlloc per op).
    const double t0 = sm11_profile_on() ? sm11_time_ms() : 0;
    if (sm11_stage_htod(sctx, t->data, nbytes, out)) {
        sm11_xfer_account(g_sm11_stage_h2d, nbytes, t0);
        return true;
    }
    size_t nb = sm11_dual_align_up(nbytes);
    // Staging a touched span only needs that span to fit; the mapping reserve is for buffer placement.
    if (sctx->stage_alloc(out, nb) != CUDA_SUCCESS) {
        fprintf(stderr, "ggml-sm11: upload alloc failed %s nbytes=%zu\n", t->name, nbytes);
        return false;
    }
    *owned = true;
    if (sctx->cu.cuMemcpyHtoD(*out, t->data, nbytes) != CUDA_SUCCESS) {
        fprintf(stderr, "ggml-sm11: upload htod failed %s nbytes=%zu\n", t->name, nbytes);
        sctx->stage_free(*out);
        *owned = false;
        return false;
    }
    sctx->mark_gpu_pending();
    sm11_xfer_account(g_sm11_stage_h2d, nbytes, t0);
    return true;
}

static bool sm11_is_kquant(enum ggml_type t) {
    return t == GGML_TYPE_Q4_K || t == GGML_TYPE_Q5_K || t == GGML_TYPE_Q6_K;
}

static CUfunction sm11_kquant_dequant(sm11_context * sctx, enum ggml_type t) {
    if (t == GGML_TYPE_Q5_K) return sctx->k.dequant_q5_K;
    if (t == GGML_TYPE_Q6_K) return sctx->k.dequant_q6_K;
    return sctx->k.dequant_q4_K;
}

static CUfunction sm11_kquant_mul_mat(sm11_context * sctx, enum ggml_type t) {
    if (t == GGML_TYPE_Q5_K) return sctx->k.mul_mat_q5_K;
    if (t == GGML_TYPE_Q6_K) return sctx->k.mul_mat_q6_K;
    return sctx->k.mul_mat_q4_K;
}

// Per-row arena staging (pre-batch path); kept for SM11_GET_ROWS_BATCH=0 / compile-out.
static bool sm11_get_rows_serial_legacy(sm11_context * sctx, CUdeviceptr dst, ggml_tensor * node,
                                        const ggml_tensor * wt, const ggml_tensor * it,
                                        const std::vector<int32_t> & ids, unsigned ncols, unsigned nrows) {
    const size_t row_w = ggml_row_size(wt->type, wt->ne[0]);
    const size_t row_f = (size_t) ncols * sizeof(float);
    CUdeviceptr ddev = dst;
    bool d_owned = false;
    if (sm11_tensor_on_host(node)) {
        if (sctx->stage_alloc(&ddev, sm11_dual_align_up(ggml_nbytes(node))) != CUDA_SUCCESS) return false;
        d_owned = true;
    }
    const bool leaf_weight = sm11_tensor_on_host(wt) && sm11_tensor_immutable_weight(wt);
    bool ok = true;
    for (unsigned r = 0; ok && r < nrows; ++r) {
        int32_t id = ids[r];
        if (id < 0 || id >= wt->ne[1]) {
            fprintf(stderr, "ggml-sm11: GET_ROWS id %d outside ne1=%lld\n", id, (long long) wt->ne[1]);
            ok = false;
            break;
        }
        const unsigned i11 = it->ne[0] ? (r / (unsigned) it->ne[0]) % (unsigned) it->ne[1] : 0;
        const unsigned i12 = (it->ne[0] && it->ne[1]) ? r / (unsigned) (it->ne[0] * it->ne[1]) : 0;
        const size_t slice = (size_t) i11 * wt->nb[2] + (size_t) i12 * wt->nb[3];
        const void * host_row = (const char *) wt->data + (size_t) id * wt->nb[1] + slice;
        CUdeviceptr qrow = 0;
        bool q_owned = false;
        if (sm11_tensor_on_host(wt)) {
            unsigned long long cached =
                (sctx->pager && leaf_weight) ? sm11_hvvram_resident(sctx->pager, host_row, row_w) : 0;
            if (cached) {
                if (sm11_profile_on()) g_sm11_stage_resident += 1;
                qrow = cached;
            } else if (sctx->pager && sm11_hvvram_arena(sctx->pager)) {
                unsigned long long arena = sm11_hvvram_arena(sctx->pager);
                if (!sm11_hvvram_stage_block(sctx->pager, host_row, row_w, arena, nullptr, 0)) {
                    ok = false;
                    break;
                }
                qrow = arena;
            } else {
                size_t nb = sm11_dual_align_up(row_w);
                if (sctx->stage_alloc(&qrow, nb) != CUDA_SUCCESS) {
                    ok = false;
                    break;
                }
                q_owned = true;
                if (sctx->cu.cuMemcpyHtoD(qrow, host_row, row_w) != CUDA_SUCCESS) {
                    ok = false;
                    break;
                }
            }
        } else {
            qrow = reinterpret_cast<CUdeviceptr>(wt->data) + (CUdeviceptr) ((size_t) id * wt->nb[1] + slice);
        }
        CUdeviceptr drow = ddev + (CUdeviceptr) ((size_t) r * row_f);
        if (wt->type == GGML_TYPE_F32) {
            sctx->mark_gpu_pending();
            ok = sctx->cu.cuMemcpyDtoD(drow, qrow, row_f) == CUDA_SUCCESS;
        } else {
            unsigned nel = ncols;
            CUdeviceptr qarg = qrow;
            void * dargs[] = { &drow, &qarg, &nel };
            unsigned gx = (nel + 255) / 256;
            ok = sctx->launch(sm11_kquant_dequant(sctx, wt->type), gx, 1, 256, dargs);
        }
        if (q_owned) sctx->stage_free(qrow);
    }
    if (ok && d_owned) {
        ok = sctx->read_device(node->data, ddev, ggml_nbytes(node));
    }
    if (d_owned) sctx->stage_free(ddev);
    return ok;
}

static bool sm11_dispatch_dev(sm11_context * sctx, ggml_tensor * node);

// Decode reuses the same host MUL_MAT weights in the same order. Record that
// sequence on the first graph, then stage weight i+1 while weight i computes.
struct sm11_wspan {
    const void * host = nullptr;
    size_t nbytes = 0;
};
static std::vector<sm11_wspan> g_sm11_wseq;
static size_t g_sm11_wseq_i = 0;
static bool g_sm11_wseq_locked = false;

static bool sm11_wspan_eq(const sm11_wspan & s, const void * host, size_t nbytes) {
    return s.host == host && s.nbytes == nbytes;
}

static void sm11_stream_stage_weight(sm11_context * sctx, const void * host, size_t nbytes) {
    if (!sctx || !sctx->pager || !host || nbytes == 0) return;
    sm11_hvvram_willneed(host, nbytes);
    if (sm11_hvvram_ahead_holds(sctx->pager, host, nbytes)) return;
    // Already resident: decode hits the cache, so do not spend the ahead slot.
    if (sm11_hvvram_resident_has(sctx->pager, host, nbytes)) return;
    (void) sm11_hvvram_stage_ahead(sctx->pager, host, nbytes);
}

// Prefer a cache hit, then a stream-ahead hit, then insert into the resident
// cache when the budget still has room. A miss falls through to tiled staging.
static CUdeviceptr sm11_mul_mat_weight_gpu(sm11_context * sctx, const ggml_tensor * wt) {
    if (!sctx || !sctx->pager || !wt || !wt->data) return 0;
    const size_t nbytes = ggml_nbytes(wt);
    const unsigned long long cached = sm11_hvvram_resident_find(sctx->pager, wt->data, nbytes);
    if (cached) return cached;
    if (sm11_risky_stream_ahead() && sm11_hvvram_ahead_hit(sctx->pager, wt->data, nbytes)) {
        return sm11_hvvram_ahead(sctx->pager);
    }
    return sm11_hvvram_resident(sctx->pager, wt->data, nbytes);
}

static void sm11_stream_ahead_after(sm11_context * sctx, const ggml_tensor * wt) {
    if (!sm11_risky_stream_ahead() || !sctx || !wt || !wt->data) return;
    if (!sm11_tensor_on_host(wt) || !sm11_tensor_immutable_weight(wt)) return;
    const void * host = wt->data;
    const size_t nbytes = ggml_nbytes(wt);
    if (!g_sm11_wseq_locked) {
        if (!g_sm11_wseq.empty() && sm11_wspan_eq(g_sm11_wseq.front(), host, nbytes) && g_sm11_wseq.size() >= 4) {
            g_sm11_wseq_locked = true;
            g_sm11_wseq_i = 0;
        } else if (g_sm11_wseq.empty() || !sm11_wspan_eq(g_sm11_wseq.back(), host, nbytes)) {
            g_sm11_wseq.push_back({ host, nbytes });
            return;
        } else {
            return;
        }
    }
    size_t found = g_sm11_wseq.size();
    for (size_t n = 0; n < g_sm11_wseq.size(); ++n) {
        const size_t i = (g_sm11_wseq_i + n) % g_sm11_wseq.size();
        if (sm11_wspan_eq(g_sm11_wseq[i], host, nbytes)) { found = i; break; }
    }
    if (found == g_sm11_wseq.size()) {
        g_sm11_wseq_locked = false;
        g_sm11_wseq.clear();
        g_sm11_wseq.push_back({ host, nbytes });
        g_sm11_wseq_i = 0;
        return;
    }
    g_sm11_wseq_i = found + 1;
    if (g_sm11_wseq_i >= g_sm11_wseq.size()) g_sm11_wseq_i = 0;
    const sm11_wspan & nxt = g_sm11_wseq[g_sm11_wseq_i];
    sm11_stream_stage_weight(sctx, nxt.host, nxt.nbytes);
}

static const ggml_tensor * sm11_storage_root(const ggml_tensor * t) {
    int guard = 0;
    while (t && t->view_src && guard++ < 24) t = t->view_src;
    return t;
}

static bool sm11_same_storage(const ggml_tensor * a, const ggml_tensor * b) {
    if (!a || !b) return false;
    if (a == b) return true;
    const ggml_tensor * ra = sm11_storage_root(a);
    const ggml_tensor * rb = sm11_storage_root(b);
    return ra && rb && ra == rb;
}

static bool sm11_node_reads(const ggml_tensor * node, const ggml_tensor * written) {
    if (!node || !written) return false;
    for (int s = 0; s < GGML_MAX_SRC; ++s) {
        if (sm11_same_storage(node->src[s], written)) return true;
    }
    return false;
}

static bool sm11_node_writes(const ggml_tensor * node, const ggml_tensor * storage) {
    if (!node || !storage) return false;
    if (sm11_same_storage(node, storage)) return true;
    // SET_ROWS updates the cache tensor named by src[0].
    if (node->op == GGML_OP_SET_ROWS && sm11_same_storage(node->src[0], storage)) return true;
    return false;
}

static bool sm11_nodes_independent(const ggml_tensor * a, const ggml_tensor * b) {
    if (!a || !b || a == b) return false;
    if (sm11_node_reads(b, a) || sm11_node_reads(a, b)) return false;
    if (sm11_node_writes(a, b) || sm11_node_writes(b, a)) return false;
    for (int s = 0; s < GGML_MAX_SRC; ++s) {
        if (a->src[s] && sm11_node_writes(b, a->src[s])) return false;
        if (b->src[s] && sm11_node_writes(a, b->src[s])) return false;
    }
    return true;
}

static bool sm11_reorder_movable(const ggml_tensor * t) {
    return t && (t->op == GGML_OP_MUL_MAT || t->op == GGML_OP_GET_ROWS);
}

// Bubble independent MUL_MAT and GET_ROWS nodes left. Default off.
static void sm11_reorder_graph(ggml_cgraph * cgraph) {
    if (!sm11_risky_reorder() || !cgraph || cgraph->n_nodes < 2) return;
    for (int i = 1; i < cgraph->n_nodes; ++i) {
        if (!sm11_reorder_movable(cgraph->nodes[i])) continue;
        int j = i;
        while (j > 0 && sm11_nodes_independent(cgraph->nodes[j - 1], cgraph->nodes[j])) {
            ggml_tensor * tmp = cgraph->nodes[j - 1];
            cgraph->nodes[j - 1] = cgraph->nodes[j];
            cgraph->nodes[j] = tmp;
            --j;
        }
    }
}

// Pin the next host immutable weights the graph will read. Default off.
static void sm11_predict_ahead(sm11_context * sctx, ggml_cgraph * cgraph, int from) {
    if (!sctx || !sctx->pager || !cgraph) return;
    const char * pin = getenv("SM11_PREDICT_PIN");
    if (!pin || !*pin || strcmp(pin, "0") == 0 || strcasecmp(pin, "false") == 0 ||
        strcasecmp(pin, "no") == 0 || strcasecmp(pin, "off") == 0) {
        return;
    }
    const void * hosts[16];
    size_t spans[16];
    int n = 0;
    const int last = std::min(cgraph->n_nodes, from + 512);
    for (int j = from; j < last && n < 16; ++j) {
        ggml_tensor * node = cgraph->nodes[j];
        if (!node) continue;
        for (int s = 0; s < GGML_MAX_SRC && n < 16; ++s) {
            const ggml_tensor * src = node->src[s];
            if (!src || !src->data || !sm11_tensor_on_host(src) || !sm11_tensor_immutable_weight(src)) continue;
            const size_t nb = ggml_nbytes(src);
            if (nb == 0 || nb > 64u * 1024u * 1024u) continue;
            bool seen = false;
            for (int k = 0; k < n; ++k) {
                if (hosts[k] == src->data && spans[k] == nb) { seen = true; break; }
            }
            if (seen) continue;
            hosts[n] = src->data;
            spans[n] = nb;
            ++n;
        }
    }
    sm11_hvvram_predict_window(sctx->pager, hosts, spans, n);
}

static void sm11_stream_ahead_graph(sm11_context * sctx, ggml_cgraph * cgraph, int from) {
    if (!sm11_risky_stream_ahead() || !sctx || !cgraph) return;
    for (int j = from; j < cgraph->n_nodes; ++j) {
        ggml_tensor * node = cgraph->nodes[j];
        if (!node || node->op != GGML_OP_MUL_MAT || !node->src[0]) continue;
        const ggml_tensor * wt = node->src[0];
        if (!wt->data || !sm11_tensor_on_host(wt) || !sm11_tensor_immutable_weight(wt)) continue;
        sm11_stream_stage_weight(sctx, wt->data, ggml_nbytes(wt));
        return;
    }
    if (g_sm11_wseq_locked && !g_sm11_wseq.empty()) {
        sm11_stream_stage_weight(sctx, g_sm11_wseq.front().host, g_sm11_wseq.front().nbytes);
    }
}

struct sm11_prof_slot {
    double ms = 0;
    long long n = 0;
    long long host_ops = 0;
};
static sm11_prof_slot g_sm11_prof[GGML_OP_COUNT];
static sm11_prof_slot g_sm11_unary[GGML_UNARY_OP_COUNT];
static long long g_sm11_prof_graphs = 0;
static double g_sm11_prof_total = 0;
static double g_sm11_prof_outside = 0;
static double g_sm11_prof_last_end = 0;

// Phase breakdown for MUL_MAT. Times are fenced so GPU work is charged to the phase that launched it.
struct sm11_mm_bucket {
    char key[128] = {};
    long long n = 0;
    double setup_ms = 0;
    double stage_ms = 0;
    double dequant_ms = 0;
    double kernel_ms = 0;
    double out_ms = 0;
    double total_ms = 0;
    double stage_bytes = 0;
    long long tiles = 0;
    unsigned k = 0, m = 0, batch = 0, tile_rows = 0;
};
static std::vector<sm11_mm_bucket> g_sm11_mm;
static sm11_mm_bucket * g_sm11_mm_cur = nullptr;

static sm11_mm_bucket * sm11_mm_bucket_for(const char * path, const ggml_tensor * wt, unsigned k, unsigned m, unsigned batch, unsigned tile_rows, bool x_host, bool d_host) {
    char key[128];
    snprintf(key, sizeof(key), "%s %s x%s d%s k=%u m=%u n=%u", path, ggml_type_name(wt->type),
             x_host ? "H" : "D", d_host ? "H" : "D", k, m, batch);
    for (auto & b : g_sm11_mm) {
        if (strcmp(b.key, key) == 0) return &b;
    }
    g_sm11_mm.emplace_back();
    sm11_mm_bucket & b = g_sm11_mm.back();
    snprintf(b.key, sizeof(b.key), "%s", key);
    b.k = k;
    b.m = m;
    b.batch = batch;
    b.tile_rows = tile_rows;
    return &b;
}

struct sm11_mm_timer {
    sm11_context * sctx;
    double t;
    explicit sm11_mm_timer(sm11_context * s) : sctx(s), t(0) {
        if (sm11_profile_on()) {
            sctx->fence();
            t = sm11_time_ms();
        }
    }
    void lap(double sm11_mm_bucket::* field) {
        if (!sm11_profile_on() || !g_sm11_mm_cur) return;
        sctx->fence();
        const double now = sm11_time_ms();
        g_sm11_mm_cur->*field += now - t;
        t = now;
    }
};

static bool sm11_row_copy_f32(sm11_context * sctx, const ggml_tensor * src, ggml_tensor * dst) {
    if (!src || !dst || !src->data || !dst->data) return false;
    if (src->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) return false;
    if (ggml_nelements(src) != ggml_nelements(dst)) return false;
    const bool src_dev = sm11_tensor_data_on_device(src);
    const bool dst_dev = sm11_tensor_data_on_device(dst);
    if (src_dev && dst_dev) {
        CUdeviceptr dptr = reinterpret_cast<CUdeviceptr>(dst->data);
        CUdeviceptr sptr = reinterpret_cast<CUdeviceptr>(src->data);
        unsigned n = static_cast<unsigned>(ggml_nelements(dst));
        unsigned gx = (n + 255) / 256;
        if (ggml_is_contiguous(src) && ggml_is_contiguous(dst)) {
            void * args[] = { &dptr, &sptr, &n };
            return sctx->launch(sctx->k.cpy_f32, gx, 1, 256, args);
        }
        unsigned ne0 = (unsigned) src->ne[0], ne1 = (unsigned) src->ne[1];
        unsigned ne2 = (unsigned) src->ne[2], ne3 = (unsigned) src->ne[3];
        uint64_t nb0 = src->nb[0], nb1 = src->nb[1], nb2 = src->nb[2], nb3 = src->nb[3];
        unsigned dne0 = (unsigned) dst->ne[0], dne1 = (unsigned) dst->ne[1];
        unsigned dne2 = (unsigned) dst->ne[2], dne3 = (unsigned) dst->ne[3];
        uint64_t dnb0 = dst->nb[0], dnb1 = dst->nb[1], dnb2 = dst->nb[2], dnb3 = dst->nb[3];
        void * args[] = {
            &dptr, &sptr, &ne0, &ne1, &ne2, &ne3, &nb0, &nb1, &nb2, &nb3,
            &dne0, &dne1, &dne2, &dne3, &dnb0, &dnb1, &dnb2, &dnb3, &n
        };
        return sctx->launch(sctx->k.cpy_strided_f32, gx, 1, 256, args);
    }
    if (sm11_profile_on()) {
        static int logged = 0;
        if (logged < 12) {
            ++logged;
            fprintf(stderr,
                    "ggml-sm11 copyprof %s src=%s src_%s ne=[%lld,%lld,%lld,%lld] nb=[%zu,%zu,%zu,%zu] dst=%s dst_%s ne=[%lld,%lld,%lld,%lld] nb=[%zu,%zu,%zu,%zu] elemwise\n",
                    ggml_op_name(dst->op),
                    src->name, src_dev ? "D" : "H",
                    (long long) src->ne[0], (long long) src->ne[1], (long long) src->ne[2], (long long) src->ne[3],
                    src->nb[0], src->nb[1], src->nb[2], src->nb[3],
                    dst->name, dst_dev ? "D" : "H",
                    (long long) dst->ne[0], (long long) dst->ne[1], (long long) dst->ne[2], (long long) dst->ne[3],
                    dst->nb[0], dst->nb[1], dst->nb[2], dst->nb[3]);
        }
    }
    // At least one side is host memory. Move whole contiguous spans instead of one float per transfer.
    if (src->data == dst->data && src_dev == dst_dev) return true;
    if (!sctx->fence()) return false;

    auto copy_span = [&](const char * sp, char * dp, size_t bytes) -> bool {
        if (bytes == 0) return true;
        if (src_dev && !dst_dev) {
            return sctx->memcpy_dtoh(dp, reinterpret_cast<CUdeviceptr>(sp), bytes);
        }
        if (!src_dev && dst_dev) {
            return sctx->cu.cuMemcpyHtoD(reinterpret_cast<CUdeviceptr>(dp), sp, bytes) == CUDA_SUCCESS;
        }
        memmove(dp, sp, bytes);
        return true;
    };

    if (ggml_is_contiguous(src) && ggml_is_contiguous(dst)) {
        return copy_span((const char *) src->data, (char *) dst->data, (size_t) ggml_nelements(src) * sizeof(float));
    }

    const size_t logical_bytes = (size_t) ggml_nelements(src) * sizeof(float);
    if ((src_dev != dst_dev) && sctx->scratch && sm11_dual_align_up(logical_bytes) <= sctx->scratch_bytes) {
        // Pack a strided device tensor into scratch with one kernel, then one bulk transfer.
        unsigned ne0 = (unsigned) src->ne[0], ne1 = (unsigned) src->ne[1];
        unsigned ne2 = (unsigned) src->ne[2], ne3 = (unsigned) src->ne[3];
        unsigned dne0 = (unsigned) dst->ne[0], dne1 = (unsigned) dst->ne[1];
        unsigned dne2 = (unsigned) dst->ne[2], dne3 = (unsigned) dst->ne[3];
        unsigned n = (unsigned) ggml_nelements(src);
        unsigned gx = (n + 255) / 256;
        uint64_t c0 = 4, c1 = 4 * (uint64_t) src->ne[0], c2 = c1 * (uint64_t) src->ne[1], c3 = c2 * (uint64_t) src->ne[2];
        if (src_dev && !dst_dev) {
            CUdeviceptr packed = sctx->scratch;
            CUdeviceptr sptr = reinterpret_cast<CUdeviceptr>(src->data);
            uint64_t nb0 = src->nb[0], nb1 = src->nb[1], nb2 = src->nb[2], nb3 = src->nb[3];
            void * args[] = {
                &packed, &sptr, &ne0, &ne1, &ne2, &ne3, &nb0, &nb1, &nb2, &nb3,
                &ne0, &ne1, &ne2, &ne3, &c0, &c1, &c2, &c3, &n
            };
            if (!sctx->launch(sctx->k.cpy_strided_f32, gx, 1, 256, args)) return false;
            if (!sctx->fence()) return false;
            if (ggml_is_contiguous(dst)) {
                return sctx->memcpy_dtoh(dst->data, packed, logical_bytes);
            }
            std::vector<float> packed_host((size_t) n);
            if (!sctx->memcpy_dtoh(packed_host.data(), packed, logical_bytes)) return false;
            // scatter into strided host dst using contiguous runs of the logical order
            int64_t lin = 0;
            for (int64_t i3 = 0; i3 < dst->ne[3]; ++i3)
            for (int64_t i2 = 0; i2 < dst->ne[2]; ++i2)
            for (int64_t i1 = 0; i1 < dst->ne[1]; ++i1) {
                char * dp = (char *) dst->data + i1 * dst->nb[1] + i2 * dst->nb[2] + i3 * dst->nb[3];
                if (dst->nb[0] == sizeof(float)) {
                    memcpy(dp, packed_host.data() + lin, (size_t) dst->ne[0] * sizeof(float));
                    lin += dst->ne[0];
                } else {
                    for (int64_t i0 = 0; i0 < dst->ne[0]; ++i0) {
                        memcpy(dp + i0 * dst->nb[0], packed_host.data() + lin, sizeof(float));
                        ++lin;
                    }
                }
            }
            return true;
        }
        if (!src_dev && dst_dev) {
            std::vector<float> packed_host((size_t) n);
            int64_t lin = 0;
            for (int64_t i3 = 0; i3 < src->ne[3]; ++i3)
            for (int64_t i2 = 0; i2 < src->ne[2]; ++i2)
            for (int64_t i1 = 0; i1 < src->ne[1]; ++i1) {
                const char * sp = (const char *) src->data + i1 * src->nb[1] + i2 * src->nb[2] + i3 * src->nb[3];
                if (src->nb[0] == sizeof(float)) {
                    memcpy(packed_host.data() + lin, sp, (size_t) src->ne[0] * sizeof(float));
                    lin += src->ne[0];
                } else {
                    for (int64_t i0 = 0; i0 < src->ne[0]; ++i0) {
                        memcpy(packed_host.data() + lin, sp + i0 * src->nb[0], sizeof(float));
                        ++lin;
                    }
                }
            }
            CUdeviceptr packed = sctx->scratch;
            if (sctx->cu.cuMemcpyHtoD(packed, packed_host.data(), logical_bytes) != CUDA_SUCCESS) return false;
            CUdeviceptr dptr = reinterpret_cast<CUdeviceptr>(dst->data);
            uint64_t dnb0 = dst->nb[0], dnb1 = dst->nb[1], dnb2 = dst->nb[2], dnb3 = dst->nb[3];
            void * args[] = {
                &dptr, &packed, &ne0, &ne1, &ne2, &ne3, &c0, &c1, &c2, &c3,
                &dne0, &dne1, &dne2, &dne3, &dnb0, &dnb1, &dnb2, &dnb3, &n
            };
            return sctx->launch(sctx->k.cpy_strided_f32, gx, 1, 256, args) && sctx->fence();
        }
    }

    if (src->nb[0] == sizeof(float) && dst->nb[0] == sizeof(float) && src->ne[0] > 0 && dst->ne[0] > 0) {
        auto run_of = [](const ggml_tensor * t) -> int64_t {
            int64_t run = t->ne[0];
            size_t span = (size_t) t->ne[0] * sizeof(float);
            for (int d = 1; d < 4; ++d) {
                if (t->ne[d] <= 1) continue;
                if (t->nb[d] != span) break;
                run *= t->ne[d];
                span *= (size_t) t->ne[d];
            }
            return run;
        };
        int64_t srun = run_of(src);
        int64_t drun = run_of(dst);
        int64_t run = srun < drun ? srun : drun;
        // A common run is valid only if it divides both contiguous runs and the logical order matches.
        if (run > 1 && srun % run == 0 && drun % run == 0) {
            const int64_t total = ggml_nelements(src);
            const size_t bytes = (size_t) run * sizeof(float);
            for (int64_t lin = 0; lin < total; lin += run) {
                int64_t s = lin, d = lin;
                const int64_t s0 = s % src->ne[0]; s /= src->ne[0];
                const int64_t s1 = src->ne[1] ? s % src->ne[1] : 0; if (src->ne[1]) s /= src->ne[1];
                const int64_t s2 = src->ne[2] ? s % src->ne[2] : 0; if (src->ne[2]) s /= src->ne[2];
                const int64_t s3 = s;
                const int64_t d0 = d % dst->ne[0]; d /= dst->ne[0];
                const int64_t d1 = dst->ne[1] ? d % dst->ne[1] : 0; if (dst->ne[1]) d /= dst->ne[1];
                const int64_t d2 = dst->ne[2] ? d % dst->ne[2] : 0; if (dst->ne[2]) d /= dst->ne[2];
                const int64_t d3 = d;
                const char * sp = (const char *) src->data + s0 * src->nb[0] + s1 * src->nb[1] + s2 * src->nb[2] + s3 * src->nb[3];
                char * dp = (char *) dst->data + d0 * dst->nb[0] + d1 * dst->nb[1] + d2 * dst->nb[2] + d3 * dst->nb[3];
                if (!copy_span(sp, dp, bytes)) return false;
            }
            return true;
        }
    }

    std::vector<float> gathered((size_t) ggml_nelements(src));
    size_t k = 0;
    for (int64_t i3 = 0; i3 < src->ne[3]; ++i3) {
        for (int64_t i2 = 0; i2 < src->ne[2]; ++i2) {
            for (int64_t i1 = 0; i1 < src->ne[1]; ++i1) {
                for (int64_t i0 = 0; i0 < src->ne[0]; ++i0) {
                    const char * sp = (const char *) src->data + i0 * src->nb[0] + i1 * src->nb[1] + i2 * src->nb[2] + i3 * src->nb[3];
                    if (src_dev) {
                        if (!sctx->memcpy_dtoh(&gathered[k], reinterpret_cast<CUdeviceptr>(sp), sizeof(float))) {
                            return false;
                        }
                    } else {
                        memcpy(&gathered[k], sp, sizeof(float));
                    }
                    ++k;
                }
            }
        }
    }
    k = 0;
    for (int64_t i3 = 0; i3 < dst->ne[3]; ++i3) {
        for (int64_t i2 = 0; i2 < dst->ne[2]; ++i2) {
            for (int64_t i1 = 0; i1 < dst->ne[1]; ++i1) {
                for (int64_t i0 = 0; i0 < dst->ne[0]; ++i0) {
                    char * dp = (char *) dst->data + i0 * dst->nb[0] + i1 * dst->nb[1] + i2 * dst->nb[2] + i3 * dst->nb[3];
                    if (dst_dev) {
                        if (sctx->cu.cuMemcpyHtoD(reinterpret_cast<CUdeviceptr>(dp), &gathered[k], sizeof(float)) != CUDA_SUCCESS) {
                            return false;
                        }
                    } else {
                        memcpy(dp, &gathered[k], sizeof(float));
                    }
                    ++k;
                }
            }
        }
    }
    return true;
}

static bool sm11_dispatch_node(sm11_context * sctx, ggml_tensor * node) {
    // Mid-prompt ubatches can build last-layer GET_ROWS with n_outputs=0.
    // Empty tensors are a no-op on CPU; SM11 must accept them too.
    if (node && ggml_nelements(node) == 0) return true;
    if ((node->op == GGML_OP_CPY || node->op == GGML_OP_CONT || node->op == GGML_OP_DUP) &&
        node->src[0] && node->src[0]->type == GGML_TYPE_F32 && node->type == GGML_TYPE_F32) {
        return sm11_row_copy_f32(sctx, node->src[0], node);
    }
    if (node->op == GGML_OP_MUL_MAT || node->op == GGML_OP_FLASH_ATTN_EXT ||
        node->op == GGML_OP_GET_ROWS || node->op == GGML_OP_SSM_CONV ||
        node->op == GGML_OP_REPEAT || node->op == GGML_OP_TOP_K ||
        node->op == GGML_OP_NONE || node->op == GGML_OP_RESHAPE ||
        node->op == GGML_OP_VIEW || node->op == GGML_OP_PERMUTE ||
        node->op == GGML_OP_TRANSPOSE ||
        (node->op == GGML_OP_CPY && node->src[0] && node->src[0]->type != node->type) ||
        (node->op == GGML_OP_UNARY && ggml_get_unary_op(node) == GGML_UNARY_OP_TANH)) {
        return sm11_dispatch_dev(sctx, node);
    }
    // FILL overwrites the whole output. Its source only supplies the shape.
    if (node->op == GGML_OP_FILL) {
        if (sm11_tensor_on_host(node)) return false;
        return sm11_dispatch_dev(sctx, node);
    }
    // Never run SET_ROWS through device staging (alloc + HtoD of full cache views per layer).
    if (node->op == GGML_OP_SET_ROWS) {
        g_fallback_sctx = sctx;
        const bool dst_dev = node->data && sm11_tensor_data_on_device(node);
        const bool s0_dev = node->src[0] && sm11_tensor_data_on_device(node->src[0]);
        const bool s1_dev = node->src[1] && sm11_tensor_data_on_device(node->src[1]);
        const bool s2_dev = node->src[2] && sm11_tensor_data_on_device(node->src[2]);
        return sm11_host_fallback(node, dst_dev, s0_dev, s1_dev, sm11_fallback_dtoh, sm11_fallback_htod, s2_dev);
    }
    CUdeviceptr tmp_src[GGML_MAX_SRC] = {};
    bool owned_src[GGML_MAX_SRC] = {};
    void * saved_src[GGML_MAX_SRC] = {};
    void * saved_dst = node->data;
    CUdeviceptr tmp_dst = 0;
    bool owned_dst = false;
    // Save every source pointer before any upload or early exit. Restore writes
    // every source, so a later source must keep its original host pointer even
    // when an earlier source is missing or its upload fails.
    for (int i = 0; i < GGML_MAX_SRC; ++i) {
        saved_src[i] = node->src[i] ? node->src[i]->data : nullptr;
    }
    bool ok = true;
    for (int i = 0; i < GGML_MAX_SRC && ok; ++i) {
        if (!node->src[i]) continue;
        if (!node->src[i]->data) { ok = false; break; }
        if (!sm11_tensor_on_host(node->src[i])) continue;
        ok = sm11_upload_tensor(sctx, node->src[i], &tmp_src[i], &owned_src[i]);
        // Zero-byte staging uses *out=0; do not store that in ->data (reads as NULL).
        if (ok && ggml_nbytes(node->src[i]) > 0) {
            node->src[i]->data = reinterpret_cast<void *>(tmp_src[i]);
        }
    }
    if (ok && node->data && sm11_tensor_on_host(node)) {
        const size_t span = ggml_nbytes(node);
        const double t0 = sm11_profile_on() ? sm11_time_ms() : 0;
        ok = sctx->stage_alloc(&tmp_dst, sm11_dual_align_up(span)) == CUDA_SUCCESS;
        owned_dst = ok;
        if (ok) {
            ok = sctx->cu.cuMemcpyHtoD(tmp_dst, saved_dst, span) == CUDA_SUCCESS;
        }
        if (ok) {
            node->data = reinterpret_cast<void *>(tmp_dst);
            sm11_xfer_account(g_sm11_stage_h2d, span, t0);
        }
    }
    if (ok) ok = sm11_dispatch_dev(sctx, node);
    if (ok && owned_dst) {
        const double t0 = sm11_profile_on() ? sm11_time_ms() : 0;
        const size_t nbytes = ggml_nbytes(node);
        ok = sctx->read_device(saved_dst, tmp_dst, nbytes);
        if (ok) sm11_xfer_account(g_sm11_stage_d2h, nbytes, t0);
    }
    node->data = saved_dst;
    if (owned_dst) sctx->stage_free(tmp_dst);
    for (int i = 0; i < GGML_MAX_SRC; ++i) {
        if (node->src[i]) node->src[i]->data = saved_src[i];
        if (owned_src[i]) sctx->stage_free(tmp_src[i]);
    }
    return ok;
}

static bool sm11_tensor_data_on_device(const ggml_tensor * t) {
    if (!t || !t->data) return false;
    if (!sm11_tensor_on_host(t)) return true;
    if (!t->buffer) return false;
    void * base = ggml_backend_buffer_get_base(t->buffer);
    if (!base) return false;
    const uintptr_t p = reinterpret_cast<uintptr_t>(t->data);
    const uintptr_t b = reinterpret_cast<uintptr_t>(base);
    const uintptr_t end = b + t->buffer->size;
    return !(p >= b && p + ggml_nbytes(t) <= end);
}

static bool sm11_memcpy_tensor(sm11_context * sctx, void * host, ggml_tensor * t, bool to_host) {
    const size_t nb = ggml_nbytes(t);
    if (!t || !t->data || !host) return false;
    if (sm11_tensor_data_on_device(t)) {
        CUdeviceptr dev = reinterpret_cast<CUdeviceptr>(t->data);
        return to_host ? sctx->memcpy_dtoh(host, dev, nb)
                       : sctx->cu.cuMemcpyHtoD(dev, host, nb) == CUDA_SUCCESS;
    }
    if (to_host) memcpy(host, t->data, nb);
    else memcpy(t->data, host, nb);
    return true;
}

template<typename row_t>
static bool sm11_set_rows_impl(sm11_context * sctx, ggml_tensor * dst, ggml_tensor * src1) {
    ggml_tensor * src0 = dst->src[0];
    if (sm11_risky_set_rows_host_inplace() && sm11_tensor_on_host(dst) && sm11_tensor_on_host(src0) &&
        sm11_tensor_on_host(src1)) {
        const int64_t nc = src0->ne[0];
        const int64_t nr = std::min(src0->ne[1], src1->ne[0]);
        const size_t rs = (size_t) nc * sizeof(row_t);
        for (int64_t i03 = 0; i03 < dst->ne[3]; ++i03) {
            for (int64_t i02 = 0; i02 < dst->ne[2]; ++i02) {
                for (int64_t i = 0; i < nr; ++i) {
                    const int64_t i12 = i03 % src1->ne[2];
                    const int64_t i11 = i02 % src1->ne[1];
                    int64_t row = 0;
                    const char * idx = reinterpret_cast<const char *>(src1->data);
                    if (src1->type == GGML_TYPE_I32) {
                        row = *reinterpret_cast<const int32_t *>(
                            idx + i * src1->nb[0] + i11 * src1->nb[1] + i12 * src1->nb[2]);
                    } else {
                        row = *reinterpret_cast<const int64_t *>(
                            idx + i * src1->nb[0] + i11 * src1->nb[1] + i12 * src1->nb[2]);
                    }
                    if (row < 0 || row >= dst->ne[1]) {
                        fprintf(stderr, "ggml-sm11: SET_ROWS index %lld outside ne1=%lld dst=%s\n",
                                (long long) row, (long long) dst->ne[1], ggml_type_name(dst->type));
                        return false;
                    }
                    const row_t * in = reinterpret_cast<const row_t *>(
                        (const char *) src0->data + i * src0->nb[1] + i02 * src0->nb[2] + i03 * src0->nb[3]);
                    row_t * out = reinterpret_cast<row_t *>(
                        (char *) dst->data + (size_t) row * dst->nb[1] + i02 * dst->nb[2] + i03 * dst->nb[3]);
                    memcpy(out, in, rs);
                }
            }
        }
        if (dst->buffer && dst->buffer->context) {
            sm11_hvvram_drop_tensor(static_cast<sm11_buffer_ctx *>(dst->buffer->context), dst, 0, ggml_nbytes(dst));
        }
        return true;
    }
    std::vector<uint8_t> v0(ggml_nbytes(src0));
    std::vector<uint8_t> v1(ggml_nbytes(src1));
    std::vector<uint8_t> vd(ggml_nbytes(dst));
    if (!sm11_memcpy_tensor(sctx, v0.data(), src0, true) ||
        !sm11_memcpy_tensor(sctx, v1.data(), src1, true) ||
        !sm11_memcpy_tensor(sctx, vd.data(), dst, true)) {
        fprintf(stderr, "ggml-sm11: SET_ROWS memcpy failed dst=%s src0=%s src1=%s\n",
                ggml_type_name(dst->type), ggml_type_name(src0->type), ggml_type_name(src1->type));
        return false;
    }
    int64_t idx0 = 0, idx1 = 0;
    if (v1.size() >= sizeof(int64_t)) memcpy(&idx0, v1.data(), sizeof(int64_t));
    if (v1.size() >= 2 * sizeof(int64_t)) memcpy(&idx1, v1.data() + sizeof(int64_t), sizeof(int64_t));
    const char * s0 = reinterpret_cast<const char *>(v0.data());
    const char * idx = reinterpret_cast<const char *>(v1.data());
    char * dd = reinterpret_cast<char *>(vd.data());
    const int64_t nc = src0->ne[0];
    const int64_t nr = std::min(src0->ne[1], src1->ne[0]);
    const size_t rs = (size_t) nc * sizeof(row_t);
    for (int64_t i03 = 0; i03 < dst->ne[3]; ++i03) {
        for (int64_t i02 = 0; i02 < dst->ne[2]; ++i02) {
            for (int64_t i = 0; i < nr; ++i) {
                const int64_t i12 = i03 % src1->ne[2];
                const int64_t i11 = i02 % src1->ne[1];
                int64_t row = 0;
                if (src1->type == GGML_TYPE_I32) {
                    row = *reinterpret_cast<const int32_t *>(
                        idx + i * src1->nb[0] + i11 * src1->nb[1] + i12 * src1->nb[2]);
                } else {
                    row = *reinterpret_cast<const int64_t *>(
                        idx + i * src1->nb[0] + i11 * src1->nb[1] + i12 * src1->nb[2]);
                }
                if (row < 0 || row >= dst->ne[1]) {
                    fprintf(stderr, "ggml-sm11: SET_ROWS index %lld outside ne1=%lld dst=%s src0=%s\n",
                            (long long) row, (long long) dst->ne[1],
                            ggml_type_name(dst->type), ggml_type_name(src0->type));
                    return false;
                }
                const row_t * in = reinterpret_cast<const row_t *>(
                    s0 + i * src0->nb[1] + i02 * src0->nb[2] + i03 * src0->nb[3]);
                row_t * out = reinterpret_cast<row_t *>(
                    dd + (size_t) row * dst->nb[1] + i02 * dst->nb[2] + i03 * dst->nb[3]);
                memcpy(out, in, rs);
            }
        }
    }
    return sm11_memcpy_tensor(sctx, vd.data(), dst, false);
}

static bool sm11_set_rows_sync(sm11_context * sctx, ggml_tensor * dst) {
    ggml_tensor * src0 = dst->src[0];
    ggml_tensor * src1 = dst->src[1];
    if (dst->type == GGML_TYPE_F32 && src0->type == GGML_TYPE_F32) {
        return sm11_set_rows_impl<float>(sctx, dst, src1);
    }
    if (dst->type == GGML_TYPE_F16 && src0->type == GGML_TYPE_F16) {
        return sm11_set_rows_impl<ggml_fp16_t>(sctx, dst, src1);
    }
    if (dst->type == GGML_TYPE_F16 && src0->type == GGML_TYPE_F32) {
        std::vector<uint8_t> v0(ggml_nbytes(src0));
        std::vector<uint8_t> v1(ggml_nbytes(src1));
        std::vector<uint8_t> vd(ggml_nbytes(dst));
        if (!sm11_memcpy_tensor(sctx, v0.data(), src0, true) ||
            !sm11_memcpy_tensor(sctx, v1.data(), src1, true) ||
            !sm11_memcpy_tensor(sctx, vd.data(), dst, true)) {
            return false;
        }
        const float * s0 = reinterpret_cast<const float *>(v0.data());
        const char * idx = reinterpret_cast<const char *>(v1.data());
        ggml_fp16_t * dd = reinterpret_cast<ggml_fp16_t *>(vd.data());
        const int64_t nc = src0->ne[0];
        const int64_t nr = src0->ne[1];
        for (int64_t i03 = 0; i03 < dst->ne[3]; ++i03) {
            for (int64_t i02 = 0; i02 < dst->ne[2]; ++i02) {
                for (int64_t i = 0; i < nr; ++i) {
                    const int64_t i12 = i03 % src1->ne[2];
                    const int64_t i11 = i02 % src1->ne[1];
                    int64_t row = 0;
                    if (src1->type == GGML_TYPE_I32) {
                        row = *reinterpret_cast<const int32_t *>(
                            idx + i * src1->nb[0] + i11 * src1->nb[1] + i12 * src1->nb[2]);
                    } else {
                        row = *reinterpret_cast<const int64_t *>(
                            idx + i * src1->nb[0] + i11 * src1->nb[1] + i12 * src1->nb[2]);
                    }
                    if (row < 0 || row >= dst->ne[1]) return false;
                    const float * in = reinterpret_cast<const float *>(
                        reinterpret_cast<const char *>(s0) +
                        i * src0->nb[1] + i02 * src0->nb[2] + i03 * src0->nb[3]);
                    ggml_fp16_t * out = reinterpret_cast<ggml_fp16_t *>(
                        reinterpret_cast<char *>(dd) +
                        (size_t) row * dst->nb[1] + i02 * dst->nb[2] + i03 * dst->nb[3]);
                    for (int64_t j = 0; j < nc; ++j) {
                        out[j] = ggml_fp32_to_fp16(in[j]);
                    }
                }
            }
        }
        return sm11_memcpy_tensor(sctx, vd.data(), dst, false);
    }
    fprintf(stderr, "ggml-sm11: SET_ROWS unsupported dst=%s src0=%s src1=%s\n",
            ggml_type_name(dst->type),
            src0 ? ggml_type_name(src0->type) : "none",
            src1 ? ggml_type_name(src1->type) : "none");
    return false;
}

static bool sm11_repeat_f32(sm11_context * sctx, ggml_tensor * node) {
    const ggml_tensor * src = node->src[0];
    std::vector<float> in(ggml_nelements(src));
    std::vector<float> out(ggml_nelements(node));
    if (!sm11_memcpy_tensor(sctx, in.data(), const_cast<ggml_tensor *>(src), true)) return false;
    for (int64_t i3 = 0; i3 < node->ne[3]; ++i3) {
        for (int64_t i2 = 0; i2 < node->ne[2]; ++i2) {
            for (int64_t i1 = 0; i1 < node->ne[1]; ++i1) {
                for (int64_t i0 = 0; i0 < node->ne[0]; ++i0) {
                    const int64_t is = ((i3 % src->ne[3]) * src->ne[2] + (i2 % src->ne[2])) * src->ne[1] * src->ne[0]
                                     + (i1 % src->ne[1]) * src->ne[0] + (i0 % src->ne[0]);
                    const int64_t id = ((i3 * node->ne[2] + i2) * node->ne[1] + i1) * node->ne[0] + i0;
                    out[(size_t) id] = in[(size_t) is];
                }
            }
        }
    }
    return sm11_memcpy_tensor(sctx, out.data(), node, false);
}

static bool sm11_top_k_f32(sm11_context * sctx, ggml_tensor * node) {
    const ggml_tensor * src = node->src[0];
    const int64_t k = node->ne[0];
    const int64_t nc = src->ne[0];
    const int64_t nr = ggml_nrows(src);
    std::vector<float> in((size_t) nc * (size_t) nr);
    std::vector<int32_t> out((size_t) ggml_nelements(node));
    if (!sm11_memcpy_tensor(sctx, in.data(), const_cast<ggml_tensor *>(src), true)) return false;
    std::vector<int32_t> idx((size_t) nc);
    for (int64_t r = 0; r < nr; ++r) {
        for (int64_t i = 0; i < nc; ++i) idx[(size_t) i] = (int32_t) i;
        const float * row = in.data() + (size_t) r * (size_t) nc;
        std::partial_sort(idx.begin(), idx.begin() + k, idx.end(),
                          [&](int32_t a, int32_t b) { return row[a] > row[b]; });
        memcpy(out.data() + (size_t) r * (size_t) k, idx.data(), (size_t) k * sizeof(int32_t));
    }
    return sm11_memcpy_tensor(sctx, out.data(), node, false);
}

static bool sm11_cpy_cast(sm11_context * sctx, ggml_tensor * node) {
    const ggml_tensor * src = node->src[0];
    const int64_t n = ggml_nelements(node);
    std::vector<uint8_t> in(ggml_nbytes(src));
    std::vector<uint8_t> out(ggml_nbytes(node));
    if (!sm11_memcpy_tensor(sctx, in.data(), const_cast<ggml_tensor *>(src), true)) return false;
    if (src->type == GGML_TYPE_I32 && node->type == GGML_TYPE_F32) {
        const int32_t * s = reinterpret_cast<const int32_t *>(in.data());
        float * d = reinterpret_cast<float *>(out.data());
        for (int64_t i = 0; i < n; ++i) d[i] = (float) s[i];
    } else if (src->type == GGML_TYPE_F16 && node->type == GGML_TYPE_F32) {
        const ggml_fp16_t * s = reinterpret_cast<const ggml_fp16_t *>(in.data());
        float * d = reinterpret_cast<float *>(out.data());
        for (int64_t i = 0; i < n; ++i) d[i] = ggml_fp16_to_fp32(s[i]);
    } else if (src->type == GGML_TYPE_F32 && node->type == GGML_TYPE_F16) {
        const float * s = reinterpret_cast<const float *>(in.data());
        ggml_fp16_t * d = reinterpret_cast<ggml_fp16_t *>(out.data());
        for (int64_t i = 0; i < n; ++i) d[i] = ggml_fp32_to_fp16(s[i]);
    } else if (src->type == GGML_TYPE_F32 && node->type == GGML_TYPE_I32) {
        const float * s = reinterpret_cast<const float *>(in.data());
        int32_t * d = reinterpret_cast<int32_t *>(out.data());
        for (int64_t i = 0; i < n; ++i) d[i] = (int32_t) s[i];
    } else {
        return false;
    }
    return sm11_memcpy_tensor(sctx, out.data(), node, false);
}

static bool sm11_tanh_f32(sm11_context * sctx, ggml_tensor * node) {
    std::vector<float> x(ggml_nelements(node));
    if (!sm11_memcpy_tensor(sctx, x.data(), node->src[0], true)) return false;
    for (float & v : x) v = tanhf(v);
    return sm11_memcpy_tensor(sctx, x.data(), node, false);
}

static bool sm11_dispatch_dev(sm11_context * sctx, ggml_tensor * node) {
    if (!node) return false;
    if (ggml_nelements(node) == 0) return true;
    if (!node->data) return false;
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
            if (src0 && src0->type != node->type) return sm11_cpy_cast(sctx, node);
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
            unsigned dne0 = (unsigned) node->ne[0], dne1 = (unsigned) node->ne[1];
            unsigned dne2 = (unsigned) node->ne[2], dne3 = (unsigned) node->ne[3];
            uint64_t dnb0 = node->nb[0], dnb1 = node->nb[1], dnb2 = node->nb[2], dnb3 = node->nb[3];
            void * args[] = {
                &dst, &src, &ne0, &ne1, &ne2, &ne3, &nb0, &nb1, &nb2, &nb3,
                &dne0, &dne1, &dne2, &dne3, &dnb0, &dnb1, &dnb2, &dnb3, &n
            };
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
            if (!node->src[0] || !node->src[1] || !node->src[0]->data || !node->src[1]->data) return false;
            if (!ggml_is_contiguous(node)) return false;
            CUdeviceptr a = reinterpret_cast<CUdeviceptr>(node->src[0]->data);
            CUdeviceptr b = reinterpret_cast<CUdeviceptr>(node->src[1]->data);
            unsigned n  = static_cast<unsigned>(ggml_nelements(node));
            unsigned gx = (n + 255) / 256;
            const bool same = ggml_are_same_shape(node->src[0], node->src[1]);
            if (same && ggml_is_contiguous(node->src[1])) {
                unsigned nb = static_cast<unsigned>(ggml_nelements(node->src[1]));
                void * args[] = { &dst, &a, &b, &n, &nb };
                CUfunction fn = (node->op == GGML_OP_ADD) ? sctx->k.add_f32 :
                                (node->op == GGML_OP_MUL) ? sctx->k.mul_f32 : sctx->k.sub_f32;
                return sctx->launch(fn, gx, 1, 256, args);
            }
            unsigned ne0 = (unsigned) node->ne[0], ne1 = (unsigned) node->ne[1];
            unsigned ne2 = (unsigned) node->ne[2], ne3 = (unsigned) node->ne[3];
            unsigned nb0 = (unsigned) node->src[1]->ne[0], nb1 = (unsigned) node->src[1]->ne[1];
            unsigned nb2 = (unsigned) node->src[1]->ne[2], nb3 = (unsigned) node->src[1]->ne[3];
            void * args[] = { &dst, &a, &b, &ne0, &ne1, &ne2, &ne3, &nb0, &nb1, &nb2, &nb3 };
            CUfunction fn = (node->op == GGML_OP_ADD) ? sctx->k.add_bcast_f32 :
                            (node->op == GGML_OP_MUL) ? sctx->k.mul_bcast_f32 : sctx->k.sub_bcast_f32;
            return sctx->launch(fn, gx, 1, 256, args);
        }
        case GGML_OP_SCALE: {
            // Packed kernel. A strided destination uses the host fallback.
            if (!node->src[0] || !ggml_is_contiguous(node->src[0]) || !ggml_is_contiguous(node)) return false;
            float s = 1.0f;
            float b = 0.0f;
            memcpy(&s, node->op_params, sizeof(float));
            memcpy(&b, static_cast<const char *>(static_cast<const void *>(node->op_params)) + sizeof(float),
                   sizeof(float));
            const size_t n = ggml_nelements(node);
            if (b != 0.0f) {
                std::vector<float> x(n), y(n);
                if (!sm11_memcpy_tensor(sctx, x.data(), node->src[0], true)) return false;
                for (size_t i = 0; i < n; ++i) y[i] = x[i] * s + b;
                return sm11_memcpy_tensor(sctx, y.data(), node, false);
            }
            CUdeviceptr src = reinterpret_cast<CUdeviceptr>(node->src[0]->data);
            unsigned un = static_cast<unsigned>(n);
            unsigned gx = (un + 255) / 256;
            void * args[] = { &dst, &src, &s, &un };
            return sctx->launch(sctx->k.scale_f32, gx, 1, 256, args);
        }
        case GGML_OP_FILL: {
            float c = 0.0f;
            memcpy(&c, node->op_params, sizeof(float));
            const size_t n = ggml_nelements(node);
            if (node->type == GGML_TYPE_F32) {
                const size_t nbytes = n * sizeof(float);
                if (c == 0.0f) {
                    sctx->mark_gpu_pending();
                    return sctx->cu.cuMemsetD8(dst, 0, nbytes) == CUDA_SUCCESS;
                }
                if (!sctx->cu.cuMemsetD32) return false;
                unsigned int pat = 0;
                memcpy(&pat, &c, sizeof(pat));
                sctx->mark_gpu_pending();
                return sctx->cu.cuMemsetD32(dst, pat, (unsigned int) n) == CUDA_SUCCESS;
            }
            if (node->type == GGML_TYPE_F16) {
                const ggml_fp16_t h = ggml_fp32_to_fp16(c);
                const size_t nbytes = n * sizeof(ggml_fp16_t);
                if (h == 0) {
                    sctx->mark_gpu_pending();
                    return sctx->cu.cuMemsetD8(dst, 0, nbytes) == CUDA_SUCCESS;
                }
                if (!sctx->cu.cuMemsetD16) return false;
                sctx->mark_gpu_pending();
                return sctx->cu.cuMemsetD16(dst, (unsigned short) h, nbytes / sizeof(unsigned short))
                       == CUDA_SUCCESS;
            }
            return false;
        }
        case GGML_OP_CLAMP: {
            if (!node->src[0] || !ggml_is_contiguous(node->src[0]) || !ggml_is_contiguous(node)) return false;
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
            if (!node->src[0] || !ggml_is_contiguous(node->src[0]) || !ggml_is_contiguous(node)) return false;
            CUdeviceptr src = reinterpret_cast<CUdeviceptr>(node->src[0]->data);
            unsigned n = static_cast<unsigned>(ggml_nelements(node));
            unsigned gx = (n + 255) / 256;
            void * args[] = { &dst, &src, &n };
            auto uop = ggml_get_unary_op(node);
            if (uop == GGML_UNARY_OP_TANH) return sm11_tanh_f32(sctx, node);
            CUfunction fn = (uop == GGML_UNARY_OP_SILU) ? sctx->k.silu_f32 :
                            (uop == GGML_UNARY_OP_GELU) ? sctx->k.gelu_f32 :
                            (uop == GGML_UNARY_OP_SOFTPLUS) ? sctx->k.softplus_f32 :
                            (uop == GGML_UNARY_OP_SIGMOID) ? sctx->k.sigmoid_f32 :
                                                          sctx->k.relu_f32;
            return fn && sctx->launch(fn, gx, 1, 256, args);
        }
        case GGML_OP_RMS_NORM:
        case GGML_OP_NORM: {
            if (node->op == GGML_OP_RMS_NORM && sm11_rms_host_on()) return false;
            if (node->op == GGML_OP_NORM && sm11_norm_host_on()) return false;
            CUdeviceptr src = reinterpret_cast<CUdeviceptr>(node->src[0]->data);
            unsigned ncols = static_cast<unsigned>(node->src[0]->ne[0]);
            unsigned nrows = static_cast<unsigned>(ggml_nrows(node->src[0]));
            if (nrows == 0 || ncols == 0) {
                fprintf(stderr, "ggml-sm11: %s empty dst=%s src=%s ne=%lld,%lld,%lld,%lld\n",
                        ggml_op_name(node->op), node->name, node->src[0]->name,
                        (long long) node->src[0]->ne[0], (long long) node->src[0]->ne[1],
                        (long long) node->src[0]->ne[2], (long long) node->src[0]->ne[3]);
            }
            float eps = 1e-5f;
            memcpy(&eps, node->op_params, sizeof(float));
            void * args[] = { &dst, &src, &ncols, &nrows, &eps };
            CUfunction fn = (node->op == GGML_OP_RMS_NORM) ? sctx->k.rms_norm_f32 : sctx->k.norm_f32;
            return sctx->launch(fn, nrows, 1, 128, args);
        }
        case GGML_OP_SOFT_MAX: {
            if (sm11_softmax_host_on()) return false;
            CUdeviceptr src = reinterpret_cast<CUdeviceptr>(node->src[0]->data);
            unsigned ncols = static_cast<unsigned>(node->src[0]->ne[0]);
            unsigned nrows = static_cast<unsigned>(ggml_nrows(node->src[0]));
            float scale = 1.0f, max_bias = 0.0f;
            memcpy(&scale, node->op_params, sizeof(float));
            memcpy(&max_bias, (const float *) node->op_params + 1, sizeof(float));
            if (node->src[1]) {
                const ggml_tensor * mask_t = node->src[1];
                CUdeviceptr mask = reinterpret_cast<CUdeviceptr>(mask_t->data);
                unsigned ne01 = (unsigned) node->src[0]->ne[1];
                unsigned ne02 = (unsigned) node->src[0]->ne[2];
                unsigned mne1 = (unsigned) mask_t->ne[1];
                unsigned mne2 = (unsigned) mask_t->ne[2];
                unsigned mne3 = (unsigned) mask_t->ne[3];
                uint64_t mnb0 = mask_t->nb[0], mnb1 = mask_t->nb[1];
                uint64_t mnb2 = mask_t->nb[2], mnb3 = mask_t->nb[3];
                unsigned mask_f16 = mask_t->type == GGML_TYPE_F16 ? 1u : 0u;
                CUdeviceptr sinks = node->src[2] ? reinterpret_cast<CUdeviceptr>(node->src[2]->data) : 0;
                unsigned n_head = ne02 ? ne02 : 1u;
                unsigned n_head_log2 = 1u;
                while ((n_head_log2 << 1) <= n_head) n_head_log2 <<= 1;
                float m0 = 1.0f, m1 = 1.0f;
                if (max_bias > 0.0f && n_head_log2 > 0) {
                    m0 = powf(2.0f, -max_bias / (float) n_head_log2);
                    m1 = powf(2.0f, -(max_bias * 0.5f) / (float) n_head_log2);
                }
                void * args[] = {
                    &dst, &src, &mask, &ncols, &nrows, &scale, &max_bias,
                    &ne01, &ne02, &mne1, &mne2, &mne3,
                    &mnb0, &mnb1, &mnb2, &mnb3, &mask_f16, &sinks,
                    &m0, &m1, &n_head_log2
                };
                return sctx->launch(sctx->k.soft_max_mask_f32, nrows, 1, 128, args);
            }
            if (node->src[2]) return false;
            void * args[] = { &dst, &src, &ncols, &nrows, &scale };
            return sctx->launch(sctx->k.soft_max_f32, nrows, 1, 128, args);
        }
        case GGML_OP_SSM_CONV: {
            // LFM3 shortconv is faster on the CPU once the small spans are host-side.
            // Live placement is sx on SM11_Host, weights and dst on the SM11 device.
            if (sm11_ssm_conv_host_on()) {
                const bool host_ok = sm11_ssm_conv_mixed(sctx, node);
                const char * dbg = getenv("GGML_SM11_DEBUG_FALLBACK");
                if (dbg && dbg[0] && dbg[0] != '0') {
                    static int logged = 0;
                    if (!logged) {
                        logged = 1;
                        fprintf(stderr,
                                "ggml-sm11: SSM_CONV host path %s dst_dev=%d sx_dev=%d c_dev=%d\n",
                                host_ok ? "ok" : "failed",
                                sm11_tensor_data_on_device(node) ? 1 : 0,
                                sm11_tensor_data_on_device(node->src[0]) ? 1 : 0,
                                sm11_tensor_data_on_device(node->src[1]) ? 1 : 0);
                    }
                }
                if (host_ok) return true;
            }
            // The PTX kernel indexes packed rows. Strided views use the host fallback.
            if (!node->src[0] || !node->src[1] ||
                !ggml_is_contiguous(node->src[0]) || !ggml_is_contiguous(node->src[1]) ||
                !ggml_is_contiguous(node)) {
                return false;
            }
            {
                const char * dbg = getenv("GGML_SM11_DEBUG_FALLBACK");
                if (dbg && dbg[0] && dbg[0] != '0') {
                    static int logged_skip = 0;
                    if (!logged_skip) {
                        logged_skip = 1;
                        fprintf(stderr,
                                "ggml-sm11: SSM_CONV GPU path dst_host=%d sx_host=%d c_host=%d dst=%s sx=%s\n",
                                sm11_tensor_on_host(node) ? 1 : 0,
                                sm11_tensor_on_host(node->src[0]) ? 1 : 0,
                                sm11_tensor_on_host(node->src[1]) ? 1 : 0,
                                node->buffer ? ggml_backend_buffer_name(node->buffer) : "-",
                                node->src[0] && node->src[0]->buffer ? ggml_backend_buffer_name(node->src[0]->buffer) : "-");
                    }
                }
            }
            void * saved_dst = node->data;
            const bool dst_host = sm11_tensor_on_host(node);
            CUdeviceptr sx = 0;
            CUdeviceptr c  = 0;
            bool sx_owned = false;
            bool c_owned  = false;
            if (!sm11_upload_tensor(sctx, node->src[0], &sx, &sx_owned)) return false;
            if (!sm11_upload_tensor(sctx, node->src[1], &c, &c_owned)) {
                if (sx_owned) sctx->stage_free(sx);
                return false;
            }
            CUdeviceptr ddev = dst;
            if (dst_host) {
                if (!sm11_stage_dst(sctx, ggml_nbytes(node), &ddev)) {
                    if (sx_owned) sctx->stage_free(sx);
                    if (c_owned) sctx->stage_free(c);
                    return false;
                }
            }
            unsigned nc  = (unsigned) node->src[1]->ne[0];
            unsigned ncs = (unsigned) node->src[0]->ne[0];
            unsigned nr  = (unsigned) node->src[0]->ne[1];
            unsigned nt  = (unsigned) node->ne[1];
            unsigned ns  = (unsigned) node->ne[2];
            unsigned n   = nr * nt * ns;
            unsigned gx  = (n + 255) / 256;
            void * args[] = { &ddev, &sx, &c, &nc, &ncs, &nr, &nt, &ns };
            bool ok = sctx->launch(sctx->k.ssm_conv_f32, gx, 1, 256, args);
            if (ok && dst_host) {
                const double t0 = sm11_profile_on() ? sm11_time_ms() : 0;
                const size_t nb = ggml_nbytes(node);
                ok = sctx->memcpy_dtoh(saved_dst, ddev, nb);
                if (ok) sm11_xfer_account(g_sm11_stage_d2h, nb, t0);
            }
            if (sx_owned) sctx->stage_free(sx);
            if (c_owned) sctx->stage_free(c);
            return ok;
        }
        case GGML_OP_GET_ROWS: {
            const ggml_tensor * wt = node->src[0];
            const ggml_tensor * it = node->src[1];
            // The gather writes packed rows. A strided destination uses the host fallback.
            if (!node->data || !wt || !it || !ggml_is_contiguous(node)) return false;
            unsigned ncols = static_cast<unsigned>(wt->ne[0]);
            unsigned nrows = static_cast<unsigned>(ggml_nelements(it));
            if (nrows == 0 || ggml_nelements(node) == 0) return true;
            std::vector<int32_t> ids(nrows);
            if (sm11_tensor_on_host(it)) {
                memcpy(ids.data(), it->data, (size_t) nrows * sizeof(int32_t));
            } else if (!sctx->memcpy_dtoh(ids.data(), reinterpret_cast<CUdeviceptr>(it->data),
                                            (size_t) nrows * sizeof(int32_t))) {
                fprintf(stderr, "ggml-sm11: GET_ROWS index DtoH failed nrows=%u type=%s\n",
                        nrows, ggml_type_name(it->type));
                return false;
            }
            CUdeviceptr idx = 0;
            bool idx_owned = false;
            const bool flat_rows = wt->ne[2] == 1 && wt->ne[3] == 1 && it->ne[1] == 1 && it->ne[2] == 1;
            if (flat_rows && wt->type == GGML_TYPE_F32 && !sm11_tensor_on_host(wt) &&
                !sm11_tensor_on_host(node)) {
                // The indices are already on the host; reject invalid rows before launching.
                for (unsigned r = 0; r < nrows; ++r) {
                    if (ids[r] < 0 || ids[r] >= wt->ne[1]) {
                        fprintf(stderr, "ggml-sm11: GET_ROWS id %d outside ne1=%lld wt=%s ne0=%lld\n",
                                ids[r], (long long) wt->ne[1], ggml_type_name(wt->type), (long long) wt->ne[0]);
                        return false;
                    }
                }
                if (!sm11_upload_tensor(sctx, it, &idx, &idx_owned)) {
                    size_t free_b = 0, total_b = 0;
                    sctx->cu.cuMemGetInfo(&free_b, &total_b);
                    fprintf(stderr, "ggml-sm11: GET_ROWS index upload failed type=%s free=%zu\n",
                            ggml_type_name(it->type), free_b);
                    return false;
                }
                CUdeviceptr src = reinterpret_cast<CUdeviceptr>(wt->data);
                void * args[] = { &dst, &src, &idx, &ncols, &nrows };
                bool ok = sctx->launch(sctx->k.get_rows_f32, nrows, 1, 128, args);
                if (idx_owned) sctx->stage_free(idx);
                return ok;
            }
            const size_t row_w = ggml_row_size(wt->type, wt->ne[0]);
            const size_t row_f = (size_t) ncols * sizeof(float);
            if (!sm11_risky_get_rows_batch()) {
                return sm11_get_rows_serial_legacy(sctx, dst, node, wt, it, ids, ncols, nrows);
            }
            const bool wt_host = sm11_tensor_on_host(wt);
            const bool dst_host = sm11_tensor_on_host(node);
            if (wt_host && dst_host) {
                float * out0 = reinterpret_cast<float *>(node->data);
                for (unsigned r = 0; r < nrows; ++r) {
                    int32_t id = ids[r];
                    if (id < 0 || id >= wt->ne[1]) {
                        fprintf(stderr, "ggml-sm11: GET_ROWS id %d outside ne1=%lld wt=%s\n",
                                id, (long long) wt->ne[1], ggml_type_name(wt->type));
                        return false;
                    }
                    const unsigned i11 = it->ne[0] ? (r / (unsigned) it->ne[0]) % (unsigned) it->ne[1] : 0;
                    const unsigned i12 = (it->ne[0] && it->ne[1]) ? r / (unsigned) (it->ne[0] * it->ne[1]) : 0;
                    const size_t slice = (size_t) i11 * wt->nb[2] + (size_t) i12 * wt->nb[3];
                    const void * host_row = (const char *) wt->data + (size_t) id * wt->nb[1] + slice;
                    float * out = out0 + (size_t) r * ncols;
                    if (wt->type == GGML_TYPE_F32) {
                        memcpy(out, host_row, row_f);
                    } else if (wt->type == GGML_TYPE_Q5_K) {
                        sm11_dequant_q5_K_host(host_row, out, (int64_t) ncols);
                    } else if (wt->type == GGML_TYPE_Q6_K) {
                        sm11_dequant_q6_K_host(host_row, out, (int64_t) ncols);
                    } else if (wt->type == GGML_TYPE_Q4_K) {
                        sm11_dequant_q4_K_host(host_row, out, (int64_t) ncols);
                    } else {
                        return false;
                    }
                }
                return true;
            }
            CUdeviceptr ddev = dst;
            bool d_owned = false;
            const bool leaf_weight = wt_host && sm11_tensor_immutable_weight(wt);
            std::vector<CUdeviceptr> qrows(nrows, 0);
            std::vector<uint8_t> qpack;
            struct pack_ref {
                unsigned r;
                size_t   off;
            };
            std::vector<pack_ref> packed;
            qpack.reserve((size_t) nrows * row_w);
            for (unsigned r = 0; r < nrows; ++r) {
                int32_t id = ids[r];
                if (id < 0 || id >= wt->ne[1]) {
                    fprintf(stderr, "ggml-sm11: GET_ROWS id %d outside ne1=%lld wt=%s ne0=%lld\n",
                            id, (long long) wt->ne[1], ggml_type_name(wt->type), (long long) wt->ne[0]);
                    return false;
                }
                const unsigned i11 = it->ne[0] ? (r / (unsigned) it->ne[0]) % (unsigned) it->ne[1] : 0;
                const unsigned i12 = (it->ne[0] && it->ne[1]) ? r / (unsigned) (it->ne[0] * it->ne[1]) : 0;
                const size_t slice = (size_t) i11 * wt->nb[2] + (size_t) i12 * wt->nb[3];
                const void * host_row = (const char *) wt->data + (size_t) id * wt->nb[1] + slice;
                if (wt_host) {
                    unsigned long long cached =
                        (sctx->pager && leaf_weight) ? sm11_hvvram_resident(sctx->pager, host_row, row_w) : 0;
                    if (cached) {
                        if (sm11_profile_on()) g_sm11_stage_resident += 1;
                        qrows[r] = cached;
                    } else {
                        const size_t off = qpack.size();
                        qpack.resize(off + row_w);
                        memcpy(qpack.data() + off, host_row, row_w);
                        packed.push_back({ r, off });
                    }
                } else {
                    qrows[r] = reinterpret_cast<CUdeviceptr>(wt->data) +
                               (CUdeviceptr) ((size_t) id * wt->nb[1] + slice);
                }
            }
            bool ok = true;
            if (dst_host) {
                if (sctx->stage_alloc(&ddev, sm11_dual_align_up(ggml_nbytes(node))) != CUDA_SUCCESS) return false;
                d_owned = true;
            }
            CUdeviceptr qbase = 0;
            bool q_owned = false;
            if (!qpack.empty()) {
                const double t0 = sm11_profile_on() ? sm11_time_ms() : 0;
                ok = sctx->stage_alloc(&qbase, sm11_dual_align_up(qpack.size())) == CUDA_SUCCESS;
                q_owned = ok;
                if (ok) ok = sctx->cu.cuMemcpyHtoD(qbase, qpack.data(), qpack.size()) == CUDA_SUCCESS;
                if (ok) {
                    sm11_xfer_account(g_sm11_stage_h2d, qpack.size(), t0);
                    for (const pack_ref & pr : packed) {
                        qrows[pr.r] = qbase + (CUdeviceptr) pr.off;
                    }
                }
            }
            for (unsigned r = 0; ok && r < nrows; ++r) {
                const CUdeviceptr qrow = qrows[r];
                if (!qrow) {
                    ok = false;
                    break;
                }
                CUdeviceptr drow = ddev + (CUdeviceptr) ((size_t) r * row_f);
                if (wt->type == GGML_TYPE_F32) {
                    sctx->mark_gpu_pending();
                    ok = sctx->cu.cuMemcpyDtoD(drow, qrow, row_f) == CUDA_SUCCESS;
                } else {
                    unsigned nel = ncols;
                    CUdeviceptr qarg = qrow;
                    void * dargs[] = { &drow, &qarg, &nel };
                    unsigned gx = (nel + 255) / 256;
                    ok = sctx->launch(sm11_kquant_dequant(sctx, wt->type), gx, 1, 256, dargs);
                    if (!ok) {
                        fprintf(stderr, "ggml-sm11: GET_ROWS dequant failed wt=%s ncols=%u\n",
                                ggml_type_name(wt->type), ncols);
                    }
                }
            }
            if (ok && d_owned) {
                const double t0 = sm11_profile_on() ? sm11_time_ms() : 0;
                const size_t nbytes = ggml_nbytes(node);
                ok = sctx->read_device(node->data, ddev, nbytes);
                if (ok) sm11_xfer_account(g_sm11_stage_d2h, nbytes, t0);
            }
            if (q_owned) sctx->stage_free(qbase);
            if (d_owned) sctx->stage_free(ddev);
            return ok;
        }
        case GGML_OP_ROPE: {
            if (sm11_rope_host_on()) return false;
            if (!node->src[0] || !node->src[1] || !ggml_is_contiguous(node->src[0]) || !ggml_is_contiguous(node)) return false;
            if (!ggml_is_contiguous(node->src[1])) return false;
            if (ggml_nelements(node->src[1]) < node->src[0]->ne[2]) return false;
            CUdeviceptr src = reinterpret_cast<CUdeviceptr>(node->src[0]->data);
            CUdeviceptr pos = reinterpret_cast<CUdeviceptr>(node->src[1]->data);
            unsigned n_dims = static_cast<unsigned>(node->op_params[1]);
            unsigned ne0 = static_cast<unsigned>(node->src[0]->ne[0]);
            unsigned ne1 = static_cast<unsigned>(node->src[0]->ne[1]);
            unsigned ne2 = static_cast<unsigned>(node->src[0]->ne[2]);
            float freq_base = 10000.0f, freq_scale = 1.0f, ext_factor = 0.0f, attn_factor = 1.0f;
            memcpy(&freq_base,   (const float *) node->op_params + 5, sizeof(float));
            memcpy(&freq_scale,  (const float *) node->op_params + 6, sizeof(float));
            memcpy(&ext_factor,  (const float *) node->op_params + 7, sizeof(float));
            memcpy(&attn_factor, (const float *) node->op_params + 8, sizeof(float));
            unsigned n_offs = (unsigned) node->op_params[15];
            if (ext_factor != 0.0f) return false;
            unsigned bx = 256;
            const int mode = node->op_params[2];
            if (mode != GGML_ROPE_TYPE_NORMAL && mode != GGML_ROPE_TYPE_NEOX) return false;
            CUdeviceptr freq = 0;
            bool freq_owned = false;
            if (node->src[2]) {
                // dispatch_node may already have staged a host freq tensor onto the device.
                if (sm11_tensor_data_on_device(node->src[2])) {
                    freq = reinterpret_cast<CUdeviceptr>(node->src[2]->data);
                } else if (!sm11_upload_tensor(sctx, node->src[2], &freq, &freq_owned)) {
                    return false;
                }
            }
            void * args[] = {
                &dst, &src, &pos, &n_dims, &ne0, &ne1, &ne2,
                &freq_base, &freq_scale, &freq, &attn_factor, &n_offs
            };
            CUfunction fn = (mode & GGML_ROPE_TYPE_NEOX) ? sctx->k.rope_neox_f32 : sctx->k.rope_f32;
            unsigned ne3 = static_cast<unsigned>(node->src[0]->ne[3]);
            bool ok = true;
            const size_t plane = (size_t) ne0 * (size_t) ne1 * (size_t) ne2 * sizeof(float);
            for (unsigned i3 = 0; ok && i3 < ne3; ++i3) {
                CUdeviceptr src_i = src + (CUdeviceptr) ((size_t) i3 * plane);
                CUdeviceptr dst_i = dst + (CUdeviceptr) ((size_t) i3 * plane);
                args[0] = &dst_i;
                args[1] = &src_i;
                ok = sctx->launch(fn, ne1, ne2, bx, args);
            }
            if (freq_owned) sctx->stage_free(freq);
            return ok;
        }
        case GGML_OP_MUL_MAT: {
            const ggml_tensor * wt = node->src[0];
            const ggml_tensor * xt = node->src[1];
            unsigned k = static_cast<unsigned>(wt->ne[0]);
            unsigned m = static_cast<unsigned>(wt->ne[1]);
            unsigned n = static_cast<unsigned>(xt->ne[1]);
            unsigned ld = m;
            bool w_host = sm11_tensor_on_host(wt);
            const bool x_host = sm11_tensor_on_host(xt);
            const bool d_host = sm11_tensor_on_host(node);
            const bool w_was_host = w_host;
            sm11_mm_timer mt(sctx);
            CUdeviceptr w_resident = 0;
            if (w_host && sctx->pager) {
                w_resident = sm11_mul_mat_weight_gpu(sctx, wt);
                // Cache full and lookahead missed: still park the whole weight in the ahead slot
                // so the tile loop does not restage every row group.
                if (!w_resident && sm11_risky_stream_ahead() &&
                    sm11_hvvram_stage_ahead(sctx->pager, wt->data, ggml_nbytes(wt))) {
                    w_resident = sm11_hvvram_ahead(sctx->pager);
                }
                if (w_resident) w_host = false;
            }
            const bool q4k_fits = true; // K-quant MUL_MAT is fused; no f32 scratch expansion.
            if (!w_host && !x_host && !d_host && q4k_fits) {
                if (sm11_profile_on()) {
                    g_sm11_mm_cur = sm11_mm_bucket_for(w_resident ? "fast-resident" : "fast-device", wt, k, m, n, m, x_host, d_host);
                    g_sm11_mm_cur->n += 1;
                    g_sm11_mm_cur->tiles += 1;
                    mt.lap(&sm11_mm_bucket::setup_ms);
                }
                CUdeviceptr w = w_resident ? w_resident : reinterpret_cast<CUdeviceptr>(wt->data);
                CUdeviceptr x = reinterpret_cast<CUdeviceptr>(xt->data);
                if (sm11_is_kquant(wt->type)) {
                    void * args[] = { &dst, &w, &x, &k, &m, &n, &ld };
                    const bool okf = sctx->launch(sm11_kquant_mul_mat(sctx, wt->type), m, n, 128, args);
                    mt.lap(&sm11_mm_bucket::kernel_ms);
                    if (okf) sm11_stream_ahead_after(sctx, wt);
                    return okf;
                }
                void * args[] = { &dst, &w, &x, &k, &m, &n, &ld };
                CUfunction fn = (wt->type == GGML_TYPE_F32)  ? sctx->k.mul_mat_f32 :
                                (wt->type == GGML_TYPE_Q4_0) ? sctx->k.mul_mat_q4_0 :
                                                               sctx->k.mul_mat_q8_0;
                const bool okf = sctx->launch(fn, m, n, 128, args);
                mt.lap(&sm11_mm_bucket::kernel_ms);
                if (okf) sm11_stream_ahead_after(sctx, wt);
                return okf;
            }
            /* Host weights: tile on the GPU and write with output stride. */

            CUdeviceptr xdev = 0;
            bool x_owned = false;
            size_t xbytes = ggml_nbytes(xt);
            if (x_host) {
                if (sctx->stage_alloc(&xdev, sm11_dual_align_up(xbytes)) != CUDA_SUCCESS) return false;
                x_owned = true;
                if (sctx->cu.cuMemcpyHtoD(xdev, xt->data, xbytes) != CUDA_SUCCESS) {
                    sctx->stage_free(xdev);
                    return false;
                }
            } else {
                xdev = reinterpret_cast<CUdeviceptr>(xt->data);
            }

            CUdeviceptr ddev = dst;
            bool d_owned = false;
            size_t dbytes = ggml_nbytes(node);
            if (d_host) {
                if (sctx->stage_alloc(&ddev, sm11_dual_align_up(dbytes)) != CUDA_SUCCESS) {
                    if (x_owned) sctx->stage_free(xdev);
                    return false;
                }
                d_owned = true;
            }

            const size_t row_w = ggml_row_size(wt->type, wt->ne[0]);
            const size_t row_f32 = (size_t) k * sizeof(float);
            unsigned long long arena = (sctx->pager) ? sm11_hvvram_arena(sctx->pager) : 0;
            size_t arena_bytes = (sctx->pager) ? sm11_hvvram_arena_bytes(sctx->pager) : 0;
            if (w_host && sctx->pager) sm11_hvvram_note_weight_stream(wt->data, ggml_nbytes(wt));
            unsigned rows_q = 1;
            if (w_host && arena && arena_bytes && row_w) rows_q = (unsigned) (arena_bytes / row_w);
            else if (row_w) rows_q = 256;
            if (rows_q < 1) rows_q = 1;
            unsigned rows_f = m;
            (void) row_f32;
            if (rows_f < 1) rows_f = 1;
            unsigned tile_rows = rows_q < rows_f ? rows_q : rows_f;
            if (tile_rows > m) tile_rows = m;
            if (sm11_profile_on()) {
                const char * path = w_host ? "tiled-whost" : (w_was_host ? "tiled-resident" : "tiled-wdev");
                g_sm11_mm_cur = sm11_mm_bucket_for(path, wt, k, m, n, tile_rows, x_host, d_host);
                g_sm11_mm_cur->n += 1;
                mt.lap(&sm11_mm_bucket::setup_ms);
            }

            bool ok = true;
            for (unsigned r0 = 0; ok && r0 < m; r0 += tile_rows) {
                unsigned nr = m - r0 < tile_rows ? m - r0 : tile_rows;
                const void * host_tile = (const char *) wt->data + (size_t) r0 * row_w;
                CUdeviceptr wtile = 0;
                bool w_owned = false;
                if (w_host) {
                    if (arena && arena_bytes >= (size_t) nr * row_w) {
                        const void * next = (r0 + nr < m)
                            ? (const char *) wt->data + (size_t) (r0 + nr) * row_w : nullptr;
                        size_t next_b = next ? (size_t) nr * row_w : 0;
                        if (!sm11_hvvram_stage_block(sctx->pager, host_tile, (size_t) nr * row_w,
                                                     arena, next, next_b)) {
                            ok = false;
                            break;
                        }
                        wtile = arena;
                    } else {
                        if (sctx->stage_alloc(&wtile, sm11_dual_align_up((size_t) nr * row_w)) != CUDA_SUCCESS) {
                            ok = false;
                            break;
                        }
                        w_owned = true;
                        if (sctx->cu.cuMemcpyHtoD(wtile, host_tile, (size_t) nr * row_w) != CUDA_SUCCESS) {
                            sctx->stage_free(wtile);
                            ok = false;
                            break;
                        }
                    }
                    if (sm11_profile_on() && g_sm11_mm_cur) {
                        g_sm11_mm_cur->stage_bytes += (double) nr * (double) row_w;
                    }
                } else {
                    CUdeviceptr wbase = w_resident ? w_resident : reinterpret_cast<CUdeviceptr>(wt->data);
                    wtile = wbase + (CUdeviceptr) ((size_t) r0 * row_w);
                }
                if (sm11_profile_on() && g_sm11_mm_cur) {
                    g_sm11_mm_cur->tiles += 1;
                    mt.lap(&sm11_mm_bucket::stage_ms);
                }
                CUdeviceptr drows = ddev + (CUdeviceptr) ((size_t) r0 * sizeof(float));
                if (sm11_is_kquant(wt->type)) {
                    void * args[] = { &drows, &wtile, &xdev, &k, &nr, &n, &ld };
                    if (!sctx->launch(sm11_kquant_mul_mat(sctx, wt->type), nr, n, 128, args)) ok = false;
                } else {
                    void * args[] = { &drows, &wtile, &xdev, &k, &nr, &n, &ld };
                    CUfunction fn = (wt->type == GGML_TYPE_F32)  ? sctx->k.mul_mat_f32 :
                                    (wt->type == GGML_TYPE_Q4_0) ? sctx->k.mul_mat_q4_0 :
                                                                   sctx->k.mul_mat_q8_0;
                    if (!sctx->launch(fn, nr, n, 128, args)) ok = false;
                }
                mt.lap(&sm11_mm_bucket::kernel_ms);
                if (w_owned) sctx->stage_free(wtile);
                mt.lap(&sm11_mm_bucket::out_ms);
            }
            if (ok && d_host) {
                ok = sctx->memcpy_dtoh(node->data, ddev, dbytes);
            }
            if (d_owned) sctx->stage_free(ddev);
            if (x_owned) sctx->stage_free(xdev);
            if (ok) sm11_stream_ahead_after(sctx, wt);
            mt.lap(&sm11_mm_bucket::out_ms);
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
                if (q_own) sctx->stage_free(qd);
                if (k_own) sctx->stage_free(kd);
                if (v_own) sctx->stage_free(vd);
                if (m_own) sctx->stage_free(md);
                return false;
            }
            if (sm11_tensor_on_host(node)) {
                if (sctx->stage_alloc(&dst, sm11_dual_align_up(ggml_nbytes(node))) != CUDA_SUCCESS) {
                    if (q_own) sctx->stage_free(qd);
                    if (k_own) sctx->stage_free(kd);
                    if (v_own) sctx->stage_free(vd);
                    if (m_own) sctx->stage_free(md);
                    return false;
                }
                d_own = true;
            }
            auto flash_cleanup = [&](bool ok) -> bool {
                if (ok && d_own) {
                    ok = sctx->memcpy_dtoh(node->data, dst, ggml_nbytes(node));
                }
                if (d_own) sctx->stage_free(dst);
                if (q_own) sctx->stage_free(qd);
                if (k_own) sctx->stage_free(kd);
                if (v_own) sctx->stage_free(vd);
                if (m_own) sctx->stage_free(md);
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
            if (max_bias != 0.0f || logit_softcap != 0.0f || node->src[4]) return flash_cleanup(false);
            unsigned k_f16 = k->type == GGML_TYPE_F16 ? 1u : 0u;
            unsigned v_f16 = v->type == GGML_TYPE_F16 ? 1u : 0u;
            uint64_t qnb1 = q->nb[1], qnb2 = q->nb[2], qnb3 = q->nb[3];
            uint64_t knb1 = k->nb[1], knb2 = k->nb[2], knb3 = k->nb[3];
            uint64_t vnb1 = v->nb[1], vnb2 = v->nb[2], vnb3 = v->nb[3];
            uint64_t dnb1 = node->nb[1], dnb2 = node->nb[2], dnb3 = node->nb[3];
            uint64_t mnb1 = mask ? mask->nb[1] : 0, mnb2 = mask ? mask->nb[2] : 0, mnb3 = mask ? mask->nb[3] : 0;
            unsigned mne2 = mask ? (unsigned) mask->ne[2] : 1u;
            unsigned mask_f16 = (mask && mask->type == GGML_TYPE_F16) ? 1u : 0u;
            uint64_t mnb0 = mask ? mask->nb[0] : 0;
            void * args[] = {
                &dst, &qd, &kd, &vd, &md,
                &DK, &DV, &nq, &nk, &nh, &nhkv, &nb, &scale, &k_f16, &v_f16,
                &qnb1, &qnb2, &qnb3, &knb1, &knb2, &knb3, &vnb1, &vnb2, &vnb3,
                &dnb1, &dnb2, &dnb3, &mnb1, &mnb2, &mnb3, &mne2, &mask_f16, &mnb0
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
                        sctx->mark_gpu_pending();
                        sctx->cu.cuMemsetD8(acc, 0, DV * sizeof(float));
                        for (unsigned ik = 0; ik < nk; ++ik) {
                            CUdeviceptr ksrc = kd + ik * knb1 + kvh * knb2 + ib * knb3;
                            CUdeviceptr vsrc = vd + ik * vnb1 + kvh * vnb2 + ib * vnb3;
                            if (k_f16) {
                                unsigned nDK = DK;
                                void * cargs[] = { &krow, &ksrc, &nDK };
                                if (!sctx->launch(sctx->k.f16_to_f32, (DK + 255) / 256, 1, 256, cargs)) return flash_cleanup(false);
                            } else {
                                sctx->mark_gpu_pending();
                                sctx->cu.cuMemcpyDtoD(krow, ksrc, DK * sizeof(float));
                            }
                            if (v_f16) {
                                unsigned nDV = DV;
                                void * cargs[] = { &vrow, &vsrc, &nDV };
                                if (!sctx->launch(sctx->k.f16_to_f32, (DV + 255) / 256, 1, 256, cargs)) return flash_cleanup(false);
                            } else {
                                sctx->mark_gpu_pending();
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
                        sctx->mark_gpu_pending();
                        sctx->cu.cuMemcpyDtoD(drow, acc, DV * sizeof(float));
                    }
                }
            }
            return flash_cleanup(true);
        }
        case GGML_OP_SET_ROWS:
            // Host-side scatter; indices (s_slot_rev) come from CPU graph nodes.
            return false;
        case GGML_OP_REPEAT:
            return sm11_repeat_f32(sctx, node);
        case GGML_OP_TOP_K:
            return sm11_top_k_f32(sctx, node);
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

static int sm11_fallback_dtoh(void * dst, unsigned long long src, size_t n) {
    if (!g_fallback_sctx) return -1;
    return g_fallback_sctx->memcpy_dtoh(dst, src, n) ? 0 : -1;
}

static int sm11_fallback_htod(unsigned long long dst, const void * src, size_t n) {
    return g_fallback_sctx ? g_fallback_sctx->cu.cuMemcpyHtoD(dst, src, n) : -1;
}

static void sm11_profile_dump() {
    fprintf(stderr, "ggml-sm11 profile graphs=%lld total_ms=%.1f outside_ms=%.1f\n",
            g_sm11_prof_graphs, g_sm11_prof_total, g_sm11_prof_outside);
    for (int op = 0; op < GGML_OP_COUNT; ++op) {
        const sm11_prof_slot & s = g_sm11_prof[op];
        if (!s.n) continue;
        fprintf(stderr, "ggml-sm11 profile %-14s n=%lld host=%lld ms=%.1f\n",
                ggml_op_name((enum ggml_op) op), s.n, s.host_ops, s.ms);
    }
    for (int op = 0; op < GGML_UNARY_OP_COUNT; ++op) {
        const auto & s = g_sm11_unary[op];
        if (!s.n) continue;
        fprintf(stderr, "ggml-sm11 unary %-14s n=%lld host=%lld ms=%.1f\n",
                ggml_unary_op_name((enum ggml_unary_op) op), s.n, s.host_ops, s.ms);
    }
    for (const auto & b : g_sm11_mm) {
        fprintf(stderr,
                "ggml-sm11 mmprof %-48s n=%lld tiles=%lld tile_rows=%u stage_mib=%.1f setup=%.1f stage=%.1f dequant=%.1f kernel=%.1f out=%.1f\n",
                b.key, b.n, b.tiles, b.tile_rows, b.stage_bytes / (1024.0 * 1024.0),
                b.setup_ms, b.stage_ms, b.dequant_ms, b.kernel_ms, b.out_ms);
    }
    fprintf(stderr,
            "ggml-sm11 xfer H2D n=%lld bytes=%lld ms=%.1f D2H n=%lld bytes=%lld ms=%.1f D2D n=%lld bytes=%lld ms=%.1f HOST n=%lld bytes=%lld ms=%.1f\n",
            g_sm11_xfer_h2d.n, g_sm11_xfer_h2d.bytes, g_sm11_xfer_h2d.ms,
            g_sm11_xfer_d2h.n, g_sm11_xfer_d2h.bytes, g_sm11_xfer_d2h.ms,
            g_sm11_xfer_d2d.n, g_sm11_xfer_d2d.bytes, g_sm11_xfer_d2d.ms,
            g_sm11_xfer_host.n, g_sm11_xfer_host.bytes, g_sm11_xfer_host.ms);
    fprintf(stderr,
            "ggml-sm11 stage H2D n=%lld bytes=%lld ms=%.1f D2H n=%lld bytes=%lld ms=%.1f resident_hits=%lld\n",
            g_sm11_stage_h2d.n, g_sm11_stage_h2d.bytes, g_sm11_stage_h2d.ms,
            g_sm11_stage_d2h.n, g_sm11_stage_d2h.bytes, g_sm11_stage_d2h.ms,
            g_sm11_stage_resident);
    fflush(stderr);
}

static enum ggml_status sm11_backend_graph_compute(ggml_backend_t backend, ggml_cgraph * cgraph) {
    auto * sctx = static_cast<sm11_context *>(backend->context);
    if (!sctx || !sctx->ready) return GGML_STATUS_FAILED;
    const bool prof = sm11_profile_on();
    if (prof) {
        const double enter = sm11_time_ms();
        if (g_sm11_prof_last_end > 0) g_sm11_prof_outside += enter - g_sm11_prof_last_end;
    }
    // Result-preserving reorder stays off until the SM11-R086 gate passes.
    // Save the caller order first. Compute may reorder, and a reused graph
    // must see the original node order after this call returns.
    std::vector<ggml_tensor *> saved_order;
    if (cgraph->n_nodes > 0) {
        saved_order.assign(cgraph->nodes, cgraph->nodes + cgraph->n_nodes);
    }
    auto restore_order = [&]() {
        if (saved_order.empty()) return;
        const int n = cgraph->n_nodes < (int) saved_order.size() ? cgraph->n_nodes : (int) saved_order.size();
        for (int i = 0; i < n; ++i) cgraph->nodes[i] = saved_order[(size_t) i];
    };
    sm11_reorder_graph(cgraph);
    // Move the first host MUL_MAT weight before the graph asks for it.
    sm11_predict_ahead(sctx, cgraph, 0);
    sm11_stream_ahead_graph(sctx, cgraph, 0);
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        ggml_tensor * node = cgraph->nodes[i];
        const double t0 = prof ? sm11_time_ms() : 0;
        auto account = [&](bool host_op) {
            if (!prof) return;
            sctx->fence();
            const double dt = sm11_time_ms() - t0;
            sm11_prof_slot & s = g_sm11_prof[node->op];
            s.ms += dt;
            s.n += 1;
            if (host_op) s.host_ops += 1;
            if (node->op == GGML_OP_UNARY) {
                auto & u = g_sm11_unary[ggml_get_unary_op(node)];
                u.ms += dt;
                ++u.n;
                if (host_op) ++u.host_ops;
            }
            g_sm11_prof_total += dt;
        };
        if (sm11_dispatch_node(sctx, node)) {
            account(node->op == GGML_OP_SET_ROWS);
            sm11_predict_ahead(sctx, cgraph, i + 1);
            if (node->op == GGML_OP_MUL_MAT) sm11_stream_ahead_graph(sctx, cgraph, i + 1);
            continue;
        }
        if (!sctx->fence()) {
            sm11_hvvram_predict_release_all(sctx->pager);
            restore_order();
            return GGML_STATUS_FAILED;
        }
        g_fallback_sctx = sctx;
        const bool dst_dev = node->data && sm11_tensor_data_on_device(node);
        const bool s0_dev = node->src[0] && sm11_tensor_data_on_device(node->src[0]);
        const bool s1_dev = node->src[1] && sm11_tensor_data_on_device(node->src[1]);
        const bool s2_dev = node->src[2] && sm11_tensor_data_on_device(node->src[2]);
        const char * dbg = getenv("GGML_SM11_DEBUG_FALLBACK");
        if (dbg && dbg[0] && dbg[0] != '0') {
            fprintf(stderr,
                    "ggml-sm11: fallback op %s dst=%s src0=%s src1=%s\n",
                    ggml_op_name(node->op),
                    node->name,
                    node->src[0] ? node->src[0]->name : "-",
                    node->src[1] ? node->src[1]->name : "-");
        }
        if (!sm11_host_fallback(node, dst_dev, s0_dev, s1_dev, sm11_fallback_dtoh, sm11_fallback_htod, s2_dev)) {
            fprintf(stderr, "ggml-sm11: unsupported op %s and host fallback failed\n",
                    ggml_op_name(node->op));
            sm11_hvvram_predict_release_all(sctx->pager);
            restore_order();
            return GGML_STATUS_FAILED;
        }
        account(true);
        sm11_predict_ahead(sctx, cgraph, i + 1);
    }
    if (prof) {
        g_sm11_prof_graphs += 1;
        if (g_sm11_prof_graphs % 4 == 0) sm11_profile_dump();
        g_sm11_prof_last_end = sm11_time_ms();
    }
    sm11_predict_ahead(sctx, cgraph, 0);
    sm11_stream_ahead_graph(sctx, cgraph, 0);
    const bool fenced = sctx->fence();
    sm11_hvvram_predict_release_all(sctx->pager);
    restore_order();
    return fenced ? GGML_STATUS_SUCCESS : GGML_STATUS_FAILED;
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

struct sm11_host_map {
    void * map = nullptr;
    size_t map_size = 0;
};

static std::unordered_map<void *, sm11_host_map> g_sm11_host_maps;

static void sm11_host_buffer_free(ggml_backend_buffer_t buffer) {
    auto it = g_sm11_host_maps.find(buffer->context);
    if (it != g_sm11_host_maps.end()) {
        if (it->second.map && it->second.map != MAP_FAILED) {
            munmap(it->second.map, it->second.map_size);
        }
        g_sm11_host_maps.erase(it);
    }
}

static ggml_backend_buffer_t sm11_host_buft_alloc_buffer(ggml_backend_buffer_type_t buft, size_t size) {
    size = sm11_dual_align_up(size);
    void * map = nullptr;
    size_t map_size = 0;
    void * ptr = nullptr;
    if (!sm11_map_host_guarded(size, &map, &map_size, &ptr)) return nullptr;
    memset(ptr, 0, size ? size : sm11_dual_align());
    ggml_backend_buffer_t buffer = ggml_backend_cpu_buffer_from_ptr(ptr, size);
    if (!buffer) {
        munmap(map, map_size);
        return nullptr;
    }
    buffer->buft = buft;
    buffer->iface.free_buffer = sm11_host_buffer_free;
    buffer->context = ptr;
    g_sm11_host_maps[ptr] = sm11_host_map{map, map_size};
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
    // Cache copies stay supported so preallocated SM11 state can run, but do not
    // pull ordinary copies onto the GPU. Shortconv COPY stays opt-in.
    if (op && (op->op == GGML_OP_SET_ROWS || op->op == GGML_OP_CPY ||
               op->op == GGML_OP_CONT || op->op == GGML_OP_DUP)) {
        return false;
    }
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
