// Native FreeBSD live test for all 16 sm_11 PTX primitives via libc6-shim / nv-sglrun.
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <string>
#include <vector>

typedef int                CUresult;
typedef int                CUdevice;
typedef void *             CUcontext;
typedef void *             CUmodule;
typedef void *             CUfunction;
typedef unsigned long long CUdeviceptr;

static CUresult (*p_cuInit)(unsigned);
static CUresult (*p_cuDeviceGetCount)(int *);
static CUresult (*p_cuDeviceGet)(CUdevice *, int);
static CUresult (*p_cuDeviceGetName)(char *, int, CUdevice);
static CUresult (*p_cuDeviceComputeCapability)(int *, int *, CUdevice);
static CUresult (*p_cuCtxCreate)(CUcontext *, unsigned, CUdevice);
static CUresult (*p_cuCtxSynchronize)(void);
static CUresult (*p_cuModuleLoadDataEx)(CUmodule *, const void *, unsigned, int *, void **);
static CUresult (*p_cuModuleGetFunction)(CUfunction *, CUmodule, const char *);
static CUresult (*p_cuMemAlloc)(CUdeviceptr *, size_t);
static CUresult (*p_cuMemFree)(CUdeviceptr);
static CUresult (*p_cuMemGetInfo)(size_t *, size_t *);
static CUresult (*p_cuMemcpyHtoD)(CUdeviceptr, const void *, size_t);
static CUresult (*p_cuMemcpyDtoH)(void *, CUdeviceptr, size_t);
static CUresult (*p_cuLaunchKernel)(CUfunction, unsigned, unsigned, unsigned,
                                    unsigned, unsigned, unsigned,
                                    unsigned, void *, void **, void **);

#define LOAD(n, s) do { \
    p_##n = (decltype(p_##n))dlsym(h, s); \
    if (!p_##n) { fprintf(stderr, "missing %s\n", s); return 1; } \
} while (0)

#define CK(e) do { \
    CUresult _r = (e); \
    if (_r) { fprintf(stderr, "FAIL %s -> %d\n", #e, _r); return 1; } \
} while (0)

static uint16_t f32_to_f16(float f) {
    uint32_t x; memcpy(&x, &f, 4);
    uint32_t sign = (x >> 16) & 0x8000;
    int32_t exp = ((x >> 23) & 0xFF) - 127 + 15;
    uint32_t mant = x & 0x007FFFFF;
    if (exp <= 0) return (uint16_t)sign;
    if (exp >= 31) return (uint16_t)(sign | 0x7C00);
    return (uint16_t)(sign | ((uint32_t)exp << 10) | (mant >> 13));
}

static float f16_to_f32(uint16_t h) {
    uint32_t sign = ((uint32_t)h & 0x8000) << 16;
    uint32_t exp  = (h >> 10) & 0x1F;
    uint32_t mant = h & 0x03FF;
    if (exp == 0) return 0.0f;
    uint32_t x = sign | ((exp + 112) << 23) | (mant << 13);
    float f; memcpy(&f, &x, 4); return f;
}

static float max_err(const std::vector<float> & a, const std::vector<float> & b) {
    if (a.size() != b.size()) return INFINITY;
    float m = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) {
        if (std::isnan(a[i]) || std::isnan(b[i])) return NAN;
        float d = std::fabs(a[i] - b[i]);
        if (std::isnan(d)) return NAN;
        if (d > m) m = d;
    }
    return m;
}

static int g_checks_run = 0;
static int g_checks_passed = 0;

static int skip_no_gpu(const char * reason, const char * detail) {
    const char * req = getenv("SM11_REQUIRE_GPU");
    const bool required = req && req[0] && strcmp(req, "0") != 0;
    if (required) {
        fprintf(stderr, "FAIL: %s (%s); SM11_REQUIRE_GPU requires a CUDA device\n", reason, detail);
        return 1;
    }
    printf("SKIP: %s (%s)\n", reason, detail);
    return 0;
}

static int check_vec(const char * name, const std::vector<float> & got, const std::vector<float> & ref, float tol) {
    ++g_checks_run;
    float e = max_err(got, ref);
    bool ok = !std::isnan(e) && (e <= tol);
    printf("  [%s] %-20s max_err=%.6g (tol=%.6g)\n", ok ? "PASS" : "FAIL", name, e, tol);
    if (ok) ++g_checks_passed;
    return ok ? 0 : 1;
}


static bool read_ptx_file(const std::string & path, std::string & out) {
    FILE * f = fopen(path.c_str(), "rb");
    if (!f) { fprintf(stderr, "FAIL cannot open PTX file %s\n", path.c_str()); return false; }
    if (fseek(f, 0, SEEK_END) != 0) { fclose(f); fprintf(stderr, "FAIL cannot seek PTX file %s\n", path.c_str()); return false; }
    long sz = ftell(f);
    if (sz <= 0 || fseek(f, 0, SEEK_SET) != 0) {
        fclose(f);
        fprintf(stderr, "FAIL empty or unreadable PTX file %s\n", path.c_str());
        return false;
    }
    out.assign((size_t)sz, '\0');
    bool ok = fread(&out[0], 1, (size_t)sz, f) == (size_t)sz;
    fclose(f);
    if (!ok) fprintf(stderr, "FAIL cannot read PTX file %s\n", path.c_str());
    return ok;
}

static void get_scale_min_k4_ref(int j, const uint8_t * q, uint8_t * d, uint8_t * m) {
    if (j < 4) {
        *d = q[j] & 63;
        *m = q[j + 4] & 63;
    } else {
        *d = (uint8_t)((q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4));
        *m = (uint8_t)((q[j + 4] >> 4)  | ((q[j] >> 6) << 4));
    }
}

static void make_q4_K_block(uint8_t * blk, unsigned seed, std::vector<float> & ref_out, size_t off) {
    memset(blk, 0, 144);
    uint16_t dh = f32_to_f16(0.05f + 0.01f * (seed % 5));
    uint16_t mh = f32_to_f16(0.02f + 0.005f * (seed % 3));
    blk[0] = dh & 0xFF; blk[1] = dh >> 8;
    blk[2] = mh & 0xFF; blk[3] = mh >> 8;
    for (int i = 0; i < 12; ++i) blk[4 + i] = (uint8_t)((seed * 17 + i * 29 + 7) & 0xFF);
    for (int i = 0; i < 128; ++i) blk[16 + i] = (uint8_t)((seed * 31 + i * 13 + 3) & 0xFF);
    const float d = f16_to_f32(dh), minv = f16_to_f32(mh);
    const uint8_t * scales = blk + 4;
    const uint8_t * q = blk + 16;
    int is = 0;
    for (int j = 0; j < 256; j += 64) {
        uint8_t sc, m;
        get_scale_min_k4_ref(is + 0, scales, &sc, &m);
        float d1 = d * sc, m1 = minv * m;
        get_scale_min_k4_ref(is + 1, scales, &sc, &m);
        float d2 = d * sc, m2 = minv * m;
        for (int l = 0; l < 32; ++l) ref_out[off + j + l]      = d1 * (q[l] & 0xF) - m1;
        for (int l = 0; l < 32; ++l) ref_out[off + j + 32 + l] = d2 * (q[l] >> 4)  - m2;
        q += 32;
        is += 2;
    }
}

static void make_q5_K_block(uint8_t * blk, unsigned seed, std::vector<float> & ref_out, size_t off) {
    memset(blk, 0, 176);
    uint16_t dh = f32_to_f16(0.04f + 0.01f * (seed % 5));
    uint16_t mh = f32_to_f16(0.015f + 0.005f * (seed % 3));
    blk[0] = dh & 0xFF; blk[1] = dh >> 8;
    blk[2] = mh & 0xFF; blk[3] = mh >> 8;
    for (int i = 0; i < 12; ++i) blk[4 + i] = (uint8_t)((seed * 19 + i * 23 + 5) & 0xFF);
    for (int i = 0; i < 32; ++i) blk[16 + i] = (uint8_t)((seed * 11 + i * 37 + 1) & 0xFF);
    for (int i = 0; i < 128; ++i) blk[48 + i] = (uint8_t)((seed * 29 + i * 17 + 9) & 0xFF);
    const float d = f16_to_f32(dh), minv = f16_to_f32(mh);
    const uint8_t * scales = blk + 4;
    const uint8_t * qh = blk + 16;
    const uint8_t * ql = blk + 48;
    int is = 0;
    uint8_t u1 = 1, u2 = 2;
    for (int j = 0; j < 256; j += 64) {
        uint8_t sc, m;
        get_scale_min_k4_ref(is + 0, scales, &sc, &m);
        float d1 = d * sc, m1 = minv * m;
        get_scale_min_k4_ref(is + 1, scales, &sc, &m);
        float d2 = d * sc, m2 = minv * m;
        for (int l = 0; l < 32; ++l)
            ref_out[off + j + l]      = d1 * ((ql[l] & 0xF) + ((qh[l] & u1) ? 16 : 0)) - m1;
        for (int l = 0; l < 32; ++l)
            ref_out[off + j + 32 + l] = d2 * ((ql[l] >> 4)  + ((qh[l] & u2) ? 16 : 0)) - m2;
        ql += 32;
        is += 2;
        u1 = (uint8_t)(u1 << 2);
        u2 = (uint8_t)(u2 << 2);
    }
}

static void make_q6_K_block(uint8_t * blk, unsigned seed, std::vector<float> & ref_out, size_t off) {
    memset(blk, 0, 210);
    for (int i = 0; i < 128; ++i) blk[i]       = (uint8_t)((seed * 23 + i * 19 + 3) & 0xFF);
    for (int i = 0; i < 64; ++i)  blk[128 + i] = (uint8_t)((seed * 13 + i * 29 + 7) & 0xFF);
    for (int i = 0; i < 16; ++i)  blk[192 + i] = (uint8_t)(int8_t)(((int)(seed * 7 + i * 5) % 31) - 15);
    uint16_t dh = f32_to_f16(0.03f + 0.01f * (seed % 4));
    blk[208] = dh & 0xFF; blk[209] = dh >> 8;
    const float d = f16_to_f32(dh);
    const uint8_t * ql = blk;
    const uint8_t * qh = blk + 128;
    const int8_t  * sc = (const int8_t *)(blk + 192);
    float * y = ref_out.data() + off;
    for (int n = 0; n < 256; n += 128) {
        for (int l = 0; l < 32; ++l) {
            int is = l / 16;
            int8_t q1 = (int8_t)((ql[l +  0] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
            int8_t q2 = (int8_t)((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
            int8_t q3 = (int8_t)((ql[l +  0] >> 4)  | (((qh[l] >> 4) & 3) << 4)) - 32;
            int8_t q4 = (int8_t)((ql[l + 32] >> 4)  | (((qh[l] >> 6) & 3) << 4)) - 32;
            y[l +  0] = d * sc[is + 0] * q1;
            y[l + 32] = d * sc[is + 2] * q2;
            y[l + 64] = d * sc[is + 4] * q3;
            y[l + 96] = d * sc[is + 6] * q4;
        }
        y  += 128;
        ql += 64;
        qh += 32;
        sc += 8;
    }
}

int main(int argc, char ** argv) {
    const char * ptx_path = argc > 1 ? argv[1] : "ggml/src/ggml-sm11/kernels_sm11.ptx";
    const char * lib_name = getenv("SM11_LIBCUDA");
    void * h = dlopen(lib_name ? lib_name : "libcuda.so.1", RTLD_LAZY);
    if (!h) h = dlopen("libcuda.so", RTLD_LAZY);
    if (!h) {
        const char * err = dlerror();
        return skip_no_gpu("libcuda.so.1 not available", err ? err : "unknown error");
    }

    LOAD(cuInit, "cuInit");
    LOAD(cuDeviceGetCount, "cuDeviceGetCount");
    LOAD(cuDeviceGet, "cuDeviceGet");
    LOAD(cuDeviceGetName, "cuDeviceGetName");
    LOAD(cuDeviceComputeCapability, "cuDeviceComputeCapability");
    LOAD(cuCtxCreate, "cuCtxCreate_v2");
    LOAD(cuCtxSynchronize, "cuCtxSynchronize");
    LOAD(cuModuleLoadDataEx, "cuModuleLoadDataEx");
    LOAD(cuModuleGetFunction, "cuModuleGetFunction");
    LOAD(cuMemAlloc, "cuMemAlloc_v2");
    LOAD(cuMemFree, "cuMemFree_v2");
    LOAD(cuMemGetInfo, "cuMemGetInfo_v2");
    LOAD(cuMemcpyHtoD, "cuMemcpyHtoD_v2");
    LOAD(cuMemcpyDtoH, "cuMemcpyDtoH_v2");
    LOAD(cuLaunchKernel, "cuLaunchKernel");

    {
        const CUresult init_r = p_cuInit(0);
        if (init_r == 100) return skip_no_gpu("no CUDA device available", "CUDA_ERROR_NO_DEVICE");
        CK(init_r);
    }
    int ndev = 0;
    CK(p_cuDeviceGetCount(&ndev));
    if (ndev == 0) return skip_no_gpu("no CUDA devices found", "ndev=0");
    if (ndev < 0) {
        fprintf(stderr, "FAIL cuDeviceGetCount returned invalid count %d\n", ndev);
        return 1;
    }
    CUdevice dev = 0; CK(p_cuDeviceGet(&dev, 0));
    char name[128] = {0}; CK(p_cuDeviceGetName(name, sizeof(name), dev));
    int maj = 0, min = 0; CK(p_cuDeviceComputeCapability(&maj, &min, dev));
    printf("Found CUDA Device 0/%d: %s (sm_%d%d)\n", ndev, name, maj, min);
    fflush(stdout);
    unsigned ctx_flags = 4u;
    if (const char * ef = getenv("SM11_CTX_FLAGS")) {
        ctx_flags = (unsigned) strtoul(ef, nullptr, 0);
    }
    CUcontext ctx = nullptr;
    CUresult cr = p_cuCtxCreate(&ctx, ctx_flags, dev);
    if (cr != 0 && ctx_flags != 0) {
        fprintf(stderr, "cuCtxCreate_v2(flags=%u) -> %d; trying flags=0\n", ctx_flags, cr);
        cr = p_cuCtxCreate(&ctx, 0, dev);
    } else if (cr != 0) {
        fprintf(stderr, "cuCtxCreate_v2(flags=0) -> %d; trying flags=4\n", cr);
        cr = p_cuCtxCreate(&ctx, 4, dev);
    }
    if (cr != 0) {
        auto p_cuCtxCreate_v1 = (CUresult(*)(CUcontext*, unsigned, CUdevice))dlsym(h, "cuCtxCreate");
        if (p_cuCtxCreate_v1) {
            fprintf(stderr, "trying cuCtxCreate (v1)...\n");
            cr = p_cuCtxCreate_v1(&ctx, 0, dev);
        }
    }
    if (cr != 0) {
        fprintf(stderr, "FAIL cuCtxCreate -> %d\n", cr);
        return 1;
    }
    size_t free_b = 0, total_b = 0; CK(p_cuMemGetInfo(&free_b, &total_b));
    printf("CUDA Context ready! VRAM %.1f/%.1f MiB\n", free_b / 1048576.0, total_b / 1048576.0);

    // The extra, fattn and kquant files are header-less fragments. Mirror the backend:
    // base + newline + extra + newline + fattn + newline + kquant, loaded as one module.
    std::string ptx_dir;
    {
        std::string p(ptx_path);
        size_t sl = p.find_last_of("/\\");
        ptx_dir = sl == std::string::npos ? "." : p.substr(0, sl);
    }
    std::string ptx;
    if (!read_ptx_file(ptx_path, ptx)) return 1;
    const char * fragments[] = { "kernels_sm11_extra.ptx", "kernels_sm11_fattn.ptx", "kernels_sm11_kquant.ptx" };
    for (const char * fragment : fragments) {
        std::string part;
        if (!read_ptx_file(ptx_dir + "/" + fragment, part)) return 1;
        ptx += "\n";
        ptx += part;
    }

    // CUjit_option values from the CUDA driver API; defined here to avoid requiring CUDA headers.
    int jit_options[] = {
        5, // CU_JIT_ERROR_LOG_BUFFER
        6, // CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES
    };
    std::vector<char> jit_error_log(16384, 0);
    void * jit_values[] = {
        (void *) jit_error_log.data(),
        (void *) (uintptr_t) (jit_error_log.size() - 1),
    };
    CUmodule mod = nullptr;
    CUresult load_result = p_cuModuleLoadDataEx(&mod, ptx.c_str(), 2, jit_options, jit_values);
    if (load_result != 0) {
        fflush(stdout);
        jit_error_log.back() = '\0';
        fprintf(stderr, "FAIL cuModuleLoadDataEx combined PTX (%s + extra + fattn + kquant) -> %d\n", ptx_path, load_result);
        if (jit_error_log[0]) fprintf(stderr, "JIT error log:\n%s\n", jit_error_log.data());
        else fprintf(stderr, "JIT error log: (driver returned no log)\n");
        fprintf(stderr, "SUMMARY: 0/32 PASS, 1 FAIL\n");
        return 1;
    }
    printf("Loaded combined PTX module %s + extra + fattn + kquant (%zu bytes)\n", ptx_path, ptx.size());

    const unsigned N = 128;
    std::vector<float> a(N), b(N), out(N), ref(N);
    for (unsigned i = 0; i < N; ++i) {
        a[i] = std::sin(i * 0.13f) * 2.0f;
        b[i] = std::cos(i * 0.17f) * 1.5f;
    }

    CUdeviceptr da = 0, db = 0, dout = 0;
    CK(p_cuMemAlloc(&da, N * 4));
    CK(p_cuMemAlloc(&db, N * 4));
    CK(p_cuMemAlloc(&dout, N * 4));
    CK(p_cuMemcpyHtoD(da, a.data(), N * 4));
    CK(p_cuMemcpyHtoD(db, b.data(), N * 4));

    int fails = 0;
    CUfunction fn = nullptr;
    unsigned n = N, nb = N;

    // 1. cpy
    CK(p_cuModuleGetFunction(&fn, mod, "sm11_cpy_f32"));
    { void * args[] = { &dout, &da, &n }; CK(p_cuLaunchKernel(fn, 1, 1, 1, 256, 1, 1, 0, nullptr, args, nullptr)); }
    CK(p_cuMemcpyDtoH(out.data(), dout, N * 4));
    fails += check_vec("sm11_cpy_f32", out, a, 1e-6f);

    // 2. add
    CK(p_cuModuleGetFunction(&fn, mod, "sm11_add_f32"));
    { void * args[] = { &dout, &da, &db, &n, &nb }; CK(p_cuLaunchKernel(fn, 1, 1, 1, 256, 1, 1, 0, nullptr, args, nullptr)); }
    CK(p_cuMemcpyDtoH(out.data(), dout, N * 4));
    for (unsigned i = 0; i < N; ++i) ref[i] = a[i] + b[i];
    fails += check_vec("sm11_add_f32", out, ref, 1e-5f);

    // 3. mul
    CK(p_cuModuleGetFunction(&fn, mod, "sm11_mul_f32"));
    { void * args[] = { &dout, &da, &db, &n, &nb }; CK(p_cuLaunchKernel(fn, 1, 1, 1, 256, 1, 1, 0, nullptr, args, nullptr)); }
    CK(p_cuMemcpyDtoH(out.data(), dout, N * 4));
    for (unsigned i = 0; i < N; ++i) ref[i] = a[i] * b[i];
    fails += check_vec("sm11_mul_f32", out, ref, 1e-5f);

    // 4. scale
    float s = 0.75f;
    CK(p_cuModuleGetFunction(&fn, mod, "sm11_scale_f32"));
    { void * args[] = { &dout, &da, &s, &n }; CK(p_cuLaunchKernel(fn, 1, 1, 1, 256, 1, 1, 0, nullptr, args, nullptr)); }
    CK(p_cuMemcpyDtoH(out.data(), dout, N * 4));
    for (unsigned i = 0; i < N; ++i) ref[i] = a[i] * s;
    fails += check_vec("sm11_scale_f32", out, ref, 1e-5f);

    // 5. silu
    CK(p_cuModuleGetFunction(&fn, mod, "sm11_silu_f32"));
    { void * args[] = { &dout, &da, &n }; CK(p_cuLaunchKernel(fn, 1, 1, 1, 256, 1, 1, 0, nullptr, args, nullptr)); }
    CK(p_cuMemcpyDtoH(out.data(), dout, N * 4));
    for (unsigned i = 0; i < N; ++i) ref[i] = a[i] / (1.0f + std::exp(-a[i]));
    fails += check_vec("sm11_silu_f32", out, ref, 1e-4f);

    // 6. gelu (approx x * sigmoid(1.702*x))
    CK(p_cuModuleGetFunction(&fn, mod, "sm11_gelu_f32"));
    { void * args[] = { &dout, &da, &n }; CK(p_cuLaunchKernel(fn, 1, 1, 1, 256, 1, 1, 0, nullptr, args, nullptr)); }
    CK(p_cuMemcpyDtoH(out.data(), dout, N * 4));
    for (unsigned i = 0; i < N; ++i) ref[i] = a[i] / (1.0f + std::exp(-1.702f * a[i]));
    fails += check_vec("sm11_gelu_f32", out, ref, 1e-4f);

    // 7. relu
    CK(p_cuModuleGetFunction(&fn, mod, "sm11_relu_f32"));
    { void * args[] = { &dout, &da, &n }; CK(p_cuLaunchKernel(fn, 1, 1, 1, 256, 1, 1, 0, nullptr, args, nullptr)); }
    CK(p_cuMemcpyDtoH(out.data(), dout, N * 4));
    for (unsigned i = 0; i < N; ++i) ref[i] = a[i] > 0.0f ? a[i] : 0.0f;
    fails += check_vec("sm11_relu_f32", out, ref, 1e-6f);

    // 8. clamp
    float lo = -0.5f, hi = 0.7f;
    CK(p_cuModuleGetFunction(&fn, mod, "sm11_clamp_f32"));
    { void * args[] = { &dout, &da, &lo, &hi, &n }; CK(p_cuLaunchKernel(fn, 1, 1, 1, 256, 1, 1, 0, nullptr, args, nullptr)); }
    CK(p_cuMemcpyDtoH(out.data(), dout, N * 4));
    for (unsigned i = 0; i < N; ++i) ref[i] = a[i] < lo ? lo : (a[i] > hi ? hi : a[i]);
    fails += check_vec("sm11_clamp_f32", out, ref, 1e-6f);

    // 9. rms_norm
    unsigned ncols = 64, nrows = 2; float eps = 1e-5f;
    CK(p_cuModuleGetFunction(&fn, mod, "sm11_rms_norm_f32"));
    { void * args[] = { &dout, &da, &ncols, &nrows, &eps }; CK(p_cuLaunchKernel(fn, nrows, 1, 1, 128, 1, 1, 0, nullptr, args, nullptr)); }
    CK(p_cuMemcpyDtoH(out.data(), dout, N * 4));
    for (unsigned r = 0; r < nrows; ++r) {
        float ss = 0.0f;
        for (unsigned c = 0; c < ncols; ++c) ss += a[r*ncols+c]*a[r*ncols+c];
        float inv = 1.0f / std::sqrt(ss / ncols + eps);
        for (unsigned c = 0; c < ncols; ++c) ref[r*ncols+c] = a[r*ncols+c] * inv;
    }
    fails += check_vec("sm11_rms_norm_f32", out, ref, 1e-4f);

    // 10. norm
    CK(p_cuModuleGetFunction(&fn, mod, "sm11_norm_f32"));
    { void * args[] = { &dout, &da, &ncols, &nrows, &eps }; CK(p_cuLaunchKernel(fn, nrows, 1, 1, 128, 1, 1, 0, nullptr, args, nullptr)); }
    CK(p_cuMemcpyDtoH(out.data(), dout, N * 4));
    for (unsigned r = 0; r < nrows; ++r) {
        float sum = 0.0f; for (unsigned c = 0; c < ncols; ++c) sum += a[r*ncols+c];
        float mean = sum / ncols;
        float var = 0.0f; for (unsigned c = 0; c < ncols; ++c) { float d = a[r*ncols+c] - mean; var += d*d; }
        float inv = 1.0f / std::sqrt(var / ncols + eps);
        for (unsigned c = 0; c < ncols; ++c) ref[r*ncols+c] = (a[r*ncols+c] - mean) * inv;
    }
    fails += check_vec("sm11_norm_f32", out, ref, 1e-4f);

    // 11. soft_max
    float scale = 0.5f;
    CK(p_cuModuleGetFunction(&fn, mod, "sm11_soft_max_f32"));
    { void * args[] = { &dout, &da, &ncols, &nrows, &scale }; CK(p_cuLaunchKernel(fn, nrows, 1, 1, 128, 1, 1, 0, nullptr, args, nullptr)); }
    CK(p_cuMemcpyDtoH(out.data(), dout, N * 4));
    for (unsigned r = 0; r < nrows; ++r) {
        float mx = -1e30f; for (unsigned c = 0; c < ncols; ++c) mx = std::max(mx, a[r*ncols+c]*scale);
        float sum = 0.0f; for (unsigned c = 0; c < ncols; ++c) { ref[r*ncols+c] = std::exp(a[r*ncols+c]*scale - mx); sum += ref[r*ncols+c]; }
        for (unsigned c = 0; c < ncols; ++c) ref[r*ncols+c] /= sum;
    }
    fails += check_vec("sm11_soft_max_f32", out, ref, 1e-4f);

    // 12. get_rows
    std::vector<int32_t> idx = { 1, 0 };
    CUdeviceptr didx = 0; CK(p_cuMemAlloc(&didx, idx.size() * 4));
    CK(p_cuMemcpyHtoD(didx, idx.data(), idx.size() * 4));
    CK(p_cuModuleGetFunction(&fn, mod, "sm11_get_rows_f32"));
    { void * args[] = { &dout, &da, &didx, &ncols, &nrows }; CK(p_cuLaunchKernel(fn, nrows, 1, 1, 128, 1, 1, 0, nullptr, args, nullptr)); }
    CK(p_cuMemcpyDtoH(out.data(), dout, N * 4));
    for (unsigned r = 0; r < nrows; ++r)
        for (unsigned c = 0; c < ncols; ++c) ref[r*ncols+c] = a[idx[r]*ncols+c];
    fails += check_vec("sm11_get_rows_f32", out, ref, 1e-6f);
    CK(p_cuMemFree(didx));

    // 13. rope (ne0=32, ne1=2, ne2=2)
    std::vector<int32_t> pos = { 0, 3 };
    CUdeviceptr dpos = 0; CK(p_cuMemAlloc(&dpos, pos.size() * 4));
    CK(p_cuMemcpyHtoD(dpos, pos.data(), pos.size() * 4));
    unsigned n_dims = 32, ne0 = 32, ne1 = 2, ne2 = 2; float fb = 10000.0f, fs = 1.0f;
    float attn_factor = 1.0f; unsigned n_offs = 0;
    CK(p_cuModuleGetFunction(&fn, mod, "sm11_rope_f32"));
    CUdeviceptr dfreq = 0;
    { void * args[] = { &dout, &da, &dpos, &n_dims, &ne0, &ne1, &ne2, &fb, &fs, &dfreq, &attn_factor, &n_offs }; CK(p_cuLaunchKernel(fn, ne1, ne2, 1, 32, 1, 1, 0, nullptr, args, nullptr)); }
    CK(p_cuMemcpyDtoH(out.data(), dout, N * 4));
    for (unsigned t = 0; t < ne2; ++t) {
        for (unsigned hh = 0; hh < ne1; ++hh) {
            unsigned base = (t * ne1 + hh) * ne0;
            for (unsigned i0 = 0; i0 < ne0; i0 += 2) {
                float theta = pos[t] * fs * std::pow(fb, -((float)i0 / (float)n_dims));
                float cs = std::cos(theta), sn = std::sin(theta);
                float x0 = a[base+i0], x1 = a[base+i0+1];
                ref[base+i0] = x0*cs - x1*sn;
                ref[base+i0+1] = x0*sn + x1*cs;
            }
        }
    }
    fails += check_vec("sm11_rope_f32", out, ref, 1e-3f);
    CK(p_cuMemFree(dpos));

    // 14. mul_mat_f32 (M=4, K=32, N=2)
    unsigned K = 32, M = 4, NB = 2;
    std::vector<float> y_out(M * NB), y_ref(M * NB);
    CK(p_cuModuleGetFunction(&fn, mod, "sm11_mul_mat_f32"));
    { void * args[] = { &dout, &da, &db, &K, &M, &NB, &M }; CK(p_cuLaunchKernel(fn, M, NB, 1, 128, 1, 1, 0, nullptr, args, nullptr)); }
    CK(p_cuMemcpyDtoH(y_out.data(), dout, M * NB * 4));
    for (unsigned nn = 0; nn < NB; ++nn)
        for (unsigned mm = 0; mm < M; ++mm) {
            float acc = 0.0f;
            for (unsigned kk = 0; kk < K; ++kk) acc += a[mm*K+kk] * b[nn*K+kk];
            y_ref[nn*M+mm] = acc;
        }
    fails += check_vec("sm11_mul_mat_f32", y_out, y_ref, 1e-4f);

    // 15. mul_mat_q4_0 (M=4, K=32, N=2)
    std::vector<uint8_t> wq4(M * 18);
    for (unsigned mm = 0; mm < M; ++mm) {
        float d = 0.25f + 0.05f * mm;
        uint16_t dh = f32_to_f16(d);
        wq4[mm*18] = dh & 0xFF; wq4[mm*18+1] = dh >> 8;
        for (int j = 0; j < 16; ++j) {
            int q0 = (int)((mm*3 + j) % 15);
            int q1 = (int)((mm*5 + j + 2) % 15);
            wq4[mm*18+2+j] = (uint8_t)(q0 | (q1 << 4));
        }
    }
    CUdeviceptr dwq4 = 0; CK(p_cuMemAlloc(&dwq4, wq4.size()));
    CK(p_cuMemcpyHtoD(dwq4, wq4.data(), wq4.size()));
    CK(p_cuModuleGetFunction(&fn, mod, "sm11_mul_mat_q4_0"));
    { void * args[] = { &dout, &dwq4, &db, &K, &M, &NB, &M }; CK(p_cuLaunchKernel(fn, M, NB, 1, 128, 1, 1, 0, nullptr, args, nullptr)); }
    CK(p_cuMemcpyDtoH(y_out.data(), dout, M * NB * 4));
    for (unsigned nn = 0; nn < NB; ++nn)
        for (unsigned mm = 0; mm < M; ++mm) {
            uint16_t dh = (uint16_t)(wq4[mm*18] | (wq4[mm*18+1] << 8));
            float d = f16_to_f32(dh);
            float acc = 0.0f;
            for (int j = 0; j < 16; ++j) {
                uint8_t pk = wq4[mm*18+2+j];
                acc += ((int)(pk & 0xF) - 8) * b[nn*K + j];
                acc += ((int)(pk >> 4) - 8) * b[nn*K + 16 + j];
            }
            y_ref[nn*M+mm] = acc * d;
        }
    fails += check_vec("sm11_mul_mat_q4_0", y_out, y_ref, 5e-3f);
    CK(p_cuMemFree(dwq4));

    // 16. mul_mat_q8_0 (M=4, K=32, N=2)
    std::vector<uint8_t> wq8(M * 34);
    for (unsigned mm = 0; mm < M; ++mm) {
        float d = 0.1f + 0.02f * mm;
        uint16_t dh = f32_to_f16(d);
        wq8[mm*34] = dh & 0xFF; wq8[mm*34+1] = dh >> 8;
        for (int j = 0; j < 32; ++j) {
            int8_t q = (int8_t)(((int)(mm*7 + j*3) % 63) - 31);
            wq8[mm*34+2+j] = (uint8_t)q;
        }
    }
    CUdeviceptr dwq8 = 0; CK(p_cuMemAlloc(&dwq8, wq8.size()));
    CK(p_cuMemcpyHtoD(dwq8, wq8.data(), wq8.size()));
    CK(p_cuModuleGetFunction(&fn, mod, "sm11_mul_mat_q8_0"));
    { void * args[] = { &dout, &dwq8, &db, &K, &M, &NB, &M }; CK(p_cuLaunchKernel(fn, M, NB, 1, 128, 1, 1, 0, nullptr, args, nullptr)); }
    CK(p_cuMemcpyDtoH(y_out.data(), dout, M * NB * 4));
    for (unsigned nn = 0; nn < NB; ++nn)
        for (unsigned mm = 0; mm < M; ++mm) {
            uint16_t dh = (uint16_t)(wq8[mm*34] | (wq8[mm*34+1] << 8));
            float d = f16_to_f32(dh);
            float acc = 0.0f;
            for (int j = 0; j < 32; ++j) {
                int8_t q = (int8_t)wq8[mm*34+2+j];
                acc += q * b[nn*K + j];
            }
            y_ref[nn*M+mm] = acc * d;
        }
    fails += check_vec("sm11_mul_mat_q8_0", y_out, y_ref, 5e-3f);
    CK(p_cuMemFree(dwq8));

    int total = 16;

    // ---- Extra PTX kernels (kernels_sm11_extra.ptx) ----
    {
        // 17. sm11_sub_f32
        CK(p_cuModuleGetFunction(&fn, mod, "sm11_sub_f32"));
        { void * args[] = { &dout, &da, &db, &n, &nb }; CK(p_cuLaunchKernel(fn, 1, 1, 1, 256, 1, 1, 0, nullptr, args, nullptr)); }
        CK(p_cuMemcpyDtoH(out.data(), dout, N * 4));
        for (unsigned i = 0; i < N; ++i) ref[i] = a[i] - b[i];
        fails += check_vec("sm11_sub_f32", out, ref, 1e-5f);
        ++total;

        // 18. sm11_sigmoid_f32
        CK(p_cuModuleGetFunction(&fn, mod, "sm11_sigmoid_f32"));
        { void * args[] = { &dout, &da, &n }; CK(p_cuLaunchKernel(fn, 1, 1, 1, 256, 1, 1, 0, nullptr, args, nullptr)); }
        CK(p_cuMemcpyDtoH(out.data(), dout, N * 4));
        for (unsigned i = 0; i < N; ++i) ref[i] = 1.0f / (1.0f + std::exp(-a[i]));
        fails += check_vec("sm11_sigmoid_f32", out, ref, 1e-5f);
        ++total;

        std::vector<float> sp(N);
        for (unsigned i = 0; i < N; ++i) {
            sp[i] = i == 0 ? 100.f : i == 1 ? -100.f : (int(i % 65) - 32) * 0.5f;
            ref[i] = (float) std::log1p(std::exp((double) sp[i]));
        }
        CK(p_cuMemcpyHtoD(da, sp.data(), N * 4));
        CK(p_cuModuleGetFunction(&fn, mod, "sm11_softplus_f32"));
        { void * args[] = { &dout, &da, &n }; CK(p_cuLaunchKernel(fn, 1, 1, 1, 256, 1, 1, 0, nullptr, args, nullptr)); }
        CK(p_cuMemcpyDtoH(out.data(), dout, N * 4));
        fails += check_vec("sm11_softplus_f32", out, ref, 1e-5f);
        ++total;
        CK(p_cuMemcpyHtoD(da, a.data(), N * 4));

        // 19. sm11_ssm_conv_f32 (nc=4, nr=8, nt=3, ns=2 => ncs=6)
        {
            unsigned nc = 4, nr = 8, nt = 3, ns = 2;
            unsigned ncs = nc - 1 + nt;
            std::vector<float> sx(ncs * nr * ns), cw(nc * nr), sy(nr * nt * ns), sref(nr * nt * ns, 0.0f);
            for (size_t i = 0; i < sx.size(); ++i) sx[i] = 0.1f * (float)((int)(i * 7 % 19) - 9);
            for (size_t i = 0; i < cw.size(); ++i) cw[i] = 0.05f * (float)((int)(i * 5 % 13) - 6);
            CUdeviceptr dsx = 0, dcw = 0, dsy = 0;
            CK(p_cuMemAlloc(&dsx, sx.size() * 4));
            CK(p_cuMemAlloc(&dcw, cw.size() * 4));
            CK(p_cuMemAlloc(&dsy, sy.size() * 4));
            CK(p_cuMemcpyHtoD(dsx, sx.data(), sx.size() * 4));
            CK(p_cuMemcpyHtoD(dcw, cw.data(), cw.size() * 4));
            CK(p_cuModuleGetFunction(&fn, mod, "sm11_ssm_conv_f32"));
            unsigned gx = (unsigned)((sy.size() + 255) / 256);
            { void * args[] = { &dsy, &dsx, &dcw, &nc, &ncs, &nr, &nt, &ns }; CK(p_cuLaunchKernel(fn, gx, 1, 1, 256, 1, 1, 0, nullptr, args, nullptr)); }
            CK(p_cuMemcpyDtoH(sy.data(), dsy, sy.size() * 4));
            for (unsigned i3 = 0; i3 < ns; ++i3)
                for (unsigned i2 = 0; i2 < nt; ++i2)
                    for (unsigned i1 = 0; i1 < nr; ++i1) {
                        float sum = 0.0f;
                        for (unsigned i0 = 0; i0 < nc; ++i0)
                            sum += sx[(i3 * nr + i1) * ncs + i2 + i0] * cw[i1 * nc + i0];
                        sref[(i3 * nt + i2) * nr + i1] = sum;
                    }
            fails += check_vec("sm11_ssm_conv_f32", sy, sref, 1e-4f);
            ++total;
            CK(p_cuMemFree(dsx)); CK(p_cuMemFree(dcw)); CK(p_cuMemFree(dsy));
        }

        // 20. sm11_rope_neox_f32 (ne0=16, ne1=2, ne2=2, n_dims=16)
        {
            unsigned ne0 = 16, ne1 = 2, ne2 = 2, n_dims = 16, n_offs = 0;
            float freq_base = 10000.0f, freq_scale = 1.0f, attn_factor = 1.0f;
            CUdeviceptr dfreq = 0;
            std::vector<float> rx(ne0 * ne1 * ne2), ry(ne0 * ne1 * ne2), rref(ne0 * ne1 * ne2);
            std::vector<int32_t> pos = { 3, 7 };
            for (size_t i = 0; i < rx.size(); ++i) rx[i] = std::sin(0.21f * (float)i);
            CUdeviceptr drx = 0, dry = 0, dpos = 0;
            CK(p_cuMemAlloc(&drx, rx.size() * 4));
            CK(p_cuMemAlloc(&dry, ry.size() * 4));
            CK(p_cuMemAlloc(&dpos, pos.size() * 4));
            CK(p_cuMemcpyHtoD(drx, rx.data(), rx.size() * 4));
            CK(p_cuMemcpyHtoD(dpos, pos.data(), pos.size() * 4));
            CK(p_cuModuleGetFunction(&fn, mod, "sm11_rope_neox_f32"));
            {
                void * args[] = { &dry, &drx, &dpos, &n_dims, &ne0, &ne1, &ne2,
                                  &freq_base, &freq_scale, &dfreq, &attn_factor, &n_offs };
                CK(p_cuLaunchKernel(fn, ne1, ne2, 1, 256, 1, 1, 0, nullptr, args, nullptr));
            }
            CK(p_cuMemcpyDtoH(ry.data(), dry, ry.size() * 4));
            unsigned half = n_dims / 2;
            for (unsigned i2 = 0; i2 < ne2; ++i2) {
                float p = (float)pos[i2] * freq_scale;
                for (unsigned i1 = 0; i1 < ne1; ++i1) {
                    size_t base_off = (i2 * ne1 + i1) * ne0;
                    for (unsigned i0 = 0; i0 < half; ++i0) {
                        float theta = p * std::pow(freq_base, -2.0f * (float)i0 / (float)n_dims);
                        float ct = std::cos(theta) * attn_factor;
                        float st = std::sin(theta) * attn_factor;
                        float x0 = rx[base_off + i0];
                        float x1 = rx[base_off + i0 + half];
                        rref[base_off + i0]        = x0 * ct - x1 * st;
                        rref[base_off + i0 + half] = x0 * st + x1 * ct;
                    }
                }
            }
            fails += check_vec("sm11_rope_neox_f32", ry, rref, 1e-4f);
            ++total;
            CK(p_cuMemFree(drx)); CK(p_cuMemFree(dry)); CK(p_cuMemFree(dpos));
        }

        // 21-23. sm11_add_bcast_f32, sm11_mul_bcast_f32, sm11_sub_bcast_f32
        {
            unsigned ne0 = 8, ne1 = 4, ne2 = 2, ne3 = 1;
            unsigned nb0 = 8, nb1 = 1, nb2 = 2, nb3 = 1;
            size_t na = (size_t)ne0 * ne1 * ne2 * ne3;
            size_t nb_el = (size_t)nb0 * nb1 * nb2 * nb3;
            std::vector<float> va(na), vb(nb_el), vy(na), vref(na);
            for (size_t i = 0; i < na; ++i) va[i] = -1.5f + 0.17f * (float)i;
            for (size_t i = 0; i < nb_el; ++i) vb[i] = 0.5f * (float)((int)i - 7);
            CUdeviceptr dva = 0, dvb = 0, dvy = 0;
            CK(p_cuMemAlloc(&dva, na * 4));
            CK(p_cuMemAlloc(&dvb, nb_el * 4));
            CK(p_cuMemAlloc(&dvy, na * 4));
            CK(p_cuMemcpyHtoD(dva, va.data(), na * 4));
            CK(p_cuMemcpyHtoD(dvb, vb.data(), nb_el * 4));
            unsigned gx = (unsigned)((na + 255) / 256);

            const char * bnames[3] = { "sm11_add_bcast_f32", "sm11_mul_bcast_f32", "sm11_sub_bcast_f32" };
            for (int op = 0; op < 3; ++op) {
                CK(p_cuModuleGetFunction(&fn, mod, bnames[op]));
                {
                    void * args[] = { &dvy, &dva, &dvb, &ne0, &ne1, &ne2, &ne3, &nb0, &nb1, &nb2, &nb3 };
                    CK(p_cuLaunchKernel(fn, gx, 1, 1, 256, 1, 1, 0, nullptr, args, nullptr));
                }
                CK(p_cuMemcpyDtoH(vy.data(), dvy, na * 4));
                for (unsigned i2 = 0; i2 < ne2; ++i2)
                    for (unsigned i1 = 0; i1 < ne1; ++i1)
                        for (unsigned i0 = 0; i0 < ne0; ++i0) {
                            size_t ia = (i2 * ne1 + i1) * ne0 + i0;
                            size_t ib = ((i2 % nb2) * nb1 + (i1 % nb1)) * nb0 + (i0 % nb0);
                            vref[ia] = op == 0 ? (va[ia] + vb[ib]) :
                                       op == 1 ? (va[ia] * vb[ib]) :
                                                 (va[ia] - vb[ib]);
                        }
                fails += check_vec(bnames[op], vy, vref, 1e-5f);
                ++total;
            }
            CK(p_cuMemFree(dva)); CK(p_cuMemFree(dvb)); CK(p_cuMemFree(dvy));
        }

        // 24-25. sm11_dequant_q4_K and sm11_mul_mat_q4_K
        {
            const unsigned KQ = 256, MQ = 3, NQ = 2, LDQ = MQ;
            std::vector<uint8_t> wq(MQ * 144);
            const unsigned DQ_N = 2 * KQ;
            std::vector<float> wref(MQ * KQ), wout(DQ_N);
            for (unsigned m = 0; m < MQ; ++m) make_q4_K_block(wq.data() + m * 144, m + 1, wref, m * KQ);

            CUdeviceptr dwq = 0, dwo = 0;
            CK(p_cuMemAlloc(&dwq, wq.size()));
            CK(p_cuMemAlloc(&dwo, DQ_N * 4));
            CK(p_cuMemcpyHtoD(dwq, wq.data(), wq.size()));
            CK(p_cuModuleGetFunction(&fn, mod, "sm11_dequant_q4_K"));
            unsigned nel = DQ_N;
            { void * args[] = { &dwo, &dwq, &nel }; CK(p_cuLaunchKernel(fn, 2, 1, 1, 256, 1, 1, 0, nullptr, args, nullptr)); }
            CK(p_cuMemcpyDtoH(wout.data(), dwo, DQ_N * 4));
            std::vector<float> wref0(wref.begin(), wref.begin() + DQ_N);
            fails += check_vec("sm11_dequant_q4_K", wout, wref0, 1e-4f);
            ++total;

            std::vector<float> xq(NQ * KQ), yq(MQ * NQ), yq_ref(MQ * NQ, 0.0f);
            for (size_t i = 0; i < xq.size(); ++i) xq[i] = std::cos(0.05f * (float)i);
            CUdeviceptr dxq = 0, dyq = 0;
            CK(p_cuMemAlloc(&dxq, xq.size() * 4));
            CK(p_cuMemAlloc(&dyq, yq.size() * 4));
            CK(p_cuMemcpyHtoD(dxq, xq.data(), xq.size() * 4));
            CK(p_cuModuleGetFunction(&fn, mod, "sm11_mul_mat_q4_K"));
            unsigned kq = KQ, mq = MQ, nq = NQ, ldq = LDQ;
            { void * args[] = { &dyq, &dwq, &dxq, &kq, &mq, &nq, &ldq }; CK(p_cuLaunchKernel(fn, MQ, NQ, 1, 128, 1, 1, 0, nullptr, args, nullptr)); }
            CK(p_cuMemcpyDtoH(yq.data(), dyq, yq.size() * 4));
            for (unsigned j = 0; j < NQ; ++j)
                for (unsigned m = 0; m < MQ; ++m) {
                    float acc = 0.0f;
                    for (unsigned t = 0; t < KQ; ++t) acc += wref[m * KQ + t] * xq[j * KQ + t];
                    yq_ref[j * MQ + m] = acc;
                }
            fails += check_vec("sm11_mul_mat_q4_K", yq, yq_ref, 5e-3f);
            ++total;
            CK(p_cuMemFree(dwq)); CK(p_cuMemFree(dwo)); CK(p_cuMemFree(dxq)); CK(p_cuMemFree(dyq));
        }
    }

    // ---- K-Quant PTX kernels (kernels_sm11_kquant.ptx) ----
    {
        // 26. sm11_concat_f32 (a={4,3,1,1}, b={4,2,1,1}, dim=1 => dst={4,5,1,1})
        {
            unsigned ne0 = 4, ne1 = 5, ne2 = 1, ne3 = 1, udim = 1;
            unsigned a0 = 4, a1 = 3, a2 = 1, a3 = 1;
            uint64_t a_nb0 = 4, a_nb1 = 16, a_nb2 = 48, a_nb3 = 48;
            uint64_t b_nb0 = 4, b_nb1 = 16, b_nb2 = 32, b_nb3 = 32;
            unsigned nel = ne0 * ne1;
            std::vector<float> ca(12), cb(8), cy(nel), cref(nel);
            for (int i = 0; i < 12; ++i) ca[i] = (float)(i + 1);
            for (int i = 0; i < 8; ++i)  cb[i] = (float)(100 + i);
            CUdeviceptr dca = 0, dcb = 0, dcy = 0;
            CK(p_cuMemAlloc(&dca, ca.size() * 4));
            CK(p_cuMemAlloc(&dcb, cb.size() * 4));
            CK(p_cuMemAlloc(&dcy, cy.size() * 4));
            CK(p_cuMemcpyHtoD(dca, ca.data(), ca.size() * 4));
            CK(p_cuMemcpyHtoD(dcb, cb.data(), cb.size() * 4));
            CK(p_cuModuleGetFunction(&fn, mod, "sm11_concat_f32"));
            {
                void * args[] = { &dcy, &dca, &dcb, &ne0, &ne1, &ne2, &ne3, &udim,
                                  &a0, &a1, &a2, &a3,
                                  &a_nb0, &a_nb1, &a_nb2, &a_nb3,
                                  &b_nb0, &b_nb1, &b_nb2, &b_nb3, &nel };
                CK(p_cuLaunchKernel(fn, 1, 1, 1, 256, 1, 1, 0, nullptr, args, nullptr));
            }
            CK(p_cuMemcpyDtoH(cy.data(), dcy, cy.size() * 4));
            for (int i = 0; i < 12; ++i) cref[i] = ca[i];
            for (int i = 0; i < 8; ++i)  cref[12 + i] = cb[i];
            fails += check_vec("sm11_concat_f32", cy, cref, 1e-6f);
            ++total;
            CK(p_cuMemFree(dca)); CK(p_cuMemFree(dcb)); CK(p_cuMemFree(dcy));
        }

        // 27. sm11_pad_f32 (src={4,3,1,1}, lp0=1, lp1=1 => dst={7,5,1,1})
        {
            unsigned ne00 = 4, ne01 = 3, ne02 = 1, ne03 = 1;
            unsigned lp0 = 1, lp1 = 1, lp2 = 0, lp3 = 0;
            unsigned ne0 = 7, ne1 = 5, ne2 = 1, ne3 = 1;
            uint64_t nb0 = 4, nb1 = 16, nb2 = 48, nb3 = 48;
            unsigned nel = ne0 * ne1;
            std::vector<float> ps(ne00 * ne01), py(nel), pref(nel, 0.0f);
            for (size_t i = 0; i < ps.size(); ++i) ps[i] = (float)(i + 1);
            CUdeviceptr dps = 0, dpy = 0;
            CK(p_cuMemAlloc(&dps, ps.size() * 4));
            CK(p_cuMemAlloc(&dpy, py.size() * 4));
            CK(p_cuMemcpyHtoD(dps, ps.data(), ps.size() * 4));
            CK(p_cuModuleGetFunction(&fn, mod, "sm11_pad_f32"));
            {
                void * args[] = { &dpy, &dps, &ne0, &ne1, &ne2, &ne3,
                                  &ne00, &ne01, &ne02, &ne03,
                                  &lp0, &lp1, &lp2, &lp3,
                                  &nb0, &nb1, &nb2, &nb3, &nel };
                CK(p_cuLaunchKernel(fn, 1, 1, 1, 256, 1, 1, 0, nullptr, args, nullptr));
            }
            CK(p_cuMemcpyDtoH(py.data(), dpy, py.size() * 4));
            for (unsigned i1 = 0; i1 < ne01; ++i1)
                for (unsigned i0 = 0; i0 < ne00; ++i0)
                    pref[(i1 + lp1) * ne0 + (i0 + lp0)] = ps[i1 * ne00 + i0];
            fails += check_vec("sm11_pad_f32", py, pref, 1e-6f);
            ++total;
            CK(p_cuMemFree(dps)); CK(p_cuMemFree(dpy));
        }

        // 28-31. sm11_dequant_q5_K, sm11_mul_mat_q5_K, sm11_dequant_q6_K, sm11_mul_mat_q6_K
        {
            const unsigned KQ = 256, MQ = 3, NQ = 2, LDQ = MQ;
            std::vector<float> xq(NQ * KQ);
            for (size_t i = 0; i < xq.size(); ++i) xq[i] = std::cos(0.05f * (float)i);
            CUdeviceptr dxq = 0, dyq = 0, dwo = 0;
            CK(p_cuMemAlloc(&dxq, xq.size() * 4));
            CK(p_cuMemAlloc(&dyq, MQ * NQ * 4));
            const unsigned DQ_N = 2 * KQ;
            CK(p_cuMemAlloc(&dwo, DQ_N * 4));
            CK(p_cuMemcpyHtoD(dxq, xq.data(), xq.size() * 4));

            // Q5_K
            {
                std::vector<uint8_t> wq(MQ * 176);
                std::vector<float> wref(MQ * KQ), wout(DQ_N), yq(MQ * NQ), yq_ref(MQ * NQ, 0.0f);
                for (unsigned m = 0; m < MQ; ++m) make_q5_K_block(wq.data() + m * 176, m + 1, wref, m * KQ);
                CUdeviceptr dwq = 0;
                CK(p_cuMemAlloc(&dwq, wq.size()));
                CK(p_cuMemcpyHtoD(dwq, wq.data(), wq.size()));
                unsigned nel = DQ_N;
                CK(p_cuModuleGetFunction(&fn, mod, "sm11_dequant_q5_K"));
                { void * args[] = { &dwo, &dwq, &nel }; CK(p_cuLaunchKernel(fn, 2, 1, 1, 256, 1, 1, 0, nullptr, args, nullptr)); }
                CK(p_cuMemcpyDtoH(wout.data(), dwo, DQ_N * 4));
                std::vector<float> wref0(wref.begin(), wref.begin() + DQ_N);
                fails += check_vec("sm11_dequant_q5_K", wout, wref0, 1e-4f);
                ++total;

                CK(p_cuModuleGetFunction(&fn, mod, "sm11_mul_mat_q5_K"));
                unsigned kq = KQ, mq = MQ, nq = NQ, ldq = LDQ;
                { void * args[] = { &dyq, &dwq, &dxq, &kq, &mq, &nq, &ldq }; CK(p_cuLaunchKernel(fn, MQ, NQ, 1, 128, 1, 1, 0, nullptr, args, nullptr)); }
                CK(p_cuMemcpyDtoH(yq.data(), dyq, yq.size() * 4));
                for (unsigned j = 0; j < NQ; ++j)
                    for (unsigned m = 0; m < MQ; ++m) {
                        float acc = 0.0f;
                        for (unsigned t = 0; t < KQ; ++t) acc += wref[m * KQ + t] * xq[j * KQ + t];
                        yq_ref[j * MQ + m] = acc;
                    }
                fails += check_vec("sm11_mul_mat_q5_K", yq, yq_ref, 5e-3f);
                ++total;
                CK(p_cuMemFree(dwq));
            }

            // Q6_K
            {
                std::vector<uint8_t> wq(MQ * 210);
                std::vector<float> wref(MQ * KQ), wout(DQ_N), yq(MQ * NQ), yq_ref(MQ * NQ, 0.0f);
                for (unsigned m = 0; m < MQ; ++m) make_q6_K_block(wq.data() + m * 210, m + 1, wref, m * KQ);
                CUdeviceptr dwq = 0;
                CK(p_cuMemAlloc(&dwq, wq.size()));
                CK(p_cuMemcpyHtoD(dwq, wq.data(), wq.size()));
                unsigned nel = DQ_N;
                CK(p_cuModuleGetFunction(&fn, mod, "sm11_dequant_q6_K"));
                { void * args[] = { &dwo, &dwq, &nel }; CK(p_cuLaunchKernel(fn, 2, 1, 1, 256, 1, 1, 0, nullptr, args, nullptr)); }
                CK(p_cuMemcpyDtoH(wout.data(), dwo, DQ_N * 4));
                std::vector<float> wref0(wref.begin(), wref.begin() + DQ_N);
                fails += check_vec("sm11_dequant_q6_K", wout, wref0, 1e-4f);
                ++total;

                CK(p_cuModuleGetFunction(&fn, mod, "sm11_mul_mat_q6_K"));
                unsigned kq = KQ, mq = MQ, nq = NQ, ldq = LDQ;
                { void * args[] = { &dyq, &dwq, &dxq, &kq, &mq, &nq, &ldq }; CK(p_cuLaunchKernel(fn, MQ, NQ, 1, 128, 1, 1, 0, nullptr, args, nullptr)); }
                CK(p_cuMemcpyDtoH(yq.data(), dyq, yq.size() * 4));
                for (unsigned j = 0; j < NQ; ++j)
                    for (unsigned m = 0; m < MQ; ++m) {
                        float acc = 0.0f;
                        for (unsigned t = 0; t < KQ; ++t) acc += wref[m * KQ + t] * xq[j * KQ + t];
                        yq_ref[j * MQ + m] = acc;
                    }
                fails += check_vec("sm11_mul_mat_q6_K", yq, yq_ref, 5e-3f);
                ++total;
                CK(p_cuMemFree(dwq));
            }
            CK(p_cuMemFree(dxq)); CK(p_cuMemFree(dyq)); CK(p_cuMemFree(dwo));
        }
    }

    CK(p_cuMemFree(da));
    CK(p_cuMemFree(db));
    CK(p_cuMemFree(dout));
    const int expected_checks = 32;
    if (g_checks_run != expected_checks || total != expected_checks) {
        fprintf(stderr, "FAIL expected %d checks, but ran %d (recorded %d)\n", expected_checks, g_checks_run, total);
        ++fails;
    }
    printf("\nSUMMARY: %d/%d PASS, %d FAIL\n", g_checks_passed, expected_checks, fails);
    return fails ? 1 : 0;
}
