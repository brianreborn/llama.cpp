// Native FreeBSD live test for all 16 sm_11 PTX primitives via libc6-shim / nv-sglrun.
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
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
    float m = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) {
        float d = std::fabs(a[i] - b[i]);
        if (d > m) m = d;
    }
    return m;
}

static int check_vec(const char * name, const std::vector<float> & got, const std::vector<float> & ref, float tol) {
    float e = max_err(got, ref);
    bool ok = (e <= tol);
    printf("  [%s] %-20s max_err=%.6g (tol=%.6g)\n", ok ? "PASS" : "FAIL", name, e, tol);
    return ok ? 0 : 1;
}

int main(int argc, char ** argv) {
    const char * ptx_path = argc > 1 ? argv[1] : "/usr/home/green/repos/llama.cpp/ggml/src/ggml-sm11/kernels_sm11.ptx";
    const char * lib_name = getenv("SM11_LIBCUDA");
    void * h = dlopen(lib_name ? lib_name : "libcuda.so.1", RTLD_LAZY);
    if (!h) h = dlopen("libcuda.so", RTLD_LAZY);
    if (!h) {
        fprintf(stderr, "dlopen libcuda.so.1 failed: %s\n", dlerror());
        return 1;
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

    CK(p_cuInit(0));
    int ndev = 0; CK(p_cuDeviceGetCount(&ndev));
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

    FILE * f = fopen(ptx_path, "rb");
    if (!f) { fprintf(stderr, "cannot open %s\n", ptx_path); return 1; }
    fseek(f, 0, SEEK_END); long sz = ftell(f); fseek(f, 0, SEEK_SET);
    std::vector<char> ptx(sz + 1, 0);
    if (fread(ptx.data(), 1, sz, f) != (size_t)sz) { fclose(f); return 1; }
    fclose(f);

    CUmodule mod = nullptr;
    CK(p_cuModuleLoadDataEx(&mod, ptx.data(), 0, nullptr, nullptr));
    printf("Loaded PTX module %s (%ld bytes)\n", ptx_path, sz);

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

    CK(p_cuMemFree(da));
    CK(p_cuMemFree(db));
    CK(p_cuMemFree(dout));
    printf("\nSUMMARY: %d/16 PASS, %d FAIL\n", 16 - fails, fails);
    return fails ? 1 : 0;
}
