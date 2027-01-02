#include "ggml.h"
#include "sm11_host.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

static int g_passed = 0;
static int g_failed = 0;

static void check_bool(const char * name, bool cond) {
    if (cond) {
        ++g_passed;
    } else {
        fprintf(stderr, "FAIL: %s\n", name);
        ++g_failed;
    }
}

static void check_vec(const char * name, const float * got, const float * ref, size_t n, float tol) {
    float max_err = 0.0f;
    size_t max_idx = 0;
    for (size_t i = 0; i < n; ++i) {
        float err = std::fabs(got[i] - ref[i]);
        if (err > max_err || std::isnan(err)) {
            max_err = err;
            max_idx = i;
        }
    }
    if (max_err <= tol && !std::isnan(max_err)) {
        ++g_passed;
    } else {
        fprintf(stderr, "FAIL: %s max_err=%g at idx=%zu (got=%g ref=%g tol=%g)\n",
                name, max_err, max_idx, got[max_idx], ref[max_idx], tol);
        ++g_failed;
    }
}

// Helper to make a non-contiguous tensor descriptor by inflating nb[1]
static ggml_tensor make_noncontig_copy(const ggml_tensor * t) {
    ggml_tensor nc = *t;
    if (nc.ne[1] > 1) {
        nc.nb[1] += sizeof(float);
    } else {
        nc.nb[0] += sizeof(float);
        nc.nb[1] = nc.nb[0] * nc.ne[0];
    }
    nc.nb[2] = nc.nb[1] * nc.ne[1];
    nc.nb[3] = nc.nb[2] * nc.ne[2];
    return nc;
}

static void test_supports_op_guards() {
    ggml_init_params params = { 16 * 1024 * 1024, nullptr, true };
    ggml_context * ctx = ggml_init(params);
    check_bool("supports_op: ctx init", ctx != nullptr);

    // Null op
    check_bool("supports_op: null op rejected", !sm11_supports_op_layout(nullptr));

    // ADD / MUL / SUB
    {
        ggml_tensor * a = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 8, 4);
        ggml_tensor * b = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 8, 1);
        ggml_tensor * add = ggml_add(ctx, a, b);
        ggml_tensor * mul = ggml_mul(ctx, a, b);
        ggml_tensor * sub = ggml_sub(ctx, a, b);
        check_bool("supports_op: ADD contiguous valid", sm11_supports_op_layout(add));
        check_bool("supports_op: MUL contiguous valid", sm11_supports_op_layout(mul));
        check_bool("supports_op: SUB contiguous valid", sm11_supports_op_layout(sub));

        ggml_tensor add_nc_dst = make_noncontig_copy(add);
        check_bool("supports_op: ADD non-contig dst rejected", !sm11_supports_op_layout(&add_nc_dst));

        ggml_tensor a_nc = make_noncontig_copy(a);
        ggml_tensor add_nc_s0 = *add;
        add_nc_s0.src[0] = &a_nc;
        check_bool("supports_op: ADD non-contig src0 rejected", !sm11_supports_op_layout(&add_nc_s0));

        ggml_tensor b_nc = make_noncontig_copy(b);
        ggml_tensor add_nc_s1 = *add;
        add_nc_s1.src[1] = &b_nc;
        check_bool("supports_op: ADD non-contig src1 rejected", !sm11_supports_op_layout(&add_nc_s1));

        ggml_tensor add_null_s1 = *add;
        add_null_s1.src[1] = nullptr;
        check_bool("supports_op: ADD null src1 rejected", !sm11_supports_op_layout(&add_null_s1));

        ggml_tensor mul_null_s0 = *mul;
        mul_null_s0.src[0] = nullptr;
        check_bool("supports_op: MUL null src0 rejected", !sm11_supports_op_layout(&mul_null_s0));
    }

    // SCALE / CLAMP
    {
        ggml_tensor * a = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 8, 4);
        ggml_tensor * sc = ggml_scale_bias(ctx, a, 2.0f, 1.0f);
        ggml_tensor * cl = ggml_clamp(ctx, a, -1.0f, 1.0f);
        check_bool("supports_op: SCALE valid", sm11_supports_op_layout(sc));
        check_bool("supports_op: CLAMP valid", sm11_supports_op_layout(cl));

        ggml_tensor sc_nc = make_noncontig_copy(sc);
        check_bool("supports_op: SCALE non-contig dst rejected", !sm11_supports_op_layout(&sc_nc));

        ggml_tensor sc_null = *sc;
        sc_null.src[0] = nullptr;
        check_bool("supports_op: SCALE null src0 rejected", !sm11_supports_op_layout(&sc_null));
    }

    // UNARY
    {
        ggml_tensor * a = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 8, 4);
        ggml_tensor * sig = ggml_sigmoid(ctx, a);
        check_bool("supports_op: UNARY SIGMOID valid", sm11_supports_op_layout(sig));

        ggml_tensor sig_nc = make_noncontig_copy(sig);
        check_bool("supports_op: UNARY non-contig dst rejected", !sm11_supports_op_layout(&sig_nc));

        ggml_tensor sig_null = *sig;
        sig_null.src[0] = nullptr;
        check_bool("supports_op: UNARY null src0 rejected", !sm11_supports_op_layout(&sig_null));
    }

    // RMS_NORM / NORM
    {
        ggml_tensor * a = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 16, 4);
        ggml_tensor * rn = ggml_rms_norm(ctx, a, 1e-5f);
        ggml_tensor * nm = ggml_norm(ctx, a, 1e-5f);
        check_bool("supports_op: RMS_NORM valid", sm11_supports_op_layout(rn));
        check_bool("supports_op: NORM valid", sm11_supports_op_layout(nm));

        ggml_tensor rn_nc = make_noncontig_copy(rn);
        check_bool("supports_op: RMS_NORM non-contig dst rejected", !sm11_supports_op_layout(&rn_nc));

        ggml_tensor nm_null = *nm;
        nm_null.src[0] = nullptr;
        check_bool("supports_op: NORM null src0 rejected", !sm11_supports_op_layout(&nm_null));
    }

    // SSM_CONV
    {
        ggml_tensor * sx = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 6, 8, 2);
        ggml_tensor * c  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 4, 8);
        ggml_tensor * sc = ggml_ssm_conv(ctx, sx, c);
        check_bool("supports_op: SSM_CONV contiguous valid", sm11_supports_op_layout(sc));

        ggml_tensor sc_nc_dst = make_noncontig_copy(sc);
        check_bool("supports_op: SSM_CONV non-contig dst rejected", !sm11_supports_op_layout(&sc_nc_dst));

        ggml_tensor sx_nc = make_noncontig_copy(sx);
        ggml_tensor sc_nc_s0 = *sc;
        sc_nc_s0.src[0] = &sx_nc;
        check_bool("supports_op: SSM_CONV non-contig src0 rejected", !sm11_supports_op_layout(&sc_nc_s0));

        ggml_tensor c_nc = make_noncontig_copy(c);
        ggml_tensor sc_nc_s1 = *sc;
        sc_nc_s1.src[1] = &c_nc;
        check_bool("supports_op: SSM_CONV non-contig src1 rejected", !sm11_supports_op_layout(&sc_nc_s1));

        ggml_tensor sc_null_s0 = *sc;
        sc_null_s0.src[0] = nullptr;
        check_bool("supports_op: SSM_CONV null src0 rejected", !sm11_supports_op_layout(&sc_null_s0));

        ggml_tensor sc_null_s1 = *sc;
        sc_null_s1.src[1] = nullptr;
        check_bool("supports_op: SSM_CONV null src1 rejected", !sm11_supports_op_layout(&sc_null_s1));
    }

    // GET_ROWS
    {
        ggml_tensor * w = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 16, 8);
        ggml_tensor * idx = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 4);
        ggml_tensor * gr = ggml_get_rows(ctx, w, idx);
        check_bool("supports_op: GET_ROWS F32 valid", sm11_supports_op_layout(gr));

        ggml_tensor gr_nc_dst = make_noncontig_copy(gr);
        check_bool("supports_op: GET_ROWS non-contig dst rejected", !sm11_supports_op_layout(&gr_nc_dst));

        ggml_tensor gr_null_s0 = *gr;
        gr_null_s0.src[0] = nullptr;
        check_bool("supports_op: GET_ROWS null src0 rejected", !sm11_supports_op_layout(&gr_null_s0));

        ggml_tensor * wq = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_K, 256, 8);
        ggml_tensor * grq = ggml_get_rows(ctx, wq, idx);
        check_bool("supports_op: GET_ROWS Q4_K valid", sm11_supports_op_layout(grq));
    }

    // ROPE
    {
        ggml_tensor * x = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 32, 4, 2);
        ggml_tensor * pos = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 2);
        ggml_tensor * rp = ggml_rope_ext(ctx, x, pos, nullptr, 32, GGML_ROPE_TYPE_NEOX, 0,
                                         10000.0f, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
        check_bool("supports_op: ROPE NEOX valid", sm11_supports_op_layout(rp));

        ggml_tensor rp_nc_dst = make_noncontig_copy(rp);
        check_bool("supports_op: ROPE non-contig dst rejected", !sm11_supports_op_layout(&rp_nc_dst));

        ggml_tensor rp_null_s0 = *rp;
        rp_null_s0.src[0] = nullptr;
        check_bool("supports_op: ROPE null src0 rejected", !sm11_supports_op_layout(&rp_null_s0));

        ggml_tensor * rp_yarn = ggml_rope_ext(ctx, x, pos, nullptr, 32, GGML_ROPE_TYPE_NEOX, 0,
                                              10000.0f, 1.0f, 1.0f, 1.0f, 0.0f, 0.0f);
        check_bool("supports_op: ROPE YaRN ext_factor!=0 rejected", !sm11_supports_op_layout(rp_yarn));
    }

    // CONCAT / PAD / SOFT_MAX
    {
        ggml_tensor * a = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 4, 3);
        ggml_tensor * b = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 4, 2);
        ggml_tensor * cat = ggml_concat(ctx, a, b, 1);
        check_bool("supports_op: CONCAT valid", sm11_supports_op_layout(cat));
        ggml_tensor cat_nc = make_noncontig_copy(cat);
        check_bool("supports_op: CONCAT non-contig dst rejected", !sm11_supports_op_layout(&cat_nc));

        ggml_tensor * pad = ggml_pad(ctx, a, 2, 1, 0, 0);
        check_bool("supports_op: PAD valid", sm11_supports_op_layout(pad));
        ggml_tensor pad_nc = make_noncontig_copy(pad);
        check_bool("supports_op: PAD non-contig dst rejected", !sm11_supports_op_layout(&pad_nc));
        ggml_tensor pad_null = *pad;
        pad_null.src[0] = nullptr;
        check_bool("supports_op: PAD null src0 rejected", !sm11_supports_op_layout(&pad_null));

        ggml_tensor * sm = ggml_soft_max(ctx, a);
        check_bool("supports_op: SOFT_MAX valid", sm11_supports_op_layout(sm));
        ggml_tensor sm_null = *sm;
        sm_null.src[0] = nullptr;
        check_bool("supports_op: SOFT_MAX null src0 rejected", !sm11_supports_op_layout(&sm_null));
    }

    // REPEAT
    {
        ggml_tensor * a = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 4, 2);
        ggml_tensor * shape = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 4, 6);
        ggml_tensor * rp = ggml_repeat(ctx, a, shape);
        check_bool("supports_op: REPEAT contiguous valid", sm11_supports_op_layout(rp));
        ggml_tensor rp_src_nc = make_noncontig_copy(a);
        ggml_tensor rp_bad_src = *rp;
        rp_bad_src.src[0] = &rp_src_nc;
        check_bool("supports_op: REPEAT non-contig src0 rejected", !sm11_supports_op_layout(&rp_bad_src));
        ggml_tensor rp_bad_dst = make_noncontig_copy(rp);
        check_bool("supports_op: REPEAT non-contig dst rejected", !sm11_supports_op_layout(&rp_bad_dst));
        ggml_tensor rp_null = *rp;
        rp_null.src[0] = nullptr;
        check_bool("supports_op: REPEAT null src0 rejected", !sm11_supports_op_layout(&rp_null));
    }

    // Type-converting CPY
    {
        const ggml_type pairs[3][2] = {
            { GGML_TYPE_I32, GGML_TYPE_F32 },
            { GGML_TYPE_F16, GGML_TYPE_F32 },
            { GGML_TYPE_F32, GGML_TYPE_F16 },
        };
        for (const auto & p : pairs) {
            ggml_tensor * a = ggml_new_tensor_2d(ctx, p[0], 4, 3);
            ggml_tensor * dst = ggml_new_tensor_2d(ctx, p[1], 4, 3);
            ggml_tensor * cp = ggml_cpy(ctx, a, dst);
            char label[128];
            auto check = [&](const char * what, bool cond) {
                snprintf(label, sizeof(label), "supports_op: CPY %s->%s %s",
                         ggml_type_name(p[0]), ggml_type_name(p[1]), what);
                check_bool(label, cond);
            };
            check("contiguous valid", sm11_supports_op_layout(cp));
            ggml_tensor src_nc = make_noncontig_copy(a);
            ggml_tensor bad_src = *cp;
            bad_src.src[0] = &src_nc;
            check("non-contig src rejected", !sm11_supports_op_layout(&bad_src));
            ggml_tensor bad_dst = make_noncontig_copy(cp);
            check("non-contig dst rejected", !sm11_supports_op_layout(&bad_dst));
            ggml_tensor null_src = *cp;
            null_src.src[0] = nullptr;
            check("null src rejected", !sm11_supports_op_layout(&null_src));
        }
        // F32 -> F32 copies still support strided tensors.
        ggml_tensor * a = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 4, 3);
        ggml_tensor * dst = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 3, 4);
        ggml_tensor * cp = ggml_cpy(ctx, ggml_transpose(ctx, a), dst);
        check_bool("supports_op: CPY F32->F32 strided src valid", sm11_supports_op_layout(cp));
    }

    // Gating for multidimensional GET_ROWS
    {
        ggml_tensor * w = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 5, 4, 2, 2);
        ggml_tensor * i2 = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 3, 2);
        ggml_tensor * w3 = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 5, 4, 2);
        ggml_tensor * i3 = ggml_new_tensor_3d(ctx, GGML_TYPE_I32, 3, 2, 2);
        check_bool("supports_op: GET_ROWS 2D indices valid", sm11_supports_op_layout(ggml_get_rows(ctx, w3, i2)));
        check_bool("supports_op: GET_ROWS 3D indices valid", sm11_supports_op_layout(ggml_get_rows(ctx, w, i3)));
    }

    ggml_free(ctx);
}

static void test_host_ops() {
    ggml_init_params params = { 32 * 1024 * 1024, nullptr, false };
    ggml_context * ctx = ggml_init(params);
    check_bool("host_ops: ctx init", ctx != nullptr);

    // 1. SSM_CONV: nc=4, nr=8, n_t=3, n_s=2 => sx shape {nc - 1 + n_t, nr, n_s} = {6, 8, 2}, c shape {4, 8}
    {
        const int nc = 4, nr = 8, n_t = 3, n_s = 2;
        const int ncs = nc - 1 + n_t;
        ggml_tensor * sx = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, ncs, nr, n_s);
        ggml_tensor * c  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, nc, nr);
        ggml_tensor * y  = ggml_ssm_conv(ctx, sx, c);

        float * sxd = (float *) sx->data;
        float * cd  = (float *) c->data;
        for (int i = 0; i < ncs * nr * n_s; ++i) sxd[i] = 0.1f * (float) ((i * 7) % 19 - 9);
        for (int i = 0; i < nc * nr; ++i) cd[i] = 0.05f * (float) ((i * 5) % 13 - 6);

        bool ok = sm11_host_fallback(y, false, false, false, nullptr, nullptr);
        check_bool("host SSM_CONV returns true", ok);

        std::vector<float> ref((size_t) (nr * n_t * n_s), 0.0f);
        for (int i3 = 0; i3 < n_s; ++i3) {
            for (int i2 = 0; i2 < n_t; ++i2) {
                for (int i1 = 0; i1 < nr; ++i1) {
                    float sum = 0.0f;
                    for (int i0 = 0; i0 < nc; ++i0) {
                        sum += sxd[(i3 * nr + i1) * ncs + i2 + i0] * cd[i1 * nc + i0];
                    }
                    ref[(size_t) ((i3 * n_t + i2) * nr + i1)] = sum;
                }
            }
        }
        check_vec("host SSM_CONV numerical", (const float *) y->data, ref.data(), ref.size(), 1e-5f);
    }

    // 2. Broadcast ADD / MUL / SUB (src0 {8, 4}, src1 {8, 1})
    {
        ggml_tensor * a = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 8, 4);
        ggml_tensor * b = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 8, 1);
        float * ad = (float *) a->data;
        float * bd = (float *) b->data;
        for (int i = 0; i < 32; ++i) ad[i] = -1.5f + 0.25f * i;
        for (int i = 0; i < 8; ++i) bd[i] = 0.5f * (i - 3);

        ggml_tensor * add = ggml_add(ctx, a, b);
        ggml_tensor * mul = ggml_mul(ctx, a, b);
        ggml_tensor * sub = ggml_sub(ctx, a, b);
        check_bool("host ADD bcast returns true", sm11_host_fallback(add, false, false, false, nullptr, nullptr));
        check_bool("host MUL bcast returns true", sm11_host_fallback(mul, false, false, false, nullptr, nullptr));
        check_bool("host SUB bcast returns true", sm11_host_fallback(sub, false, false, false, nullptr, nullptr));

        std::vector<float> r_add(32), r_mul(32), r_sub(32);
        for (int i1 = 0; i1 < 4; ++i1) {
            for (int i0 = 0; i0 < 8; ++i0) {
                r_add[i1 * 8 + i0] = ad[i1 * 8 + i0] + bd[i0];
                r_mul[i1 * 8 + i0] = ad[i1 * 8 + i0] * bd[i0];
                r_sub[i1 * 8 + i0] = ad[i1 * 8 + i0] - bd[i0];
            }
        }
        check_vec("host ADD bcast numerical", (const float *) add->data, r_add.data(), 32, 1e-5f);
        check_vec("host MUL bcast numerical", (const float *) mul->data, r_mul.data(), 32, 1e-5f);
        check_vec("host SUB bcast numerical", (const float *) sub->data, r_sub.data(), 32, 1e-5f);
    }

    // 3. SCALE with bias (scale=2.5, bias=-1.25)
    {
        ggml_tensor * a = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 16);
        float * ad = (float *) a->data;
        std::vector<float> ref(16);
        for (int i = 0; i < 16; ++i) {
            ad[i] = -3.0f + 0.4f * i;
            ref[i] = ad[i] * 2.5f - 1.25f;
        }
        ggml_tensor * sc = ggml_scale_bias(ctx, a, 2.5f, -1.25f);
        check_bool("host SCALE+bias returns true", sm11_host_fallback(sc, false, false, false, nullptr, nullptr));
        check_vec("host SCALE+bias numerical", (const float *) sc->data, ref.data(), 16, 1e-5f);
    }

    for (auto type : { GGML_TYPE_F32, GGML_TYPE_F16 }) {
        auto * a = ggml_new_tensor_1d(ctx, type, 16);
        auto * fill = ggml_fill_inplace(ctx, a, -1.5f);
        check_bool("host FILL", sm11_host_fallback(fill, false, false, false, nullptr, nullptr));
        check_bool("host FILL value", type == GGML_TYPE_F32 ? static_cast<float *>(a->data)[15] == -1.5f : static_cast<ggml_fp16_t *>(a->data)[15] == ggml_fp32_to_fp16(-1.5f));
        check_bool("reject device FILL", !sm11_host_fallback(fill, true, false, false, nullptr, nullptr));
    }

    // 4. SIGMOID
    {
        ggml_tensor * a = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 16);
        float * ad = (float *) a->data;
        std::vector<float> ref(16);
        for (int i = 0; i < 16; ++i) {
            ad[i] = -4.0f + 0.5f * i;
            ref[i] = 1.0f / (1.0f + std::exp(-ad[i]));
        }
        ggml_tensor * sig = ggml_sigmoid(ctx, a);
        check_bool("host SIGMOID returns true", sm11_host_fallback(sig, false, false, false, nullptr, nullptr));
        check_vec("host SIGMOID numerical", (const float *) sig->data, ref.data(), 16, 1e-5f);

        ggml_tensor * soft = ggml_softplus(ctx, a);
        check_bool("supports_op: SOFTPLUS", sm11_supports_op_layout(soft));
        for (int i = 0; i < 16; ++i) {
            ad[i] = (i - 8) * 16.0f;
            ref[i] = (float) std::log1p(std::exp((double) ad[i]));
        }
        check_bool("host SOFTPLUS", sm11_host_fallback(soft, false, false, false, nullptr, nullptr));
        check_vec("host SOFTPLUS numerical", (const float *) soft->data, ref.data(), 16, 1e-5f);
    }

    // 5. Strided CONT / CPY (layout/stride math via gather_f32 & scatter_f32)
    {
        ggml_tensor * a = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 4, 3);
        float * ad = (float *) a->data;
        for (int i = 0; i < 12; ++i) ad[i] = (float) (i + 1);
        ggml_tensor * at = ggml_transpose(ctx, a); // shape {3, 4}, non-contiguous
        ggml_tensor * cont = ggml_cont(ctx, at);
        check_bool("host CONT transposed returns true", sm11_host_fallback(cont, false, false, false, nullptr, nullptr));
        std::vector<float> ref(12);
        for (int r = 0; r < 4; ++r)
            for (int c = 0; c < 3; ++c)
                ref[r * 3 + c] = ad[c * 4 + r];
        check_vec("host CONT transposed numerical", (const float *) cont->data, ref.data(), 12, 1e-5f);
    }

    // 6. GET_ROWS valid F32 gather + out-of-bounds rejection (SM11-R023)
    {
        const int nc = 5, nr = 6;
        ggml_tensor * w = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, nc, nr);
        float * wd = (float *) w->data;
        for (int r = 0; r < nr; ++r)
            for (int c = 0; c < nc; ++c)
                wd[r * nc + c] = 10.0f * r + (float) c;

        ggml_tensor * idx = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 4);
        int32_t * id = (int32_t *) idx->data;
        id[0] = 3; id[1] = 0; id[2] = 5; id[3] = 2;

        ggml_tensor * gr = ggml_get_rows(ctx, w, idx);
        check_bool("host GET_ROWS valid returns true", sm11_host_fallback(gr, false, false, false, nullptr, nullptr));
        std::vector<float> ref(4 * nc);
        for (int i = 0; i < 4; ++i)
            for (int c = 0; c < nc; ++c)
                ref[i * nc + c] = wd[id[i] * nc + c];
        check_vec("host GET_ROWS numerical", (const float *) gr->data, ref.data(), ref.size(), 1e-5f);

        // Out-of-bounds negative & >= nr
        id[2] = -1;
        check_bool("host GET_ROWS oob(-1) returns false", !sm11_host_fallback(gr, false, false, false, nullptr, nullptr));
        id[2] = nr;
        check_bool("host GET_ROWS oob(nr) returns false", !sm11_host_fallback(gr, false, false, false, nullptr, nullptr));
    }

    // 6b. GET_ROWS with 2D and 3D indices, selecting a distinct source slice per index group
    for (int dims = 2; dims <= 3; ++dims) {
        const int nc = 5, nr = 4, ni = 3, n2 = 2, n3 = dims == 3 ? 2 : 1;
        ggml_tensor * w = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, nc, nr, n2, n3);
        ggml_tensor * idx = dims == 2 ? ggml_new_tensor_2d(ctx, GGML_TYPE_I32, ni, n2)
                                      : ggml_new_tensor_3d(ctx, GGML_TYPE_I32, ni, n2, n3);
        float * wd = (float *) w->data;
        int32_t * id = (int32_t *) idx->data;
        for (int i3 = 0; i3 < n3; ++i3)
            for (int i2 = 0; i2 < n2; ++i2)
                for (int r = 0; r < nr; ++r)
                    for (int c = 0; c < nc; ++c)
                        wd[((i3 * n2 + i2) * nr + r) * nc + c] = (float) (1000 * i3 + 100 * i2 + 10 * r + c);
        std::vector<float> ref;
        for (int i3 = 0; i3 < n3; ++i3)
            for (int i2 = 0; i2 < n2; ++i2)
                for (int i = 0; i < ni; ++i) {
                    const int r = (i * 3 + i2 + 2 * i3 + 1) % nr;
                    id[(i3 * n2 + i2) * ni + i] = r;
                    for (int c = 0; c < nc; ++c)
                        ref.push_back((float) (1000 * i3 + 100 * i2 + 10 * r + c));
                }
        ggml_tensor * gr = ggml_get_rows(ctx, w, idx);
        check_bool(dims == 2 ? "host GET_ROWS 2D indices returns true" : "host GET_ROWS 3D indices returns true",
                   sm11_host_fallback(gr, false, false, false, nullptr, nullptr));
        check_vec(dims == 2 ? "host GET_ROWS 2D indices numerical" : "host GET_ROWS 3D indices numerical",
                  (const float *) gr->data, ref.data(), ref.size(), 1e-5f);
        // An invalid index in the last slice must also be rejected.
        const int last = ni * n2 * n3 - 1;
        id[last] = -1;
        check_bool(dims == 2 ? "host GET_ROWS 2D oob(-1) returns false" : "host GET_ROWS 3D oob(-1) returns false",
                   !sm11_host_fallback(gr, false, false, false, nullptr, nullptr));
        id[last] = nr;
        check_bool(dims == 2 ? "host GET_ROWS 2D oob(nr) returns false" : "host GET_ROWS 3D oob(nr) returns false",
                   !sm11_host_fallback(gr, false, false, false, nullptr, nullptr));
    }

    // 7. SET_ROWS valid F32 scatter + out-of-bounds rejection
    {
        const int nc = 5, dst_rows = 6, n_set = 3;
        ggml_tensor * dst = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, nc, dst_rows);
        memset(dst->data, 0, ggml_nbytes(dst));
        ggml_tensor * src = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, nc, n_set);
        float * sd = (float *) src->data;
        for (int r = 0; r < n_set; ++r)
            for (int c = 0; c < nc; ++c)
                sd[r * nc + c] = 100.0f * (r + 1) + (float) c;

        ggml_tensor * idx = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, n_set);
        int64_t * id = (int64_t *) idx->data;
        id[0] = 4; id[1] = 1; id[2] = 0;

        ggml_tensor * sr = ggml_set_rows(ctx, dst, src, idx);
        check_bool("host SET_ROWS valid returns true", sm11_host_fallback(sr, false, false, false, nullptr, nullptr));
        std::vector<float> ref(dst_rows * nc, 0.0f);
        for (int r = 0; r < n_set; ++r)
            for (int c = 0; c < nc; ++c)
                ref[id[r] * nc + c] = sd[r * nc + c];
        check_vec("host SET_ROWS numerical", (const float *) dst->data, ref.data(), ref.size(), 1e-5f);

        id[1] = -1;
        check_bool("host SET_ROWS oob(-1) returns false", !sm11_host_fallback(sr, false, false, false, nullptr, nullptr));
        id[1] = dst_rows;
        check_bool("host SET_ROWS oob(dst_rows) returns false", !sm11_host_fallback(sr, false, false, false, nullptr, nullptr));
    }

    ggml_free(ctx);
}

static void test_kquant_dequant_and_mulmat() {
    const int64_t n = 512; // 2 super-blocks of 256
    std::vector<float> src(n);
    for (int64_t i = 0; i < n; ++i) {
        src[i] = std::sin(0.13f * (float) i) * 2.5f + std::cos(0.07f * (float) i) * 0.7f;
    }

    struct {
        ggml_type type;
        const char * name;
        void (*fn)(const void *, float *, int64_t);
    } cases[] = {
        { GGML_TYPE_Q4_K, "Q4_K", sm11_dequant_q4_K_host },
        { GGML_TYPE_Q5_K, "Q5_K", sm11_dequant_q5_K_host },
        { GGML_TYPE_Q6_K, "Q6_K", sm11_dequant_q6_K_host },
    };

    for (const auto & tc : cases) {
        const size_t qbytes = ggml_row_size(tc.type, n);
        std::vector<uint8_t> qbuf(qbytes);
        ggml_quantize_chunk(tc.type, src.data(), qbuf.data(), 0, 1, n, nullptr);

        std::vector<float> got(n), ref(n);
        tc.fn(qbuf.data(), got.data(), n);
        ggml_get_type_traits(tc.type)->to_float(qbuf.data(), ref.data(), n);

        char label[64];
        snprintf(label, sizeof(label), "dequant %s host vs ggml", tc.name);
        check_vec(label, got.data(), ref.data(), (size_t) n, 1e-4f);
    }

    // Also test host MUL_MAT fallback for Q4_K (k=256, m=3, n=2)
    ggml_init_params params = { 8 * 1024 * 1024, nullptr, false };
    ggml_context * ctx = ggml_init(params);
    const int64_t k = 256, m = 3, nb = 2;
    ggml_tensor * w = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_K, k, m);
    ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, nb);
    std::vector<float> wf_in((size_t) (k * m));
    for (int64_t i = 0; i < k * m; ++i) wf_in[(size_t) i] = std::sin(0.09f * (float) i);
    ggml_quantize_chunk(GGML_TYPE_Q4_K, wf_in.data(), w->data, 0, m, k, nullptr);

    float * xd = (float *) x->data;
    for (int64_t i = 0; i < k * nb; ++i) xd[i] = std::cos(0.05f * (float) i);

    ggml_tensor * mm = ggml_mul_mat(ctx, w, x);
    check_bool("host MUL_MAT Q4_K returns true", sm11_host_fallback(mm, false, false, false, nullptr, nullptr));

    std::vector<float> wf_ref((size_t) (k * m));
    ggml_get_type_traits(GGML_TYPE_Q4_K)->to_float(w->data, wf_ref.data(), k * m);
    std::vector<float> y_ref((size_t) (m * nb), 0.0f);
    for (int64_t j = 0; j < nb; ++j) {
        for (int64_t i = 0; i < m; ++i) {
            float acc = 0.0f;
            for (int64_t t = 0; t < k; ++t) acc += wf_ref[(size_t) (i * k + t)] * xd[j * k + t];
            y_ref[(size_t) (j * m + i)] = acc;
        }
    }
    check_vec("host MUL_MAT Q4_K numerical", (const float *) mm->data, y_ref.data(), y_ref.size(), 1e-3f);
    ggml_free(ctx);
}

int main() {
    test_supports_op_guards();
    test_host_ops();
    test_kquant_dequant_and_mulmat();
    printf("test_sm11_host: %d/%d PASS, %d FAIL\n", g_passed, g_passed + g_failed, g_failed);
    return g_failed ? 1 : 0;
}
