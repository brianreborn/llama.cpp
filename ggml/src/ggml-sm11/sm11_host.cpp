#include "sm11_host.h"

#include "ggml.h"
#include "ggml-impl.h"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

static float fp16_to_fp32(uint16_t h) {
    const uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1fu;
    uint32_t mant = h & 0x3ffu;
    uint32_t bits;
    if (exp == 0) {
        if (mant == 0) bits = sign;
        else {
            exp = 127 - 15 + 1;
            while ((mant & 0x400u) == 0) { mant <<= 1; exp--; }
            mant &= 0x3ffu;
            bits = sign | (exp << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7f800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 127 - 15) << 23) | (mant << 13);
    }
    float f;
    memcpy(&f, &bits, 4);
    return f;
}

static void get_scale_min_k4(int j, const uint8_t * q, uint8_t * d, uint8_t * m) {
    if (j < 4) { *d = q[j] & 63; *m = q[j + 4] & 63; }
    else {
        *d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        *m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
    }
}

void sm11_dequant_q4_K_host(const void * src, float * dst, int64_t n) {
    const uint8_t * base = (const uint8_t *) src;
    const int64_t nb = n / 256;
    for (int64_t i = 0; i < nb; ++i) {
        const uint8_t * blk = base + i * 144;
        uint16_t dh, mh;
        memcpy(&dh, blk, 2);
        memcpy(&mh, blk + 2, 2);
        const float d = fp16_to_fp32(dh);
        const float minv = fp16_to_fp32(mh);
        const uint8_t * scales = blk + 4;
        const uint8_t * q = blk + 16;
        int is = 0;
        float * y = dst + i * 256;
        for (int j = 0; j < 256; j += 64) {
            uint8_t sc, m;
            get_scale_min_k4(is + 0, scales, &sc, &m);
            const float d1 = d * sc, m1 = minv * m;
            get_scale_min_k4(is + 1, scales, &sc, &m);
            const float d2 = d * sc, m2 = minv * m;
            for (int l = 0; l < 32; ++l) y[j + l] = d1 * (q[l] & 0xF) - m1;
            for (int l = 0; l < 32; ++l) y[j + 32 + l] = d2 * (q[l] >> 4) - m2;
            q += 32;
            is += 2;
        }
    }
}

void sm11_dequant_q5_K_host(const void * src, float * dst, int64_t n) {
    const uint8_t * base = (const uint8_t *) src;
    const int64_t nb = n / 256;
    for (int64_t i = 0; i < nb; ++i) {
        const uint8_t * blk = base + i * 176;
        uint16_t dh, mh;
        memcpy(&dh, blk, 2);
        memcpy(&mh, blk + 2, 2);
        const float d = fp16_to_fp32(dh);
        const float minv = fp16_to_fp32(mh);
        const uint8_t * scales = blk + 4;
        const uint8_t * qh = blk + 16;
        const uint8_t * ql = blk + 48;
        int is = 0;
        uint8_t u1 = 1, u2 = 2;
        float * y = dst + i * 256;
        for (int j = 0; j < 256; j += 64) {
            uint8_t sc, m;
            get_scale_min_k4(is + 0, scales, &sc, &m);
            const float d1 = d * sc, m1 = minv * m;
            get_scale_min_k4(is + 1, scales, &sc, &m);
            const float d2 = d * sc, m2 = minv * m;
            for (int l = 0; l < 32; ++l) y[j + l] = d1 * ((ql[l] & 0xF) + ((qh[l] & u1) ? 16 : 0)) - m1;
            for (int l = 0; l < 32; ++l) y[j + 32 + l] = d2 * ((ql[l] >> 4) + ((qh[l] & u2) ? 16 : 0)) - m2;
            ql += 32;
            is += 2;
            u1 = (uint8_t) (u1 << 2);
            u2 = (uint8_t) (u2 << 2);
        }
    }
}

void sm11_dequant_q6_K_host(const void * src, float * dst, int64_t n) {
    const uint8_t * base = (const uint8_t *) src;
    const int64_t nb = n / 256;
    for (int64_t i = 0; i < nb; ++i) {
        const uint8_t * blk = base + i * 210;
        const uint8_t * ql = blk;
        const uint8_t * qh = blk + 128;
        const int8_t * sc = (const int8_t *) (blk + 192);
        uint16_t dh;
        memcpy(&dh, blk + 208, 2);
        const float d = fp16_to_fp32(dh);
        float * y = dst + i * 256;
        for (int n128 = 0; n128 < 256; n128 += 128) {
            for (int l = 0; l < 32; ++l) {
                const int is = l / 16;
                const int8_t q1 = (int8_t) ((ql[l +  0] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
                const int8_t q2 = (int8_t) ((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
                const int8_t q3 = (int8_t) ((ql[l +  0] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
                const int8_t q4 = (int8_t) ((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
                y[l +  0] = d * sc[is + 0] * q1;
                y[l + 32] = d * sc[is + 2] * q2;
                y[l + 64] = d * sc[is + 4] * q3;
                y[l + 96] = d * sc[is + 6] * q4;
            }
            y += 128;
            ql += 64;
            qh += 32;
            sc += 8;
        }
    }
}

static bool tensor_host_f32(const ggml_tensor * t, std::vector<float> & out, bool device,
                            int (*dtoh)(void *, unsigned long long, size_t)) {
    const size_t n = (size_t) ggml_nelements(t);
    out.resize(n);
    if (t->type != GGML_TYPE_F32) return false;
    if (!device) {
        memcpy(out.data(), t->data, n * sizeof(float));
        return true;
    }
    return dtoh && dtoh(out.data(), (unsigned long long) (uintptr_t) t->data, n * sizeof(float)) == 0;
}

bool sm11_host_fallback(ggml_tensor * node, bool dst_dev, bool s0_dev, bool s1_dev,
                        int (*dtoh)(void *, unsigned long long, size_t),
                        int (*htod)(unsigned long long, const void *, size_t)) {
    if (!node) return false;
    auto copy_out = [&](const std::vector<float> & y) -> bool {
        if (dst_dev) return htod && htod((unsigned long long) (uintptr_t) node->data, y.data(), y.size() * 4) == 0;
        memcpy(node->data, y.data(), y.size() * 4);
        return true;
    };

    if (node->op == GGML_OP_UNARY && ggml_get_unary_op(node) == GGML_UNARY_OP_SIGMOID) {
        std::vector<float> x, y;
        if (!tensor_host_f32(node->src[0], x, s0_dev, dtoh)) return false;
        y.resize(x.size());
        for (size_t i = 0; i < x.size(); ++i) y[i] = 1.f / (1.f + expf(-x[i]));
        return copy_out(y);
    }
    if (node->op == GGML_OP_SSM_CONV) {
        const ggml_tensor * sx = node->src[0];
        const ggml_tensor * c = node->src[1];
        if (sx->type != GGML_TYPE_F32 || c->type != GGML_TYPE_F32) return false;
        std::vector<float> x, w, y;
        if (!tensor_host_f32(sx, x, s0_dev, dtoh) || !tensor_host_f32(c, w, s1_dev, dtoh)) return false;
        const int nc = (int) c->ne[0];
        const int ncs = (int) sx->ne[0];
        const int nr = (int) sx->ne[1];
        const int n_t = (int) node->ne[1];
        const int n_s = (int) node->ne[2];
        y.assign((size_t) ggml_nelements(node), 0.f);
        for (int i3 = 0; i3 < n_s; ++i3) {
            for (int i2 = 0; i2 < n_t; ++i2) {
                for (int i1 = 0; i1 < nr; ++i1) {
                    float sum = 0.f;
                    const float * s = x.data() + ((i3 * sx->ne[1] + i1) * ncs + i2);
                    const float * cw = w.data() + i1 * nc;
                    for (int i0 = 0; i0 < nc; ++i0) sum += s[i0] * cw[i0];
                    y[(size_t) ((i3 * n_t + i2) * nr + i1)] = sum;
                }
            }
        }
        return copy_out(y);
    }
    if (node->op == GGML_OP_MUL_MAT &&
        (node->src[0]->type == GGML_TYPE_Q4_K || node->src[0]->type == GGML_TYPE_Q5_K ||
         node->src[0]->type == GGML_TYPE_Q6_K)) {
        const ggml_tensor * w = node->src[0];
        const ggml_tensor * x = node->src[1];
        if (x->type != GGML_TYPE_F32) return false;
        const int64_t k = w->ne[0], m = w->ne[1], n = x->ne[1];
        std::vector<float> wf((size_t) (k * m)), xf, y((size_t) (m * n));
        auto dequant = [&](const void * raw) {
            if (w->type == GGML_TYPE_Q5_K) sm11_dequant_q5_K_host(raw, wf.data(), k * m);
            else if (w->type == GGML_TYPE_Q6_K) sm11_dequant_q6_K_host(raw, wf.data(), k * m);
            else sm11_dequant_q4_K_host(raw, wf.data(), k * m);
        };
        if (s0_dev) {
            std::vector<uint8_t> raw(ggml_nbytes(w));
            if (!dtoh || dtoh(raw.data(), (unsigned long long) (uintptr_t) w->data, raw.size()) != 0) return false;
            dequant(raw.data());
        } else {
            dequant(w->data);
        }
        if (!tensor_host_f32(x, xf, s1_dev, dtoh)) return false;
        for (int64_t j = 0; j < n; ++j) {
            for (int64_t i = 0; i < m; ++i) {
                float sum = 0.f;
                const float * wr = wf.data() + i * k;
                const float * xr = xf.data() + j * k;
                for (int64_t t = 0; t < k; ++t) sum += wr[t] * xr[t];
                y[(size_t) (j * m + i)] = sum;
            }
        }
        return copy_out(y);
    }
    if (node->op == GGML_OP_SUB || node->op == GGML_OP_ADD || node->op == GGML_OP_MUL) {
        std::vector<float> a, b, y;
        if (!tensor_host_f32(node->src[0], a, s0_dev, dtoh) || !tensor_host_f32(node->src[1], b, s1_dev, dtoh)) return false;
        y.resize(a.size());
        const ggml_tensor * t0 = node->src[0];
        const ggml_tensor * t1 = node->src[1];
        for (int64_t i3 = 0; i3 < node->ne[3]; ++i3) {
            for (int64_t i2 = 0; i2 < node->ne[2]; ++i2) {
                for (int64_t i1 = 0; i1 < node->ne[1]; ++i1) {
                    for (int64_t i0 = 0; i0 < node->ne[0]; ++i0) {
                        const int64_t ia = ((i3 * t0->ne[2] + i2) * t0->ne[1] + i1) * t0->ne[0] + i0;
                        const int64_t ib = ((i3 % t1->ne[3] * t1->ne[2] + i2 % t1->ne[2]) * t1->ne[1] + i1 % t1->ne[1]) * t1->ne[0] + i0 % t1->ne[0];
                        const int64_t iy = ((i3 * node->ne[2] + i2) * node->ne[1] + i1) * node->ne[0] + i0;
                        const float bv = b[(size_t) ib];
                        y[(size_t) iy] = node->op == GGML_OP_SUB ? a[(size_t) ia] - bv :
                                         node->op == GGML_OP_MUL ? a[(size_t) ia] * bv :
                                                                   a[(size_t) ia] + bv;
                    }
                }
            }
        }
        return copy_out(y);
    }
    return false;
}
