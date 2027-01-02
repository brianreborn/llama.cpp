#include "sm11_host.h"

#include "sm11_iface.h"
#include "ggml.h"
#include "ggml-impl.h"

#include <algorithm>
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

static bool tensor_has_data(const ggml_tensor * t) {
    return t && t->data;
}

static float sm11_rope_yarn_ramp(const float low, const float high, const int i0) {
    const float y = (i0 / 2 - low) / std::max(0.001f, high - low);
    return 1.f - std::min(1.f, std::max(0.f, y));
}

static void sm11_rope_yarn(const float theta_extrap, const float freq_scale, float corr_dims[2],
                           const int64_t i0, const float ext_factor, float mscale,
                           float * cos_theta, float * sin_theta) {
    float theta_interp = freq_scale * theta_extrap;
    float theta = theta_interp;
    if (ext_factor != 0.0f) {
        const float ramp_mix = sm11_rope_yarn_ramp(corr_dims[0], corr_dims[1], (int) i0) * ext_factor;
        theta = theta_interp * (1 - ramp_mix) + theta_extrap * ramp_mix;
        mscale *= 1.0f + 0.1f * logf(1.0f / freq_scale);
    }
    *cos_theta = cosf(theta) * mscale;
    *sin_theta = sinf(theta) * mscale;
}

static void sm11_rope_cache_init(const float theta_base, const float freq_scale,
                                 const float * freq_factors, float corr_dims[2], const int64_t ne0,
                                 const float ext_factor, const float mscale, float * cache,
                                 const float theta_scale) {
    float theta = theta_base;
    for (int64_t i0 = 0; i0 < ne0; i0 += 2) {
        const float ff = freq_factors ? freq_factors[i0 / 2] : 1.0f;
        sm11_rope_yarn(theta / ff, freq_scale, corr_dims, i0, ext_factor, mscale,
                       &cache[i0 + 0], &cache[i0 + 1]);
        theta *= theta_scale;
    }
}

static void sm11_rotate_pairs(const int64_t n, const int64_t n_offset, const float * cache,
                              const float * src_data, float * dst_data, const int scale) {
    for (int64_t i0 = 0; i0 < n; i0 += 2) {
        const int64_t ic = i0 / scale;
        const float cos_theta = cache[i0 + 0];
        const float sin_theta = cache[i0 + 1];
        const float x0 = src_data[ic];
        const float x1 = src_data[ic + n_offset];
        dst_data[ic] = x0 * cos_theta - x1 * sin_theta;
        dst_data[ic + n_offset] = x0 * sin_theta + x1 * cos_theta;
    }
}

static bool copy_span(void * dst, const ggml_tensor * t, bool device,
                      int (*dtoh)(void *, unsigned long long, size_t),
                      int (*htod)(unsigned long long, const void *, size_t),
                      bool to_host) {
    if (!tensor_has_data(t) || !dst) return false;
    const size_t nb = ggml_nbytes(t);
    if (!device) {
        if (to_host) memcpy(dst, t->data, nb);
        else memcpy(t->data, dst, nb);
        return true;
    }
    if (to_host) return dtoh && dtoh(dst, (unsigned long long) (uintptr_t) t->data, nb) == 0;
    return htod && htod((unsigned long long) (uintptr_t) t->data, dst, nb) == 0;
}

static bool gather_f32(const ggml_tensor * t, std::vector<float> & out, bool device,
                       int (*dtoh)(void *, unsigned long long, size_t),
                       int (*htod)(unsigned long long, const void *, size_t)) {
    if (!tensor_has_data(t) || t->type != GGML_TYPE_F32) return false;
    const size_t n = (size_t) ggml_nelements(t);
    out.resize(n);
    if (ggml_is_contiguous(t)) {
        if (!device) {
            memcpy(out.data(), t->data, n * sizeof(float));
            return true;
        }
        return dtoh && dtoh(out.data(), (unsigned long long) (uintptr_t) t->data, n * sizeof(float)) == 0;
    }
    std::vector<uint8_t> span(ggml_nbytes(t));
    if (!copy_span(span.data(), t, device, dtoh, htod, true)) return false;
    size_t k = 0;
    for (int64_t i3 = 0; i3 < t->ne[3]; ++i3) {
        for (int64_t i2 = 0; i2 < t->ne[2]; ++i2) {
            for (int64_t i1 = 0; i1 < t->ne[1]; ++i1) {
                for (int64_t i0 = 0; i0 < t->ne[0]; ++i0) {
                    const size_t off = (size_t) (i0 * t->nb[0] + i1 * t->nb[1] + i2 * t->nb[2] + i3 * t->nb[3]);
                    memcpy(&out[k++], span.data() + off, sizeof(float));
                }
            }
        }
    }
    return true;
}

static bool gather_i32(const ggml_tensor * t, std::vector<int32_t> & out, const bool device,
                       int (*dtoh)(void *, unsigned long long, size_t),
                       int (*htod)(unsigned long long, const void *, size_t)) {
    if (!tensor_has_data(t) || t->type != GGML_TYPE_I32) return false;
    const size_t n = (size_t) ggml_nelements(t);
    out.resize(n);
    if (ggml_is_contiguous(t)) {
        if (!device) {
            memcpy(out.data(), t->data, n * sizeof(int32_t));
            return true;
        }
        return dtoh && dtoh(out.data(), (unsigned long long) (uintptr_t) t->data, n * sizeof(int32_t)) == 0;
    }
    std::vector<uint8_t> span(ggml_nbytes(t));
    if (!copy_span(span.data(), t, device, dtoh, htod, true)) return false;
    size_t k = 0;
    for (int64_t i3 = 0; i3 < t->ne[3]; ++i3) {
        for (int64_t i2 = 0; i2 < t->ne[2]; ++i2) {
            for (int64_t i1 = 0; i1 < t->ne[1]; ++i1) {
                for (int64_t i0 = 0; i0 < t->ne[0]; ++i0) {
                    const size_t off =
                        (size_t) (i0 * t->nb[0] + i1 * t->nb[1] + i2 * t->nb[2] + i3 * t->nb[3]);
                    memcpy(&out[k++], span.data() + off, sizeof(int32_t));
                }
            }
        }
    }
    return true;
}

static bool scatter_f32(ggml_tensor * t, const std::vector<float> & in, bool device,
                        int (*dtoh)(void *, unsigned long long, size_t),
                        int (*htod)(unsigned long long, const void *, size_t)) {
    if (!tensor_has_data(t) || t->type != GGML_TYPE_F32) return false;
    if (ggml_is_contiguous(t)) {
        if (!device) {
            memcpy(t->data, in.data(), in.size() * sizeof(float));
            return true;
        }
        return htod && htod((unsigned long long) (uintptr_t) t->data, in.data(), in.size() * sizeof(float)) == 0;
    }
    std::vector<uint8_t> span(ggml_nbytes(t));
    if (!copy_span(span.data(), t, device, dtoh, htod, true)) return false;
    size_t k = 0;
    for (int64_t i3 = 0; i3 < t->ne[3]; ++i3) {
        for (int64_t i2 = 0; i2 < t->ne[2]; ++i2) {
            for (int64_t i1 = 0; i1 < t->ne[1]; ++i1) {
                for (int64_t i0 = 0; i0 < t->ne[0]; ++i0) {
                    const size_t off = (size_t) (i0 * t->nb[0] + i1 * t->nb[1] + i2 * t->nb[2] + i3 * t->nb[3]);
                    memcpy(span.data() + off, &in[k++], sizeof(float));
                }
            }
        }
    }
    return copy_span(span.data(), t, device, dtoh, htod, false);
}

static bool tensor_host_f32(const ggml_tensor * t, std::vector<float> & out, bool device,
                            int (*dtoh)(void *, unsigned long long, size_t)) {
    return gather_f32(t, out, device, dtoh, nullptr);
}

bool sm11_host_fallback(ggml_tensor * node, bool dst_dev, bool s0_dev, bool s1_dev,
                        int (*dtoh)(void *, unsigned long long, size_t),
                        int (*htod)(unsigned long long, const void *, size_t),
                        bool s2_dev) {
    if (!node) return false;
    if (ggml_nelements(node) == 0) return true;
    auto blob = [&](const ggml_tensor * t, bool dev, std::vector<uint8_t> & out) -> bool {
        if (!tensor_has_data(t)) return false;
        out.resize(ggml_nbytes(t));
        return copy_span(out.data(), t, dev, dtoh, htod, true);
    };
    auto blob_out = [&](bool dev, const std::vector<uint8_t> & in) -> bool {
        if (!tensor_has_data(node) || in.size() != ggml_nbytes(node)) return false;
        return copy_span(const_cast<uint8_t *>(in.data()), node, dev, dtoh, htod, false);
    };
    if (node->op == GGML_OP_FILL && !dst_dev && node->data && ggml_is_contiguous(node)) {
        float value;
        memcpy(&value, node->op_params, sizeof(value));
        if (node->type == GGML_TYPE_F32) {
            std::fill_n(static_cast<float *>(node->data), ggml_nelements(node), value);
        } else if (node->type == GGML_TYPE_F16) {
            std::fill_n(static_cast<ggml_fp16_t *>(node->data), ggml_nelements(node), ggml_fp32_to_fp16(value));
        } else {
            return false;
        }
        return true;
    }
    if (node->op == GGML_OP_ARANGE && node->type == GGML_TYPE_F32 && ggml_is_contiguous(node)) {
        float start = 0.f, stop = 0.f, step = 1.f;
        memcpy(&start, node->op_params, sizeof(float));
        memcpy(&stop, static_cast<const char *>(static_cast<const void *>(node->op_params)) + sizeof(float),
               sizeof(float));
        memcpy(&step, static_cast<const char *>(static_cast<const void *>(node->op_params)) + 2 * sizeof(float),
               sizeof(float));
        const int64_t steps = (int64_t) std::ceil((stop - start) / step);
        if (steps != ggml_nelements(node)) return false;
        std::vector<float> y((size_t) steps);
        for (int64_t i = 0; i < steps; ++i) y[(size_t) i] = start + step * (float) i;
        return scatter_f32(node, y, dst_dev, dtoh, htod);
    }
    if ((node->op == GGML_OP_CPY || node->op == GGML_OP_CONT || node->op == GGML_OP_DUP) &&
        node->src[0] && node->src[0]->type == GGML_TYPE_F32 && node->type == GGML_TYPE_I32) {
        std::vector<float> x;
        if (!gather_f32(node->src[0], x, s0_dev, dtoh, htod)) return false;
        std::vector<uint8_t> out(ggml_nbytes(node));
        int32_t * d = reinterpret_cast<int32_t *>(out.data());
        for (size_t i = 0; i < x.size(); ++i) d[i] = (int32_t) x[i];
        return blob_out(dst_dev, out);
    }
    if ((node->op == GGML_OP_CPY || node->op == GGML_OP_CONT || node->op == GGML_OP_DUP) &&
        node->src[0] && node->src[0]->type == node->type) {
        if (node->type == GGML_TYPE_F32) {
            std::vector<float> vals;
            return gather_f32(node->src[0], vals, s0_dev, dtoh, htod) &&
                   scatter_f32(node, vals, dst_dev, dtoh, htod);
        }
        if (!tensor_has_data(node->src[0]) || !tensor_has_data(node)) return false;
        if (ggml_is_contiguous(node->src[0]) && ggml_is_contiguous(node) &&
            ggml_nbytes(node->src[0]) == ggml_nbytes(node)) {
            std::vector<uint8_t> buf;
            return blob(node->src[0], s0_dev, buf) && blob_out(dst_dev, buf);
        }
        return false;
    }
    if (node->op == GGML_OP_SET_ROWS && node->src[0] && node->src[1] &&
        (node->src[1]->type == GGML_TYPE_I32 || node->src[1]->type == GGML_TYPE_I64)) {
        const ggml_tensor * src0 = node->src[0];
        const ggml_tensor * src1 = node->src[1];
        const bool f32_dst = node->type == GGML_TYPE_F32 && src0->type == GGML_TYPE_F32;
        const bool f16_dst = node->type == GGML_TYPE_F16 &&
                             (src0->type == GGML_TYPE_F16 || src0->type == GGML_TYPE_F32);
        if (!f32_dst && !f16_dst) return false;
        std::vector<uint8_t> s0b, s1b, db;
        const bool in_place = sm11_tensor_on_host(node) && sm11_tensor_on_host(src0) &&
                              sm11_tensor_on_host(src1);
        if (!in_place) {
            if (!blob(src0, s0_dev, s0b) || !blob(src1, s1_dev, s1b) || !blob(node, dst_dev, db)) {
                return false;
            }
        } else if (!tensor_has_data(src0) || !tensor_has_data(src1) || !tensor_has_data(node)) {
            return false;
        }
        const char * s0 = in_place ? (const char *) src0->data : (const char *) s0b.data();
        const char * idx = in_place ? (const char *) src1->data : (const char *) s1b.data();
        char * dd = in_place ? (char *) node->data : (char *) db.data();
        const int64_t nc = src0->ne[0];
        const int64_t nr = src0->ne[1];
        auto row_index = [&](int64_t i, int64_t i11, int64_t i12) -> int64_t {
            if (src1->type == GGML_TYPE_I32) {
                return *reinterpret_cast<const int32_t *>(
                    idx + i * src1->nb[0] + i11 * src1->nb[1] + i12 * src1->nb[2]);
            }
            return *reinterpret_cast<const int64_t *>(
                idx + i * src1->nb[0] + i11 * src1->nb[1] + i12 * src1->nb[2]);
        };
        for (int64_t i03 = 0; i03 < node->ne[3]; ++i03) {
            for (int64_t i02 = 0; i02 < node->ne[2]; ++i02) {
                for (int64_t i = 0; i < nr; ++i) {
                    const int64_t i12 = i03 % src1->ne[2];
                    const int64_t i11 = i02 % src1->ne[1];
                    const int64_t i1 = row_index(i, i11, i12);
                    if (i1 < 0 || i1 >= node->ne[1]) {
                        fprintf(stderr,
                                "ggml-sm11: SET_ROWS host bounds i1=%lld ne1=%lld dst=%s src1=%s\n",
                                (long long) i1, (long long) node->ne[1],
                                node->name, src1->name);
                        return false;
                    }
                    if (f32_dst) {
                        const size_t rs = (size_t) nc * sizeof(float);
                        memcpy(dd + i1 * node->nb[1] + i02 * node->nb[2] + i03 * node->nb[3],
                               s0 + i * src0->nb[1] + i02 * src0->nb[2] + i03 * src0->nb[3],
                               rs);
                    } else if (src0->type == GGML_TYPE_F16) {
                        const size_t rs = (size_t) nc * sizeof(ggml_fp16_t);
                        memcpy(dd + i1 * node->nb[1] + i02 * node->nb[2] + i03 * node->nb[3],
                               s0 + i * src0->nb[1] + i02 * src0->nb[2] + i03 * src0->nb[3],
                               rs);
                    } else {
                        const float * in = reinterpret_cast<const float *>(
                            s0 + i * src0->nb[1] + i02 * src0->nb[2] + i03 * src0->nb[3]);
                        ggml_fp16_t * out = reinterpret_cast<ggml_fp16_t *>(
                            dd + i1 * node->nb[1] + i02 * node->nb[2] + i03 * node->nb[3]);
                        for (int64_t j = 0; j < nc; ++j) out[j] = ggml_fp32_to_fp16(in[j]);
                    }
                }
            }
        }
        if (in_place) return true;
        if (!tensor_has_data(node)) return false;
        if (!dst_dev) {
            memcpy(node->data, db.data(), db.size());
            return true;
        }
        return htod && htod((unsigned long long) (uintptr_t) node->data, db.data(), db.size()) == 0;
    }
    if (node->op == GGML_OP_GET_ROWS && node->src[0] && node->src[1] &&
        node->type == GGML_TYPE_F32 && node->src[1]->type == GGML_TYPE_I32) {
        const ggml_tensor * src0 = node->src[0];
        const ggml_tensor * src1 = node->src[1];
        const bool f32 = src0->type == GGML_TYPE_F32;
        const bool kq = src0->type == GGML_TYPE_Q4_K || src0->type == GGML_TYPE_Q5_K ||
                        src0->type == GGML_TYPE_Q6_K;
        if (!f32 && !kq) return false;
        if (kq && (src0->ne[0] % 256) != 0) return false;
        if (src0->ne[2] != src1->ne[1] || src0->ne[3] != src1->ne[2]) return false;
        std::vector<uint8_t> s0b, s1b;
        if (!blob(src0, s0_dev, s0b) || !blob(src1, s1_dev, s1b)) return false;
        std::vector<float> y((size_t) ggml_nelements(node));
        const int64_t nc = src0->ne[0];
        size_t k = 0;
        if (nc < 0 || node->ne[2] > src0->ne[2] || node->ne[3] > src0->ne[3]) return false;
        const size_t row_bytes = (size_t) nc * sizeof(float);
        for (int64_t i3 = 0; i3 < node->ne[3]; ++i3) {
            for (int64_t i2 = 0; i2 < node->ne[2]; ++i2) {
                for (int64_t i1 = 0; i1 < node->ne[1]; ++i1) {
                    const size_t ioff = (size_t) (i1 * src1->nb[0] + i2 * src1->nb[1] + i3 * src1->nb[2]);
                    if (ioff + sizeof(int32_t) > s1b.size()) return false;
                    const int32_t row = *reinterpret_cast<const int32_t *>(s1b.data() + ioff);
                    if (row < 0 || row >= src0->ne[1]) return false;
                    if (src0->type == GGML_TYPE_F32) {
                        const size_t soff = (size_t) (row * src0->nb[1] + i2 * src0->nb[2] + i3 * src0->nb[3]);
                        if (soff > s0b.size() || row_bytes > s0b.size() - soff) return false;
                        if (k + (size_t) nc > y.size()) return false;
                        memcpy(y.data() + k, s0b.data() + soff, row_bytes);
                        k += (size_t) nc;
                    } else {
                        const size_t soff = (size_t) (row * src0->nb[1] + i2 * src0->nb[2] + i3 * src0->nb[3]);
                        const size_t row_b = (size_t) ggml_row_size(src0->type, nc);
                        if (soff > s0b.size() || row_b > s0b.size() - soff) return false;
                        if (k + (size_t) nc > y.size()) return false;
                        if (src0->type == GGML_TYPE_Q5_K) sm11_dequant_q5_K_host(s0b.data() + soff, y.data() + k, nc);
                        else if (src0->type == GGML_TYPE_Q6_K) sm11_dequant_q6_K_host(s0b.data() + soff, y.data() + k, nc);
                        else sm11_dequant_q4_K_host(s0b.data() + soff, y.data() + k, nc);
                        k += (size_t) nc;
                    }
                }
            }
        }
        return scatter_f32(node, y, dst_dev, dtoh, htod);
    }
    auto copy_out = [&](const std::vector<float> & y) -> bool {
        return scatter_f32(node, y, dst_dev, dtoh, htod);
    };

    if (node->op == GGML_OP_UNARY && node->src[0] && node->src[0]->type == GGML_TYPE_F32 &&
        node->type == GGML_TYPE_F32) {
        const auto uop = ggml_get_unary_op(node);
        if (uop == GGML_UNARY_OP_SILU || uop == GGML_UNARY_OP_GELU || uop == GGML_UNARY_OP_RELU ||
            uop == GGML_UNARY_OP_SIGMOID || uop == GGML_UNARY_OP_SOFTPLUS || uop == GGML_UNARY_OP_TANH) {
            std::vector<float> x, y;
            if (!tensor_host_f32(node->src[0], x, s0_dev, dtoh)) return false;
            y.resize(x.size());
            for (size_t i = 0; i < x.size(); ++i) {
                const float v = x[i];
                if (uop == GGML_UNARY_OP_SILU) y[i] = v / (1.f + expf(-v));
                else if (uop == GGML_UNARY_OP_GELU) {
                    y[i] = 0.5f * v * (1.f + tanhf(0.7978845608028654f * v * (1.f + 0.044715f * v * v)));
                } else if (uop == GGML_UNARY_OP_RELU) y[i] = v > 0.f ? v : 0.f;
                else if (uop == GGML_UNARY_OP_SOFTPLUS) y[i] = fmaxf(v, 0.f) + log1pf(expf(-fabsf(v)));
                else if (uop == GGML_UNARY_OP_TANH) y[i] = tanhf(v);
                else y[i] = 1.f / (1.f + expf(-v));
            }
            return copy_out(y);
        }
    }
    if (node->op == GGML_OP_CLAMP && node->src[0] && node->src[0]->type == GGML_TYPE_F32 &&
        node->type == GGML_TYPE_F32) {
        float lo = 0.f, hi = 0.f;
        memcpy(&lo, node->op_params, sizeof(float));
        memcpy(&hi, static_cast<const char *>(static_cast<const void *>(node->op_params)) + sizeof(float),
               sizeof(float));
        std::vector<float> x, y;
        if (!tensor_host_f32(node->src[0], x, s0_dev, dtoh)) return false;
        y.resize(x.size());
        for (size_t i = 0; i < x.size(); ++i) {
            const float v = x[i];
            y[i] = v < lo ? lo : (v > hi ? hi : v);
        }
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
    if (node->op == GGML_OP_ROPE && node->src[0] && node->src[1] &&
        node->src[0]->type == GGML_TYPE_F32 && node->src[1]->type == GGML_TYPE_I32 &&
        node->type == GGML_TYPE_F32) {
        const ggml_tensor * src0 = node->src[0];
        const int n_dims = node->op_params[1];
        const int mode = node->op_params[2];
        const int n_ctx_orig = node->op_params[4];
        if (mode != GGML_ROPE_TYPE_NORMAL && mode != GGML_ROPE_TYPE_NEOX) return false;
        float freq_base = 10000.f, freq_scale = 1.f, ext_factor = 0.f, attn_factor = 1.f;
        float beta_fast = 0.f, beta_slow = 0.f;
        memcpy(&freq_base, (const float *) node->op_params + 5, sizeof(float));
        memcpy(&freq_scale, (const float *) node->op_params + 6, sizeof(float));
        memcpy(&ext_factor, (const float *) node->op_params + 7, sizeof(float));
        memcpy(&attn_factor, (const float *) node->op_params + 8, sizeof(float));
        memcpy(&beta_fast, (const float *) node->op_params + 9, sizeof(float));
        memcpy(&beta_slow, (const float *) node->op_params + 10, sizeof(float));
        const int n_offs = node->op_params[15];
        if (n_dims <= 0 || (n_dims % 2) != 0 || n_offs < 0 || (n_offs % 2) != 0) return false;
        if (n_offs + n_dims > src0->ne[0]) return false;
        if (ggml_nelements(node->src[1]) < src0->ne[2]) return false;
        std::vector<float> x;
        if (!tensor_host_f32(src0, x, s0_dev, dtoh)) return false;
        std::vector<int32_t> pos;
        if (!gather_i32(node->src[1], pos, s1_dev, dtoh, htod)) return false;
        std::vector<float> freq_factors;
        const float * ff = nullptr;
        if (node->src[2]) {
            if (node->src[2]->type != GGML_TYPE_F32) return false;
            if (node->src[2]->ne[0] < n_dims / 2) return false;
            if (!tensor_host_f32(node->src[2], freq_factors, s2_dev, dtoh)) return false;
            ff = freq_factors.data();
        }
        std::vector<float> y = x;
        const float theta_scale = powf(freq_base, -2.0f / (float) n_dims);
        float corr_dims[2];
        ggml_rope_yarn_corr_dims(n_dims, n_ctx_orig, freq_base, beta_fast, beta_slow,
                                 ggml_rope_get_truncate(node), corr_dims);
        std::vector<float> cache((size_t) src0->ne[0], 0.f);
        const int64_t ne0 = src0->ne[0];
        const int64_t ne1 = src0->ne[1];
        const int64_t ne2 = src0->ne[2];
        const int64_t ne3 = src0->ne[3];
        int64_t last_i2 = -1;
        for (int64_t i3 = 0; i3 < ne3; ++i3) {
            for (int64_t i2 = 0; i2 < ne2; ++i2) {
                for (int64_t i1 = 0; i1 < ne1; ++i1) {
                    const size_t row_base = (size_t) (((i3 * ne2 + i2) * ne1 + i1) * ne0);
                    if (last_i2 != i2) {
                        sm11_rope_cache_init((float) pos[(size_t) i2], freq_scale, ff, corr_dims, ne0,
                                             ext_factor, attn_factor, cache.data(), theta_scale);
                        last_i2 = i2;
                    }
                    const float * src_row = x.data() + row_base;
                    float * dst_row = y.data() + row_base;
                    switch (mode) {
                        case GGML_ROPE_TYPE_NORMAL:
                            sm11_rotate_pairs(n_dims, 1, cache.data(), src_row + n_offs, dst_row + n_offs, 1);
                            break;
                        case GGML_ROPE_TYPE_NEOX:
                            sm11_rotate_pairs(n_dims, n_dims / 2, cache.data(), src_row + n_offs,
                                              dst_row + n_offs, 2);
                            break;
                        default:
                            return false;
                    }
                    for (int64_t i0 = 0; i0 < ne0; i0 += 2) {
                        if (i0 == n_offs) {
                            i0 += n_dims - 2;
                            continue;
                        }
                        dst_row[i0] = src_row[i0];
                        dst_row[i0 + 1] = src_row[i0 + 1];
                    }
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
        if (!tensor_has_data(w) || !tensor_has_data(x)) return false;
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
    if (node->op == GGML_OP_SCALE && node->src[0] && node->src[0]->type == GGML_TYPE_F32 &&
        node->type == GGML_TYPE_F32) {
        float s = 1.f, b = 0.f;
        memcpy(&s, node->op_params, sizeof(float));
        memcpy(&b, static_cast<const char *>(static_cast<const void *>(node->op_params)) + sizeof(float),
               sizeof(float));
        std::vector<float> x, y;
        if (!tensor_host_f32(node->src[0], x, s0_dev, dtoh)) return false;
        y.resize(x.size());
        for (size_t i = 0; i < x.size(); ++i) y[i] = x[i] * s + b;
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
    if ((node->op == GGML_OP_RMS_NORM || node->op == GGML_OP_NORM) &&
        node->src[0] && node->src[0]->type == GGML_TYPE_F32 && node->type == GGML_TYPE_F32 &&
        ggml_is_contiguous(node->src[0]) && ggml_is_contiguous(node)) {
        std::vector<float> x, y;
        if (!tensor_host_f32(node->src[0], x, s0_dev, dtoh)) return false;
        y.resize(x.size());
        float eps = 0.f;
        memcpy(&eps, node->op_params, sizeof(float));
        const int64_t nc = node->src[0]->ne[0];
        const int64_t nr = ggml_nrows(node->src[0]);
        if (nc <= 0) return false;
        for (int64_t r = 0; r < nr; ++r) {
            const float * xr = x.data() + (size_t) r * (size_t) nc;
            float * yr = y.data() + (size_t) r * (size_t) nc;
            if (node->op == GGML_OP_RMS_NORM) {
                // Match ggml_compute_forward_rms_norm_f32: float square, double sum.
                double sum = 0.0;
                for (int64_t i = 0; i < nc; ++i) sum += (double) (xr[i] * xr[i]);
                const float mean = (float) (sum / (double) nc);
                const float scale = 1.0f / sqrtf(mean + eps);
                for (int64_t i = 0; i < nc; ++i) yr[i] = xr[i] * scale;
            } else {
                // Match ggml_compute_forward_norm_f32: double sum, float mean, double variance.
                double sum = 0.0;
                for (int64_t i = 0; i < nc; ++i) sum += (double) xr[i];
                const float mean = (float) sum / (float) nc;
                double var = 0.0;
                for (int64_t i = 0; i < nc; ++i) {
                    const float d = xr[i] - mean;
                    yr[i] = d;
                    var += (double) (d * d);
                }
                // CPU stores the double variance in a float before sqrtf.
                const float variance = (float) (var / (double) nc);
                const float scale = 1.0f / sqrtf(variance + eps);
                for (int64_t i = 0; i < nc; ++i) yr[i] *= scale;
            }
        }
        return copy_out(y);
    }
    if (node->op == GGML_OP_SOFT_MAX && node->src[0] &&
        node->src[0]->type == GGML_TYPE_F32 && node->type == GGML_TYPE_F32 &&
        ggml_is_contiguous(node->src[0]) && ggml_is_contiguous(node)) {
        const ggml_tensor * src0 = node->src[0];
        const ggml_tensor * src1 = node->src[1];
        const ggml_tensor * src2 = node->src[2];
        if (src1 && src1->type != GGML_TYPE_F32 && src1->type != GGML_TYPE_F16) return false;
        if (src1 && !ggml_is_contiguous(src1)) return false;
        if (src2 && (src2->type != GGML_TYPE_F32 || !ggml_is_contiguous(src2) || src2->ne[0] < src0->ne[2])) return false;
        std::vector<float> x, y;
        if (!tensor_host_f32(src0, x, s0_dev, dtoh)) return false;
        y.resize(x.size());
        float scale = 1.f, max_bias = 0.f;
        memcpy(&scale, node->op_params, sizeof(float));
        memcpy(&max_bias, (const float *) node->op_params + 1, sizeof(float));
        const uint32_t n_head = (uint32_t) src0->ne[2];
        const uint32_t n_head_log2 = n_head ? 1u << (uint32_t) floor(log2((double) n_head)) : 1u;
        const float m0 = powf(2.0f, -(max_bias) / (float) n_head_log2);
        const float m1 = powf(2.0f, -(max_bias / 2.0f) / (float) n_head_log2);
        std::vector<uint8_t> mask;
        if (src1) {
            if (src1->ne[1] < src0->ne[1]) return false;
            mask.resize(ggml_nbytes(src1));
            const bool mask_dev = s1_dev;
            if (!mask_dev) memcpy(mask.data(), src1->data, mask.size());
            else if (!dtoh || dtoh(mask.data(), (unsigned long long) (uintptr_t) src1->data, mask.size()) != 0) return false;
        }
        std::vector<float> sinks;
        if (src2) {
            sinks.resize((size_t) src0->ne[2]);
            if (!s2_dev) memcpy(sinks.data(), src2->data, sinks.size() * sizeof(float));
            else if (!dtoh || dtoh(sinks.data(), (unsigned long long) (uintptr_t) src2->data, sinks.size() * sizeof(float)) != 0) return false;
        }
        const int64_t nc = src0->ne[0];
        for (int64_t i3 = 0; i3 < src0->ne[3]; ++i3) {
            for (int64_t i2 = 0; i2 < src0->ne[2]; ++i2) {
                const uint32_t h = (uint32_t) i2;
                const float slope = (max_bias > 0.0f) ? (h < n_head_log2 ? powf(m0, (float) (h + 1)) : powf(m1, (float) (2 * (h - n_head_log2) + 1))) : 1.0f;
                for (int64_t i1 = 0; i1 < src0->ne[1]; ++i1) {
                    const size_t row = (size_t) (((i3 * src0->ne[2] + i2) * src0->ne[1] + i1) * nc);
                    float maxv = -INFINITY;
                    for (int64_t i0 = 0; i0 < nc; ++i0) {
                        float v = x[row + (size_t) i0] * scale;
                        if (src1) {
                            const int64_t mi1 = i1;
                            const int64_t mi2 = i2 % src1->ne[2];
                            const int64_t mi3 = i3 % src1->ne[3];
                            const size_t mo = (size_t) (i0 * src1->nb[0] + mi1 * src1->nb[1] + mi2 * src1->nb[2] + mi3 * src1->nb[3]);
                            float mv;
                            if (src1->type == GGML_TYPE_F16) {
                                uint16_t mh;
                                memcpy(&mh, mask.data() + mo, sizeof(mh));
                                mv = fp16_to_fp32(mh);
                            } else {
                                memcpy(&mv, mask.data() + mo, sizeof(mv));
                            }
                            v += slope * mv;
                        }
                        y[row + (size_t) i0] = v;
                        if (v > maxv) maxv = v;
                    }
                    // CPU softmax folds the sink into the max and the denominator.
                    if (src2 && sinks[(size_t) i2] > maxv) maxv = sinks[(size_t) i2];
                    double sum = 0.0;
                    for (int64_t i0 = 0; i0 < nc; ++i0) {
                        const float e = expf(y[row + (size_t) i0] - maxv);
                        y[row + (size_t) i0] = e;
                        sum += (double) e;
                    }
                    if (src2) sum += (double) expf(sinks[(size_t) i2] - maxv);
                    const float inv = sum > 0.0 ? (float) (1.0 / sum) : 0.f;
                    for (int64_t i0 = 0; i0 < nc; ++i0) y[row + (size_t) i0] *= inv;
                }
            }
        }
        return copy_out(y);
    }
    return false;
}
