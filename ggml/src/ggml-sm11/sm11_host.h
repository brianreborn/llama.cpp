#pragma once
#include "ggml.h"
#include <stdbool.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

void sm11_dequant_q4_K_host(const void * src, float * dst, int64_t n);
void sm11_dequant_q5_K_host(const void * src, float * dst, int64_t n);
void sm11_dequant_q6_K_host(const void * src, float * dst, int64_t n);
bool sm11_host_fallback(struct ggml_tensor * node, bool dst_dev, bool s0_dev, bool s1_dev,
                        int (*dtoh)(void *, unsigned long long, size_t),
                        int (*htod)(unsigned long long, const void *, size_t),
                        bool s2_dev = false);

bool sm11_supports_op_layout(const struct ggml_tensor * op);

#ifdef __cplusplus
}
#endif
