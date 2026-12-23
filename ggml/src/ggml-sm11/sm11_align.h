#pragma once

#include <stddef.h>
#include <stdint.h>

/*
 * Dual alignment for buffers that are shared between CPU and GPU, or
 * shuffled between them without a layout transform.
 *
 * GPU requirement on SM11 / CUDA driver allocations: 256 bytes.
 * CPU requirement: cache line, overridable at build time with
 * SM11_CACHE_LINE_SIZE so the same binary policy works on 64/128/256-byte
 * architectures.
 */
#ifndef SM11_CACHE_LINE_SIZE
#  if defined(__POWER9_VECTOR__)
#    define SM11_CACHE_LINE_SIZE 128
#  elif defined(__VXE__) || defined(__VXE2__)
#    define SM11_CACHE_LINE_SIZE 256
#  else
#    define SM11_CACHE_LINE_SIZE 64
#  endif
#endif

#ifndef SM11_GPU_ALIGN
#  define SM11_GPU_ALIGN 256
#endif

static inline size_t sm11_lcm_size(size_t a, size_t b) {
    size_t x = a, y = b;
    while (y != 0) {
        size_t t = x % y;
        x = y;
        y = t;
    }
    return a / x * b;
}

static inline size_t sm11_dual_align(void) {
    return sm11_lcm_size((size_t) SM11_GPU_ALIGN, (size_t) SM11_CACHE_LINE_SIZE);
}

static inline size_t sm11_align_up(size_t n, size_t a) {
    if (a == 0) return n;
    return (n + a - 1) / a * a;
}

static inline size_t sm11_dual_align_up(size_t n) {
    return sm11_align_up(n, sm11_dual_align());
}

static inline size_t sm11_cache_align_up(size_t n) {
    return sm11_align_up(n, (size_t) SM11_CACHE_LINE_SIZE);
}
