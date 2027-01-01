#pragma once

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Self-contained nvso(4) client for ggml-sm11. ABI matches gpu-legacy/nvso. */
int sm11_nvso_enabled(void);
int sm11_nvso_ensure(void);
int sm11_nvso_post_h2d(uint64_t host_src, uint64_t gpu_dst, uint32_t len);
int sm11_nvso_tile_pin(uint64_t host_src, uint32_t len, uint64_t gpu_dst);
int sm11_nvso_tile_unpin(uint32_t tile_id);
int sm11_nvso_tile_unpin_all(void);

#ifdef __cplusplus
}
#endif
