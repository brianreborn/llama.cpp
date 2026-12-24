#pragma once

/* Risky SM11/HVVRAM experiments: compile out with CMake -DGGML_SM11_RISKY_*=OFF,
 * or disable at runtime without rebuild via SM11_FENCE_COALESCE=0,
 * SM11_GET_TENSOR_N=0, SM11_SET_ROWS_HOST_INPLACE=0, SM11_GET_ROWS_BATCH=0,
 * SM11_STREAM_AHEAD=0. */

#ifndef GGML_SM11_RISKY_FENCE_COALESCE
#define GGML_SM11_RISKY_FENCE_COALESCE 1
#endif

#ifndef GGML_SM11_RISKY_GET_TENSOR_N
#define GGML_SM11_RISKY_GET_TENSOR_N 1
#endif

#ifndef GGML_SM11_RISKY_SET_ROWS_HOST_INPLACE
#define GGML_SM11_RISKY_SET_ROWS_HOST_INPLACE 1
#endif

#ifndef GGML_SM11_RISKY_GET_ROWS_BATCH
#define GGML_SM11_RISKY_GET_ROWS_BATCH 1
#endif

#ifndef GGML_SM11_RISKY_STREAM_AHEAD
#define GGML_SM11_RISKY_STREAM_AHEAD 1
#endif

#ifndef GGML_SM11_RISKY_REORDER
#define GGML_SM11_RISKY_REORDER 1
#endif

#ifdef __cplusplus

bool sm11_risky_fence_coalesce();
bool sm11_risky_get_tensor_n();
bool sm11_risky_set_rows_host_inplace();
bool sm11_risky_get_rows_batch();
bool sm11_risky_stream_ahead();
bool sm11_risky_reorder();

#endif