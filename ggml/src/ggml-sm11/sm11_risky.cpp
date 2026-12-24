#include "sm11_risky.h"

#include <cstdlib>
#include <cstring>
#include <strings.h>

namespace {

bool env_default_on(const char * name) {
    const char * e = getenv(name);
    if (!e || !*e) {
        return true;
    }
    return strcmp(e, "0") != 0 && strcasecmp(e, "false") != 0 && strcasecmp(e, "off") != 0 &&
           strcasecmp(e, "no") != 0;
}

} // namespace

bool sm11_risky_fence_coalesce() {
#if GGML_SM11_RISKY_FENCE_COALESCE
    return env_default_on("SM11_FENCE_COALESCE");
#else
    return false;
#endif
}

bool sm11_risky_get_tensor_n() {
#if GGML_SM11_RISKY_GET_TENSOR_N
    return env_default_on("SM11_GET_TENSOR_N");
#else
    return false;
#endif
}

bool sm11_risky_set_rows_host_inplace() {
#if GGML_SM11_RISKY_SET_ROWS_HOST_INPLACE
    return env_default_on("SM11_SET_ROWS_HOST_INPLACE");
#else
    return false;
#endif
}

bool sm11_risky_get_rows_batch() {
#if GGML_SM11_RISKY_GET_ROWS_BATCH
    return env_default_on("SM11_GET_ROWS_BATCH");
#else
    return false;
#endif
}

bool sm11_risky_stream_ahead() {
#if GGML_SM11_RISKY_STREAM_AHEAD
    return env_default_on("SM11_STREAM_AHEAD");
#else
    return false;
#endif
}

bool sm11_risky_reorder() {
#if GGML_SM11_RISKY_REORDER
    // Result-preserving reorder stays off until SM11-R020, Harness 5/6, and the
    // matrix-bullets near-tie gate pass. Unset means off.
    const char * e = getenv("SM11_REORDER");
    if (!e || !*e) return false;
    return strcmp(e, "0") != 0 && strcasecmp(e, "false") != 0 && strcasecmp(e, "off") != 0 &&
           strcasecmp(e, "no") != 0;
#else
    return false;
#endif
}