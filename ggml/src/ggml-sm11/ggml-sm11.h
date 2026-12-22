#pragma once

#include "ggml.h"
#include "ggml-backend.h"

#ifdef __cplusplus
extern "C" {
#endif

GGML_BACKEND_API ggml_backend_reg_t ggml_backend_sm11_reg(void);
GGML_BACKEND_API ggml_backend_t     ggml_backend_sm11_init(int device);
GGML_BACKEND_API bool               ggml_backend_is_sm11(ggml_backend_t backend);
GGML_BACKEND_API int                ggml_backend_sm11_get_device_count(void);
GGML_BACKEND_API void               ggml_backend_sm11_get_device_description(int device, char * description, size_t description_size);

#ifdef __cplusplus
}
#endif
