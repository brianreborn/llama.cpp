cmake_minimum_required(VERSION 3.16)
project(ggml-sm11 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

set(SM11_SOURCES
    ggml-sm11.cpp
    sm11_hvvram.cpp
    sm11_host.cpp
    sm11_nvso.cpp
    sm11_risky.cpp
)

option(GGML_SM11_RISKY_FENCE_COALESCE "SM11: skip idle GPU event polls (scheduler D2H)" ON)
option(GGML_SM11_RISKY_GET_TENSOR_N "SM11: batched buffer get_tensor_n" ON)
option(GGML_SM11_RISKY_SET_ROWS_HOST_INPLACE "SM11: SET_ROWS scatter on host HVVRAM" ON)
option(GGML_SM11_RISKY_GET_ROWS_BATCH "SM11: packed GET_ROWS H2D / host dequant" ON)
option(GGML_SM11_RISKY_STREAM_AHEAD "SM11: predict and stage the next HVVRAM weight" ON)
option(GGML_SM11_RISKY_REORDER "SM11: result-preserving reorder of independent nodes" ON)

macro(sm11_risky_def name opt)
    if (${opt})
        target_compile_definitions(ggml-sm11 PRIVATE ${name}=1)
    else()
        target_compile_definitions(ggml-sm11 PRIVATE ${name}=0)
    endif()
endmacro()

if(CMAKE_CURRENT_SOURCE_DIR STREQUAL CMAKE_SOURCE_DIR)
    set(GGML_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../..")
    add_library(ggml-sm11 SHARED ${SM11_SOURCES})
    target_compile_definitions(ggml-sm11 PRIVATE GGML_BACKEND_DL GGML_BACKEND_BUILD GGML_BACKEND_SHARED)
    target_include_directories(ggml-sm11 PRIVATE
        "${GGML_ROOT}/include"
        "${GGML_ROOT}/src"
        "${CMAKE_CURRENT_SOURCE_DIR}"
    )
    target_link_libraries(ggml-sm11 PRIVATE ${CMAKE_DL_LIBS})
    sm11_risky_def(GGML_SM11_RISKY_FENCE_COALESCE GGML_SM11_RISKY_FENCE_COALESCE)
    sm11_risky_def(GGML_SM11_RISKY_GET_TENSOR_N GGML_SM11_RISKY_GET_TENSOR_N)
    sm11_risky_def(GGML_SM11_RISKY_SET_ROWS_HOST_INPLACE GGML_SM11_RISKY_SET_ROWS_HOST_INPLACE)
    sm11_risky_def(GGML_SM11_RISKY_GET_ROWS_BATCH GGML_SM11_RISKY_GET_ROWS_BATCH)
    sm11_risky_def(GGML_SM11_RISKY_STREAM_AHEAD GGML_SM11_RISKY_STREAM_AHEAD)
    sm11_risky_def(GGML_SM11_RISKY_REORDER GGML_SM11_RISKY_REORDER)
else()
    ggml_add_backend_library(ggml-sm11
        ${SM11_SOURCES}
        ggml-sm11.h
        sm11_iface.h
        sm11_host.h
        sm11_risky.h
    )
    target_include_directories(ggml-sm11 PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
    target_link_libraries(ggml-sm11 PRIVATE ${CMAKE_DL_LIBS})
    sm11_risky_def(GGML_SM11_RISKY_FENCE_COALESCE GGML_SM11_RISKY_FENCE_COALESCE)
    sm11_risky_def(GGML_SM11_RISKY_GET_TENSOR_N GGML_SM11_RISKY_GET_TENSOR_N)
    sm11_risky_def(GGML_SM11_RISKY_SET_ROWS_HOST_INPLACE GGML_SM11_RISKY_SET_ROWS_HOST_INPLACE)
    sm11_risky_def(GGML_SM11_RISKY_GET_ROWS_BATCH GGML_SM11_RISKY_GET_ROWS_BATCH)
    sm11_risky_def(GGML_SM11_RISKY_STREAM_AHEAD GGML_SM11_RISKY_STREAM_AHEAD)
    sm11_risky_def(GGML_SM11_RISKY_REORDER GGML_SM11_RISKY_REORDER)
endif()

configure_file(
    "${CMAKE_CURRENT_SOURCE_DIR}/kernels_sm11.ptx"
    "${CMAKE_CURRENT_BINARY_DIR}/kernels_sm11.ptx"
    COPYONLY
)
configure_file(
    "${CMAKE_CURRENT_SOURCE_DIR}/kernels_sm11_extra.ptx"
    "${CMAKE_CURRENT_BINARY_DIR}/kernels_sm11_extra.ptx"
    COPYONLY
)
configure_file(
    "${CMAKE_CURRENT_SOURCE_DIR}/kernels_sm11_fattn.ptx"
    "${CMAKE_CURRENT_BINARY_DIR}/kernels_sm11_fattn.ptx"
    COPYONLY
)
configure_file(
    "${CMAKE_CURRENT_SOURCE_DIR}/kernels_sm11_kquant.ptx"
    "${CMAKE_CURRENT_BINARY_DIR}/kernels_sm11_kquant.ptx"
    COPYONLY
)

# Dynamically loaded backends are MODULE libraries and cannot be linked into an executable.
if(NOT CMAKE_CURRENT_SOURCE_DIR STREQUAL CMAKE_SOURCE_DIR AND (LLAMA_BUILD_TESTS OR GGML_BUILD_TESTS) AND NOT GGML_BACKEND_DL)
    add_executable(test_sm11_host test_sm11_host.cpp)
    target_include_directories(test_sm11_host PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
    target_link_libraries(test_sm11_host PRIVATE ggml-sm11 ggml-base)
endif()
