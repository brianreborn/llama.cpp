cmake_minimum_required(VERSION 3.16)
project(ggml-sm11 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if(CMAKE_CURRENT_SOURCE_DIR STREQUAL CMAKE_SOURCE_DIR)
    # Standalone build against llama.cpp ggml headers
    set(GGML_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../..")
    add_library(ggml-sm11 SHARED ggml-sm11.cpp)
    target_compile_definitions(ggml-sm11 PRIVATE GGML_BACKEND_DL GGML_BACKEND_BUILD GGML_BACKEND_SHARED)
    target_include_directories(ggml-sm11 PRIVATE
        "${GGML_ROOT}/include"
        "${GGML_ROOT}/src"
        "${CMAKE_CURRENT_SOURCE_DIR}"
    )
    target_link_libraries(ggml-sm11 PRIVATE ${CMAKE_DL_LIBS})
else()
    # In-tree build inside llama.cpp/ggml
    ggml_add_backend_library(ggml-sm11
        ggml-sm11.cpp
        ggml-sm11.h
    )
    target_include_directories(ggml-sm11 PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
    target_link_libraries(ggml-sm11 PRIVATE ${CMAKE_DL_LIBS})
endif()

configure_file(
    "${CMAKE_CURRENT_SOURCE_DIR}/kernels_sm11.ptx"
    "${CMAKE_CURRENT_BINARY_DIR}/kernels_sm11.ptx"
    COPYONLY
)
