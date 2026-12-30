cmake_minimum_required(VERSION 3.16)
project(opengp-eval-native LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

set(LLAMA_CPP_DIR       "${CMAKE_CURRENT_SOURCE_DIR}/../../others/llama_cpp" CACHE PATH "Path to unmodified llama.cpp source tree")
set(LLAMA_CPP_BUILD_DIR "${LLAMA_CPP_DIR}/build"                             CACHE PATH "Path to llama.cpp build directory")
set(OPENGP_DIR          "${CMAKE_CURRENT_SOURCE_DIR}/../../opengp_eval_support" CACHE PATH "Path to OpenGP source tree")
set(OPENGP_BUILD_DIR    "${OPENGP_DIR}/build-eval"                           CACHE PATH "Path to OpenGP diagnostics build directory")

add_library(eval_native_common STATIC
    common/eval_io.cpp
)
target_include_directories(eval_native_common PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/common")

# -----------------------------------------------------------------------------
# 1. llama_eval_exporter (links strictly unmodified libllama.so + libllama-common.so)
# -----------------------------------------------------------------------------
option(BUILD_LLAMA_EXPORTER "Build native llama.cpp diagnostic exporter" ON)
if (BUILD_LLAMA_EXPORTER)
    find_library(LLAMA_LIB        NAMES llama        HINTS "${LLAMA_CPP_BUILD_DIR}/bin" "${LLAMA_CPP_BUILD_DIR}/src" NO_DEFAULT_PATH)
    find_library(LLAMA_COMMON_LIB NAMES llama-common common HINTS "${LLAMA_CPP_BUILD_DIR}/bin" "${LLAMA_CPP_BUILD_DIR}/common" NO_DEFAULT_PATH)
    find_library(LLAMA_GGML_LIB   NAMES ggml         HINTS "${LLAMA_CPP_BUILD_DIR}/bin" "${LLAMA_CPP_BUILD_DIR}/ggml/src" NO_DEFAULT_PATH)
    find_library(LLAMA_GGML_BASE  NAMES ggml-base    HINTS "${LLAMA_CPP_BUILD_DIR}/bin" "${LLAMA_CPP_BUILD_DIR}/ggml/src" NO_DEFAULT_PATH)

    if (LLAMA_LIB AND LLAMA_GGML_LIB AND LLAMA_GGML_BASE)
        add_executable(llama_eval_exporter llama_cpp/main.cpp)
        target_include_directories(llama_eval_exporter PRIVATE
            "${LLAMA_CPP_DIR}/include"
            "${LLAMA_CPP_DIR}/common"
            "${LLAMA_CPP_DIR}/ggml/include"
            "${LLAMA_CPP_DIR}/vendor"
        )
        target_link_libraries(llama_eval_exporter PRIVATE
            eval_native_common
            "${LLAMA_LIB}"
            "${LLAMA_GGML_LIB}"
            "${LLAMA_GGML_BASE}"
        )
        if (LLAMA_COMMON_LIB)
            target_link_libraries(llama_eval_exporter PRIVATE "${LLAMA_COMMON_LIB}")
            target_compile_definitions(llama_eval_exporter PRIVATE EVAL_HAS_LLAMA_COMMON=1)
        endif()
        set_target_properties(llama_eval_exporter PROPERTIES
            BUILD_RPATH "${LLAMA_CPP_BUILD_DIR}/bin"
            INSTALL_RPATH "${LLAMA_CPP_BUILD_DIR}/bin"
        )
        message(STATUS "llama_eval_exporter: linking against ${LLAMA_LIB}")
    else()
        message(WARNING "llama.cpp libraries not found under ${LLAMA_CPP_BUILD_DIR}; skipping llama_eval_exporter")
    endif()
endif()

# -----------------------------------------------------------------------------
# 2. opengp_eval_exporter (separate binary — never shares GGML symbols with llama.cpp)
# -----------------------------------------------------------------------------
option(BUILD_OPENGP_EXPORTER "Build native OpenGP single-node diagnostic exporter" ON)
if (BUILD_OPENGP_EXPORTER)
    set(OGP_RESP_LIB "${OPENGP_BUILD_DIR}/libopengp_responder_core.a")
    set(OGP_REAS_LIB "${OPENGP_BUILD_DIR}/libopengp_reasoner_core.a")
    set(OGP_PERC_LIB "${OPENGP_BUILD_DIR}/libopengp_perception_core.a")

    if (EXISTS "${OGP_RESP_LIB}" AND EXISTS "${OGP_REAS_LIB}" AND EXISTS "${OGP_PERC_LIB}")
        find_package(Threads REQUIRED)
        add_executable(opengp_eval_exporter opengp/main.cpp)
        target_include_directories(opengp_eval_exporter PRIVATE
            "${OPENGP_DIR}/include"
            "${OPENGP_DIR}/vendor/ggml/include"
        )
        target_compile_definitions(opengp_eval_exporter PRIVATE OPENGP_ENABLE_DIAGNOSTICS=1)

        # Discover built GGML static/shared libs inside OPENGP_BUILD_DIR/vendor/ggml
        file(GLOB_RECURSE OGP_GGML_LIBS
            "${OPENGP_BUILD_DIR}/vendor/ggml/libggml*.a"
            "${OPENGP_BUILD_DIR}/vendor/ggml/libggml*.so"
        )
        target_link_libraries(opengp_eval_exporter PRIVATE
            eval_native_common
            "${OGP_RESP_LIB}"
            "${OGP_REAS_LIB}"
            "${OGP_PERC_LIB}"
            ${OGP_GGML_LIBS}
            Threads::Threads
            dl
            m
        )

        # Link Vulkan / CUDA / OpenMP runtime libs if OpenGP was built with them
        if (EXISTS "${OPENGP_BUILD_DIR}/CMakeCache.txt")
            file(READ "${OPENGP_BUILD_DIR}/CMakeCache.txt" OGP_CACHE)
            if (OGP_CACHE MATCHES "Vulkan_LIBRARY:FILEPATH=([^\n]+)")
                if (EXISTS "${CMAKE_MATCH_1}")
                    target_link_libraries(opengp_eval_exporter PRIVATE "${CMAKE_MATCH_1}")
                endif()
            endif()
            if (OGP_CACHE MATCHES "OPENGP_CUDA:BOOL=ON" OR EXISTS "${OPENGP_BUILD_DIR}/vendor/ggml/libggml-cuda.a")
                find_package(CUDAToolkit REQUIRED)
                target_link_libraries(opengp_eval_exporter PRIVATE
                    CUDA::cudart
                    CUDA::cublas
                    CUDA::cublasLt
                    CUDA::cuda_driver
                )
            endif()
        endif()

        find_package(OpenMP QUIET)
        if (OpenMP_CXX_FOUND)
            target_link_libraries(opengp_eval_exporter PRIVATE OpenMP::OpenMP_CXX)
        endif()

        # Pass rpath for any shared ggml libs under OPENGP_BUILD_DIR
        set_target_properties(opengp_eval_exporter PROPERTIES
            BUILD_RPATH "${OPENGP_BUILD_DIR}:${OPENGP_BUILD_DIR}/vendor/ggml/src"
        )
        message(STATUS "opengp_eval_exporter: linking against ${OPENGP_BUILD_DIR}")
    else()
        message(WARNING "OpenGP static libraries not found under ${OPENGP_BUILD_DIR}; skipping opengp_eval_exporter")
    endif()
endif()
