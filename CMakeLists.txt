cmake_minimum_required(VERSION 3.18 FATAL_ERROR)
project(neuron-gate LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

# ── build options ──────────────────────────────────────────────
option(AIR_BUILD_TESTS      "Build unit tests"           ON)
option(AIR_BUILD_BENCHMARKS "Build micro-benchmarks"     OFF)
option(AIR_USE_TENSORRT     "Link against TensorRT-LLM"  OFF)

# ── CUDA architectures (Ampere + Hopper by default) ──────────
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES 80 86 89 90)
endif()

# ── find packages ─────────────────────────────────────────────
find_package(CUDAToolkit REQUIRED)
find_package(Threads REQUIRED)

# ── core library ──────────────────────────────────────────────
add_library(air_core STATIC
    src/complexity_classifier.cpp
    src/inference_router.cpp
    src/model_tier.cpp
    src/metrics_exporter.cpp
    src/request_batcher.cpp
    src/cuda/classifier_kernels.cu
)

target_include_directories(air_core PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)

target_link_libraries(air_core PUBLIC
    CUDA::cudart
    Threads::Threads
)

# Enable device lambda and relaxed-constexpr for CUDA
target_compile_options(air_core PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:--extended-lambda --expt-relaxed-constexpr>
)

if(AIR_USE_TENSORRT)
    # TensorRT-LLM headers/libs expected in TENSORRT_LLM_DIR
    if(DEFINED ENV{TENSORRT_LLM_DIR})
        set(TENSORRT_LLM_DIR $ENV{TENSORRT_LLM_DIR})
    endif()
    if(TENSORRT_LLM_DIR)
        target_include_directories(air_core PUBLIC ${TENSORRT_LLM_DIR}/include)
        target_link_directories(air_core PUBLIC ${TENSORRT_LLM_DIR}/lib)
        target_link_libraries(air_core PUBLIC nvinfer nvinfer_plugin)
        target_compile_definitions(air_core PUBLIC AIR_HAS_TENSORRT=1)
    endif()
endif()

# ── main executable ───────────────────────────────────────────
add_executable(air_server src/main.cpp)
target_link_libraries(air_server PRIVATE air_core)

# ── tests ─────────────────────────────────────────────────────
if(AIR_BUILD_TESTS)
    enable_testing()
    add_executable(air_tests tests/test_router.cpp)
    target_link_libraries(air_tests PRIVATE air_core)
    add_test(NAME air_unit_tests COMMAND air_tests)
endif()

# ── benchmarks ────────────────────────────────────────────────
if(AIR_BUILD_BENCHMARKS)
    add_executable(air_bench benchmarks/bench_classifier.cpp)
    target_link_libraries(air_bench PRIVATE air_core)
endif()

# ── install ───────────────────────────────────────────────────
install(TARGETS air_server RUNTIME DESTINATION bin)
install(DIRECTORY include/ DESTINATION include)
install(FILES config/router_config.yaml DESTINATION etc/air)
