# src/models/nemotron_h/nemotron_h.cmake - the Nemotron-H model: its kernels, its library and its tests.
# Mamba-2, attention and MoE layers. The experts are not gated (relu^2) and live in the shared expert tier; the Mamba-2
# scan, its conv and gated norm, and the 128-wide attention are the model's own kernels.
set(_nemotron_h_kernel_cu_srcs src/models/nemotron_h/kernels/ops.cu)
basalt_mark_hip_sources(${_nemotron_h_kernel_cu_srcs})
add_library(model_nemotron_h STATIC src/models/nemotron_h/adapter.cpp src/models/nemotron_h/pack.cpp
  src/models/nemotron_h/model.cpp src/models/nemotron_h/session.cpp src/models/nemotron_h/session_head.cpp
  src/models/nemotron_h/prompt_moe.cpp ${_nemotron_h_kernel_cu_srcs})
target_include_directories(model_nemotron_h PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/src
  PRIVATE ${_gpu_include_directories} ${CMAKE_CURRENT_SOURCE_DIR}/src/program/tokenizer)
target_link_libraries(model_nemotron_h PUBLIC model tokenizer core kernels expert_tier mmq ${_gpu_runtime_target})

if(BUILD_TESTING)
  # the Mamba-2 conv, scan and gated norm, the attention and the expert sum against double CPU references (GPU)
  add_executable(nemotron_h_ops_parity tests/models/nemotron_h/ops_parity.cpp)
  target_include_directories(nemotron_h_ops_parity PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${_gpu_include_directories})
  target_link_libraries(nemotron_h_ops_parity PRIVATE model_nemotron_h kernels kernels_cpu ggml_quants ${_gpu_runtime_target})
  basalt_gpu_test(NAME nemotron_h_ops_parity COMMAND nemotron_h_ops_parity)
  # the kernels' own cost: us per call and GB/s over the bytes each moves (GPU)
  if(BASALT_BUILD_BENCH)
    add_executable(nemotron_h_kernel_bench tests/models/nemotron_h/kernels/bench.cpp)
    target_include_directories(nemotron_h_kernel_bench PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${_gpu_include_directories})
    target_link_libraries(nemotron_h_kernel_bench PRIVATE model_nemotron_h ${_gpu_runtime_target})
    basalt_gpu_test(NAME nemotron_h_kernel_bench COMMAND nemotron_h_kernel_bench)
  endif()
endif()
