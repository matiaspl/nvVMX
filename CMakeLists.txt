cmake_minimum_required(VERSION 3.18)
project(nvVMX CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

option(VMXCUDA_WITH_CUDA "Build the CUDA backend" ON)
option(VMXCUDA_WITH_TESTS "Build tests" ON)

set(VMXCUDA_SOURCES
  src/vmx_tables.cpp
  src/vmx_transform.cpp
  src/vmx_color.cpp
  src/vmx_codec.cpp
  src/vmx_api.cpp
)

add_library(nvvmx SHARED ${VMXCUDA_SOURCES})
add_library(vmxcuda ALIAS nvvmx)
target_include_directories(nvvmx PUBLIC include PRIVATE src)
# Identical float results on host and device require no FMA contraction on
# either side; the kernels accumulate in float in the same order as the
# reference implementation.
target_compile_options(nvvmx PRIVATE -Wall -Wextra -Wno-unused-parameter -ffp-contract=off)
target_link_libraries(nvvmx PRIVATE m)

# ---- CUDA backend ----------------------------------------------------------
#
# Two ways to build the kernels:
#   * nvcc through CMake's CUDA language (default, needs a compatible host gcc)
#   * clang++ in CUDA mode (VMXCUDA_CUDA_CLANG=ON) for hosts where nvcc cannot
#     find a supported gcc (for example Fedora 44 with glibc 2.42)
#
# Both compile the same sources; output is expected to be identical.
set(VMXCUDA_CUDA_ARCH "75;86;89" CACHE STRING "CUDA architectures (first entry is used for clang)")
set(VMXCUDA_CUDA_CLANG OFF CACHE BOOL "Compile .cu files with clang++ CUDA mode")
set(VMXCUDA_CUDA_PATH "/usr/local/cuda" CACHE PATH "CUDA toolkit root for the clang path")

set(VMXCUDA_CUDA_SOURCES
  src/cuda/vmx_backend_cuda.cpp
)
set(VMXCUDA_CU_FILES
  src/cuda/vmx_kernels.cu
  src/cuda/vmx_entropy_kernels.cu
)

if(VMXCUDA_WITH_CUDA AND VMXCUDA_CUDA_CLANG)
  find_program(VMXCUDA_CLANGXX NAMES clang++)
  if(NOT VMXCUDA_CLANGXX)
    message(FATAL_ERROR "VMXCUDA_CUDA_CLANG is ON but clang++ was not found")
  endif()
  list(GET VMXCUDA_CUDA_ARCH 0 VMXCUDA_ARCH_FIRST)
  set(VMXCUDA_CU_OBJS "")
  foreach(src ${VMXCUDA_CU_FILES})
    get_filename_component(name ${src} NAME_WE)
    set(obj ${CMAKE_BINARY_DIR}/cuda/${name}.o)
    add_custom_command(
      OUTPUT ${obj}
      COMMAND ${CMAKE_COMMAND} -E make_directory ${CMAKE_BINARY_DIR}/cuda
      COMMAND ${VMXCUDA_CLANGXX} -x cuda --cuda-path=${VMXCUDA_CUDA_PATH}
              --cuda-gpu-arch=sm_${VMXCUDA_ARCH_FIRST} -std=c++17 -O3 -fPIC
              -ffp-contract=off -Wno-unknown-cuda-version
              -I${CMAKE_CURRENT_SOURCE_DIR}/src -I${CMAKE_CURRENT_SOURCE_DIR}/src/cuda
              -c ${CMAKE_CURRENT_SOURCE_DIR}/${src} -o ${obj}
      DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/${src}
              ${CMAKE_CURRENT_SOURCE_DIR}/src/cuda/vmx_device.cuh
              ${CMAKE_CURRENT_SOURCE_DIR}/src/cuda/vmx_cuda_common.h
      COMMENT "CUDA ${name}.cu"
      VERBATIM)
    list(APPEND VMXCUDA_CU_OBJS ${obj})
  endforeach()
  target_sources(nvvmx PRIVATE ${VMXCUDA_CUDA_SOURCES} ${VMXCUDA_CU_OBJS})
  target_compile_definitions(nvvmx PRIVATE VMXCUDA_WITH_CUDA=1)
  target_include_directories(nvvmx PRIVATE src/cuda ${VMXCUDA_CUDA_PATH}/include)
  find_library(VMXCUDA_CUDART NAMES cudart PATHS ${VMXCUDA_CUDA_PATH}/lib64 ${VMXCUDA_CUDA_PATH}/lib NO_DEFAULT_PATH)
  if(NOT VMXCUDA_CUDART)
    message(FATAL_ERROR "libcudart not found under ${VMXCUDA_CUDA_PATH}")
  endif()
  target_link_libraries(nvvmx PRIVATE ${VMXCUDA_CUDART})
  set_source_files_properties(${VMXCUDA_CU_OBJS} PROPERTIES EXTERNAL_OBJECT TRUE GENERATED TRUE)
  message(STATUS "nvvmx: CUDA backend via clang (sm_${VMXCUDA_ARCH_FIRST}, ${VMXCUDA_CUDA_PATH})")
else()
  include(CheckLanguage)
  check_language(CUDA)
  if(VMXCUDA_WITH_CUDA AND CMAKE_CUDA_COMPILER)
    enable_language(CUDA)
    find_package(CUDAToolkit REQUIRED)
    set(CMAKE_CUDA_STANDARD 17)
    target_sources(nvvmx PRIVATE ${VMXCUDA_CUDA_SOURCES} ${VMXCUDA_CU_FILES})
    target_compile_definitions(nvvmx PRIVATE VMXCUDA_WITH_CUDA=1)
    target_include_directories(nvvmx PRIVATE src/cuda)
    set_target_properties(nvvmx PROPERTIES CUDA_ARCHITECTURES "${VMXCUDA_CUDA_ARCH}")
    target_compile_options(nvvmx PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-fmad=false>)
    target_link_libraries(nvvmx PRIVATE CUDA::cudart)
    message(STATUS "nvvmx: CUDA backend via nvcc (arch ${VMXCUDA_CUDA_ARCH})")
  else()
    target_sources(nvvmx PRIVATE src/vmx_cuda_stub.cpp)
    message(STATUS "nvvmx: building CPU reference only (no CUDA compiler)")
  endif()
endif()

# ---- tools -----------------------------------------------------------------
add_executable(vmxcli tools/vmxcli.cpp)
target_link_libraries(vmxcli PRIVATE nvvmx)

if(VMXCUDA_WITH_TESTS)
  enable_testing()
  add_executable(vmx_tests tests/vmx_tests.cpp)
  target_link_libraries(vmx_tests PRIVATE nvvmx)
  target_include_directories(vmx_tests PRIVATE src)
  add_test(NAME vmx_tests COMMAND vmx_tests)

  # GPU verification and benchmark; reports "no CUDA device" without a GPU.
  add_executable(vmx_gpu_tests tests/vmx_gpu_tests.cpp)
  target_link_libraries(vmx_gpu_tests PRIVATE nvvmx)
  # The device-memory cases allocate their own CUDA buffers, as any caller of
  # the device entry points must, so they need the runtime's own header.
  if(VMXCUDA_WITH_CUDA AND (VMXCUDA_CUDA_CLANG OR CMAKE_CUDA_COMPILER))
    target_compile_definitions(vmx_gpu_tests PRIVATE VMXCUDA_TESTS_CUDA=1)
    if(VMXCUDA_CUDA_CLANG)
      target_include_directories(vmx_gpu_tests PRIVATE ${VMXCUDA_CUDA_PATH}/include)
      target_link_libraries(vmx_gpu_tests PRIVATE ${VMXCUDA_CUDART})
    else()
      target_link_libraries(vmx_gpu_tests PRIVATE CUDA::cudart)
    endif()
  endif()
endif()

# ---- optional parity harness against libvmx --------------------------------
# Configure with -DVMXCUDA_LIBVMX=<dir containing libvmx.dylib/.so and vmxcodec.h>
#   VMXCUDA_LIBVMX_INCLUDE: dir with vmxcodec.h
#   VMXCUDA_LIBVMX_LIBRARY: full path to libvmx.dylib / libvmx.so
set(VMXCUDA_LIBVMX_INCLUDE "" CACHE PATH "Directory with libvmx's vmxcodec.h")
set(VMXCUDA_LIBVMX_LIBRARY "" CACHE FILEPATH "Path to a built libvmx shared library")
if(VMXCUDA_LIBVMX_INCLUDE AND VMXCUDA_LIBVMX_LIBRARY)
  if(TARGET vmx_gpu_tests AND VMXCUDA_WITH_CUDA AND (VMXCUDA_CUDA_CLANG OR CMAKE_CUDA_COMPILER))
    if(VMXCUDA_CUDA_CLANG)
      target_include_directories(vmx_gpu_tests PRIVATE ${VMXCUDA_CUDA_PATH}/include)
      target_link_libraries(vmx_gpu_tests PRIVATE ${VMXCUDA_CUDART})
    else()
      target_link_libraries(vmx_gpu_tests PRIVATE CUDA::cudart)
    endif()
    target_include_directories(vmx_gpu_tests PRIVATE ${VMXCUDA_LIBVMX_INCLUDE})
    target_link_libraries(vmx_gpu_tests PRIVATE ${VMXCUDA_LIBVMX_LIBRARY})
    target_compile_definitions(vmx_gpu_tests PRIVATE VMXCUDA_BENCH_LIBVMX=1)
  endif()
  add_executable(vmx_parity tools/vmx_parity.cpp)
  target_include_directories(vmx_parity PRIVATE ${VMXCUDA_LIBVMX_INCLUDE})
  target_link_libraries(vmx_parity PRIVATE nvvmx ${VMXCUDA_LIBVMX_LIBRARY})
  message(STATUS "nvvmx: libvmx parity harness enabled")
endif()
