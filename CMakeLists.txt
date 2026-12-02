cmake_minimum_required(VERSION 3.16)
project(hnurmvision_training LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(hnurm_interfaces REQUIRED)
# 第 4 讲通过订阅 /tf 读取仿真真值，用于课业演示的误差对比
find_package(tf2_msgs REQUIRED)
find_package(OpenCV REQUIRED COMPONENTS core imgproc highgui calib3d)
find_package(Eigen3 REQUIRED)
find_package(yaml-cpp REQUIRED)

# ---------------- TensorRT ----------------
# 留空则自动在常见位置查找；也可以手动指定：
#   cmake .. -DTENSORRT_ROOT=/path/to/TensorRT-10.5.0
set(TENSORRT_ROOT "" CACHE PATH "TensorRT 安装根目录（留空自动查找）")
if(NOT TENSORRT_ROOT)
  foreach(_cand
      "$ENV{HOME}/TensorRT-10.5.0"
      "$ENV{HOME}/TensorRT"
      "/usr/local/TensorRT-10.5.0"
      "/usr/local/TensorRT"
      "/usr")
    if(EXISTS "${_cand}/include/NvInfer.h" OR EXISTS "${_cand}/include/x86_64-linux-gnu/NvInfer.h")
      set(TENSORRT_ROOT "${_cand}")
      break()
    endif()
  endforeach()
endif()

if(TENSORRT_ROOT)
  set(_trt_include_hints "${TENSORRT_ROOT}/include" "${TENSORRT_ROOT}/include/x86_64-linux-gnu")
  set(_trt_lib_hints "${TENSORRT_ROOT}/lib" "${TENSORRT_ROOT}/lib/x86_64-linux-gnu")
endif()

find_path(TENSORRT_INCLUDE_DIR
  NAMES NvInfer.h
  HINTS ${_trt_include_hints}
  PATHS /usr/include /usr/include/x86_64-linux-gnu)
find_library(TENSORRT_NVINFER_LIBRARY
  NAMES nvinfer
  HINTS ${_trt_lib_hints}
  PATHS /usr/lib /usr/lib/x86_64-linux-gnu /lib/x86_64-linux-gnu)
find_library(TENSORRT_PLUGIN_LIBRARY
  NAMES nvinfer_plugin
  HINTS ${_trt_lib_hints}
  PATHS /usr/lib /usr/lib/x86_64-linux-gnu /lib/x86_64-linux-gnu)

# ---------------- CUDA runtime ----------------
# CMake 自带的 FindCUDAToolkit 能识别就直接用 CUDA::cudart；
# 否则退回到手动找 cuda_runtime_api.h / libcudart.so。
find_package(CUDAToolkit QUIET)
if(CUDAToolkit_FOUND)
  set(CUDART_LIBRARY CUDA::cudart)
  set(CUDA_INCLUDE_DIRS ${CUDAToolkit_INCLUDE_DIRS})
else()
  find_path(CUDA_INCLUDE_DIR
    NAMES cuda_runtime_api.h
    HINTS
      "$ENV{CUDA_HOME}/include"
      /usr/local/cuda/include
      /usr/local/cuda-13.2/targets/x86_64-linux/include)
  find_library(CUDART_LIBRARY
    NAMES cudart
    HINTS
      "$ENV{CUDA_HOME}/lib64"
      /usr/local/cuda/lib64
      /usr/local/cuda-13.2/targets/x86_64-linux/lib
      /usr/lib/x86_64-linux-gnu)
  set(CUDA_INCLUDE_DIRS ${CUDA_INCLUDE_DIR})
endif()

if(NOT TENSORRT_INCLUDE_DIR OR NOT TENSORRT_NVINFER_LIBRARY OR NOT TENSORRT_PLUGIN_LIBRARY)
  message(FATAL_ERROR
    "未找到 TensorRT。请安装 TensorRT 或通过 -DTENSORRT_ROOT=<TensorRT 根目录> 指定。")
endif()
if(NOT CUDART_LIBRARY OR NOT CUDA_INCLUDE_DIRS)
  message(FATAL_ERROR "未找到 CUDA runtime（cuda_runtime_api.h / libcudart）。")
endif()

add_library(training_io io/config.cpp)
target_include_directories(training_io PUBLIC include io ${OpenCV_INCLUDE_DIRS})
target_link_libraries(training_io Eigen3::Eigen yaml-cpp ${OpenCV_LIBS})
ament_target_dependencies(training_io rclcpp sensor_msgs hnurm_interfaces tf2_msgs)
target_compile_options(training_io PRIVATE -Wall -Wextra -Wpedantic)

add_library(training_lessons
  lessons/lesson02_io.cpp
  lessons/lesson03_detection.cpp
  lessons/lesson04_tracking.cpp
  lessons/lesson05_aiming.cpp
  src/shot_trace_logger.cpp
  src/trt_engine.cpp)
# 第三讲检测使用 TensorRT 原生 C++ API 推理
target_include_directories(training_lessons PUBLIC include
  PRIVATE ${TENSORRT_INCLUDE_DIR} ${CUDA_INCLUDE_DIRS})
target_link_libraries(training_lessons PUBLIC training_io
  PRIVATE ${TENSORRT_NVINFER_LIBRARY} ${TENSORRT_PLUGIN_LIBRARY} ${CUDART_LIBRARY})

add_executable(training src/main.cpp)
target_link_libraries(training PRIVATE training_lessons)
