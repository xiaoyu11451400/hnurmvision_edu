#include "trt_engine.hpp"

#include <NvInfer.h>
#include <NvInferPlugin.h>
#include <cuda_fp16.h>
#include <cuda_runtime_api.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

#include <opencv2/imgproc.hpp>

namespace training {
namespace {

#define TRT_CUDA_CHECK(call)                                                           \
  do {                                                                                 \
    const cudaError_t err = (call);                                                    \
    if (err != cudaSuccess) {                                                          \
      throw std::runtime_error(std::string("[trt] CUDA 错误: ") +                      \
                               cudaGetErrorString(err) + " (" #call ")");              \
    }                                                                                  \
  } while (0)

class TrtLogger : public nvinfer1::ILogger {
 public:
  void log(Severity severity, const char* msg) noexcept override {
    // 只打印 warning 及以上，避免每帧刷屏
    if (severity <= Severity::kWARNING) {
      std::fprintf(stderr, "[TensorRT] %s\n", msg);
    }
  }
};

size_t dataTypeSize(nvinfer1::DataType type) {
  switch (type) {
    case nvinfer1::DataType::kFLOAT:
      return sizeof(float);
    case nvinfer1::DataType::kHALF:
      return sizeof(__half);
    case nvinfer1::DataType::kINT32:
      return sizeof(int32_t);
    case nvinfer1::DataType::kINT64:
      return sizeof(int64_t);
    case nvinfer1::DataType::kBOOL:
      return sizeof(bool);
    case nvinfer1::DataType::kUINT8:
      return sizeof(uint8_t);
    default:
      return 0;
  }
}

size_t tensorVolume(const nvinfer1::Dims& dims, const char* name) {
  if (dims.nbDims <= 0) {
    throw std::runtime_error(std::string("[trt] 张量 ") + name + " 的维度非法");
  }
  size_t volume = 1;
  for (int i = 0; i < dims.nbDims; ++i) {
    if (dims.d[i] < 0) {
      throw std::runtime_error(std::string("[trt] 张量 ") + name +
                               " 是动态形状，本封装只支持静态 shape");
    }
    volume *= static_cast<size_t>(dims.d[i]);
  }
  return volume;
}

}  // namespace

struct TensorRTEngine::Impl {
  TrtLogger logger;
  nvinfer1::IRuntime* runtime = nullptr;
  nvinfer1::ICudaEngine* engine = nullptr;
  nvinfer1::IExecutionContext* context = nullptr;
  cudaStream_t stream = nullptr;

  std::string input_name;
  std::string output_name;
  nvinfer1::DataType input_type = nvinfer1::DataType::kFLOAT;
  nvinfer1::DataType output_type = nvinfer1::DataType::kFLOAT;
  nvinfer1::Dims input_dims{};
  nvinfer1::Dims output_dims{};
  std::vector<int64_t> output_shape;

  int input_w = 0;
  int input_h = 0;
  size_t input_elems = 0;
  size_t output_elems = 0;
  size_t input_bytes = 0;
  size_t output_bytes = 0;

  // GPU 显存：构造时申请一次，infer() 复用
  void* dev_input = nullptr;
  void* dev_output = nullptr;
  // 锁页内存：H2D / D2H 拷贝更快
  void* host_input = nullptr;
  void* host_output = nullptr;

  ~Impl() {
    // TensorRT 10 起统一用 delete 释放接口对象
    delete context;
    delete engine;
    delete runtime;
    if (dev_input) cudaFree(dev_input);
    if (dev_output) cudaFree(dev_output);
    if (host_input) cudaFreeHost(host_input);
    if (host_output) cudaFreeHost(host_output);
    if (stream) cudaStreamDestroy(stream);
  }
};

TensorRTEngine::TensorRTEngine(const std::string& engine_path, int device_id)
    : impl_(std::make_unique<Impl>()) {
  Impl& d = *impl_;

  TRT_CUDA_CHECK(cudaSetDevice(device_id));

  // 1. 读取序列化引擎
  std::ifstream file(engine_path, std::ios::binary | std::ios::ate);
  if (!file) {
    throw std::runtime_error("[trt] 无法打开引擎文件: " + engine_path);
  }
  const std::streamsize size = file.tellg();
  if (size <= 0) {
    throw std::runtime_error("[trt] 引擎文件为空: " + engine_path);
  }
  file.seekg(0, std::ios::beg);
  std::vector<char> engine_data(static_cast<size_t>(size));
  if (!file.read(engine_data.data(), size)) {
    throw std::runtime_error("[trt] 读取引擎文件失败: " + engine_path);
  }

  // 2. 反序列化
  initLibNvInferPlugins(&d.logger, "");
  d.runtime = nvinfer1::createInferRuntime(d.logger);
  if (!d.runtime) {
    throw std::runtime_error("[trt] createInferRuntime 失败");
  }
  d.engine = d.runtime->deserializeCudaEngine(engine_data.data(), engine_data.size());
  if (!d.engine) {
    throw std::runtime_error("[trt] deserializeCudaEngine 失败（引擎与当前 TensorRT/GPU 不匹配？）: " +
                             engine_path);
  }
  d.context = d.engine->createExecutionContext();
  if (!d.context) {
    throw std::runtime_error("[trt] createExecutionContext 失败");
  }

  // 3. 自动获取输入 / 输出张量名（不依赖硬编码的 'x'）
  for (int32_t i = 0; i < d.engine->getNbIOTensors(); ++i) {
    const char* name = d.engine->getIOTensorName(i);
    if (!name) continue;
    const nvinfer1::TensorIOMode mode = d.engine->getTensorIOMode(name);
    if (mode == nvinfer1::TensorIOMode::kINPUT && d.input_name.empty()) {
      d.input_name = name;
    } else if (mode == nvinfer1::TensorIOMode::kOUTPUT && d.output_name.empty()) {
      d.output_name = name;
    }
  }
  if (d.input_name.empty() || d.output_name.empty()) {
    throw std::runtime_error("[trt] 引擎缺少输入或输出张量");
  }

  d.input_type = d.engine->getTensorDataType(d.input_name.c_str());
  d.output_type = d.engine->getTensorDataType(d.output_name.c_str());
  d.input_dims = d.engine->getTensorShape(d.input_name.c_str());
  d.output_dims = d.engine->getTensorShape(d.output_name.c_str());

  if (d.input_type != nvinfer1::DataType::kFLOAT && d.input_type != nvinfer1::DataType::kHALF) {
    throw std::runtime_error("[trt] 不支持的输入数据类型（只支持 FP32/FP16）");
  }
  if (d.output_type != nvinfer1::DataType::kFLOAT && d.output_type != nvinfer1::DataType::kHALF) {
    throw std::runtime_error("[trt] 不支持的输出数据类型（只支持 FP32/FP16）");
  }

  // 期望 NCHW 的 [1, 3, H, W]
  if (d.input_dims.nbDims != 4) {
    throw std::runtime_error("[trt] 输入张量必须是 4 维 NCHW");
  }
  if (d.input_dims.d[0] != 1 || d.input_dims.d[1] != 3) {
    throw std::runtime_error("[trt] 输入张量必须是 [1, 3, H, W]");
  }
  d.input_h = d.input_dims.d[2];
  d.input_w = d.input_dims.d[3];
  if (d.input_h <= 0 || d.input_w <= 0) {
    throw std::runtime_error("[trt] 输入张量的 H/W 必须为静态正数");
  }

  d.output_shape.assign(d.output_dims.d, d.output_dims.d + d.output_dims.nbDims);
  d.input_elems = tensorVolume(d.input_dims, d.input_name.c_str());
  d.output_elems = tensorVolume(d.output_dims, d.output_name.c_str());
  d.input_bytes = d.input_elems * dataTypeSize(d.input_type);
  d.output_bytes = d.output_elems * dataTypeSize(d.output_type);

  // 4. 一次性分配显存与锁页内存
  TRT_CUDA_CHECK(cudaMalloc(&d.dev_input, d.input_bytes));
  TRT_CUDA_CHECK(cudaMalloc(&d.dev_output, d.output_bytes));
  TRT_CUDA_CHECK(cudaMallocHost(&d.host_input, d.input_bytes));
  TRT_CUDA_CHECK(cudaMallocHost(&d.host_output, d.output_bytes));
  TRT_CUDA_CHECK(cudaStreamCreate(&d.stream));

  // 地址固定不变，构造时绑定一次即可
  if (!d.context->setTensorAddress(d.input_name.c_str(), d.dev_input)) {
    throw std::runtime_error("[trt] setTensorAddress(input) 失败");
  }
  if (!d.context->setTensorAddress(d.output_name.c_str(), d.dev_output)) {
    throw std::runtime_error("[trt] setTensorAddress(output) 失败");
  }

  std::fprintf(stderr,
               "[trt] 引擎已加载: input='%s' [1,3,%d,%d] %s, output='%s' %d 维 %s\n",
               d.input_name.c_str(), d.input_h, d.input_w,
               d.input_type == nvinfer1::DataType::kFLOAT ? "FP32" : "FP16",
               d.output_name.c_str(), d.output_dims.nbDims,
               d.output_type == nvinfer1::DataType::kFLOAT ? "FP32" : "FP16");
}

TensorRTEngine::~TensorRTEngine() = default;
TensorRTEngine::TensorRTEngine(TensorRTEngine&&) noexcept = default;
TensorRTEngine& TensorRTEngine::operator=(TensorRTEngine&&) noexcept = default;

InferResult TensorRTEngine::infer(const cv::Mat& bgr) {
  Impl& d = *impl_;
  if (bgr.empty()) {
    throw std::runtime_error("[trt] infer() 收到空图像");
  }
  if (bgr.type() != CV_8UC3) {
    throw std::runtime_error("[trt] infer() 只支持 CV_8UC3 的 BGR 图像");
  }

  // ---------------- 1. Letterbox：保持比例缩放到 640x640，灰边填充 ----------------
  const float ratio = std::min(static_cast<float>(d.input_w) / bgr.cols,
                               static_cast<float>(d.input_h) / bgr.rows);
  const int new_w = static_cast<int>(std::round(bgr.cols * ratio));
  const int new_h = static_cast<int>(std::round(bgr.rows * ratio));
  const cv::Point2f pad((d.input_w - new_w) / 2.f, (d.input_h - new_h) / 2.f);

  cv::Mat resized;
  cv::resize(bgr, resized, cv::Size(new_w, new_h), 0, 0, cv::INTER_LINEAR);
  cv::Mat letterboxed(d.input_h, d.input_w, CV_8UC3, cv::Scalar(114, 114, 114));
  resized.copyTo(letterboxed(
      cv::Rect(static_cast<int>(pad.x), static_cast<int>(pad.y), new_w, new_h)));

  // ---------------- 2. BGR->RGB、归一化、HWC->CHW ----------------
  cv::Mat rgb;
  cv::cvtColor(letterboxed, rgb, cv::COLOR_BGR2RGB);
  cv::Mat f;
  rgb.convertTo(f, CV_32FC3, 1.0 / 255.0);

  std::vector<cv::Mat> planes;
  cv::split(f, planes);
  const size_t plane_size = static_cast<size_t>(d.input_h) * d.input_w;

  if (d.input_type == nvinfer1::DataType::kFLOAT) {
    float* dst = static_cast<float*>(d.host_input);
    for (int c = 0; c < 3; ++c) {
      std::memcpy(dst + c * plane_size, planes[c].ptr<float>(),
                  plane_size * sizeof(float));
    }
  } else {
    __half* dst = static_cast<__half*>(d.host_input);
    for (int c = 0; c < 3; ++c) {
      const float* src = planes[c].ptr<float>();
      for (size_t i = 0; i < plane_size; ++i) {
        dst[c * plane_size + i] = __float2half_rn(src[i]);
      }
    }
  }

  // ---------------- 3. 异步 H2D -> 推理 -> D2H，然后同步 ----------------
  TRT_CUDA_CHECK(cudaMemcpyAsync(d.dev_input, d.host_input, d.input_bytes,
                                 cudaMemcpyHostToDevice, d.stream));
  if (!d.context->enqueueV3(d.stream)) {
    throw std::runtime_error("[trt] enqueueV3 失败");
  }
  TRT_CUDA_CHECK(cudaMemcpyAsync(d.host_output, d.dev_output, d.output_bytes,
                                 cudaMemcpyDeviceToHost, d.stream));
  TRT_CUDA_CHECK(cudaStreamSynchronize(d.stream));

  // ---------------- 4. 结果拷回 vector<float> ----------------
  InferResult result;
  result.shape = d.output_shape;
  result.data.resize(d.output_elems);
  if (d.output_type == nvinfer1::DataType::kFLOAT) {
    std::memcpy(result.data.data(), d.host_output, d.output_bytes);
  } else {
    const __half* src = static_cast<const __half*>(d.host_output);
    for (size_t i = 0; i < d.output_elems; ++i) {
      result.data[i] = __half2float(src[i]);
    }
  }
  result.letterboxed = letterboxed;
  result.letterbox_scale = ratio;
  result.letterbox_pad = pad;
  return result;
}

const std::string& TensorRTEngine::inputName() const { return impl_->input_name; }
const std::string& TensorRTEngine::outputName() const { return impl_->output_name; }
const std::vector<int64_t>& TensorRTEngine::outputShape() const { return impl_->output_shape; }
int TensorRTEngine::inputWidth() const { return impl_->input_w; }
int TensorRTEngine::inputHeight() const { return impl_->input_h; }

}  // namespace training
