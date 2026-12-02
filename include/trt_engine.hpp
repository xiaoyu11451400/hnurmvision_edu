#pragma once

#include <opencv2/core.hpp>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace training {

// 一次 TensorRT 推理的完整结果。
// 注意：data / letterboxed 指向引擎内部复用的缓冲区，只在“下一次 infer() 之前”有效。
// 这样每帧不再为 ~8400x26 的输出分配、清零、拷贝一个 std::vector<float>。
struct InferResult {
  // 网络输出，按 [1, box_length, num_boxes] 展平存放（row-major）。
  // FP32 引擎时直接指向锁页显存回拷缓冲区；FP16 时指向引擎内部的转换缓冲。
  const float* data = nullptr;
  size_t size = 0;
  // 输出张量形状，例如 {1, 26, 8400}。
  std::vector<int64_t> shape;
  // 预处理时生成的 640x640 letterbox 图（BGR，灰边 114），
  // 后处理里的 warpArmorRoi / 关键点校验需要用它。
  cv::Mat letterboxed;
  // 原图 -> letterbox 的缩放比例与左上角填充量，用于把坐标映射回原图：
  //   x_orig = (x_letterbox - letterbox_pad.x) / letterbox_scale
  float letterbox_scale = 1.f;
  cv::Point2f letterbox_pad{0.f, 0.f};
};

// TensorRT 引擎封装：加载 .engine、一次性分配 GPU 显存、预处理、推理、拷回。
// 所有 CUDA / TensorRT 资源都在构造时申请、析构时释放，infer() 内部不再 malloc。
// 该类不可拷贝；一个实例只应被一个线程调用 infer()。
class TensorRTEngine {
 public:
  explicit TensorRTEngine(const std::string& engine_path, int device_id = 0);
  ~TensorRTEngine();

  TensorRTEngine(const TensorRTEngine&) = delete;
  TensorRTEngine& operator=(const TensorRTEngine&) = delete;
  TensorRTEngine(TensorRTEngine&&) noexcept;
  TensorRTEngine& operator=(TensorRTEngine&&) noexcept;

  // 输入必须是 CV_8UC3 的 BGR 图像。内部完成：
  // Letterbox -> BGR2RGB -> /255 -> HWC2CHW -> H2D -> enqueueV3 -> D2H。
  InferResult infer(const cv::Mat& bgr);

  const std::string& inputName() const;
  const std::string& outputName() const;
  // 引擎输出形状（构造时从 engine 读取），例如 {1, 26, 8400}。
  const std::vector<int64_t>& outputShape() const;

  int inputWidth() const;
  int inputHeight() const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace training
