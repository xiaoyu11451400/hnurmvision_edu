// ===========================================================================
//  YOLO-pose 装甲板检测独立推理程序（ONNX Runtime + CUDA）
//
//  模型：model/best.onnx（YOLO26-pose / YOLOv8-pose 格式）
//        - 输入  [1, 3, 960, 960]  RGB, NCHW, float32, 0~1
//        - 输出  [1, 26, 18900]
//          [0..3]   cx, cy, w, h        （DFL 已在图内解码，单位为 960 空间像素）
//          [4..17]  14 个类别置信度      （已 sigmoid）
//          [18..25] 4 个关键点 * (x,y)   （该模型 kpt_shape=[4,2]，无置信度）
//
//  类别：B1, B2, B3, B4, B5, BO, BS, R1, R2, R3, R4, R5, RO, RS
//  注意：类别数和关键点维度从 ONNX 元数据读取，不再写死；
//        换用 6 类 / 4×3 关键点的模型也能直接解析。
//
//  编译（在仓库根目录执行）：
//    ORT=~/robomaster-yolo-pose/onnxruntime-linux-x64-gpu-1.23.2
//    g++ main.cpp -o detect -std=c++17 -I $ORT/include -L $ORT/lib \
//        -lonnxruntime $(pkg-config --cflags --libs opencv4) -Wl,-rpath,$ORT/lib
//
//  运行：
//    ./detect <输入图像或视频> [模型路径] [输出图像路径]
//    ./detect test.jpg
//    ./detect test.jpg model/best.onnx result.jpg
// ===========================================================================

#include <onnxruntime_cxx_api.h>
#include <opencv2/opencv.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using Clock = std::chrono::steady_clock;

// ---------------- 模型 / 后处理参数 ----------------
constexpr int INPUT_W = 960;
constexpr int INPUT_H = 960;

// 关键点个数固定为 4；每个关键点有几个值、类别有几个，
// 由 ONNX 元数据 kpt_shape / names 自动识别（见 readLayout）。
constexpr int NUM_KEYPOINTS = 4;

constexpr int BOX_VALUES = 4;
constexpr int CLS_OFFSET = BOX_VALUES;  // 4
constexpr int OUTPUT_CHANNELS = 26;
constexpr int EXPECTED_ANCHORS = 18900;

constexpr float CONF_THRESHOLD = 0.25f;
constexpr float NMS_THRESHOLD = 0.45f;
constexpr float KPT_CONF_THRESHOLD = 0.5f;  // 仅当 kpt_dims == 3 时有效

// 从模型元数据得到的输出布局。
struct ModelLayout {
  int num_classes = 0;
  int kpt_dims = 0;    // 2 = (x,y)，3 = (x,y,conf)
  int kpt_offset = 0;  // 关键点在 26 个通道中的起始索引
  std::vector<std::string> class_names;
};

// 模型关键点顺序：左上、左下、右下、右上（见 armor_pose.yaml 的 flip_idx）。
// 画框和输出统一重排成：左上、右上、右下、左下。
constexpr int kCornerOrder[NUM_KEYPOINTS] = {0, 3, 2, 1};

// ---------------- 数据结构 ----------------
struct Detection {
  cv::Rect2f box;  // 960x960 letterbox 坐标系：左上角 + 宽高
  float confidence = 0.f;
  int class_id = -1;
  std::array<cv::Point2f, NUM_KEYPOINTS> kpts{};
  std::array<bool, NUM_KEYPOINTS> kpt_visible{{true, true, true, true}};
};

// ---------------- 预处理：letterbox ----------------
// 保持长宽比缩放到 960x960，空白处填灰色 (114,114,114)。
void letterbox(const cv::Mat& image, cv::Mat& out, float& ratio, cv::Point2f& pad) {
  ratio = std::min(static_cast<float>(INPUT_W) / image.cols,
                   static_cast<float>(INPUT_H) / image.rows);
  const int new_w = static_cast<int>(std::round(image.cols * ratio));
  const int new_h = static_cast<int>(std::round(image.rows * ratio));

  cv::Mat resized;
  cv::resize(image, resized, cv::Size(new_w, new_h), 0, 0, cv::INTER_LINEAR);

  pad = cv::Point2f((INPUT_W - new_w) / 2.0f, (INPUT_H - new_h) / 2.0f);
  out = cv::Mat(INPUT_H, INPUT_W, CV_8UC3, cv::Scalar(114, 114, 114));
  resized.copyTo(out(cv::Rect(static_cast<int>(pad.x), static_cast<int>(pad.y), new_w, new_h)));
}

float iou(const cv::Rect2f& a, const cv::Rect2f& b) {
  const float inter_w = std::min(a.x + a.width, b.x + b.width) - std::max(a.x, b.x);
  const float inter_h = std::min(a.y + a.height, b.y + b.height) - std::max(a.y, b.y);
  if (inter_w <= 0.f || inter_h <= 0.f) return 0.f;
  const float inter = inter_w * inter_h;
  const float uni = a.width * a.height + b.width * b.height - inter;
  return uni > 0.f ? inter / uni : 0.f;
}

// 按类别分别做 NMS：只有同一类别的框之间才互相抑制。
std::vector<int> nmsPerClass(const std::vector<Detection>& detections) {
  std::vector<int> order(detections.size());
  std::iota(order.begin(), order.end(), 0);
  std::sort(order.begin(), order.end(), [&](int a, int b) {
    return detections[a].confidence > detections[b].confidence;
  });

  std::vector<bool> suppressed(detections.size(), false);
  std::vector<int> keep;
  keep.reserve(detections.size());

  for (size_t m = 0; m < order.size(); ++m) {
    const int idx = order[m];
    if (suppressed[idx]) continue;
    keep.push_back(idx);

    for (size_t n = m + 1; n < order.size(); ++n) {
      const int other = order[n];
      if (suppressed[other]) continue;
      if (detections[idx].class_id != detections[other].class_id) continue;
      if (iou(detections[idx].box, detections[other].box) > NMS_THRESHOLD) {
        suppressed[other] = true;
      }
    }
  }
  return keep;
}

// ---------------- 可视化 ----------------
void drawDetections(cv::Mat& image, const std::vector<Detection>& detections,
                    const std::vector<int>& keep, float ratio, const cv::Point2f& pad,
                    const std::vector<std::string>& class_names) {
  const cv::Scalar green(0, 255, 0);
  const cv::Scalar red(0, 0, 255);

  // letterbox 逆变换：x_orig = (x_960 - pad.x) / ratio
  const auto toOriginal = [ratio, pad](const cv::Point2f& p) {
    return cv::Point2f((p.x - pad.x) / ratio, (p.y - pad.y) / ratio);
  };

  for (const int idx : keep) {
    const Detection& d = detections[idx];

    std::array<cv::Point, NUM_KEYPOINTS> pts{};
    std::array<bool, NUM_KEYPOINTS> visible{};
    for (int k = 0; k < NUM_KEYPOINTS; ++k) {
      const cv::Point2f p = toOriginal(d.kpts[kCornerOrder[k]]);
      pts[k] = cv::Point(cvRound(p.x), cvRound(p.y));
      visible[k] = d.kpt_visible[kCornerOrder[k]];
    }

    // 绿色检测框：四角连线
    for (int k = 0; k < NUM_KEYPOINTS; ++k) {
      cv::line(image, pts[k], pts[(k + 1) % NUM_KEYPOINTS], green, 2, cv::LINE_AA);
    }

    // 四个角点：可见 -> 实心绿点；不可见 -> 空心红点
    for (int k = 0; k < NUM_KEYPOINTS; ++k) {
      if (visible[k]) {
        cv::circle(image, pts[k], 4, green, cv::FILLED, cv::LINE_AA);
      } else {
        cv::circle(image, pts[k], 4, red, 1, cv::LINE_AA);
      }
    }

    // 类别 + 置信度
    const char* name = (d.class_id >= 0 &&
                        d.class_id < static_cast<int>(class_names.size()))
                           ? class_names[d.class_id].c_str()
                           : "?";
    char label[64];
    std::snprintf(label, sizeof(label), "%s %.2f", name, d.confidence);
    const cv::Point text_org(pts[0].x, std::max(pts[0].y - 8, 20));
    cv::putText(image, label, text_org, cv::FONT_HERSHEY_SIMPLEX, 0.6, green, 2, cv::LINE_AA);
  }
}

std::string shapeToString(const std::vector<int64_t>& shape) {
  std::string text = "[";
  for (size_t i = 0; i < shape.size(); ++i) {
    if (i != 0) text += ", ";
    text += std::to_string(shape[i]);
  }
  text += "]";
  return text;
}

// 从 "kpt_shape = [4, 2]" 这类字符串里提取所有整数。
std::vector<int> parseInts(const std::string& text) {
  std::vector<int> values;
  int current = -1;
  for (const char ch : text) {
    if (ch >= '0' && ch <= '9') {
      current = (current < 0 ? 0 : current * 10) + (ch - '0');
    } else if (current >= 0) {
      values.push_back(current);
      current = -1;
    }
  }
  if (current >= 0) values.push_back(current);
  return values;
}

// 从 "{0: 'B1', 1: 'B2', ...}" 里按顺序提取所有引号字符串。
std::vector<std::string> parseQuotedStrings(const std::string& text) {
  std::vector<std::string> values;
  for (size_t i = 0; i < text.size(); ++i) {
    if (text[i] != '\'' && text[i] != '"') continue;
    const char quote = text[i];
    const size_t end = text.find(quote, i + 1);
    if (end == std::string::npos) break;
    values.push_back(text.substr(i + 1, end - i - 1));
    i = end;
  }
  return values;
}

// 读取 Ultralytics 写入 ONNX 的元数据，自动推导类别数/关键点维度。
// best.onnx: kpt_shape=[4,2], names 14 类 -> 4 + 14 + 8 = 26。
ModelLayout readLayout(Ort::Session& session, int output_channels) {
  ModelLayout layout;
  Ort::AllocatorWithDefaultOptions allocator;

  int kpt_count = NUM_KEYPOINTS;
  int kpt_dims = 3;  // 元数据缺失时的保守默认值

  auto metadata = session.GetModelMetadata();

  try {
    auto kpt_shape_ptr = metadata.LookupCustomMetadataMapAllocated("kpt_shape", allocator);
    if (kpt_shape_ptr) {
      const std::vector<int> nums = parseInts(kpt_shape_ptr.get());
      if (nums.size() >= 2 && nums[0] > 0 && (nums[1] == 2 || nums[1] == 3)) {
        kpt_count = nums[0];
        kpt_dims = nums[1];
      }
    }
  } catch (const std::exception&) {
    // 没有 kpt_shape 元数据时继续用默认值
  }

  try {
    auto names_ptr = metadata.LookupCustomMetadataMapAllocated("names", allocator);
    if (names_ptr) layout.class_names = parseQuotedStrings(names_ptr.get());
  } catch (const std::exception&) {
    // 没有 names 元数据时回退到按通道数推导
  }

  if (kpt_count != NUM_KEYPOINTS) {
    throw std::runtime_error("当前程序只支持 4 个关键点，模型 kpt_shape[0]=" +
                             std::to_string(kpt_count));
  }

  // 优先用 names 元数据确定类别数（可兼容 26 通道里带填充的模型）
  if (!layout.class_names.empty()) {
    layout.num_classes = static_cast<int>(layout.class_names.size());
  } else {
    layout.num_classes = output_channels - BOX_VALUES - kpt_count * kpt_dims;
  }

  if (layout.num_classes <= 0) {
    throw std::runtime_error("无法推导类别数，请检查模型的 kpt_shape/names 元数据");
  }
  if (BOX_VALUES + layout.num_classes + kpt_count * kpt_dims > output_channels) {
    throw std::runtime_error("输出通道数不足：4 + " + std::to_string(layout.num_classes) +
                             " 类 + " + std::to_string(kpt_count) + "×" +
                             std::to_string(kpt_dims) + " 关键点 > " +
                             std::to_string(output_channels));
  }

  // 元数据里的类别名不足时补 class_i
  for (int i = static_cast<int>(layout.class_names.size()); i < layout.num_classes; ++i) {
    layout.class_names.push_back("class_" + std::to_string(i));
  }

  layout.kpt_dims = kpt_dims;
  layout.kpt_offset = BOX_VALUES + layout.num_classes;
  return layout;
}

// ---------------- ONNX Runtime 会话 ----------------
// 优先 CUDAExecutionProvider；Append 或 Session 构造失败时回退 CPU。
std::unique_ptr<Ort::Session> createSession(Ort::Env& env, const std::string& model_path,
                                            std::string& provider) {
  const std::vector<std::string> available = Ort::GetAvailableProviders();
  std::string joined;
  for (const std::string& name : available) {
    if (!joined.empty()) joined += ", ";
    joined += name;
  }
  std::cout << "[detect] 可用 provider: " << joined << "\n";

  const bool has_cuda =
      std::find(available.begin(), available.end(), "CUDAExecutionProvider") != available.end();

  if (has_cuda) {
    try {
      Ort::SessionOptions options;
      options.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
      options.SetIntraOpNumThreads(4);
      options.SetInterOpNumThreads(1);

      OrtCUDAProviderOptions cuda_options{};
      cuda_options.device_id = 0;
      options.AppendExecutionProvider_CUDA(cuda_options);

      auto session = std::make_unique<Ort::Session>(env, model_path.c_str(), options);
      provider = "CUDAExecutionProvider";
      std::cout << "[detect] 已启用 CUDAExecutionProvider (device 0)\n";
      return session;
    } catch (const std::exception& e) {
      std::cerr << "[detect] CUDAExecutionProvider 初始化失败，回退 CPU: " << e.what()
                << "\n";
    }
  }

  // 不显式 Append CPU：ONNX Runtime 默认就会使用 CPUExecutionProvider。
  Ort::SessionOptions options;
  options.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
  options.SetIntraOpNumThreads(4);
  options.SetInterOpNumThreads(1);

  auto session = std::make_unique<Ort::Session>(env, model_path.c_str(), options);
  provider = "CPUExecutionProvider";
  std::cout << "[detect] 已启用 CPUExecutionProvider\n";
  return session;
}

}  // namespace

int main(int argc, char** argv) {
  try {
    if (argc < 2) {
      std::cerr << "用法: " << argv[0]
                << " <输入图像或视频> [模型路径] [输出图像路径]\n"
                << "示例: " << argv[0] << " test.jpg\n"
                << "示例: " << argv[0] << " test.jpg model/best.onnx result.jpg\n";
      return 1;
    }

    const std::string input_path = argv[1];
    const std::string model_path = (argc > 2) ? argv[2] : "model/best.onnx";
    const std::string output_path = (argc > 3) ? argv[3] : "result.jpg";

    // ---------------- 1. 读取输入 ----------------
    cv::Mat image = cv::imread(input_path, cv::IMREAD_COLOR);
    if (image.empty()) {
      // 不是图片就尝试当视频读第一帧
      cv::VideoCapture cap(input_path);
      if (cap.isOpened()) cap >> image;
    }
    if (image.empty()) {
      std::cerr << "[detect] 无法读取输入: " << input_path << "\n";
      return 1;
    }
    std::cout << "[detect] 输入图像: " << image.cols << "x" << image.rows << "\n";

    // ---------------- 2. 加载模型 ----------------
    Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "detect");
    std::string provider;
    auto session = createSession(env, model_path, provider);

    Ort::AllocatorWithDefaultOptions allocator;
    const std::string input_name = session->GetInputNameAllocated(0, allocator).get();
    const std::string output_name = session->GetOutputNameAllocated(0, allocator).get();

    const std::vector<int64_t> input_shape =
        session->GetInputTypeInfo(0).GetTensorTypeAndShapeInfo().GetShape();
    const std::vector<int64_t> output_shape =
        session->GetOutputTypeInfo(0).GetTensorTypeAndShapeInfo().GetShape();
    std::cout << "[detect] 模型: " << model_path << "\n"
              << "[detect] 输入 " << input_name << ": " << shapeToString(input_shape) << "\n"
              << "[detect] 输出 " << output_name << ": " << shapeToString(output_shape) << "\n";

    if (input_shape.size() != 4 || input_shape[1] != 3 || input_shape[2] != INPUT_H ||
        input_shape[3] != INPUT_W) {
      throw std::runtime_error("模型输入不是 [1, 3, 960, 960]");
    }
    if (output_shape.size() != 3 || output_shape[1] != OUTPUT_CHANNELS) {
      throw std::runtime_error("模型输出不是 [1, 26, N]");
    }
    const int num_anchors = static_cast<int>(output_shape[2]);
    if (num_anchors != EXPECTED_ANCHORS) {
      std::cerr << "[detect] 警告: anchor 数 " << num_anchors << "，期望 "
                << EXPECTED_ANCHORS << "\n";
    }

    // 从 ONNX 元数据读取真实布局（类别数 / 关键点维度）
    const ModelLayout layout = readLayout(*session, static_cast<int>(output_shape[1]));
    std::cout << "[detect] 布局: " << layout.num_classes << " 类, 4 关键点×"
              << layout.kpt_dims << " 值, 关键点起始索引 " << layout.kpt_offset << "\n"
              << "[detect] 类别:";
    for (const std::string& name : layout.class_names) std::cout << " " << name;
    std::cout << "\n";

    const char* input_names[] = {input_name.c_str()};
    const char* output_names[] = {output_name.c_str()};
    Ort::MemoryInfo memory_info =
        Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);

    // 预热一次，避免把 CUDA 初始化/显存分配算进正式耗时
    {
      std::vector<float> zeros(static_cast<size_t>(3) * INPUT_H * INPUT_W, 0.f);
      std::array<int64_t, 4> warm_shape{1, 3, INPUT_H, INPUT_W};
      Ort::Value tensor = Ort::Value::CreateTensor<float>(
          memory_info, zeros.data(), zeros.size(), warm_shape.data(), warm_shape.size());
      session->Run(Ort::RunOptions{nullptr}, input_names, &tensor, 1, output_names, 1);
      std::cout << "[detect] 模型预热完成\n";
    }

    // ---------------- 3. 预处理 ----------------
    const auto t0 = Clock::now();

    cv::Mat letterboxed;
    float ratio = 1.f;
    cv::Point2f pad;
    letterbox(image, letterboxed, ratio, pad);

    cv::Mat rgb;
    cv::cvtColor(letterboxed, rgb, cv::COLOR_BGR2RGB);

    cv::Mat f;
    rgb.convertTo(f, CV_32F, 1.0 / 255.0);

    std::vector<cv::Mat> planes;
    cv::split(f, planes);
    std::vector<float> input_data(static_cast<size_t>(3) * INPUT_H * INPUT_W);
    const size_t plane_size = static_cast<size_t>(INPUT_H) * INPUT_W;
    for (int c = 0; c < 3; ++c) {
      std::memcpy(input_data.data() + c * plane_size, planes[c].ptr<float>(),
                  plane_size * sizeof(float));
    }

    const auto t1 = Clock::now();

    // ---------------- 4. 推理 ----------------
    const std::array<int64_t, 4> tensor_shape{1, 3, INPUT_H, INPUT_W};
    Ort::Value input_tensor = Ort::Value::CreateTensor<float>(
        memory_info, input_data.data(), input_data.size(), tensor_shape.data(),
        tensor_shape.size());

    std::vector<Ort::Value> outputs = session->Run(
        Ort::RunOptions{nullptr}, input_names, &input_tensor, 1, output_names, 1);

    const auto t2 = Clock::now();

    const std::vector<int64_t> out_shape =
        outputs[0].GetTensorTypeAndShapeInfo().GetShape();
    if (out_shape.size() != 3 || out_shape[1] != OUTPUT_CHANNELS) {
      throw std::runtime_error("推理输出形状异常");
    }
    const int anchors = static_cast<int>(out_shape[2]);
    float* raw = outputs[0].GetTensorMutableData<float>();

    // ---------------- 5. 输出解析 ----------------
    // 原始布局 [26, anchors] -> 转置成 [anchors, 26]
    cv::Mat raw_mat(OUTPUT_CHANNELS, anchors, CV_32F, raw);
    cv::Mat pred;
    cv::transpose(raw_mat, pred);

    std::vector<Detection> detections;
    detections.reserve(64);
    int invisible_kpts = 0;

    for (int i = 0; i < anchors; ++i) {
      const float* row = pred.ptr<float>(i);

      // 索引 4 起是类别分数（数量由模型元数据决定），已经 sigmoid，直接取最大
      float confidence = 0.f;
      int class_id = -1;
      for (int c = 0; c < layout.num_classes; ++c) {
        const float score = row[CLS_OFFSET + c];
        if (score > confidence) {
          confidence = score;
          class_id = c;
        }
      }
      if (confidence < CONF_THRESHOLD) continue;

      Detection d;
      d.confidence = confidence;
      d.class_id = class_id;

      // 索引 0~3：cx, cy, w, h（960 空间像素）
      const float cx = row[0];
      const float cy = row[1];
      const float w = row[2];
      const float h = row[3];
      d.box = cv::Rect2f(cx - w / 2.f, cy - h / 2.f, w, h);

      // 关键点从 layout.kpt_offset 开始，每个占 layout.kpt_dims 个值。
      // best.onnx 的 kpt_dims=2（只有 x,y），因此没有不可见标记。
      for (int k = 0; k < NUM_KEYPOINTS; ++k) {
        const int base = layout.kpt_offset + layout.kpt_dims * k;
        d.kpts[k] = cv::Point2f(row[base], row[base + 1]);
        if (layout.kpt_dims >= 3) {
          d.kpt_visible[k] = row[base + 2] >= KPT_CONF_THRESHOLD;
          if (!d.kpt_visible[k]) ++invisible_kpts;
        } else {
          d.kpt_visible[k] = true;
        }
      }

      detections.push_back(d);
    }

    // ---------------- 6. 按类别 NMS ----------------
    const std::vector<int> keep = nmsPerClass(detections);

    // ---------------- 7. 画框并保存 ----------------
    drawDetections(image, detections, keep, ratio, pad, layout.class_names);

    if (!cv::imwrite(output_path, image)) {
      std::cerr << "[detect] 保存失败: " << output_path << "\n";
      return 1;
    }

    const auto t3 = Clock::now();
    const double pre_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    const double infer_ms = std::chrono::duration<double, std::milli>(t2 - t1).count();
    const double post_ms = std::chrono::duration<double, std::milli>(t3 - t2).count();
    const double total_ms = pre_ms + infer_ms + post_ms;

    std::printf(
        "[detect] provider=%s  detections=%zu  keypoints_invisible=%d\n"
        "[detect] 预处理 %.2f ms | 推理 %.2f ms | 后处理 %.2f ms | 总耗时 %.2f ms "
        "(%.1f FPS)\n"
        "[detect] 结果已保存: %s\n",
        provider.c_str(), keep.size(), invisible_kpts, pre_ms, infer_ms, post_ms,
        total_ms, total_ms > 0.0 ? 1000.0 / total_ms : 0.0, output_path.c_str());

    return 0;
  } catch (const Ort::Exception& e) {
    std::cerr << "[detect] ONNX Runtime 错误: " << e.what() << "\n";
    return 1;
  } catch (const std::exception& e) {
    std::cerr << "[detect] 错误: " << e.what() << "\n";
    return 1;
  }
}
