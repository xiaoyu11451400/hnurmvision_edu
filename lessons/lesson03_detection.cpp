#include <array>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

#include <opencv2/opencv.hpp>
#include <openvino/openvino.hpp>

#include "lessons.hpp"

namespace training {
namespace {

// ---------------- 模型与后处理配置 ----------------
const std::string MODEL_PATH = "model/best.xml";
// 置信度阈值：装甲板在远处像素少，网络得分偏低，0.65 会大面积漏检；
// 先降到 0.35 观察命中率，误检交给第四讲的几何/关联筛选处理。
constexpr float CONF_THRESHOLD = 0.3f;
// NMS 阈值：0.4 对重叠装甲板偏严，放到 0.5（同一辆车相邻板 IoU 通常 < 0.5）
constexpr float NMS_THRESHOLD = 0.5f;
constexpr int INPUT_W = 640;
constexpr int INPUT_H = 640;
constexpr int NUM_KEYPOINTS = 4;  // 每个装甲板 4 个角点，每个点 x,y 两个值

// 是否做 BGR -> RGB 通道交换。
// Ultralytics 训练时把 BGR 图像转成 RGB 送入网络，而 OpenVINO 只做计算、
// 不会自动交换通道，所以这里必须交换。
// 在验证集 200 张图上实测：交换后召回 85.8%，不交换只有 72.6%。
constexpr bool SWAP_RB = true;

constexpr int VIEW_LINE_THICKNESS = 2;
constexpr double VIEW_FONT_SCALE = 0.6;
constexpr int VIEW_FONT_THICKNESS = 2;
// 角点标记：红色实心圆点（半径随画面尺寸固定，方便看清四角位置）
constexpr int VIEW_CORNER_RADIUS = 4;
constexpr int VIEW_CORNER_THICKNESS = cv::FILLED;
// 角点编号文字：比标签小一号，颜色暗一些，避免盖住装甲板本身
constexpr double VIEW_CORNER_FONT_SCALE = 0.4;
constexpr int VIEW_CORNER_FONT_THICKNESS = 1;

// ---------------- 装甲板数字校验（跨板误检兜底） ----------------
// 所有阈值都用相对比例，避免装甲板远近导致绝对像素阈值失效。
// 以下阈值整体放宽：原来的参数在真实画面上会把正常装甲板全部误杀，
// 先保证召回，误检再交给后面讲的几何/关联筛选处理。
constexpr double DIGIT_MIN_AREA_RATIO = 0.001;   // 数字外接矩形至少占 ROI 的 0.1%
// 远处小 ROI（十几像素高）里数字常占整板高度、面积接近 40%；原来的 35%
// 会误杀这类正常目标。放到 90% 后仍能挡住几乎铺满 ROI 的整块板/外框轮廓。
constexpr double DIGIT_MAX_AREA_RATIO = 0.90;
constexpr double DIGIT_CENTER_MIN_X = 0.20;      // 数字中心 X 落在中间 60% 区域
constexpr double DIGIT_CENTER_MAX_X = 0.80;
constexpr double DIGIT_MIN_ASPECT = 0.5;         // 高宽比：透视/倾斜时数字可能偏扁
constexpr double DIGIT_MAX_ASPECT = 10.0;        // 排除过细的竖线噪点
constexpr double DIGIT_MIN_HEIGHT_RATIO = 0.05;  // 数字高度至少占 ROI 的 5%
// 远处目标拉正后的 ROI 只有十几像素高，数字常常顶满整条板（高度占比接近 100%），
// 原来的 0.98 会把这类正常检测全部误杀。整块板本身由面积上限（35%）兜住，
// 这里不再限制最大高度。
constexpr double DIGIT_MAX_HEIGHT_RATIO = 1.0;
constexpr double DIGIT_MIN_FILL_RATIO = 0.08;    // 轮廓面积 / 外接矩形面积
constexpr int DIGIT_MIN_HEIGHT_PX = 5;
// Otsu 失效（过曝 / 几乎全黑）时的固定阈值：比数字亮度低、比底板亮。
// 仿真渲染的数字灰度只有 70 左右，固定阈值只能当作兜底，不能替代 Otsu。
constexpr double DIGIT_FIXED_THRESHOLD = 110.0;

// ---------------- 远距离颜色校验 ----------------
// 只在关键点小到 letterbox 图无法拉正、必须改用原图分辨率校验时启用。
// 真装甲的灯条是"浅色"高亮灯条：蓝方为亮青/蓝，红方为亮红。仿真实测
// 真装甲灯条 V=247~255、S≈250；背景哨站板的灯条是深蓝（V≈175~228），
// 能量机关是橙色，都过不了这道亮度/饱和度门槛。
constexpr int BAR_MIN_VALUE = 235;       // HSV 的 V 下限（0~255）
constexpr int BAR_MIN_SATURATION = 160;  // HSV 的 S 下限
constexpr int BAR_MIN_PIXELS = 3;        // 原图里至少要有这么多灯条像素

// ---------------- 模型加载（整个进程只执行一次） ----------------
// 把 Core / 模型 / InferRequest 封装在一起。
// 注意成员声明顺序：core 必须比 compiled 先构造、后析构。
struct Detector {
  ov::Core core;
  ov::CompiledModel compiled;
  ov::InferRequest request;
  int box_length = 0;       // 每个预测框的输出长度
  int num_classes = 0;      // 类别数（从输出维度推导）
  int kpt_offset = 0;       // 关键点在输出中的起始行

  Detector() {
    // read_model 会自动识别 .xml + 同目录 .bin
    const std::shared_ptr<ov::Model> model = core.read_model(MODEL_PATH);
    compiled = core.compile_model(model, "CPU");
    request = compiled.create_infer_request();

    // 输出形状为 [1, box_length, num_boxes]，例如 [1, 26, 8400]
    const auto shape = compiled.output().get_partial_shape();
    if (shape.size() < 3 || !shape[1].is_static() || !shape[2].is_static()) {
      throw std::runtime_error("[lesson03] 模型输出形状必须是静态的 [1, N, 8400]");
    }
    box_length = static_cast<int>(shape[1].get_length());
    // 输出布局：4(xywh) + num_classes(各类别分数) + 8(4 个关键点 xy)
    num_classes = box_length - 4 - 2 * NUM_KEYPOINTS;
    kpt_offset = 4 + num_classes;
    if (num_classes <= 0) {
      throw std::runtime_error("[lesson03] 模型输出维度异常: " + std::to_string(box_length));
    }
    std::cerr << "[lesson03] 模型输出每行 " << box_length << " 个值（" << num_classes
              << " 类），关键点从索引 " << kpt_offset << " 开始\n";
  }
};

Detector& detector() {
  // C++11 起，函数内 static 局部变量的初始化是线程安全的
  static Detector instance;
  return instance;
}

// ---------------- 预处理：Letterbox ----------------
// 保持长宽比缩放，再把图像居中放进 640x640 的灰色画布。
// ratio 返回缩放比例，pad 返回左上角填充宽度，用于后处理逆映射。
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

// ---------------- IoU ----------------
float iou(const cv::Rect2f& a, const cv::Rect2f& b) {
  const float inter_w = std::min(a.x + a.width, b.x + b.width) - std::max(a.x, b.x);
  const float inter_h = std::min(a.y + a.height, b.y + b.height) - std::max(a.y, b.y);
  if (inter_w <= 0.f || inter_h <= 0.f) return 0.f;
  const float inter = inter_w * inter_h;
  const float uni = a.width * a.height + b.width * b.height - inter;
  return uni > 0.f ? inter / uni : 0.f;
}

// ---------------- 可视化：四角连线 + 类别与置信度 ----------------
// 在 image 上原地绘制；corners 是浮点坐标，画线前转成整数像素。
void drawArmors(cv::Mat& image, const std::vector<Armor>& armors) {
  for (const Armor& armor : armors) {
    std::array<cv::Point, 4> pts{};
    for (int i = 0; i < 4; ++i) {
      pts[i] = cv::Point(cvRound(armor.corners[i].x), cvRound(armor.corners[i].y));
    }
    const cv::Scalar green(0, 255, 0);
    for (int i = 0; i < 4; ++i) {
      cv::line(image, pts[i], pts[(i + 1) % 4], green, VIEW_LINE_THICKNESS);
    }
    // 四个角点：红色实心圆 + 序号（1=左上 2=右上 3=右下 4=左下，
    // 与 Armor.corners 的顺序一致，方便核对 PnP 使用的点序是否正确）
    const cv::Scalar corner_color(0, 0, 255);
    for (int i = 0; i < 4; ++i) {
      cv::circle(image, pts[i], VIEW_CORNER_RADIUS, corner_color, VIEW_CORNER_THICKNESS);
      const std::string index = std::to_string(i + 1);
      cv::putText(image, index, cv::Point(pts[i].x + VIEW_CORNER_RADIUS + 2, pts[i].y - 2),
                  cv::FONT_HERSHEY_SIMPLEX, VIEW_CORNER_FONT_SCALE, corner_color,
                  VIEW_CORNER_FONT_THICKNESS);
    }
    // 文字放在左上角点的左上方，保留两位小数
    char label[64];
    std::snprintf(label, sizeof(label), "%d %.2f", armor.class_id, armor.confidence);
    const cv::Point text_org(pts[0].x, std::max(pts[0].y - 8, 20));
    cv::putText(image, label, text_org, cv::FONT_HERSHEY_SIMPLEX, VIEW_FONT_SCALE, green,
                VIEW_FONT_THICKNESS);
  }
}

// ---------------- 按角点把装甲板透视拉正 ----------------
// kpts 是模型输出的 4 个关键点，顺序为 左上、左下、右下、右上（letterbox 坐标系）。
// 输出统一为左上、右上、右下、左下的矩形 ROI，供 verifyArmorDigit 使用。
// 边长按原四边形估计；过大的装甲板等比缩小，保证校验始终在很小的图上进行。
cv::Mat warpArmorRoi(const cv::Mat& image, const std::array<cv::Point2f, 4>& kpts) {
  constexpr float kMaxSide = 160.f;  // 拉正后的最长边上限（像素）
  constexpr float kMinSide = 8.f;    // 低于此尺寸数字只有几个像素，校验没有意义

  const auto dist = [](const cv::Point2f& a, const cv::Point2f& b) {
    return static_cast<float>(cv::norm(a - b));
  };
  // 上边 0-3、下边 1-2、左边 0-1、右边 3-2 取平均，抵消轻微透视误差
  const float width = 0.5f * (dist(kpts[0], kpts[3]) + dist(kpts[1], kpts[2]));
  const float height = 0.5f * (dist(kpts[0], kpts[1]) + dist(kpts[3], kpts[2]));
  if (width < kMinSide || height < kMinSide) return cv::Mat();

  // 只缩小不放大，且宽高用同一比例，避免长宽比被改变
  const float scale = std::min(1.f, kMaxSide / std::max(width, height));
  const int dst_w = std::max(cvRound(width * scale), 1);
  const int dst_h = std::max(cvRound(height * scale), 1);

  // 模型关键点顺序是 左上、左下、右下、右上；目标矩形要求 左上、右上、右下、左下
  const std::vector<cv::Point2f> src = {kpts[0], kpts[3], kpts[2], kpts[1]};
  const std::vector<cv::Point2f> dst = {
      cv::Point2f(0.f, 0.f),
      cv::Point2f(static_cast<float>(dst_w - 1), 0.f),
      cv::Point2f(static_cast<float>(dst_w - 1), static_cast<float>(dst_h - 1)),
      cv::Point2f(0.f, static_cast<float>(dst_h - 1))};

  cv::Mat roi;
  cv::warpPerspective(image, roi, cv::getPerspectiveTransform(src, dst), cv::Size(dst_w, dst_h),
                      cv::INTER_LINEAR);
  return roi;
}

}  // namespace

// 在第二讲订阅到的原始相机图像上原地绘制；由 main 调用，绘制后仍在原显示窗口输出。
void lesson03_draw_armors(cv::Mat& image, const std::vector<Armor>& armors) {
  if (!image.empty()) drawArmors(image, armors);
}

// 轻量级数字校验：要求装甲板中间必须有一个比底板亮的数字（实车画面里是白色灯箱）。
// roiImg 是已经按角点透视拉正（或直接裁剪）的装甲板局部图。
// 返回 true 表示找到了符合几何条件的数字；false 说明中间只有黑色缝隙/噪声，
// 很可能是网络把两块相邻装甲板之间的区域误当成了一块板。
// 全程只做小尺寸 ROI 上的灰度化、阈值和轮廓分析，耗时在微秒级。
// reason 非空时写入第一个拒绝原因（调试用），成功时写入 "ok"。
namespace {
// 远距离兜底：检测框里是否含有"浅色灯条"像素。
// 蓝方灯条取 H∈[70,135]（青~蓝），红方取 H≤15 或 H≥165；并要求高亮、高饱和。
// 直接在原始分辨率图上裁剪，远处目标也还有几十个像素，比 letterbox 图可靠。
bool hasBrightLightBar(const cv::Mat& bgr, const cv::Rect& box) {
  if (bgr.empty()) return false;
  const cv::Rect roi = box & cv::Rect(0, 0, bgr.cols, bgr.rows);
  if (roi.width < 2 || roi.height < 2) return false;

  cv::Mat hsv;
  cv::cvtColor(bgr(roi), hsv, cv::COLOR_BGR2HSV);

  cv::Mat blue, red_low, red_high;
  cv::inRange(hsv, cv::Scalar(70, BAR_MIN_SATURATION, BAR_MIN_VALUE),
              cv::Scalar(135, 255, 255), blue);
  cv::inRange(hsv, cv::Scalar(0, BAR_MIN_SATURATION, BAR_MIN_VALUE), cv::Scalar(15, 255, 255),
              red_low);
  cv::inRange(hsv, cv::Scalar(165, BAR_MIN_SATURATION, BAR_MIN_VALUE), cv::Scalar(180, 255, 255),
              red_high);

  const int count = cv::countNonZero(blue) + cv::countNonZero(red_low) + cv::countNonZero(red_high);
  return count >= BAR_MIN_PIXELS;
}

bool findDigitContour(const cv::Mat& binary, const char** reason);

bool verifyArmorDigitImpl(const cv::Mat& roiImg, const char** reason) {
  const auto fail = [reason](const char* why) {
    if (reason) *reason = why;
    return false;
  };
  // 过于细小的 ROI 没有足够的像素容纳数字，直接判负。
  if (roiImg.empty() || roiImg.cols < 8 || roiImg.rows < 8) return fail("tiny_roi");

  // ---------------- 1. 灰度化 ----------------
  cv::Mat gray;
  if (roiImg.channels() == 3) {
    cv::cvtColor(roiImg, gray, cv::COLOR_BGR2GRAY);
  } else if (roiImg.channels() == 4) {
    cv::cvtColor(roiImg, gray, cv::COLOR_BGRA2GRAY);
  } else {
    gray = roiImg;
  }
  if (gray.depth() != CV_8U) {
    cv::Mat gray8;
    gray.convertTo(gray8, CV_8U);
    gray = gray8;
  }

  // 3x3 高斯模糊：抹掉灯条边缘的锯齿和传感器噪点，避免它们被当成轮廓。
  // 核很小，不会把数字笔画糊掉。
  cv::Mat smoothed;
  cv::GaussianBlur(gray, smoothed, cv::Size(3, 3), 0);

  // ---------------- 2/3/4. 二值化 -> 找轮廓 -> 几何校验 ----------------
  // 数字在仿真和实车画面里的亮度差得很远：实车里数字是灯箱，接近高亮白；
  // 仿真实测数字灰度只有 70 左右（比两侧灯条的 110~170 还暗）。
  // 因此这里两套二值化各试一次，任意一套能找到几何合格的数字就通过：
  //   1) Otsu：正常画面（数字比底板亮、直方图双峰）几乎总能切对；
  //   2) 固定阈值：ROI 过曝或几乎全黑、Otsu 失效时的兜底。
  // 注意不能像旧代码那样"先看白色占比再二选一"：小 ROI 里数字加左右灯条
  // 本来就占接近一半面积，白色占比 0.5 是正常值，旧逻辑会误判成过曝切到
  // 固定阈值，把 70 灰度的数字整块丢掉，导致移动靶时检测时有时无。
  cv::Mat otsu_binary;
  cv::threshold(smoothed, otsu_binary, 0, 255, cv::THRESH_BINARY | cv::THRESH_OTSU);
  const char* otsu_reason = nullptr;
  if (findDigitContour(otsu_binary, &otsu_reason)) {
    if (reason) *reason = "ok";
    return true;
  }

  cv::Mat fixed_binary;
  cv::threshold(smoothed, fixed_binary, DIGIT_FIXED_THRESHOLD, 255, cv::THRESH_BINARY);
  if (findDigitContour(fixed_binary, nullptr)) {
    if (reason) *reason = "ok";
    return true;
  }

  // 两套都失败：报告 Otsu 路线的原因（通常更能反映真实画面情况）
  return fail(otsu_reason ? otsu_reason : "no_contour");
}

// 在二值图上寻找符合几何条件的数字轮廓（验证逻辑的主体）。
// binary 是 CV_8UC1、非零即"亮"；reason 非空时写入第一个拒绝原因，成功写 "ok"。
bool findDigitContour(const cv::Mat& binary, const char** reason) {
  const auto fail = [reason](const char* why) {
    if (reason) *reason = why;
    return false;
  };
  // RETR_EXTERNAL：只要外层轮廓，数字内部的孔洞（0/6/8/9）不用管。
  std::vector<std::vector<cv::Point>> contours;
  cv::findContours(binary, contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);

  const double roi_w = static_cast<double>(binary.cols);
  const double roi_h = static_cast<double>(binary.rows);
  const double roi_area = roi_w * roi_h;

  const char* first_reason = nullptr;  // 只用于调试：记录第一个被剔除的原因
  const auto skip = [&first_reason](const char* why) {
    if (!first_reason) first_reason = why;
  };
  for (const std::vector<cv::Point>& contour : contours) {
    const cv::Rect box = cv::boundingRect(contour);
    if (box.width <= 0 || box.height <= 0) {
      skip("empty_box");
      continue;
    }

    // 高宽比：数字是竖长的，扁平的横向亮边（灯条、装甲板外框）在这里被剔除。
    const double aspect = static_cast<double>(box.height) / box.width;
    if (aspect < DIGIT_MIN_ASPECT || aspect > DIGIT_MAX_ASPECT) {
      skip("aspect");
      continue;
    }

    // 面积：太小是噪点，太大是灯条或整块装甲板。
    const double box_area = static_cast<double>(box.width) * box.height;
    if (box.height < DIGIT_MIN_HEIGHT_PX) {
      skip("height_px");
      continue;
    }
    if (box_area < roi_area * DIGIT_MIN_AREA_RATIO) {
      skip("area_min");
      continue;
    }
    if (box_area > roi_area * DIGIT_MAX_AREA_RATIO) {
      skip("area_max");
      continue;
    }

    // 高度占比：数字应明显高于噪点，又不能几乎占满整板。
    const double height_ratio = box.height / roi_h;
    if (height_ratio < DIGIT_MIN_HEIGHT_RATIO) {
      skip("height_ratio_min");
      continue;
    }
    if (height_ratio > DIGIT_MAX_HEIGHT_RATIO) {
      skip("height_ratio_max");
      continue;
    }

    // 位置：真正的数字一定在图像正中间。跨板错位框的中间是两块板之间的
    // 黑色缝隙；即使左右灯条边缘被二值化成白色，它们的中心也不在中间区间。
    const double center_x = box.x + box.width * 0.5;
    if (center_x < roi_w * DIGIT_CENTER_MIN_X) {
      skip("center_x_min");
      continue;
    }
    if (center_x > roi_w * DIGIT_CENTER_MAX_X) {
      skip("center_x_max");
      continue;
    }

    // 填充率：数字笔画应占外接矩形的大半；细线条噪声只占很小一部分。
    const double fill_ratio = cv::contourArea(contour) / box_area;
    if (fill_ratio < DIGIT_MIN_FILL_RATIO) {
      skip("fill_ratio");
      continue;
    }

    if (reason) *reason = "ok";
    return true;
  }

  return fail(first_reason ? first_reason : "no_contour");
}
}  // namespace

bool verifyArmorDigit(const cv::Mat& roiImg) { return verifyArmorDigitImpl(roiImg, nullptr); }

// 第三讲：装甲板检测
// 输入：不可修改的 CV_8UC3 BGR 图像。
// 输出：Armor 列表；角点顺序为左上、右上、右下、左下，单位为像素。
// 图像坐标原点在左上；无法识别编号时 class_id=-1；没有装甲板时返回空列表。
std::vector<Armor> lesson03_detection(const cv::Mat& image) {
  std::vector<Armor> armors;
  if (image.empty()) return armors;

  Detector& det = detector();

  // ---------------- 1. 图像预处理 ----------------
  cv::Mat letterboxed;
  float ratio = 1.f;
  cv::Point2f pad;
  letterbox(image, letterboxed, ratio, pad);

  cv::Mat rgb;
  if (SWAP_RB) {
    cv::cvtColor(letterboxed, rgb, cv::COLOR_BGR2RGB);
  } else {
    rgb = letterboxed;
  }

  // 归一化到 [0, 1] 并转为 float32
  cv::Mat f;
  rgb.convertTo(f, CV_32F, 1.0 / 255.0);

  // HWC -> NCHW：split 出 3 个通道，再依次拼进连续内存
  std::vector<cv::Mat> planes;
  cv::split(f, planes);
  std::vector<float> input_data(static_cast<size_t>(3) * INPUT_H * INPUT_W);
  const size_t plane_size = static_cast<size_t>(INPUT_H) * INPUT_W;
  for (int c = 0; c < 3; ++c) {
    std::memcpy(input_data.data() + c * plane_size, planes[c].ptr<float>(),
                plane_size * sizeof(float));
  }

  // 用连续内存包装成 OpenVINO 张量，避免额外拷贝
  ov::Tensor input_tensor(ov::element::f32, {1, 3, INPUT_H, INPUT_W}, input_data.data());
  det.request.set_input_tensor(input_tensor);

  // ---------------- 2. 推理 ----------------
  det.request.infer();

  const ov::Tensor output = det.request.get_output_tensor();  // [1, box_length, num_boxes]
  const ov::Shape& shape = output.get_shape();
  const int num_boxes = static_cast<int>(shape[2]);
  const float* data = output.data<const float>();

  // 输出按行存放：第 row 个属性、第 i 个预测框位于 data[row * num_boxes + i]
  const auto at = [data, num_boxes](int row, int i) {
    return data[static_cast<size_t>(row) * num_boxes + i];
  };

  // Letterbox 逆映射：x_in = x_orig * ratio + pad.x  =>  x_orig = (x_in - pad.x) / ratio
  const auto toOriginal = [ratio, pad](const cv::Point2f& p) {
    return cv::Point2f((p.x - pad.x) / ratio, (p.y - pad.y) / ratio);
  };

  // ---------------- 3. 遍历预测框，按置信度过滤 ----------------
  struct Detection {
    cv::Rect2f box;                     // 640x640 letterbox 坐标系下的 xywh
    float confidence = 0.f;
    int class_id = -1;
    std::array<cv::Point2f, 4> kpts{};  // 640x640 letterbox 坐标系下的关键点
  };
  std::vector<Detection> detections;

  // ---------------- 调试：神经网络原始输出 ----------------
  // 设置环境变量 LESSON03_DEBUG=1 后，每帧打印"过阈值前"得分最高的若干候选，
  // 用来判断网络到底是没认出来（最高分都很低），还是认出来了但被阈值/类别过滤掉。
  const bool debug = std::getenv("LESSON03_DEBUG") != nullptr;
  float debug_top_score = 0.f;
  int debug_top_class = -1;
  int debug_above_threshold = 0;
  int debug_digit_rejected = 0;
  int debug_empty_warp = 0;
  int debug_color_rejected = 0;

  for (int i = 0; i < num_boxes; ++i) {
    // 索引 4 起是各类别分数（单类别模型时索引 4 就是置信度）。
    // 取最大类别分数作为该框的置信度和类别。
    float confidence = 0.f;
    int class_id = -1;
    for (int c = 0; c < det.num_classes; ++c) {
      const float score = at(4 + c, i);
      if (score > confidence) {
        confidence = score;
        class_id = c;
      }
    }
    if (debug) {
      if (confidence > debug_top_score) {
        debug_top_score = confidence;
        debug_top_class = class_id;
      }
      if (confidence >= CONF_THRESHOLD) ++debug_above_threshold;
    }

    if (confidence < CONF_THRESHOLD) continue;

    Detection d;
    d.confidence = confidence;
    d.class_id = class_id;

    // xywh（中心点 + 宽高）转 xywh（左上角 + 宽高）
    const float cx = at(0, i), cy = at(1, i), w = at(2, i), h = at(3, i);
    d.box = cv::Rect2f(cx - w / 2.f, cy - h / 2.f, w, h);

    // 索引 kpt_offset ~ kpt_offset+7 是 4 个关键点的 x,y
    for (int k = 0; k < NUM_KEYPOINTS; ++k) {
      d.kpts[k] = cv::Point2f(at(det.kpt_offset + 2 * k, i), at(det.kpt_offset + 2 * k + 1, i));
    }

    // ---------------- 跨板误检兜底：装甲板中间必须有白色数字 ----------------
    // 用关键点把检测框透视拉正后做轻量几何校验。返回 false 说明中间只有
    // 两块装甲板之间的黑色缝隙，是典型的跨板误检，直接丢弃（不再参与 NMS）。
    //
    // 拉正先用 letterbox 图；失败再退回原始分辨率图。远处装甲板在 640x640 的
    // letterbox 图上只剩 12x5 px 左右，高度不足 warpArmorRoi 的 8 px 下限，
    // 但原图（1440x1080）上同一块板还有 27x11 px，足够做数字校验。只按 letterbox
    // 尺寸判断会把远处目标整片丢掉；改用原图分辨率校验，再在下面加一道颜色门槛
    // 区分"真装甲的浅色灯条"和"背景的深色/橙色亮板"。
    std::array<cv::Point2f, NUM_KEYPOINTS> kpts_orig{};
    for (int k = 0; k < NUM_KEYPOINTS; ++k) kpts_orig[k] = toOriginal(d.kpts[k]);

    cv::Mat armor_roi = warpArmorRoi(letterboxed, d.kpts);
    bool used_original_scale = false;
    if (armor_roi.empty()) {
      armor_roi = warpArmorRoi(image, kpts_orig);
      used_original_scale = !armor_roi.empty();
    }
    if (armor_roi.empty()) {
      // 原始分辨率下都凑不出 8 px 板面：要么目标真的太小，要么是背景亮板
      // （能量机关、哨站塔图形）。这个尺寸下数字校验和 PnP 都不可用，丢弃。
      if (debug) {
        ++debug_empty_warp;
        std::fprintf(stderr, "[lesson03][dbg]   reject empty_warp box=%.1fx%.1f class=%d\n",
                     d.box.width, d.box.height, d.class_id);
      }
      continue;
    }

    // 远距离路径（letterbox 图放不下、改在原图上校验）再加一道颜色门槛：
    // 框里必须有高亮、高饱和的浅色灯条。背景哨站板的深蓝灯条和橙色能量机关
    // 会被挡掉；真装甲的浅色灯条 V 接近 255，能稳定通过。
    if (used_original_scale) {
      const int margin = 2;  // 原图像素；防止检测框略微内缩切掉灯条
      const cv::Rect box_orig(
          cvRound((d.box.x - pad.x) / ratio) - margin,
          cvRound((d.box.y - pad.y) / ratio) - margin,
          cvRound(d.box.width / ratio) + 2 * margin,
          cvRound(d.box.height / ratio) + 2 * margin);
      if (!hasBrightLightBar(image, box_orig)) {
        if (debug) {
          ++debug_color_rejected;
          std::fprintf(stderr, "[lesson03][dbg]   reject dim_bar box=%.1fx%.1f class=%d\n",
                       d.box.width, d.box.height, d.class_id);
        }
        continue;
      }
    }
    const char* reject_reason = nullptr;
    if (!verifyArmorDigitImpl(armor_roi, debug ? &reject_reason : nullptr)) {
      if (debug) {
        ++debug_digit_rejected;
        // 调试：把前若干个被拒的 ROI 存下来，方便肉眼确认是不是校验本身误杀。
        static int dumped = 0;
        if (dumped < 40) {
          char path[96];
          std::snprintf(path, sizeof(path), "/tmp/lesson03_roi_%02d_%s.png", dumped++,
                        reject_reason ? reject_reason : "unknown");
          cv::imwrite(path, armor_roi);
          std::fprintf(stderr, "[lesson03][dbg]   reject roi=%dx%d reason=%s\n", armor_roi.cols,
                       armor_roi.rows, reject_reason ? reject_reason : "unknown");
        }
      }
      continue;
    }
    detections.push_back(d);
  }

  // ---------------- 4. NMS（非极大值抑制） ----------------
  // 按置信度从高到低排序，逐个保留，并抑制与其 IoU 超过阈值的低分框。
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
      if (!suppressed[other] && iou(detections[idx].box, detections[other].box) > NMS_THRESHOLD) {
        suppressed[other] = true;
      }
    }
  }

  // ---------------- 5. 坐标逆映射 ----------------
  // toOriginal 已在推理后定义（数字校验的远距离兜底也要用）。
  // 训练标注的关键点顺序是 左上、左下、右下、右上（见 armor_pose.yaml 中
  // flip_idx: [3, 2, 1, 0]，水平翻转后顺序不变）。Armor 要求
  // 左上、右上、右下、左下，所以这里重排索引。
  // 实测不重排时平均角点误差从 6.5px 增大到 34.8px。
  constexpr int kCornerOrder[NUM_KEYPOINTS] = {0, 3, 2, 1};

  armors.reserve(keep.size());
  for (const int idx : keep) {
    const Detection& d = detections[idx];

    Armor armor;
    armor.confidence = d.confidence;
    armor.class_id = d.class_id;
    for (int k = 0; k < NUM_KEYPOINTS; ++k) {
      armor.corners[k] = toOriginal(d.kpts[kCornerOrder[k]]);
    }

    // 大小板判断：Pose 模型不直接输出该属性，这里按角点包围框的宽高比近似：
    // 小装甲板接近 1:1，大装甲板接近 2:1。阈值可按实际数据调整。
    const cv::Rect2f kpt_box = cv::boundingRect(
        std::vector<cv::Point2f>(armor.corners.begin(), armor.corners.end()));
    armor.large_armor = kpt_box.width > 0 && kpt_box.height > 0 &&
                        (kpt_box.width / kpt_box.height) > 1.5f;

    armors.push_back(armor);
  }

  // 按置信度降序返回，调用方可以直接取第一个作为最可信目标
  std::sort(armors.begin(), armors.end(),
            [](const Armor& a, const Armor& b) { return a.confidence > b.confidence; });

  if (debug) {
    // 每帧一行：最高原始分/类别、过阈值框数、NMS 后框数
    std::fprintf(stderr,
                 "[lesson03][dbg] top_score=%.3f top_class=%d above_thr(%.2f)=%d "
                 "digit_rejected=%d empty_warp=%d dim_bar=%d nms_kept=%d\n",
                 debug_top_score, debug_top_class, static_cast<double>(CONF_THRESHOLD),
                 debug_above_threshold, debug_digit_rejected, debug_empty_warp,
                 debug_color_rejected, static_cast<int>(keep.size()));
    for (const Armor& armor : armors) {
      // 中心点用原始图像坐标，方便在窗口里对照误检落在了画面哪个位置
      // （例如背景哨站板在画面左右两侧，真目标始终在中间）。
      float cx = 0.f, cy = 0.f;
      for (const cv::Point2f& p : armor.corners) {
        cx += p.x * 0.25f;
        cy += p.y * 0.25f;
      }
      std::fprintf(stderr,
                   "[lesson03][dbg]   armor class=%d score=%.3f large=%d cx=%.0f cy=%.0f\n",
                   armor.class_id, armor.confidence, static_cast<int>(armor.large_armor), cx, cy);
    }
  }

  // ---------------- 6. 可视化 ----------------
  // 绘制交给 main 在原始相机图像上完成（lesson03_draw_armors），
  // 这里只返回检测结果，保证第四讲 PnP 拿到的是未绘制的图像。
  return armors;
}
}  // namespace training
