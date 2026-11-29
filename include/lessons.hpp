#pragma once
#include "aiming_state.hpp"
#include "types.hpp"
#include "tracking_state.hpp"
#include <optional>
#include <vector>

namespace training {
std::vector<Armor> lesson03_detection(const cv::Mat& image);
// 把检测框和置信度直接绘制在传入的相机图像上（原地修改，不拷贝）
void lesson03_draw_armors(cv::Mat& image, const std::vector<Armor>& armors);
// 第三讲兜底校验：判断装甲板局部图（按角点裁剪或透视拉正）正中间是否有白色数字。
// 用于过滤“跨板误检”假框；ROI 为空或过小时返回 false。
bool verifyArmorDigit(const cv::Mat& roiImg);
std::optional<Target> lesson04_tracking(const std::vector<Armor>& armors,
    TimePoint timestamp, const Eigen::Quaterniond& imu_q, const CameraCalibration& calibration, TrackingState& state);
// 把第四讲的跟踪框、250 ms 预测框和误差文字直接绘制在相机画面上（原地修改）。
// 由 main 在检测框绘制之后调用，保证 PnP 先使用未绘制的原始图像。
void lesson04_draw_tracking(cv::Mat& image, const TrackingState& state);

// 第五讲：弹道解算与开火。
// 三参数版本是课业规定的纯函数接口；带 AimState 的版本由控制线程使用，
// 负责跨帧的延迟统计、丢靶短时预测和重新捕获。
Command lesson05_aiming(const Target& target, TimePoint timestamp, double bullet_speed);
Command lesson05_aiming(const AimInputs& inputs, TimePoint now, AimState& state);
void lesson05_draw_aiming(cv::Mat& image, const AimTelemetry& telemetry);
}  // namespace training
