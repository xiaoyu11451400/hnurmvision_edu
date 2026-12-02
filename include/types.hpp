#pragma once
#include <Eigen/Geometry>
#include <opencv2/core.hpp>
#include <array>
#include <chrono>
#include <string>
#include <vector>

namespace training {
using Clock = std::chrono::steady_clock;
using TimePoint = Clock::time_point;
constexpr double kPi = 3.14159265358979323846;

// IO 提供的算法输入；错误、连接状态和设备模式留在 IO 层。
struct CameraCalibration {
  cv::Mat matrix; // 3x3 CV_64F，相机光学坐标系
  cv::Mat distortion;
  Eigen::Matrix3d camera_to_gimbal = Eigen::Matrix3d::Identity();
  Eigen::Vector3d camera_to_gimbal_translation = Eigen::Vector3d::Zero();
  unsigned width=0, height=0;
  bool valid() const { return !matrix.empty(); }
};

// /tf 中的一条坐标变换：child 坐标系在 parent 坐标系下的位姿。
// 仿真器把 "map" -> "odom" -> "gimbal_link" -> "camera_link"
// -> "camera_optical_frame" 以及 "map" -> "armor_<id>" 全部放进同一条 TFMessage，
// 因此一条消息即可还原任意已发布坐标系之间的相对位姿。
struct TfTransform {
  std::string parent;  // 父坐标系名，对应 header.frame_id
  std::string child;   // 子坐标系名，对应 child_frame_id
  Eigen::Vector3d translation = Eigen::Vector3d::Zero();  // m
  Eigen::Quaterniond rotation = Eigen::Quaterniond::Identity();
};

// 仿真真值（只读，仅用于课业演示中的误差展示，绝不参与滤波）。
struct GroundTruth {
  bool valid = false;
  TimePoint timestamp{};
  std::vector<TfTransform> transforms;  // 本帧 tf 树（可能包含能量机关等无关目标）
};

struct SensorData {
  cv::Mat image;  // CV_8UC3，BGR，独立拥有像素内存
  TimePoint timestamp{};
  Eigen::Quaterniond imu_q = Eigen::Quaterniond::Identity();
  double bullet_speed = 0;  // m/s
  GroundTruth ground_truth;   // /tf 真值，可能无效
};

// 云台当前姿态（来自 /vision_receive_data 的反馈）。
// yaw 是世界系绝对偏航角；pitch 是枪管相对水平面的仰角（抬头为正）。
// 仿真反馈里的 pitch 是云台本体的协议俯仰角，水平时固定为 25°（装配仰角），
// IO 层负责换算成这里的仰角。
struct GimbalState {
  bool valid = false;
  TimePoint timestamp{};  // 该反馈对应的时刻
  double yaw = 0.0;       // rad，世界系
  double pitch = 0.0;     // rad，枪管仰角，抬头为正
};

// 第三讲输出：一块装甲板的图像观测。
struct Armor {
  std::array<cv::Point2f, 4> corners{};  // 左上、右上、右下、左下
  bool large_armor = false;
  int class_id = -1;
  double confidence = 0;
};

// 第四讲输出：当前观测时刻的单目标状态。无目标用 std::nullopt 表示。
struct Target {
  Eigen::Vector3d position = Eigen::Vector3d::Zero();  // m，IMU稳定系中相对云台原点的目标向量
  Eigen::Vector3d velocity = Eigen::Vector3d::Zero();  // m/s，同一坐标系
  // 本帧直接观测（PnP + 无滞后平滑）得到的板心世界坐标。
  // 与 position 的区别：position 是 EKF 状态，跟踪机动时会滞后一帧以上；
  // 这里的量测已用 EKF 速度补偿到本帧时刻，适合用来拟合长时间的运动模型
  // （第五讲的正弦模型），不会把滤波滞后当成目标真的落后。
  bool has_measured_position = false;
  Eigen::Vector3d measured_position = Eigen::Vector3d::Zero();
  // 本帧没有直接观测，position 由跟踪模型外推得到（TEMP_LOST）。
  // 第五讲据此决定是否继续盲射；短暂遮挡时仍然保持云台预测。
  bool predicted = false;
  // 旋转靶太快 / 没有可命中板时，第四讲输出的是旋转中心而不是某块板；
  // 此时云台可以跟中心等待，但不应开火。
  bool centered = false;

  // 旋转靶整车状态（仅 spin 模式有效）。第五讲用它在命中时刻沿圆弧预测
  // 被瞄准板的真实位置，而不是沿当前切线做直线外推。
  bool spin_valid = false;
  Eigen::Vector3d spin_center = Eigen::Vector3d::Zero();
  Eigen::Vector3d spin_center_velocity = Eigen::Vector3d::Zero();
  double spin_radius = 0.0;
  double spin_theta = 0.0;
  double spin_omega = 0.0;

  // 枪口在世界系（原点=云台原点）的位置，来自仿真 /tf 的 gimbal_link->muzzle。
  // 弹道解算必须从真实出膛点起算；固定在代码里的高度补偿只在标定距离下成立，
  // 这里改为每帧按当前云台姿态实时旋转换算。TF 不可用时为空（原点兜底）。
  bool has_muzzle_offset = false;
  Eigen::Vector3d muzzle_offset = Eigen::Vector3d::Zero();
};

// 第五讲输出：绝对角使用 rad，IO 边界统一转换单位和方向。
struct Command {
  bool control = false;
  bool shoot = false;
  double yaw = 0;
  double pitch = 0;
};
}  // namespace training
