#pragma once

#include "types.hpp"

#include <Eigen/Core>
#include <Eigen/Geometry>

#include <array>
#include <cmath>
#include <deque>
#include <vector>

namespace training {
// 仅第四讲使用；由学员设计跨帧状态，其余讲不接收它。

// ---------------------------------------------------------------------------
// 跟踪阶段（状态机）
//
//   LOST       当前没有锁定目标，每帧在候选板里重新挑选
//   DETECTING  刚刚发现候选目标，需要连续若干帧都选中"同一块"板子才允许锁定
//   TRACKING   已锁定，每帧做 EKF 更新
//   TEMP_LOST  锁定后暂时看不到目标：只用 EKF 外推；在宽限时间内重新看到同一块
//              板子就回到 TRACKING，否则退回 LOST
//
// 这样做的目的（见讲义"*状态机"）：避免相邻两帧在几块板子之间来回横跳，
// 把"当前在看的这块板"显式记录下来。
// ---------------------------------------------------------------------------
enum class TrackPhase { kLost, kDetecting, kTracking, kTempLost };

// 一块装甲板的完整观测：筛选通过、PnP 成功、并换算到世界系后的结果。
struct ArmorObservation {
  Armor armor;                                 // 第三讲的原始观测（需重投影时用）
  cv::Vec3d rvec{};                            // 装甲板系 -> 相机光学系 的旋转向量
  Eigen::Vector3d tvec_camera = Eigen::Vector3d::Zero();      // 板中心在相机光学系，m
  Eigen::Vector3d position_world = Eigen::Vector3d::Zero();   // 板中心在 IMU 稳定系，m
  double reprojection_rms_px = 0.0;            // PnP 重投影均方根误差（像素）
  double range_m = 0.0;                        // 到云台原点的距离，m
  int threat_rank = 2;                         // 威胁优先级，数字越小越优先
  double half_w = 0.0;                         // 本次解算采用的装甲板半宽，m
  double half_h = 0.0;                         // 本次解算采用的装甲板半高，m
  // 这块板法线在世界系中的方位角（= 观测对应的 EKF 偏航状态），rad
  double plate_yaw = 0.0;
};

// ---------------------------------------------------------------------------
// 旋转模型扩展卡尔曼滤波器（车体中心 + 偏航角/角速度）
//
// 为什么不再直接用板中心做匀速滤波：
//   一块装甲板绕车体中心做圆周运动。若只对被观测的这块板做匀速模型，目标原地旋转时
//   板中心在横向上快速摆动，匀速外推会把 250 ms 后的位置推出去（表现为橙框甩到车体外侧）。
//
// 状态 x = [cx, cy, cz, vx, vy, vz, psi, omega]^T
//   (cx,cy,cz) 车体中心在世界系（IMU 稳定系，x 前、y 左、z 上，原点在云台原点）的位置，m
//   (vx,vy,vz) 车体平移速度，m/s
//   psi        车体偏航角（绕 z 轴），rad
//   omega      偏航角速度，rad/s
//
// 过程模型：平移匀速 + 偏航匀角速度
//   c_{k+1} = c_k + v_k * dt
//   v_{k+1} = v_k
//   psi_{k+1} = psi_k + omega_k * dt
//   omega_{k+1} = omega_k
// 过程噪声：平移侧为白噪声加速度；偏航侧为白噪声角加速度（含少量随机游走）。
//
// 观测模型（EKF 的关键，强非线性）：
//   观测 z 是"某块装甲板中心"在相机系下的位置。车体中心与板中心的关系为
//       p_armor_world = c + Rz(psi) * lever
//   其中 lever 是该装甲板在"车体偏航角为 0"时相对车体中心的偏移（车体系下，m）。
//   于是
//       h(x) = A * (c + Rz(psi) * lever) + b
//       A = R_c2g^T * R_gimbal_^T          （世界 -> 相机 的旋转）
//       b = -R_c2g^T * t_c2g                （相机外参平移部分）
//   对 psi 求导：
//       d(Rz(psi) lever)/d psi = Rz(psi) * [-lever.y, lever.x, 0]^T
//   因此雅可比 H（3x8）里，psi 那一列是 A * 上述导数，其余列全为 0。
//   这正是"扩展"卡尔曼滤波的含义：H 随状态（psi）逐帧变化。
// ---------------------------------------------------------------------------
struct TargetEkf {
  using Vec8 = Eigen::Matrix<double, 8, 1>;
  using Mat8 = Eigen::Matrix<double, 8, 8>;

  // 初始不确定度
  static constexpr double kInitialPositionVariance = 0.05 * 0.05;  // m^2
  static constexpr double kInitialVelocityVariance = 1.0;          // (m/s)^2
  static constexpr double kInitialYawVariance = kPi * kPi;         // rad^2，未观测前完全未知
  static constexpr double kInitialOmegaVariance = 9.0;             // (rad/s)^2，±3 rad/s

  Vec8 x = Vec8::Zero();
  Mat8 P = Mat8::Identity();
  bool initialized = false;

  // 用第一帧观测初始化：已知该板相对车体中心的 offset（含其朝向），
  // 反推出车体中心的位置与一个"与观测一致"的偏航角假设。
  void reset(const Eigen::Vector3d& armor_position_world, const Eigen::Vector3d& offset_world) {
    x.setZero();
    x.head<3>() = armor_position_world - offset_world;  // 车体中心
    P.setZero();
    P.topLeftCorner<3, 3>() = Eigen::Matrix3d::Identity() * kInitialPositionVariance;
    P.block<3, 3>(3, 3) = Eigen::Matrix3d::Identity() * kInitialVelocityVariance;
    P(6, 6) = kInitialYawVariance;
    P(7, 7) = kInitialOmegaVariance;
    initialized = true;
  }

  // 由偏航角构造绕 z 的旋转矩阵
  static Eigen::Matrix3d rz(double psi) {
    Eigen::Matrix3d m = Eigen::Matrix3d::Identity();
    const double c = std::cos(psi);
    const double s = std::sin(psi);
    m(0, 0) = c; m(0, 1) = -s;
    m(1, 0) = s; m(1, 1) = c;
    return m;
  }

  // 由车体中心 + 偏航角 + 偏移量算出板中心（世界系）
  static Eigen::Vector3d armorPosition(const Eigen::Vector3d& center, double psi,
                                       const Eigen::Vector3d& lever) {
    return center + rz(psi) * lever;
  }

  // 时间更新。dt 单位 s；accel_var 单位 (m/s^2)^2；yaw_accel_var 单位 (rad/s^2)^2。
  void predict(double dt, double accel_var, double yaw_accel_var) {
    if (!initialized || dt <= 0.0) return;

    Mat8 F = Mat8::Identity();
    F.block<3, 3>(0, 3) = Eigen::Matrix3d::Identity() * dt;  // c += v*dt
    F(6, 7) = dt;                                            // psi += omega*dt

    Mat8 Q = Mat8::Zero();
    const double q = accel_var;
    Q.block<3, 3>(0, 0) = Eigen::Matrix3d::Identity() * (0.25 * dt * dt * dt * dt * q);
    Q.block<3, 3>(0, 3) = Eigen::Matrix3d::Identity() * (0.5 * dt * dt * dt * q);
    Q.block<3, 3>(3, 0) = Q.block<3, 3>(0, 3);
    Q.block<3, 3>(3, 3) = Eigen::Matrix3d::Identity() * (dt * dt * q);
    // 偏航通道：白噪声角加速度 + 角速度随机游走
    const double qy = yaw_accel_var;
    Q(6, 6) = 0.25 * dt * dt * dt * dt * qy + kOmegaRandomWalk * dt * dt * dt;
    Q(6, 7) = 0.5 * dt * dt * dt * qy;
    Q(7, 6) = Q(6, 7);
    Q(7, 7) = dt * dt * qy + kOmegaRandomWalk * dt;

    x = F * x;
    P = F * P * F.transpose() + Q;
  }

  // 量测更新。z_camera 为 PnP 得到的板中心（相机系），
  // A/b 为世界->相机的仿射观测函数参数，lever 为观测板相对车体中心的偏移（车体系）。
  // 返回 false 表示被马氏距离门限拒绝。
  bool update(const Eigen::Vector3d& z_camera, const Eigen::Matrix3d& A,
              const Eigen::Vector3d& b, const Eigen::Vector3d& lever, double sigma_position,
              double gate_chi2, double lever_sigma, const Eigen::Vector3d& lever_point) {
    if (!initialized) return false;

    const Eigen::Vector3d c = x.head<3>();
    const double psi = x(6);
    const Eigen::Matrix3d R = rz(psi);
    const Eigen::Vector3d h = A * (c + R * lever) + b;

    Eigen::Matrix<double, 3, 8> H = Eigen::Matrix<double, 3, 8>::Zero();
    H.leftCols<3>() = A;  // d h / d c
    // d h / d psi = A * Rz(psi) * [-lever.y, lever.x, 0]
    const Eigen::Vector3d dRzLever(-lever.y(), lever.x(), 0.0);
    H.col(6) = A * R * dRzLever;

    const Eigen::Vector3d y = z_camera - h;
    Eigen::Matrix3d Rm = Eigen::Matrix3d::Identity() * (sigma_position * sigma_position);

    // 装甲板偏移量的量测协方差：把"是哪块板"的不确定性（lever_sigma，m）折算到观测空间，
    // 近似为沿视线切向的额外方差（板号不同主要改变横向位置）。
    if (lever_sigma > 0.0 && lever_point.squaredNorm() > 1e-9) {
      const Eigen::Vector3d los = lever_point.normalized();
      const Eigen::Matrix3d tangent = Eigen::Matrix3d::Identity() - los * los.transpose();
      Rm += tangent * (lever_sigma * lever_sigma);
    }

    const Eigen::Matrix3d S = H * P * H.transpose() + Rm;
    const double d2 = y.transpose() * S.inverse() * y;
    if (!(d2 >= 0.0) || d2 > gate_chi2) return false;

    const Eigen::Matrix<double, 8, 3> K = P * H.transpose() * S.inverse();
    x += K * y;
    x(6) = std::atan2(std::sin(x(6)), std::cos(x(6)));  // 归一化到 [-pi, pi]

    const Mat8 I_KH = Mat8::Identity() - K * H;
    P = I_KH * P * I_KH.transpose() + K * Rm * K.transpose();
    return true;
  }

  // 角速度随机游走强度（(rad/s)^2 每单位 s 的进程噪声系数）
  static constexpr double kOmegaRandomWalk = 4.0;
};

// 一条"n 毫秒后"的预测记录，用于真正到点后与真值/实测比对。
// 注意：预测是在观测时刻 t0 算出的，代表 t0 + n 时刻的位置。到点后用"那时"的
// 真值来比较才有意义，所以到点时记录会被挂到 pending_prediction_errors 里，
// 等下一帧（即 t0 + n 的图像帧）拿到该时刻真值后再结算。
//
// 记录的是"车体中心 + 偏航角"：预测框的 3D 位置由这两者加上观测板的 offset 反推得到，
// 而不是直接外推板中心（否则目标原地旋转时框会甩到车体外侧）。
struct PredictionRecord {
  TimePoint due{};                                 // 目标时刻 = 观测时刻 + n
  Eigen::Vector3d center_world = Eigen::Vector3d::Zero();  // 预测的车体中心（IMU 稳定系）
  double yaw = 0.0;                                        // 预测的车体偏航角，rad
  Eigen::Vector3d position_world = Eigen::Vector3d::Zero();  // 反推出来的板中心（世界系，仅显示）
  Eigen::Vector3d position_camera = Eigen::Vector3d::Zero(); // 反推出来的板中心（相机系）
  // 由"车体偏航角 + 观测板 offset"算出的装甲板朝向（相机系旋转向量）与尺寸
  cv::Vec3d rvec{};
  double half_w = 0.0;
  double half_h = 0.0;
};

// 已到点、但仍在等"到点时刻真值"的预测。
struct PendingPredictionError {
  TimePoint due{};
  Eigen::Vector3d position_camera = Eigen::Vector3d::Zero();
};

struct TrackingState {
  // ---- 状态机 ----
  TrackPhase phase = TrackPhase::kLost;
  int detect_streak = 0;               // DETECTING 阶段滑窗内的命中帧数
  // LOST 状态的看门狗计数：连续多少帧没有成功用上任何观测。
  // 达到上限后强制 resetLock，保证不会因为残留的病态状态卡死在 LOST。
  int lost_watchdog_frames = 0;
  // 目标硬锁（ID Lock）的超时计数：锁定后连续多少帧没有用上该 ID 的观测。
  // 达到上限就强制解除锁定（清空 locked_class_id），允许重新挑选目标。
  int locked_lost_frames = 0;
  std::deque<bool> hit_window;         // DETECTING 阶段的命中历史（true=本帧命中同一块板）
  TimePoint last_frame_time{};         // 上一帧图像时刻（求 dt 用）
  TimePoint last_seen_time{};          // 最近一次有效观测时刻
  TimePoint temp_lost_since{};         // 进入 TEMP_LOST 的时刻
  int locked_class_id = -1;            // 锁定目标的装甲板编号（-1 表示未知）
  bool has_frame_time = false;
  // 控制台误差摘要的节流计时（每秒最多一条）
  TimePoint last_log_time{};
  bool has_log_time = false;

  // ---- 滤波器 ----
  TargetEkf ekf;

  // ---- 上一帧有效观测（关联、画框、投影用） ----
  bool has_last_observation = false;
  Armor last_armor;
  cv::Vec3d last_rvec{};
  double last_half_w = 0.0;   // 上次解算采用的板半宽，画框时保持一致
  double last_half_h = 0.0;   // 上次解算采用的板半高
  Eigen::Vector3d last_tvec_camera = Eigen::Vector3d::Zero();
  // 观测板相对车体中心的偏移（车体系，z=0）。由 PnP 位姿 + 已知板编号/朝向推断，
  // 用于把板观测换算成车体中心观测，并在预测时反推板位置。
  Eigen::Vector3d last_lever_body = Eigen::Vector3d::Zero();
  // 上次观测那块的板法线方位角（世界系，rad）——只有它变化时板朝向才需要重新旋转
  double last_plate_yaw = 0.0;

  // ---- 观测/预测模型状态隔离 ----
  // 两种模式共用一个 8 状态 EKF [c,v,psi,omega]，区别在于 c 的含义：
  //   false（常态，板中心模型）：c = 当前被观测装甲板的中心。
  //        观测 h(x) = A*c + b，lever 置零；psi/omega 只由观测方位角维护，不参与位置更新。
  //        白框直接咬住神经网络给出的装甲板中心，平移预测按 c + v*n 外推。
  //   true（旋转/换板态，车体中心模型）：c = 车体中心。
  //        观测 h(x) = A*(c + Rz(psi)*lever) + b；板位由车体中心 + 偏航角反推，
  //        目标原地旋转时预测框沿圆周推进，不会甩到车体外侧。
  // 只在检测到换板（偏航 90° 突变 + 位置跳变）时进入车体中心模型；
  // 目标转停（角速度足够小且保持足够帧数）后切回板中心模型。
  bool vehicle_center_model = false;
  int vehicle_model_hold_frames = 0;  // 车体中心模型还需保持的帧数（每次换板重置）
  // 板中心模式下用相邻帧板方位角变化估计的角速度（EMA），
  // 作为进入车体中心模型时的 omega 初值。
  double omega_obs = 0.0;

  bool suppress_prediction_box = false;  // 本帧不画预测框（换板瞬间）
  bool prediction_valid = false;         // 本帧预测框是否可绘制
  // 侧面视角画框基准（仅显示用）：板外法线与相机视线夹角 > 45° 时为 true，
  // 此时黄框/橙框已整体对齐到本帧检测框中心，避免透视形变造成的明显错位。
  bool has_side_view_align = false;
  double side_view_yaw_deg = 0.0;

  // ---- 250 ms 预测历史 ----
  std::deque<PredictionRecord> predictions;
  // 已到点、等下一帧真值再结算的预测
  std::deque<PendingPredictionError> pending_prediction_errors;

  // ---- 本帧误差（供画面左下角显示） ----
  bool has_pnp_error = false;          // PnP 解算位姿 vs /tf 真值（3D 欧氏距离）
  double pnp_error_mm = 0.0;
  double pnp_range_error_mm = 0.0;     // 仅测距误差：|PnP 距离| - |真值距离|
  double pnp_reprojection_px = 0.0;    // PnP 重投影 RMS，像素
  bool has_prediction_error = false;   // 250 ms 预测 vs 真值
  double prediction_error_mm = 0.0;
  double prediction_error_px = 0.0;      // 同一次误差的像素表示
  double prediction_error_to_measure_mm = 0.0;  // 预测 vs 到点时的实测（自洽检查）
  double prediction_error_avg_mm = 0.0;         // 最近若干次预测误差的平均
  std::deque<double> prediction_error_history;

  // ---- 本帧待绘制的框（图像坐标，左上/右上/右下/左下） ----
  bool has_estimated_box = false;
  std::array<cv::Point2f, 4> estimated_box{};
  bool has_predicted_box = false;
  std::array<cv::Point2f, 4> predicted_box{};

  // ---- 真值（仅显示误差，不参与滤波） ----
  GroundTruth ground_truth;
  // 仿真真值"装甲节点"与检测关键点中心之间的固定偏置（相机系，m）。
  // 每帧用"实测 - 真值"做滑动平均更新；仅用于把预测误差从固定偏置里剥离出来。
  bool has_truth_bias = false;
  Eigen::Vector3d truth_bias_camera = Eigen::Vector3d::Zero();
};

}  // namespace training
