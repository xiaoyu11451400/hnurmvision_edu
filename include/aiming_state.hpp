#pragma once
#include "types.hpp"

#include <Eigen/Core>
#include <deque>
#include <optional>

namespace training {

// ===========================================================================
//  第五讲：弹道解算与开火
//
//  坐标约定与第四讲一致：世界/IMU 稳定系，x 前、y 左、z 上，原点在云台中心。
//  Command.yaw   = 世界系绝对偏航角 atan2(y, x)
//  Command.pitch = 枪管相对水平面的仰角（抬头为正），IO 层再换算成 25° 零位。
// ===========================================================================

// 弹道模型参数。
//
// 仿真器 config.toml 中 [projectile.aerodynamics].enabled = false，
// linear_damping = 0，因此实际只有重力（g = 9.81 m/s²），默认走真空解析解。
// 如果以后打开空气阻力，把 drag_enabled 置 true 即可切换到数值积分模型；
// drag_k = 0.5 * rho * Cd * A / m，单位 1/m。
// 仿真给出的球体参数：rho=1.225、Cd=0.22516、直径 17 mm、质量 3.2 g，
// 对应 drag_k ≈ 0.00978 1/m（25 m/s 时约 6.1 m/s² 的减速度）。
struct BallisticParams {
  double gravity = 9.81;        // m/s²
  bool drag_enabled = false;    // 真空 / 二次阻力
  double drag_k = 0.0;          // 1/m
  double integration_step = 0.002;  // 阻力模型 RK4 步长，s
  double max_flight_time = 3.5;     // s，超过视为无解
};

struct BallisticSolution {
  bool solvable = false;
  double pitch = 0.0;        // 仰角 rad，抬头为正
  double flight_time = 0.0;  // s
  double distance = 0.0;     // 水平距离 m
  double height = 0.0;       // 目标相对炮口高度 m
  bool drag_used = false;
};

// 解弹道：给定弹速、水平距离 d、相对高度 h，求仰角和飞行时间。
// 真空模型用二次方程 a·tan²θ − d·tanθ + (a+h) = 0 的低伸解；
// 有阻力时用 RK4 积分 + 对 θ 的二分搜索。
BallisticSolution solveBallistic(double v0, double distance, double height,
                                 const BallisticParams& params);

// 实测弹速滤波：滑窗/指数平滑 + 野值抑制，并处理弹速跳变。
// 输入来自 /vision_receive_data 的 bullet_speed（实车会随摩擦轮状态波动）。
struct BulletSpeedEstimator {
  bool has = false;
  double value = 0.0;       // 平滑后的弹速 m/s
  double latest_raw = 0.0;  // 最近一次原始测量
  double candidate = 0.0;   // 持续偏离时的候选值
  TimePoint candidate_since{};
  TimePoint last_update{};

  // 返回当前使用的弹速；无有效测量时返回 NaN。
  double update(double measured, TimePoint now);
  void reset();
};

// 一帧解算需要的输入。
struct AimInputs {
  std::optional<Target> target;  // 最新跟踪结果；nullopt = 跟踪已 LOST
  TimePoint target_time{};       // 该结果对应的图像时刻（曝光时刻）
  double bullet_speed = 0.0;     // 实测弹速（m/s）
  double inference_ms = 0.0;     // 采集→跟踪输出耗时，仅用于统计
  GimbalState gimbal;            // 云台反馈
  // 纯函数接口没有云台反馈：按"有解即可开火"处理；主程序保持 false，
  // 只有反馈确认云台对准才允许开火。
  bool assume_aligned = false;
};

// 展示/调试用的解算结果快照（可跨线程拷贝）。
struct AimTelemetry {
  bool control = false;
  bool shoot = false;
  bool solvable = false;
  bool drag = false;
  bool coasting = false;
  bool aligned = false;
  bool centered = false;
  bool target_predicted = false;
  bool smooth = false;  // 目标处于平稳平直段，开火门控已放宽

  double v0 = 0.0;        // 平滑后弹速
  double v0_raw = 0.0;    // 原始弹速
  double obs_ms = 0.0;    // Δt1：曝光→解算
  double comm_ms = 0.0;   // 通信/反馈年龄估计
  double cmd_ms = 0.0;    // 指令→仿真 Update 的等待时间
  double infer_ms = 0.0;  // 推理耗时
  double solve_us = 0.0;  // 本帧解算耗时

  double flight_s = 0.0;
  double distance = 0.0;
  double height = 0.0;
  double lead_m = 0.0;    // |p_hit - p_obs|，提前量
  double v_est = 0.0;     // 短时运动模型给出的速度模长
  double a_est = 0.0;     // 短时运动模型给出的加速度模长
  double v_target = 0.0;  // 第四讲 EKF 给出的速度模长
  double pitch_deg = 0.0;
  double yaw_deg = 0.0;
  int iterations = 0;

  double gimbal_yaw_deg = 0.0;
  double gimbal_pitch_deg = 0.0;
  double yaw_err_deg = 0.0;
  double pitch_err_deg = 0.0;

  Eigen::Vector3d aim_point = Eigen::Vector3d::Zero();
  Eigen::Vector3d target_position = Eigen::Vector3d::Zero();
  // 本帧弹道解算实际使用的出膛点（世界系，原点=云台原点）。
  bool has_launch_point = false;
  Eigen::Vector3d launch_point = Eigen::Vector3d::Zero();
  double target_age_ms = 0.0;
};

// 跨帧状态：延迟统计、目标记忆/短时外推、重捕确认、指令连续性。
struct AimState {
  BallisticParams ballistics;
  BulletSpeedEstimator bullet_speed;

  // 链路延迟统计（指数平滑）
  double obs_latency_ms = 0.0;
  double comm_latency_ms = 0.0;
  double inference_ms = 0.0;
  double gimbal_error_deg = 0.0;
  // 云台反馈角速度（相邻两帧反馈差分 + 平滑）。开火门控用它预测几毫秒后的
  // 对准情况：只要"子弹出膛时"能对上就提前发 FIRE，提高射频占空比。
  bool has_gimbal_rate = false;
  TimePoint last_gimbal_time{};
  double last_gimbal_yaw = 0.0;
  double last_gimbal_pitch = 0.0;
  double gimbal_yaw_rate = 0.0;
  double gimbal_pitch_rate = 0.0;
  double solve_us = 0.0;

  // 视觉结果周期：用于估计"指令发出→仿真 Update 处理"的等待时间。
  // 仿真的云台/开火在 Update 里处理，指令到达相位随机，平均要等半个到一个周期。
  TimePoint last_result_time{};
  bool has_result_time = false;
  double frame_period_ms = 0.0;
  double command_delay_ms = 0.0;

  // 目标记忆：跟踪 LOST 后仍按最后速度外推一小段时间
  bool has_target_memory = false;
  Target last_target;
  TimePoint last_target_time{};
  bool coasting = false;
  int predicted_streak = 0;
  int lost_frames = 0;

  // 短时运动模型：对最近 0.4 s 的直接观测做二次拟合，得到位置/速度/加速度。
  // 横向靶在换向附近有 ~1.2 m/s² 的加速度，只做匀速外推会少算几厘米提前量；
  // 旋转靶的板则体现为向心加速度。换板造成的位置跳变会清空历史重新拟合。
  struct MotionSample {
    TimePoint time{};
    Eigen::Vector3d position = Eigen::Vector3d::Zero();
    // 该样本时刻的估计速度（第五讲用于校验正弦模型的频率是否合理）。
    Eigen::Vector3d velocity = Eigen::Vector3d::Zero();
  };
  std::deque<MotionSample> motion_samples;
  bool has_motion = false;
  // 最近一次二次拟合是否通过了残差/一致性检查。用于区分"平滑可信的运动"
  // 与"刚重置/拟合失败只能退回 EKF 速度"的情况，决定开火门控的宽严。
  bool motion_fit_trusted = false;

  // 往复目标（平移靶）的正弦模型：p(t) = center + axis·(a·sin(w t)+b·cos(w t))。
  // 端点处速度→0，二次拟合的端点导数不稳定；直接拟合整个往复轨迹可以把
  // 换向端的系统性外偏消掉。仅在轨迹近似直线、拟合残差小时启用。
  std::deque<MotionSample> sine_samples;
  // 静止->运动 的切换检测：考核换靶后旧的静止靶会停在同一位置，
  // 仅靠位置跳变识别不到；用"长时间静止后突然运动"作为换靶信号清空正弦历史。
  // 本次换靶/开始运动的时刻：用于 T=0~2s / 2~5s / >5s 的分段策略。
  bool still_active = false;
  TimePoint still_since{};
  // 绝对静止（量测位置在 0.4~0.6 s 内几乎不动）的持续计时：静止时禁止外推。
  bool static_active = false;
  TimePoint static_since{};
  bool static_reported = false;
  // 送进动态公式的输入低通（EMA alpha=0.2）+ 20% 野值丢弃。
  // 只平滑"公式输入"，不改变最终下发的云台角。
  bool has_lead_filter = false;
  double filtered_flight_s = 0.0;
  double filtered_vx = 0.0;
  TimePoint lead_filter_time{};
  // 控制线程被阻塞（单拍 >20 ms）后的恢复计数：前 3 拍收严开火门限。
  int recovery_ticks = 0;
  // 最近一次"明显运动"（速度>0.3 m/s）的时刻。往复靶在折返点也会短暂
  // 静止，不能把它误判成"换了一辆静止靶"而清空正弦历史；只有距离上一次
  // 明显运动已经很久，才认为是从静止靶切换到运动靶。
  bool has_last_fast_time = false;
  TimePoint last_fast_time{};
  // 正弦历史的大跳变确认：单帧 >0.5 m 的跳变绝大多数是 PnP 离群/背景误检。
  // 若下一帧仍出现在新位置附近，才认定为真实换靶/重捕并清空历史；否则只丢弃
  // 这一帧离群样本，早已收敛的正弦模型不受影响（否则会"抖一下"重新学 2.5 s）。
  bool has_sine_pending_jump = false;
  Eigen::Vector3d sine_pending_jump_position = Eigen::Vector3d::Zero();
  TimePoint sine_pending_jump_time{};
  bool sinusoid_valid = false;
  TimePoint sinusoid_ref{};
  Eigen::Vector3d sinusoid_center = Eigen::Vector3d::Zero();
  Eigen::Vector3d sinusoid_axis = Eigen::Vector3d::UnitX();
  double sinusoid_sin = 0.0;
  double sinusoid_cos = 0.0;
  double sinusoid_omega = 0.0;
  double sinusoid_rms = 1.0;  // 当前拟合残差（m）
  // 上一段有效正弦模型的周期先验：正弦历史被换板/重捕清空后，目标的往复
  // 周期不会变，用旧频率只重建相位/幅值，恢复时间从 ~1 个周期降到 ~0.35 个。
  bool has_sinusoid_prior = false;
  double sinusoid_prior_omega = 0.0;
  Eigen::Vector3d sinusoid_prior_axis = Eigen::Vector3d::UnitX();
  TimePoint sinusoid_prior_time{};
  // 正弦模型首次生效的时刻：用于 CV->正弦 0.4 s 预测混合，消除切换跳变。
  bool has_sinusoid_since = false;
  TimePoint sinusoid_valid_since{};
  double sinusoid_blend_sec = 0.4;   // 接入混合时长（按接管时残差自适应）
  double sinusoid_speed_max = 0.0;   // 模型的峰值速度 A*omega
  double sinusoid_amplitude = 0.0;   // 模型振幅 A（用于判定边界区）
  TimePoint motion_time{};
  Eigen::Vector3d motion_position = Eigen::Vector3d::Zero();
  Eigen::Vector3d motion_velocity = Eigen::Vector3d::Zero();
  Eigen::Vector3d motion_acceleration = Eigen::Vector3d::Zero();

  // 重捕确认：丢失后重新出现且位置跳变较大时，连续两帧一致才接受
  bool has_pending_reacquire = false;
  Target pending_target;
  TimePoint pending_time{};
  int pending_frames = 0;

  // 指令连续性：限制单步角度变化，避免云台被跳变的目标带得乱甩
  bool has_command = false;
  double commanded_yaw = 0.0;
  double commanded_pitch = 0.0;
  TimePoint last_command_time{};

  AimTelemetry telemetry;

  void reset();
};

// 状态化接口：控制线程每帧调用，内部负责预测、弹道、开火门控、丢靶外推。
Command lesson05_aiming(const AimInputs& inputs, TimePoint now, AimState& state);

// 课业要求的纯函数接口：每帧独立，不跨帧记忆。
Command lesson05_aiming(const Target& target, TimePoint timestamp, double bullet_speed);

// 把弹道/延迟/云台对齐信息画在画面上。
void lesson05_draw_aiming(cv::Mat& image, const AimTelemetry& telemetry);

}  // namespace training
