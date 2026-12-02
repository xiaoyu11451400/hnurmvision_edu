#pragma once

#include "aiming_state.hpp"
#include "types.hpp"

#include <Eigen/Core>

#include <deque>
#include <fstream>
#include <string>
#include <utility>
#include <vector>

namespace training {

// 逐发记录瞄准快照 + 事后弹道落点误差，默认关闭。
// 设置环境变量 SHOT_TRACE=1 打开，输出 logs/shot_trace.csv。
//
// 触发：仿真器的 FIRE 是"持续电平"，实际以 10 Hz 射频发射；因此这里在
// shoot 上升沿立即记录，并在 shoot 保持期间按 kShotIntervalSec（100 ms）
// 每个射频周期再记录一次。绝不会每帧都写。
//
// 误差结算：开火瞬间用 actual_yaw/pitch、实测弹速和飞行时间外推一条
// 无阻力弹道，得到理论落点；子弹到达时刻从 /tf 真值历史里取距离瞄准点
// 最近的装甲板中心，两者欧氏距离即 error_mm；再投影到弹道垂直方向得到
// error_perp_mm（真正的脱靶距离，不受测距偏差影响）。error_perp_mm 大于
// 半块装甲板宽度（约 67.5 mm）时 predicted_hit=0。
class ShotTraceLogger {
 public:
  ShotTraceLogger(bool enabled, const std::string& path);
  ~ShotTraceLogger();

  // 追加一帧 /tf 真值（世界系各装甲板中心）。由控制线程在收到新结果时调用。
  void add_truth(TimePoint time, const std::vector<Eigen::Vector3d,
                                                 Eigen::aligned_allocator<Eigen::Vector3d>>& positions);

  // 每个控制节拍调用：检测开火触发、记录快照、结算到期的子弹误差。
  void update(TimePoint now, const Command& command, const AimTelemetry& telemetry,
              const GimbalState& gimbal, const Eigen::Vector3d& predicted_velocity,
              double fitted_residual_m);

 private:
  struct TruthSample {
    TimePoint time{};
    std::vector<Eigen::Vector3d, Eigen::aligned_allocator<Eigen::Vector3d>> positions;
  };

  struct Shot {
    double timestamp_ms = 0.0;
    int index = 0;
    TimePoint shot_time{};
    TimePoint arrival{};
    double aim_yaw_deg = 0.0;
    double aim_pitch_deg = 0.0;
    double actual_yaw_deg = 0.0;
    double actual_pitch_deg = 0.0;
    Eigen::Vector3d target = Eigen::Vector3d::Zero();
    double predicted_vx = 0.0;
    double predicted_vy = 0.0;
    double fitted_residual_mm = 0.0;
    double bullet_speed = 0.0;
    double flight_s = 0.0;
    double range_m = 0.0;
    bool has_launch = false;
    Eigen::Vector3d launch = Eigen::Vector3d::Zero();
    double yaw_diff_deg = 0.0;
    double pitch_diff_deg = 0.0;
    Eigen::Vector3d impact = Eigen::Vector3d::Zero();
    bool has_truth = false;
    Eigen::Vector3d truth = Eigen::Vector3d::Zero();
    double error_mm = 0.0;
    double error_perp_mm = 0.0;
    bool predicted_hit = false;
  };

  void write_row(const Shot& shot);
  // 在 t 时刻插值真值，取离 reference 最近的装甲板中心。
  bool truth_at(TimePoint t, const Eigen::Vector3d& reference, Eigen::Vector3d& out) const;
  Eigen::Vector3d compute_impact(const Shot& shot) const;

  std::ofstream out_;
  int shot_index_ = 0;
  bool was_shooting_ = false;
  bool has_last_shot_ = false;
  TimePoint last_shot_time_{};
  std::deque<Shot> pending_;
  std::deque<TruthSample> truth_history_;
};

// SHOT_TRACE=1 时启用（默认关闭，考核时可不开）。
bool shot_trace_enabled();

}  // namespace training
