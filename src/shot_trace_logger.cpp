#include "shot_trace_logger.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <iomanip>
#include <limits>


namespace training {
namespace {

constexpr double kShotIntervalSec = 0.10;      // 仿真器 FIRE 射频上限 10 Hz
constexpr double kTruthMaxAgeSec = 0.12;       // 落点时刻附近允许的真值样本误差
constexpr double kTruthGiveUpSec = 0.25;       // 超过到达时刻这么久仍无真值则写 NaN
constexpr double kArmorHalfWidthM = 0.0675;    // 小装甲板半宽 135 mm / 2
constexpr double kGravity = 9.81;

double secondsBetween(TimePoint later, TimePoint earlier) {
  return std::chrono::duration<double>(later - earlier).count();
}

double wrapPi(double angle) { return std::atan2(std::sin(angle), std::cos(angle)); }

double epoch_ms() {
  return std::chrono::duration<double, std::milli>(
             std::chrono::system_clock::now().time_since_epoch())
      .count();
}

bool is_finite(double value) { return std::isfinite(value); }

}  // namespace

bool shot_trace_enabled() {
  const char* value = std::getenv("SHOT_TRACE");
  return value != nullptr && value[0] != '\0' && value[0] != '0';
}

ShotTraceLogger::ShotTraceLogger(bool enabled, const std::string& path) {
  if (!enabled) return;
  std::error_code ec;
  const std::filesystem::path file(path);
  if (file.has_parent_path()) {
    std::filesystem::create_directories(file.parent_path(), ec);
  }
  out_.open(path, std::ios::out | std::ios::trunc);
  if (!out_.is_open()) return;
  out_ << "timestamp_ms,shot_index,"
          "aim_yaw_deg,aim_pitch_deg,actual_yaw_deg,actual_pitch_deg,"
          "target_x,target_y,target_z,predicted_vx,predicted_vy,fitted_residual_mm,"
          "bullet_speed_mps,flight_time_ms,range_m,"
          "aim_actual_yaw_diff_deg,aim_actual_pitch_diff_deg,"
          "impact_x,impact_y,impact_z,truth_x,truth_y,truth_z,"
          "error_mm,error_perp_mm,predicted_hit\n";
  out_.flush();
}

ShotTraceLogger::~ShotTraceLogger() {
  if (!out_.is_open()) return;
  // 程序退出时还在飞行中的子弹：真值已经来不及结算，写 NaN 占位，
  // 保证 CSV 的行数与实际发射数一致。
  while (!pending_.empty()) {
    Shot& shot = pending_.front();
    shot.error_mm = std::numeric_limits<double>::quiet_NaN();
    shot.error_perp_mm = std::numeric_limits<double>::quiet_NaN();
    shot.predicted_hit = false;
    write_row(shot);
    pending_.pop_front();
  }
  out_.flush();
}

void ShotTraceLogger::add_truth(
    TimePoint time,
    const std::vector<Eigen::Vector3d, Eigen::aligned_allocator<Eigen::Vector3d>>& positions) {
  if (!out_.is_open() || positions.empty()) return;
  if (!truth_history_.empty() && time <= truth_history_.back().time) return;
  truth_history_.push_back(TruthSample{time, positions});
  while (truth_history_.size() > 400) truth_history_.pop_front();
}

namespace {
bool pick_nearest_armor(
    const std::vector<Eigen::Vector3d, Eigen::aligned_allocator<Eigen::Vector3d>>& positions,
    const Eigen::Vector3d& reference, Eigen::Vector3d& out) {
  double best = std::numeric_limits<double>::max();
  bool found = false;
  for (const Eigen::Vector3d& position : positions) {
    const double d = (position - reference).norm();
    if (d < best) {
      best = d;
      out = position;
      found = true;
    }
  }
  return found;
}
}  // namespace

// 在到达时刻对真值做线性插值：/tf 只有 10~20 Hz，直接用最近一帧会在
// 1 m/s 的平移靶上引入几十毫米的时间对齐误差。
bool ShotTraceLogger::truth_at(TimePoint t, const Eigen::Vector3d& reference,
                               Eigen::Vector3d& out) const {
  const TruthSample* before = nullptr;
  const TruthSample* after = nullptr;
  for (const TruthSample& sample : truth_history_) {
    if (sample.time <= t) {
      before = &sample;
    } else {
      after = &sample;
      break;
    }
  }
  if (before != nullptr && after != nullptr &&
      secondsBetween(after->time, before->time) <= 0.20) {
    const double total = secondsBetween(after->time, before->time);
    const double used = secondsBetween(t, before->time);
    const double w = total > 1e-9 ? std::clamp(used / total, 0.0, 1.0) : 0.0;
    Eigen::Vector3d p0;
    Eigen::Vector3d p1;
    if (pick_nearest_armor(before->positions, reference, p0) &&
        pick_nearest_armor(after->positions, reference, p1)) {
      out = (1.0 - w) * p0 + w * p1;
      return true;
    }
  }
  const TruthSample* nearest = nullptr;
  double best_dt = kTruthMaxAgeSec;
  for (const TruthSample& sample : truth_history_) {
    const double dt = std::abs(secondsBetween(sample.time, t));
    if (dt <= best_dt) {
      best_dt = dt;
      nearest = &sample;
    }
  }
  return nearest != nullptr && pick_nearest_armor(nearest->positions, reference, out);
}

Eigen::Vector3d ShotTraceLogger::compute_impact(const Shot& shot) const {
  if (!is_finite(shot.actual_yaw_deg) || !is_finite(shot.actual_pitch_deg) ||
      !(shot.bullet_speed > 0.0) || !(shot.flight_s > 0.0)) {
    return Eigen::Vector3d::Constant(std::numeric_limits<double>::quiet_NaN());
  }
  const double yaw = shot.actual_yaw_deg * kPi / 180.0;
  const double pitch = shot.actual_pitch_deg * kPi / 180.0;
  const double cp = std::cos(pitch);
  const double sp = std::sin(pitch);
  const Eigen::Vector3d velocity(shot.bullet_speed * cp * std::cos(yaw),
                                 shot.bullet_speed * cp * std::sin(yaw),
                                 shot.bullet_speed * sp);
  const double t = shot.flight_s;
  // 仿真的弹丸从 vehicle.glb 的 SHOT_DIRECTION 节点出膛，比相机光心（世界系
  // 原点）高约 47 mm；不补这一项，静态段会看到 truth_z - impact_z ≈ -47 mm
  // 的固定偏置。与 lesson05 的 kLaunchHeightOffsetM 是同一标定量。
  constexpr double kLaunchHeightM = -0.050;
  return velocity * t + Eigen::Vector3d(0.0, 0.0,
                                        kLaunchHeightM - 0.5 * kGravity * t * t);
}

void ShotTraceLogger::update(TimePoint now, const Command& command,
                             const AimTelemetry& telemetry, const GimbalState& gimbal,
                             const Eigen::Vector3d& predicted_velocity,
                             double fitted_residual_m) {
  if (!out_.is_open()) return;

  // ---- 1. 结算已经到达的子弹 ----
  while (!pending_.empty()) {
    Shot& shot = pending_.front();
    if (now < shot.arrival) break;

    Eigen::Vector3d matched;
    const bool found = truth_at(shot.arrival, shot.target, matched);
    if (!found) {
      if (secondsBetween(now, shot.arrival) < kTruthGiveUpSec) {
        break;  // 真值还没来，下个节拍再试
      }
      shot.error_mm = std::numeric_limits<double>::quiet_NaN();
      shot.error_perp_mm = std::numeric_limits<double>::quiet_NaN();
      shot.predicted_hit = false;
      write_row(shot);
      pending_.pop_front();
      continue;
    }

    shot.has_truth = true;
    shot.truth = matched;
    shot.error_mm = (matched - shot.impact).norm() * 1000.0;

    // 命中与否由"偏离弹道垂直方向的距离"决定：沿弹道方向的深度差
    // （PnP 测距偏差/枪口前后位置）不影响打在装甲板平面上。
    const double yaw = shot.actual_yaw_deg * kPi / 180.0;
    const double pitch = shot.actual_pitch_deg * kPi / 180.0;
    const Eigen::Vector3d direction(std::cos(pitch) * std::cos(yaw),
                                    std::cos(pitch) * std::sin(yaw),
                                    std::sin(pitch) - kGravity * shot.flight_s /
                                                          std::max(shot.bullet_speed, 1e-3));
    const Eigen::Vector3d delta = matched - shot.impact;
    const double dir_norm = direction.norm();
    shot.error_perp_mm =
        dir_norm > 1e-9 ? delta.cross(direction).norm() / dir_norm * 1000.0
                        : shot.error_mm;
    shot.predicted_hit = shot.error_perp_mm <= kArmorHalfWidthM * 1000.0;
    write_row(shot);
    pending_.pop_front();
  }

  // ---- 2. 开火触发：上升沿立即记；持续 FIRE 时按仿真 10 Hz 射频每发记一次 ----
  const bool shooting = command.shoot;
  const bool rising_edge = shooting && !was_shooting_;
  const bool next_round =
      shooting && has_last_shot_ && secondsBetween(now, last_shot_time_) >= kShotIntervalSec;
  was_shooting_ = shooting;
  if (!(rising_edge || next_round)) return;

  Shot shot;
  shot.timestamp_ms = epoch_ms();
  shot.index = shot_index_++;
  shot.shot_time = now;
  shot.aim_yaw_deg = command.yaw * 180.0 / kPi;
  shot.aim_pitch_deg = command.pitch * 180.0 / kPi;
  shot.actual_yaw_deg = gimbal.valid ? gimbal.yaw * 180.0 / kPi
                                     : std::numeric_limits<double>::quiet_NaN();
  shot.actual_pitch_deg = gimbal.valid ? gimbal.pitch * 180.0 / kPi
                                       : std::numeric_limits<double>::quiet_NaN();
  shot.target = telemetry.aim_point;
  shot.predicted_vx = predicted_velocity.x();
  shot.predicted_vy = predicted_velocity.y();
  shot.fitted_residual_mm =
      is_finite(fitted_residual_m) ? fitted_residual_m * 1000.0
                                       : std::numeric_limits<double>::quiet_NaN();
  shot.bullet_speed = telemetry.v0;
  shot.flight_s = telemetry.flight_s;
  shot.range_m = telemetry.aim_point.norm();
  shot.yaw_diff_deg =
      gimbal.valid ? wrapPi(command.yaw - gimbal.yaw) * 180.0 / kPi
                   : std::numeric_limits<double>::quiet_NaN();
  shot.pitch_diff_deg =
      gimbal.valid ? (command.pitch - gimbal.pitch) * 180.0 / kPi
                   : std::numeric_limits<double>::quiet_NaN();
  shot.impact = compute_impact(shot);
  shot.arrival = now + std::chrono::duration_cast<Clock::duration>(
                           std::chrono::duration<double>(std::max(0.0, shot.flight_s)));

  last_shot_time_ = now;
  has_last_shot_ = true;
  pending_.push_back(shot);
  while (pending_.size() > 100) pending_.pop_front();
}

void ShotTraceLogger::write_row(const Shot& shot) {
  if (!out_.is_open()) return;
  const auto value = [](double v) {
    return std::isfinite(v) ? v : std::numeric_limits<double>::quiet_NaN();
  };
  out_ << std::fixed << std::setprecision(3) << shot.timestamp_ms << ',' << shot.index << ','
       << value(shot.aim_yaw_deg) << ',' << value(shot.aim_pitch_deg) << ','
       << value(shot.actual_yaw_deg) << ',' << value(shot.actual_pitch_deg) << ','
       << value(shot.target.x()) << ',' << value(shot.target.y()) << ','
       << value(shot.target.z()) << ',' << value(shot.predicted_vx) << ','
       << value(shot.predicted_vy) << ',' << value(shot.fitted_residual_mm) << ','
       << value(shot.bullet_speed) << ',' << std::setprecision(1)
       << value(shot.flight_s * 1000.0) << ',' << std::setprecision(3)
       << value(shot.range_m) << ',' << value(shot.yaw_diff_deg) << ','
       << value(shot.pitch_diff_deg) << ',' << value(shot.impact.x()) << ','
       << value(shot.impact.y()) << ',' << value(shot.impact.z()) << ','
       << value(shot.truth.x()) << ',' << value(shot.truth.y()) << ','
       << value(shot.truth.z()) << ',' << std::setprecision(2)
       << value(shot.error_mm) << ',' << value(shot.error_perp_mm) << ','
       << (shot.predicted_hit ? 1 : 0) << '\n';
  out_.flush();
}

}  // namespace training
