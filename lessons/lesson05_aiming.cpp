#include "lessons.hpp"

#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>

namespace training {
namespace {

bool sineDebugEnabled() {
  static const bool enabled = std::getenv("LESSON05_DEBUG") != nullptr;
  return enabled;
}


// ---------------------------------------------------------------------------
//  时间 / 角度工具
// ---------------------------------------------------------------------------
double secondsBetween(TimePoint later, TimePoint earlier) {
  return std::chrono::duration<double>(later - earlier).count();
}

double wrapPi(double angle) { return std::atan2(std::sin(angle), std::cos(angle)); }

double ema(double& value, double sample, double alpha) {
  value += alpha * (sample - value);
  return value;
}

// ---------------------------------------------------------------------------
//  弹道模型
// ---------------------------------------------------------------------------
BallisticSolution solveBallisticVacuum(double v0, double d, double h, double g,
                                       double max_flight_time) {
  BallisticSolution out;
  out.distance = d;
  out.height = h;
  out.drag_used = false;
  if (!(v0 > 0.0) || !(d > 0.0) || !std::isfinite(v0) || !std::isfinite(d) ||
      !std::isfinite(h) || !std::isfinite(g) || g <= 0.0) {
    return out;
  }

  // 水平：d = v0·cosθ·t，竖直：h = v0·sinθ·t − ½gt²
  // 消去 t 得 a·tan²θ − d·tanθ + (a+h) = 0，a = g·d²/(2v0²)。
  // 取低伸解（飞行时间短的解）。
  const double a = 0.5 * g * d * d / (v0 * v0);
  double tan_theta = 0.0;
  if (a < 1e-12) {
    tan_theta = h / d;
  } else {
    const double discriminant = d * d - 4.0 * a * (a + h);
    if (discriminant < 0.0) return out;  // 弹速不足/目标太高，打不到
    // 低伸根的数值稳定写法：2(a+h) / (d + sqrt(...))
    tan_theta = 2.0 * (a + h) / (d + std::sqrt(discriminant));
  }
  if (!std::isfinite(tan_theta)) return out;

  const double theta = std::atan(tan_theta);
  const double cos_theta = std::cos(theta);
  if (cos_theta <= 1e-6) return out;
  const double tf = d / (v0 * cos_theta);
  if (!std::isfinite(tf) || tf <= 0.0 || tf > max_flight_time) return out;

  out.pitch = theta;
  out.flight_time = tf;
  out.solvable = true;
  return out;
}

// 二次阻力模型：a = g_vec − k·|v|·v，k = ½ρCdA/m。
// 没有解析解，用 RK4 积分到 x = d，再对仰角二分（从低伸分支找第一个根）。
struct DragState {
  double x = 0.0;
  double y = 0.0;
  double vx = 0.0;
  double vy = 0.0;
};

DragState dragDerivative(const DragState& s, double g, double k) {
  const double speed = std::hypot(s.vx, s.vy);
  DragState out;
  out.x = s.vx;
  out.y = s.vy;
  out.vx = -k * speed * s.vx;
  out.vy = -g - k * speed * s.vy;
  return out;
}

DragState dragStep(const DragState& s, double g, double k, double h) {
  const DragState k1 = dragDerivative(s, g, k);
  DragState s2{s.x + 0.5 * h * k1.x, s.y + 0.5 * h * k1.y, s.vx + 0.5 * h * k1.vx,
               s.vy + 0.5 * h * k1.vy};
  const DragState k2 = dragDerivative(s2, g, k);
  DragState s3{s.x + 0.5 * h * k2.x, s.y + 0.5 * h * k2.y, s.vx + 0.5 * h * k2.vx,
               s.vy + 0.5 * h * k2.vy};
  const DragState k3 = dragDerivative(s3, g, k);
  DragState s4{s.x + h * k3.x, s.y + h * k3.y, s.vx + h * k3.vx, s.vy + h * k3.vy};
  const DragState k4 = dragDerivative(s4, g, k);

  DragState out;
  out.x = s.x + h / 6.0 * (k1.x + 2.0 * k2.x + 2.0 * k3.x + k4.x);
  out.y = s.y + h / 6.0 * (k1.y + 2.0 * k2.y + 2.0 * k3.y + k4.y);
  out.vx = s.vx + h / 6.0 * (k1.vx + 2.0 * k2.vx + 2.0 * k3.vx + k4.vx);
  out.vy = s.vy + h / 6.0 * (k1.vy + 2.0 * k2.vy + 2.0 * k3.vy + k4.vy);
  return out;
}

// 返回子弹到达 x = d 时的 y 和飞行时间。射程不够时返回 false。
bool dragImpact(double v0, double theta, double g, double k, double d, double max_time,
                double step, double& y_at_d, double& time_at_d) {
  if (d <= 0.0 || !std::isfinite(d)) return false;
  const double h = std::clamp(step, 1e-4, 0.02);
  DragState s{0.0, 0.0, v0 * std::cos(theta), v0 * std::sin(theta)};
  double t = 0.0;
  while (t < max_time) {
    const double dt = std::min(h, max_time - t);
    const DragState next = dragStep(s, g, k, dt);
    if (next.x >= d) {
      const double span = std::max(next.x - s.x, 1e-12);
      const double frac = std::clamp((d - s.x) / span, 0.0, 1.0);
      y_at_d = s.y + frac * (next.y - s.y);
      time_at_d = t + frac * dt;
      return std::isfinite(y_at_d) && std::isfinite(time_at_d);
    }
    s = next;
    t += dt;
  }
  return false;
}

BallisticSolution solveBallisticDrag(double v0, double d, double h, const BallisticParams& p) {
  BallisticSolution out;
  out.distance = d;
  out.height = h;
  out.drag_used = true;
  if (!(v0 > 0.0) || !(d > 0.0) || !std::isfinite(v0) || !std::isfinite(d) ||
      !std::isfinite(h) || p.gravity <= 0.0 || p.drag_k < 0.0) {
    return out;
  }

  // 在 [-80°, 80°] 上扫描，找仰角从"打低"到"打高"的第一个穿越点，
  // 即低伸弹道；高伸解虽然也可能存在，但不适合火控。
  const double kDeg = kPi / 180.0;
  constexpr int kScanSteps = 80;
  constexpr double kScanMinDeg = -80.0;
  constexpr double kScanMaxDeg = 80.0;

  double lower = 0.0;
  double upper = 0.0;
  double previous_theta = 0.0;
  double previous_error = 0.0;
  bool have_previous = false;
  bool bracketed = false;

  for (int i = 0; i <= kScanSteps; ++i) {
    const double theta =
        (kScanMinDeg + (kScanMaxDeg - kScanMinDeg) * i / kScanSteps) * kDeg;
    double y = 0.0;
    double t = 0.0;
    if (!dragImpact(v0, theta, p.gravity, p.drag_k, d, p.max_flight_time,
                    p.integration_step, y, t)) {
      have_previous = false;  // 这个仰角射程不够
      continue;
    }
    const double error = y - h;
    if (have_previous && previous_error < 0.0 && error >= 0.0) {
      lower = previous_theta;
      upper = theta;
      bracketed = true;
      break;
    }
    previous_theta = theta;
    previous_error = error;
    have_previous = true;
  }
  if (!bracketed) return out;

  for (int i = 0; i < 32 && upper - lower > 1e-6; ++i) {
    const double mid = 0.5 * (lower + upper);
    double y = 0.0;
    double t = 0.0;
    if (!dragImpact(v0, mid, p.gravity, p.drag_k, d, p.max_flight_time,
                    p.integration_step, y, t)) {
      return out;
    }
    if (y - h < 0.0) {
      lower = mid;
    } else {
      upper = mid;
    }
  }

  const double theta = 0.5 * (lower + upper);
  double y = 0.0;
  double t = 0.0;
  if (!dragImpact(v0, theta, p.gravity, p.drag_k, d, p.max_flight_time,
                  p.integration_step, y, t)) {
    return out;
  }
  if (!std::isfinite(t) || t <= 0.0 || t > p.max_flight_time) return out;
  out.pitch = theta;
  out.flight_time = t;
  out.solvable = true;
  return out;
}

// ---------------------------------------------------------------------------
//  门控参数
// ---------------------------------------------------------------------------
constexpr double kFireAlignRad = 0.35 * kPi / 180.0;  // 开火所需的云台对准误差
// 运动平稳（中段、速度稳定、拟合可信）时放宽对准门限：此时预测误差本身很小，
// 云台跟随误差是主要残差，放宽能把射频打满；折返/急停附近仍用严格门限。
constexpr double kFireAlignRelaxedRad = 1.10 * kPi / 180.0;
// 正弦爆发期的"倾泻"门限。之前 spray 完全绕过对准门控，云台瞬时被甩开时
// 也照样开火（实测 1.8% 的弹在对准时偏差 >1.1°，最大 2.1°），直接变成脱靶。
// 保留一个宽松门限：正常正弦跟踪时 |err|<0.3°，射频不受影响；只挡掉瞬态。
constexpr double kFireAlignSprayRad = 0.80 * kPi / 180.0;
// 折返点（|vx|<0.2 m/s）收紧 spray 门限：此时目标速度方向即将反转，云台
// 跟随的瞬态误差最容易被放大成脱靶。只挡 0.5~0.8° 的瞬态弹，射频影响很小。
constexpr double kFireAlignSpraySlowRad = 0.50 * kPi / 180.0;
// 旋转靶：命中点每转过 90° 换一块板，云台指令会有一个 5.7°/3m 的小台阶，
// 切换瞬间的严格 0.35° 门限会丢掉这一发；旋转靶的相位预测已由第四讲给出，
// 放宽到 0.8° 可把射频拉满（空枪不扣分，DPS 只看命中）。
constexpr double kFireAlignSpinRad = 0.80 * kPi / 180.0;
constexpr double kSlowTurnVxMps = 0.20;
constexpr double kSmoothMinSpeedMps = 0.25;
constexpr double kSmoothMaxAccelMps2 = 0.35;
// 平稳段允许最多少帧外推后开火（TEMP_LOST 的单帧外推仍可用）。
constexpr int kSmoothPredictedStreak = 1;
constexpr double kCoastMaxSec = 0.45;                 // 丢靶后最多继续外推多久
// 正弦轨迹已锁定时的丢靶外推上限。轨迹是周期已知的往复运动，预测不依赖
// 当前量测的时效；检测断档 1 s 内继续按模型射击，比停火更划算。
constexpr double kSineCoastMaxSec = 1.5;
constexpr double kShootMaxTargetAgeSec = 0.35;        // 超过这个年龄不盲射
// 注：这是"图像年龄"，已经由上面的外推补偿；阈值只用于防止拿几帧前的旧状态乱打。
constexpr double kReacquireGapSec = 0.20;             // 判定"重新捕获"的最短间隔
constexpr double kReacquireJumpM = 0.70;              // 重新捕获时允许的位置跳变
constexpr double kReacquireConsistencyM = 0.30;       // 连续两帧候选的一致性
constexpr double kPendingWindowSec = 0.25;
constexpr int kReacquireConfirmFrames = 2;
constexpr double kFireDelaySec = 0.0;                 // 仿真无电控/摩擦轮发弹延时
// 链路里无法直接测到的那一段（图像回读/发布、DDS 排队、云台响应、控制线程
// 取结果）的标定补偿。竖直偏置修正后重新扫描 0/10/15/25/35/50 ms（15 s、
// 1 m/s、每档 3~7 次，后段做了 0/15 ms 交替对比）：15 ms 的命中率和 DPS
// 都最好（0 ms 均值 78.9%/69.1，15 ms 81.6%/75.2，35 ms 起明显变差）。
constexpr double kExtraLeadLatencySec = 0.015;
// 速度相关的动态时间补偿：预测时刻 = now + 飞行 + 标定延迟 + K·vx。
// 正弦靶中段速度最大、两端最小，固定延迟会留下方向/相位相关的残差。
// K 的单位是 s/(m/s)：K=0.004 即 1 m/s 时再多提前 4 ms（15 ms 下 0/0.004
// 交替对比：0.004 均值 85.3%/78.2，K=0 为 82.3%/73.9；K=0.008 反而变差）。
constexpr double kVelocityLeadGainSecPerMps = 0.004;
constexpr double kMaxCommLatencySec = 0.02;           // 通信延迟估计的限幅
constexpr double kMaxCommandSlewRadps = 3.0;  // 正常跟随：略高于仿真云台 2.5 rad/s
// 冷启动（正弦模型还没建立）时降速：历史不足时预测点会跳，快速甩狙只会白丢弹。
constexpr double kColdStartSlewRadps = 1.5;
// 开火指令提前量：云台角速度已知，预测 8 ms 后能否对上。
// 这样不用等反馈完全到位才发 FIRE，能把射频占空比拉满。
// 旋转靶：命中时刻被瞄准板的法线与视线的夹角余弦低于该值时，
// 板已经接近侧对，提前量再准也打不中，改为瞄旋转中心并停止开火。
constexpr double kSpinAimMinFacing = 0.30;          // 略高于云台 2.5 rad/s 限速
// 命中点沿装甲板切向的偏移。仿真对"旋转中的 trimesh"做连续扫掠查询时，正对
// 板心的命中会偶发 QueryFailure（数值失败，不算命中）；把命中点沿板面切向
// 偏 3 cm 仍在板宽内，用于验证是否能绕开该查询失败。0 表示打在板心。
constexpr double kSpinAimTangentialOffsetM = 0.0;
constexpr double kSpinAimVerticalOffsetM = 0.0;
constexpr double kMinForwardM = 0.10;
constexpr double kMinElevationRad = -0.35;
constexpr double kMaxElevationRad = 0.90;
constexpr int kFixpointMaxIterations = 8;
constexpr double kFixpointToleranceSec = 0.001;       // 1 ms
constexpr double kLatencyEmaAlpha = 0.1;
constexpr double kSpeedEmaTau = 0.25;                 // 弹速平滑时间常数 s
constexpr double kSpeedOutlierMps = 1.5;              // 超过视为野值
constexpr double kSpeedCandidateHoldSec = 0.25;       // 新弹速持续多久才采纳

// 短时运动模型（二次拟合）参数。窗口取 0.6 s（约 12 帧）以平均 PnP 的横向噪声；
// 加速度只取拟合值的一半并限幅——二次项对位置噪声最敏感，宁可少补也不可过冲。
constexpr std::size_t kMotionMaxSamples = 16;
constexpr double kMotionWindowSec = 0.60;
constexpr double kMotionMinSpanSec = 0.30;
constexpr std::size_t kMotionMinSamples = 5;
constexpr double kMotionMaxResidualM = 0.050;
constexpr double kMotionResetSpeedMps = 1.2;          // 跳变检测：允许的目标速度
constexpr double kMotionResetMarginM = 0.06;
constexpr double kMotionAccelUseThreshold = 0.40;     // 小于这个加速度视为噪声
constexpr double kMotionAccelDamping = 0.5;

// DPS 导向的"倾泻"模式：考核只计有效命中伤害，空枪不扣分，射频上限 10 Hz。
// 当往复正弦模型有效（残差足够小）时，跳过对准/新鲜度门控，只要还瞄着目标
// 就持续发 FIRE。停火并不会把省下的射频留给以后，只会丢掉当前这一发。
constexpr double kMotionMaxAccelMps2 = 1.5;
// 小于这个速度按静止处理：静止靶的 EKF 速度本身有几厘米/秒的噪声，
// 外推 0.3 s 会变成好几厘米的横向偏差。
constexpr double kVelocityDeadbandMps = 0.20;
// ---- 绝对静止判定（防守）----
// 只看 EKF 速度不够：刚换靶/丢帧后 EKF 会给静止靶算出 0.2 m/s 量级的假速度，
// 外推 200~250 ms 就会把预测框甩出十几厘米。这里用"最近 0.4~0.6 s 的量测位置
// 几乎不动"来判定静止，并禁止一切外推。
constexpr double kStaticDisplacementM = 0.090;  // 窗口内相对最新点的最大偏移（含 PnP 测距噪声）
constexpr double kStaticMinSpanSec = 0.40;
constexpr double kStaticHoldSec = 0.50;

// 往复正弦模型参数。平移靶是"1 m/s 往复"的固定轨迹，端点速度为零，
// 任何基于瞬时速度的线性/二次外推在换向端都会系统性地向外多打。
// 用最近若干秒的整段轨迹拟合正弦，端点位置/速度都直接由模型给出。
constexpr std::size_t kSineMaxSamples = 220;
constexpr double kSineWindowSec = 8.0;
constexpr std::size_t kSineMinSamples = 10;
// 最短样本跨度。注意真正决定"能不能用"的是下面的频率可辨识性门限
// （无周期先验时窗口需覆盖 ≥0.65 个周期）：1.8 s 只是样本数的下限，
// 更短的窗口拟合出的模型残差很小但外推可达半米，不能用。
constexpr double kSineMinSpanSec = 1.8;
constexpr double kSineMinAmpM = 0.06;
constexpr double kSineMaxResidualM = 0.035;
constexpr double kSineMinAxisRatio = 4.0;  // 主轴方差/次轴方差，排除圆周运动
// 模型速度与实测速度的逐样本 RMS 上限。EKF 速度本身有约 0.1~0.2 m/s 的
// 滞后误差，留足余量；频率错误的短窗拟合会明显超过这个值。
constexpr double kSineMaxVelocityRmsMps = 0.40;

// 正弦历史允许的最大观测间隔。超过该间隔才认为"换了一段轨迹"。
// 轨迹是同一个往复运动时，中间丢几帧不影响模型；设得太小会在检测断档后
// 反复清空历史，重新积累近一个周期才恢复。真正的换靶由位置跳变和
// "静止→运动"检测负责。清空后若旧周期还在（2.5 s 内），会用周期先验
// 只重建相位，恢复时间降到 ~0.35 个周期。
constexpr double kSineMaxGapSec = 2.0;
// 重捕后位置与当前正弦模型预测的最大允许偏差。小于它认为还是同一段往复
// 运动（检测断档/重捕），保留历史；大于它才认为换了目标/板，清空重学。
constexpr double kSineReacquireConsistentM = 0.18;

void updateSinusoidModel(AimState& state);
Eigen::Vector3d predictSinusoid(const AimState& state, double dt);

// 用最近 0.6 s 的直接观测拟合 p(τ) = p0 + v·τ + ½a·τ²。
// 只做匀速外推时，横向靶在换向附近会少算几厘米提前量；二次项补上这一块。
void updateMotionModel(AimState& state, const Target& target, TimePoint target_time,
                       bool direct) {
  if (!direct) {
    if (!state.has_motion) {
      state.has_motion = true;
      state.motion_time = target_time;
      state.motion_position = target.position;
      state.motion_velocity = target.velocity;
      state.motion_acceleration.setZero();
    }
    return;
  }

  state.motion_fit_trusted = false;  // 本帧重新拟合，成功后再置 true
  // 短时运动模型优先用第四讲的"无滞后板心量测"：EKF 在折返点会因常速度模型
  // 过冲（实测换向端瞄准点超前 50~95 mm），而正弦模型还没来得及接管。
  const Eigen::Vector3d direct_position =
      target.has_measured_position ? target.measured_position : target.position;
  auto& samples = state.motion_samples;
  if (!samples.empty()) {
    const double dt = secondsBetween(target_time, samples.back().time);
    const double jump = (direct_position - samples.back().position).norm();
    if (dt <= 0.0) {
      samples.back() = AimState::MotionSample{target_time, direct_position};
    } else if (dt > 0.30 ||
               jump > kMotionResetSpeedMps * dt + kMotionResetMarginM) {
      // 换板/换目标造成的位置跳变：旧历史不再代表同一个运动体。
      samples.clear();
      samples.push_back(AimState::MotionSample{target_time, direct_position});
    } else {
      samples.push_back(AimState::MotionSample{target_time, direct_position});
    }
  } else {
    samples.push_back(AimState::MotionSample{target_time, direct_position});
  }
  while (samples.size() > kMotionMaxSamples) samples.pop_front();
  while (!samples.empty() &&
         secondsBetween(target_time, samples.front().time) > kMotionWindowSec) {
    samples.pop_front();
  }

  // 静止 -> 运动：长时间静止后速度突然上来，说明换到了平移靶（考核换靶时
  // 静止靶和平移靶在 solo 模式下位置相同，位置跳变检测不到）。
  {
    const double speed = target.velocity.norm();
    if (speed < 0.12) {
      if (!state.still_active) {
        state.still_active = true;
        state.still_since = target_time;
      }
    } else if (speed > 0.30) {
      // 往复靶每次经过折返点都会短暂"静止"；只要距离上一次明显运动还不到
      // 1.5 s，就按同一段往复轨迹处理，绝不能清空正弦历史。
      const bool recently_moving =
          state.has_last_fast_time &&
          secondsBetween(target_time, state.last_fast_time) < 1.5;
      if (state.still_active &&
          secondsBetween(target_time, state.still_since) > 0.5 && !recently_moving) {
        // 正弦模型已经锁定说明这是一辆往复靶，短暂的"静止"只是 EKF 速度
        // 在折返/丢帧时的假象；此时清空历史会让云台明显抖一下并重新学 2.5 s。
        if (state.sinusoid_valid) {
          if (sineDebugEnabled()) {
            std::fprintf(stderr,
                         "SINE KEEP!!! reason=still_but_model_valid v=%.3f still=%.2fs n=%zu\n",
                         speed, secondsBetween(target_time, state.still_since),
                         state.sine_samples.size());
          }
        } else {
          if (sineDebugEnabled()) {
            std::fprintf(stderr,
                         "SINE RESET!!! reason=still_to_moving v=%.3f still=%.2fs n=%zu\n",
                         speed, secondsBetween(target_time, state.still_since),
                         state.sine_samples.size());
          }
          state.sine_samples.clear();
          state.has_sine_pending_jump = false;
        }
      }
      state.still_active = false;
      state.has_last_fast_time = true;
      state.last_fast_time = target_time;
    }
  }
  // 正弦模型用更长的时间窗（往复周期 4 s 量级），单独维护一条历史。
  // 优先使用第四讲的"无滞后板心量测"：EKF 状态在机动时会滞后 50~150 ms，
  // 若直接拟合 EKF 位置，整条正弦会被拖后，最终表现为系统性瞄偏。
  // 量测不可用（外推帧）时退回 EKF 位置。
  const Eigen::Vector3d sine_position =
      target.has_measured_position ? target.measured_position : target.position;
  // 换靶/重捕会带来 >0.5 m 的位置跳变（正常运动一帧最多几厘米）：
  // 这是重新开始拟合的信号。考核切换靶后有 2 s 不计分，正好用来采数据；
  // 从跳变后的第一帧开始，2.5 s 即可接管，赶在计分开始前后完成。
  bool skip_sample = false;
  if (!state.sine_samples.empty()) {
    const double sine_dt = secondsBetween(target_time, state.sine_samples.back().time);
    const double sine_jump = (sine_position - state.sine_samples.back().position).norm();
    constexpr double kSineJumpConfirmSec = 0.40;
    constexpr double kSineJumpConfirmM = 0.25;
    if (sine_dt > kSineMaxGapSec) {
      if (sineDebugEnabled()) {
        std::fprintf(stderr,
                     "SINE RESET!!! reason=gap dt=%.3f jump=%.3f v=%.3f n=%zu\n",
                     sine_dt, sine_jump, target.velocity.norm(), state.sine_samples.size());
      }
      state.sine_samples.clear();
      state.has_sine_pending_jump = false;
    } else if (sine_jump > 0.5) {
      // 单帧大跳变先当作离群点：不加入样本、也不清空已收敛的模型。
      // 只有下一帧仍出现在同一新位置附近，才确认是真实换靶/重捕。
      const bool confirmed =
          state.has_sine_pending_jump &&
          secondsBetween(target_time, state.sine_pending_jump_time) < kSineJumpConfirmSec &&
          (sine_position - state.sine_pending_jump_position).norm() < kSineJumpConfirmM;
      if (confirmed) {
        // 重捕确认后，先看新位置是否仍落在已收敛正弦模型的预测上。
        // 若是，说明目标没有换（只是检测断档/重捕），继续用模型；否则才清空。
        // 这样一次 PnP 离群造成的 TEMP_LOST→LOST→重捕不会再摧毁 8 s 的历史。
        bool model_consistent = false;
        double model_error = 0.0;
        if (state.sinusoid_valid) {
          const Eigen::Vector3d predicted =
              predictSinusoid(state, secondsBetween(target_time, state.sinusoid_ref));
          model_error = (sine_position - predicted).norm();
          model_consistent = model_error < kSineReacquireConsistentM;
        }
        if (model_consistent) {
          state.has_sine_pending_jump = false;
          if (sineDebugEnabled()) {
            std::fprintf(stderr,
                         "SINE KEEP!!! reason=reacquire_consistent dt=%.3f jump=%.3f "
                         "model_err=%.3fm n=%zu\n",
                         sine_dt, sine_jump, model_error, state.sine_samples.size());
          }
        } else {
          if (sineDebugEnabled()) {
            std::fprintf(stderr,
                         "SINE RESET!!! reason=jump_confirmed dt=%.3f jump=%.3f "
                         "model_err=%.3fm n=%zu\n",
                         sine_dt, sine_jump, model_error, state.sine_samples.size());
          }
          state.sine_samples.clear();
          state.has_sine_pending_jump = false;
        }
      } else {
        state.has_sine_pending_jump = true;
        state.sine_pending_jump_position = sine_position;
        state.sine_pending_jump_time = target_time;
        skip_sample = true;
        if (sineDebugEnabled()) {
          std::fprintf(stderr,
                       "SINE OUTLIER!!! dt=%.3f jump=%.3f v=%.3f n=%zu\n",
                       sine_dt, sine_jump, target.velocity.norm(), state.sine_samples.size());
        }
      }
    } else {
      state.has_sine_pending_jump = false;
    }
  }
  if (!skip_sample) {
    state.sine_samples.push_back(
        AimState::MotionSample{target_time, sine_position, target.velocity});
  }
  while (state.sine_samples.size() > kSineMaxSamples) state.sine_samples.pop_front();
  while (!state.sine_samples.empty() &&
         secondsBetween(target_time, state.sine_samples.front().time) > kSineWindowSec) {
    state.sine_samples.pop_front();
  }
  const bool sine_was_valid = state.sinusoid_valid;
  updateSinusoidModel(state);
  if (sineDebugEnabled() && sine_was_valid && !state.sinusoid_valid) {
    std::fprintf(stderr,
                 "SINE LOST!!! n=%zu span=%.2f rms=%.3f amp=%.3f v=%.3f\n",
                 state.sine_samples.size(),
                 state.sine_samples.empty()
                     ? 0.0
                     : secondsBetween(state.sine_samples.back().time,
                                      state.sine_samples.front().time),
                 state.sinusoid_rms, state.sinusoid_amplitude, target.velocity.norm());
  }

  // 先用第四讲的速度作为兜底；拟合成功再替换。
  state.has_motion = true;
  state.motion_time = target_time;
  state.motion_position = direct_position;
  state.motion_velocity = target.velocity;
  state.motion_acceleration.setZero();

  if (samples.size() < kMotionMinSamples) return;
  const double span = secondsBetween(target_time, samples.front().time);
  if (span < kMotionMinSpanSec) return;

  // 归一化时间 u = (t - target_time) / span ∈ [-1, 0]，
  // 基函数 [1, u, u²]，拟合系数直接对应 p0、v0/span、a0/span²。
  Eigen::Matrix3d normal = Eigen::Matrix3d::Zero();
  Eigen::Matrix3d rhs = Eigen::Matrix3d::Zero();
  for (const auto& sample : samples) {
    const double u =
        std::clamp(secondsBetween(sample.time, target_time) / span, -1.0, 0.0);
    const Eigen::Vector3d basis(1.0, u, u * u);
    normal += basis * basis.transpose();
    rhs += basis * sample.position.transpose();
  }
  const Eigen::Matrix3d coefficients = normal.ldlt().solve(rhs);
  if (!coefficients.allFinite()) return;

  Eigen::Vector3d velocity = coefficients.row(1).transpose() / span;
  Eigen::Vector3d acceleration =
      2.0 * coefficients.row(2).transpose() / (span * span);
  if (!velocity.allFinite() || !acceleration.allFinite()) return;

  double squared_error = 0.0;
  for (const auto& sample : samples) {
    const double u =
        std::clamp(secondsBetween(sample.time, target_time) / span, -1.0, 0.0);
    const Eigen::Vector3d prediction =
        coefficients.row(0).transpose() + velocity * (u * span) +
        0.5 * acceleration * (u * span) * (u * span);
    squared_error += (prediction - sample.position).squaredNorm();
  }
  const double rms = std::sqrt(squared_error / static_cast<double>(samples.size()));
  // 只根据"量测位置拟合本身"判可信度。旧的"拟合速度必须接近 EKF 速度"校验
  // 在 PnP 离群把 EKF 速度带到 2 m/s 以上时，会把正确的拟合丢掉、反而采用
  // 坏 EKF 速度，正弦模型一失效云台就跟着抖。这里改用物理速度上限兜底。
  if (rms > kMotionMaxResidualM || !velocity.allFinite() ||
      velocity.norm() > 3.0) {
    return;  // 拟合不可信，保留第四讲的速度
  }

  state.motion_velocity = velocity;
  state.motion_fit_trusted = true;
  const double accel_norm = acceleration.norm();
  if (accel_norm >= kMotionAccelUseThreshold) {
    acceleration *= kMotionAccelDamping;
    const double damped_norm = acceleration.norm();
    if (damped_norm > kMotionMaxAccelMps2) {
      acceleration *= kMotionMaxAccelMps2 / damped_norm;
    }
    state.motion_acceleration = acceleration;
  }
}

// 在已知运动近似"沿一条直线的往复"时，拟合 p(t)=center+axis·(a·sin(wt)+b·cos(wt))。
// 频率在 [0.3, 4.0] rad/s 内粗搜 + 三轮细化；对每个频率做线性最小二乘
// （未知量 a,b,常数），取整段残差最小者。残差、振幅、主轴方差比任一不满足就置无效，
// 这样静止靶（振幅小）和旋转靶（圆周运动，主轴比≈1）都不会误用。
void updateSinusoidModel(AimState& state) {
  const bool was_valid = state.sinusoid_valid;
  state.sinusoid_valid = false;
  state.sinusoid_rms = 1.0;
  const auto& samples = state.sine_samples;
  if (samples.size() < kSineMinSamples) return;
  const double span = secondsBetween(samples.back().time, samples.front().time);
  // 上一段模型刚失效（换板/重捕清空历史）时，沿用旧周期作为先验：
  // 往复目标的周期不会因为换一块板而改变，只需重建相位/幅值。
  const double prior_period =
      (state.has_sinusoid_prior && state.sinusoid_prior_omega > 0.2)
          ? 2.0 * kPi / state.sinusoid_prior_omega
          : 0.0;
  // 先验只用于"短窗重建"阶段（span < 0.9 个周期）。模型一旦按先验生效，
  // 后续帧继续走先验，直到窗口足够长再切回全频段搜索；否则每一帧都会在
  // "先验有效 / 全搜索无效"之间来回跳，正弦模型闪烁。
  const bool prior_recent =
      state.has_sinusoid_prior && prior_period > 0.0 &&
      secondsBetween(samples.back().time, state.sinusoid_prior_time) < 2.5 &&
      span >= 0.35 * prior_period && span < 0.90 * prior_period;
  if (!(span >= kSineMinSpanSec) && !prior_recent) return;

  Eigen::Vector3d mean = Eigen::Vector3d::Zero();
  for (const auto& sample : samples) mean += sample.position;
  mean /= static_cast<double>(samples.size());

  double cxx = 0.0;
  double cxy = 0.0;
  double cyy = 0.0;
  for (const auto& sample : samples) {
    const double dx = sample.position.x() - mean.x();
    const double dy = sample.position.y() - mean.y();
    cxx += dx * dx;
    cxy += dx * dy;
    cyy += dy * dy;
  }
  const double n = static_cast<double>(samples.size());
  cxx /= n;
  cxy /= n;
  cyy /= n;
  const double trace = cxx + cyy;
  const double disc = std::sqrt(std::max(0.0, 0.25 * (cxx - cyy) * (cxx - cyy) + cxy * cxy));
  const double lambda_max = 0.5 * trace + disc;
  const double lambda_min = std::max(0.5 * trace - disc, 1e-9);
  if (!(lambda_max / lambda_min >= kSineMinAxisRatio)) return;  // 不是直线往复

  Eigen::Vector2d axis2;
  if (std::abs(cxy) > 1e-9) {
    axis2 = Eigen::Vector2d(cxy, lambda_max - cxx).normalized();
  } else {
    axis2 = (cxx >= cyy) ? Eigen::Vector2d(1.0, 0.0) : Eigen::Vector2d(0.0, 1.0);
  }
  const Eigen::Vector3d axis(axis2.x(), axis2.y(), 0.0);
  const double mean_along = mean.dot(axis);
  const TimePoint ref = samples.front().time;
  // 先验只在运动轴基本不变时使用；轴方向变了说明可能换了目标/运动模式。
  const bool prior_ok =
      prior_recent && std::abs(axis.dot(state.sinusoid_prior_axis)) > 0.90;

  double best_omega = 0.0;
  double best_rms = std::numeric_limits<double>::max();
  double best_sin = 0.0;
  double best_cos = 0.0;
  double best_const = 0.0;
  const auto fit_at = [&](double omega, double& coef_sin, double& coef_cos,
                          double& coef_const, double& rms) {
    Eigen::Matrix3d normal = Eigen::Matrix3d::Zero();
    Eigen::Vector3d rhs = Eigen::Vector3d::Zero();
    for (const auto& sample : samples) {
      const double t = secondsBetween(sample.time, ref);
      const double u = sample.position.dot(axis) - mean_along;
      const Eigen::Vector3d basis(std::sin(omega * t), std::cos(omega * t), 1.0);
      normal += basis * basis.transpose();
      rhs += basis * u;
    }
    const Eigen::Vector3d coef = normal.ldlt().solve(rhs);
    if (!coef.allFinite()) {
      rms = std::numeric_limits<double>::max();
      return;
    }
    double sq = 0.0;
    for (const auto& sample : samples) {
      const double t = secondsBetween(sample.time, ref);
      const double u = sample.position.dot(axis) - mean_along;
      const double predicted =
          coef(0) * std::sin(omega * t) + coef(1) * std::cos(omega * t) + coef(2);
      sq += (predicted - u) * (predicted - u);
    }
    coef_sin = coef(0);
    coef_cos = coef(1);
    coef_const = coef(2);
    rms = std::sqrt(sq / n);
  };

  // 有周期先验时只在小范围内搜频率，避免短窗上拟合出另一条"看起来也对"的正弦。
  const double omega_lo = prior_ok ? 0.96 * state.sinusoid_prior_omega : 0.3;
  const double omega_hi = prior_ok ? 1.04 * state.sinusoid_prior_omega : 4.0;
  constexpr int kCoarseSteps = 60;
  for (int i = 0; i <= kCoarseSteps; ++i) {
    const double omega =
        omega_lo + (omega_hi - omega_lo) * static_cast<double>(i) / kCoarseSteps;
    double a = 0.0;
    double b = 0.0;
    double c = 0.0;
    double rms = 0.0;
    fit_at(omega, a, b, c, rms);
    if (rms < best_rms) {
      best_rms = rms;
      best_omega = omega;
      best_sin = a;
      best_cos = b;
      best_const = c;
    }
  }
  double step = 0.06;
  for (int round = 0; round < 3; ++round) {
    const double center = best_omega;
    for (int i = -15; i <= 15; ++i) {
      const double omega = center + step * static_cast<double>(i) / 15.0;
      if (omega < 0.2) continue;
      double a = 0.0;
      double b = 0.0;
      double c = 0.0;
      double rms = 0.0;
      fit_at(omega, a, b, c, rms);
      if (rms < best_rms) {
        best_rms = rms;
        best_omega = omega;
        best_sin = a;
        best_cos = b;
        best_const = c;
      }
    }
    step /= 4.0;
  }

  const double amplitude = std::hypot(best_sin, best_cos);
  if (!(amplitude >= kSineMinAmpM) || !(best_rms <= kSineMaxResidualM)) return;

  // 短窗口下"很慢的正弦"也能把一段轨迹拟合得很平（残差可能低于门限），
  // 但它的速度幅值远小于真实目标。用窗口内实测速度的峰值做交叉校验：
  // 真模型的 A·ω 应接近观测到的最大速度；错误慢模型的 A·ω 明显偏小。
  double observed_peak_speed = 0.0;
  for (const auto& sample : samples) {
    observed_peak_speed = std::max(observed_peak_speed, sample.velocity.norm());
  }
  // 峰速校验只用于"短窗口刚接管且没有周期先验"的阶段。窗口覆盖大半个周期后，
  // 位置拟合本身已经足够定频；此时 EKF 速度在折返点的滞后/噪声反而会把正确
  // 模型误判掉。有周期先验时频率已被约束，短窗靠近折返点也会让观测峰速偏小，
  // 不再用峰速否定它。
  if (span < 4.0 && !prior_ok) {
    const double model_peak_speed = amplitude * best_omega;
    if (observed_peak_speed > 0.20 &&
        (model_peak_speed < 0.60 * observed_peak_speed ||
         model_peak_speed > 1.60 * observed_peak_speed + 0.20)) {
      return;
    }
  }
  if (span < 4.0) {
    // 峰速一致还不够：短窗上一条"频率偏快"的假正弦可能有相同的 A·ω，
    // 但它的速度相位与实测对不上。逐样本比较模型速度与实测速度的 RMS。
    double velocity_sq = 0.0;
    for (const auto& sample : samples) {
      const double t = secondsBetween(sample.time, ref);
      const double model_v =
          best_omega * (best_sin * std::cos(best_omega * t) -
                        best_cos * std::sin(best_omega * t));
      const double observed_v = sample.velocity.dot(axis);
      const double dv = model_v - observed_v;
      velocity_sq += dv * dv;
    }
    // 速度校验门限随目标速度放大：EKF 速度噪声与目标速度同量级增长，
    // 固定 0.40 m/s 会把 1.5~2 m/s 的正确模型误判掉。
    const double velocity_rms_limit =
        std::max(kSineMaxVelocityRmsMps, 0.50 * observed_peak_speed);
    if (std::sqrt(velocity_sq / static_cast<double>(samples.size())) >
        velocity_rms_limit) {
      return;
    }
  }

  // 频率可辨识性：窗口不足 ~0.9 个周期时，(A, 相位, 常数项) 之间存在近简并，
  // 可以拟合出残差很小、但外推半米开外的假正弦（实测 1.8~3 s 窗口 c 可达
  // ±0.28 m）。这类模型比"暂时没有正弦"危害大得多，直接判无效，
  // 让第五讲退回短时二次模型，等窗口覆盖一个完整周期后再接管。
  const double estimated_period = 2.0 * kPi / best_omega;
  if (prior_ok) {
    if (!(span >= 0.35 * estimated_period)) return;
  } else if (!(span >= 0.65 * estimated_period)) {
    return;
  }

  state.sinusoid_valid = true;
  state.sinusoid_ref = ref;
  state.has_sinusoid_prior = true;
  // 只用"全频段搜索"的结果更新周期先验。若用先验拟合的结果反过来更新先验，
  // 频率会沿搜索边界逐次漂移（实测可从 1.57 一路爬到 1.71 rad/s）。
  if (!prior_ok) {
    state.sinusoid_prior_omega = best_omega;
    state.sinusoid_prior_axis = axis;
  }
  state.sinusoid_prior_time = samples.back().time;
  // 用拟合常数项 c 修正中心：模型为 mean_along + c + a·sin + b·cos。
  // 只用样本均值时会丢掉 c，而窗口覆盖非整数周期/采样不匀时 c 不为零，
  // 表现为整段瞄准的横向常值偏移（逐发实测可达 30~60 mm）。
  state.sinusoid_center = mean + axis * best_const;
  state.sinusoid_axis = axis;
  state.sinusoid_sin = best_sin;
  state.sinusoid_cos = best_cos;
  state.sinusoid_omega = best_omega;
  state.sinusoid_rms = best_rms;
  state.sinusoid_speed_max = amplitude * best_omega;
  state.sinusoid_amplitude = amplitude;
  if (!was_valid) {
    state.has_sinusoid_since = true;
    state.sinusoid_valid_since = samples.back().time;
    // 残差小 -> 更快进入纯正弦；残差接近门限 -> 混合更久，防跳变。
    state.sinusoid_blend_sec = 0.40;
  }
  if (sineDebugEnabled()) {
    // 低频（1 Hz）模型自检：中心/频率/幅值是否随窗口滑动漂移。
    static TimePoint last_model_log{};
    if (last_model_log == TimePoint{} ||
        secondsBetween(samples.back().time, last_model_log) >= 1.0) {
      const double t_new = secondsBetween(samples.back().time, ref);
      std::fprintf(stderr,
                   "SINE MODEL t=%.3f span=%.2f n=%zu w=%.4f amp=%.3f rms=%.1fmm "
                   "c=%.1fmm center=(%.3f %.3f %.3f) axis=(%.2f %.2f) ab=(%.3f %.3f) "
                   "t_new=%.2f\n",
                   std::chrono::duration<double>(samples.back().time.time_since_epoch())
                       .count(),
                   span, samples.size(), best_omega, amplitude, best_rms * 1000.0,
                   best_const * 1000.0, state.sinusoid_center.x(),
                   state.sinusoid_center.y(), state.sinusoid_center.z(), axis.x(),
                   axis.y(), best_sin, best_cos, t_new);
      last_model_log = samples.back().time;
    }
  }
}

// 正弦模型在参考时刻之后 dt 秒的位置。
Eigen::Vector3d predictSinusoid(const AimState& state, double dt) {
  const double w = state.sinusoid_omega;
  const double s = state.sinusoid_sin * std::sin(w * dt) +
                   state.sinusoid_cos * std::cos(w * dt);
  return state.sinusoid_center + state.sinusoid_axis * s;
}

}  // namespace

// ===========================================================================
//  弹道入口
// ===========================================================================
BallisticSolution solveBallistic(double v0, double distance, double height,
                                 const BallisticParams& params) {
  if (params.drag_enabled && params.drag_k > 0.0) {
    return solveBallisticDrag(v0, distance, height, params);
  }
  return solveBallisticVacuum(v0, distance, height, params.gravity,
                              params.max_flight_time);
}

// ===========================================================================
//  实测弹速滤波
// ===========================================================================
void BulletSpeedEstimator::reset() {
  has = false;
  value = 0.0;
  latest_raw = 0.0;
  candidate = 0.0;
  candidate_since = TimePoint{};
  last_update = TimePoint{};
}

double BulletSpeedEstimator::update(double measured, TimePoint now) {
  constexpr double kMinSpeed = 5.0;
  constexpr double kMaxSpeed = 45.0;

  if (!std::isfinite(measured) || measured < kMinSpeed || measured > kMaxSpeed) {
    return has ? value : std::numeric_limits<double>::quiet_NaN();
  }
  latest_raw = measured;

  if (!has) {
    has = true;
    value = measured;
    candidate = measured;
    candidate_since = now;
    last_update = now;
    return value;
  }

  const double dt = std::clamp(secondsBetween(now, last_update), 0.0, 0.5);
  last_update = now;
  const double difference = measured - value;

  if (std::abs(difference) <= kSpeedOutlierMps) {
    // 正常波动：按时间常数做指数平滑，抑制摩擦轮测量噪声。
    const double alpha = 1.0 - std::exp(-dt / kSpeedEmaTau);
    value += alpha * difference;
    candidate = value;
    candidate_since = now;
  } else {
    // 明显偏离：先当野值；只有持续 kSpeedCandidateHoldSec 才认为是真实跳变。
    if (std::abs(measured - candidate) > 0.5) {
      candidate = measured;
      candidate_since = now;
    } else if (secondsBetween(now, candidate_since) >= kSpeedCandidateHoldSec) {
      value = measured;
      candidate = measured;
      candidate_since = now;
    }
  }
  return value;
}

// ===========================================================================
//  跨帧状态
// ===========================================================================
void AimState::reset() {
  bullet_speed.reset();
  obs_latency_ms = 0.0;
  comm_latency_ms = 0.0;
  inference_ms = 0.0;
  gimbal_error_deg = 0.0;
  has_gimbal_rate = false;
  last_gimbal_time = TimePoint{};
  last_gimbal_yaw = 0.0;
  last_gimbal_pitch = 0.0;
  gimbal_yaw_rate = 0.0;
  gimbal_pitch_rate = 0.0;
  solve_us = 0.0;

  last_result_time = TimePoint{};
  has_result_time = false;
  frame_period_ms = 0.0;
  command_delay_ms = 0.0;

  has_target_memory = false;
  last_target = Target{};
  last_target_time = TimePoint{};
  coasting = false;
  predicted_streak = 0;
  lost_frames = 0;

  motion_samples.clear();
  has_motion = false;
  motion_fit_trusted = false;
  motion_time = TimePoint{};
  motion_position.setZero();
  motion_velocity.setZero();
  motion_acceleration.setZero();

  still_active = false;
  still_since = TimePoint{};
  static_active = false;
  static_since = TimePoint{};
  has_lead_filter = false;
  filtered_flight_s = 0.0;
  filtered_vx = 0.0;
  has_last_fast_time = false;
  last_fast_time = TimePoint{};
  sinusoid_rms = 1.0;
  has_sinusoid_since = false;
  sinusoid_valid_since = TimePoint{};
  sinusoid_blend_sec = 0.4;
  sinusoid_speed_max = 0.0;
  sinusoid_amplitude = 0.0;

  has_pending_reacquire = false;
  pending_target = Target{};
  pending_time = TimePoint{};
  pending_frames = 0;

  has_command = false;
  commanded_yaw = 0.0;
  commanded_pitch = 0.0;
  last_command_time = TimePoint{};

  telemetry = AimTelemetry{};
}

// ===========================================================================
//  第五讲主流程
// ===========================================================================
Command lesson05_aiming(const AimInputs& inputs, TimePoint now, AimState& state) {
  const auto solve_start = Clock::now();
  Command command;

  AimTelemetry& tel = state.telemetry;
  tel = AimTelemetry{};
  tel.drag = state.ballistics.drag_enabled && state.ballistics.drag_k > 0.0;
  tel.infer_ms = inputs.inference_ms;
  if (inputs.inference_ms > 0.0) {
    ema(state.inference_ms, inputs.inference_ms, 0.2);
    tel.infer_ms = state.inference_ms;
  }

  // ---- 1. 实测弹速（不是写死的 25 m/s） ----
  // 控制节拍监测：500 Hz 线程若被阻塞（单拍 >20 ms），恢复后的前 3 拍把
  // 开火门限收严，避免用停顿期间的陈旧瞄准点继续倾泻。
  const double control_dt =
      state.has_command ? secondsBetween(now, state.last_command_time) : 0.0;
  if (control_dt > 0.020) {
    state.recovery_ticks = 3;
  } else if (state.recovery_ticks > 0) {
    --state.recovery_ticks;
  }

  const double v0 = state.bullet_speed.update(inputs.bullet_speed, now);
  tel.v0 = v0;
  tel.v0_raw = state.bullet_speed.latest_raw;
  if (!std::isfinite(v0) || v0 <= 0.0) {
    tel.solve_us =
        std::chrono::duration<double, std::micro>(Clock::now() - solve_start).count();
    state.solve_us = tel.solve_us;
    return command;  // 没有有效弹速 -> 不控制
  }

  // ---- 2. 通信延迟：反馈消息的年龄（往返近似对称） ----
  double comm_latency = 0.0;
  if (inputs.gimbal.valid) {
    comm_latency = std::clamp(secondsBetween(now, inputs.gimbal.timestamp), 0.0,
                              kMaxCommLatencySec);
    ema(state.comm_latency_ms, comm_latency * 1000.0, kLatencyEmaAlpha);
    tel.comm_ms = state.comm_latency_ms;
  }

  // 云台角速度：反馈帧变化时差分并平滑，供开火门控做 8 ms 预测。
  if (inputs.gimbal.valid) {
    if (state.has_gimbal_rate) {
      const double dt_rate = secondsBetween(inputs.gimbal.timestamp, state.last_gimbal_time);
      if (dt_rate > 0.001 && dt_rate < 0.1) {
        ema(state.gimbal_yaw_rate,
            wrapPi(inputs.gimbal.yaw - state.last_gimbal_yaw) / dt_rate, 0.5);
        ema(state.gimbal_pitch_rate,
            (inputs.gimbal.pitch - state.last_gimbal_pitch) / dt_rate, 0.5);
      }
    }
    state.last_gimbal_time = inputs.gimbal.timestamp;
    state.last_gimbal_yaw = inputs.gimbal.yaw;
    state.last_gimbal_pitch = inputs.gimbal.pitch;
    state.has_gimbal_rate = true;
  }

  // ---- 3. 目标记忆 / 短时预测 / 重新捕获 ----
  bool have_target = false;
  Target target;
  TimePoint target_time;

  // 控制线程比视觉快：如果视觉线程卡住，拿到的结果会越来越旧。
  // 超过短时外推窗口就按"丢靶"处理，不能拿着几秒前的位置继续算。
  // 正弦模型有效时轨迹是已知的（往复运动），可以安全外推更久；这样检测
  // 偶发断档不会让云台停火，直接保住射频占空比。
  const double coast_limit = state.sinusoid_valid ? kSineCoastMaxSec : kCoastMaxSec;
  const bool input_fresh =
      inputs.target.has_value() &&
      secondsBetween(now, inputs.target_time) <= coast_limit;

  if (input_fresh) {
    target_time = inputs.target_time;
    bool accept = true;

    if (state.has_target_memory) {
      // 与"最近一次直接观测 + 运动模型外推"比较，而不是与上一帧预测比较：
      // 这样即使中间连续多帧都是 TEMP_LOST 外推，重新出现时的跳变仍能被识别。
      const TimePoint reference_time =
          state.has_motion ? state.motion_time : state.last_target_time;
      const Eigen::Vector3d reference_position =
          state.has_motion ? state.motion_position : state.last_target.position;
      const Eigen::Vector3d reference_velocity =
          state.has_motion ? state.motion_velocity : state.last_target.velocity;
      const Eigen::Vector3d reference_acceleration =
          state.has_motion ? state.motion_acceleration : Eigen::Vector3d::Zero();
      const double gap = secondsBetween(target_time, reference_time);
      // 只在"刚刚丢过靶/只有外推帧"之后才做重捕确认。
      // 连续的直接观测流里，正常运动/换板交给第四讲处理，不要在这里反复拒绝，
      // 否则控制线程会退回 coast 状态、长时间无法开火。
      const bool after_loss =
          state.predicted_streak > 0 || state.coasting || state.lost_frames > 0;
      if (gap > kReacquireGapSec && after_loss) {
        const Eigen::Vector3d predicted =
            reference_position + reference_velocity * gap +
            0.5 * reference_acceleration * gap * gap;
        const double jump = (inputs.target->position - predicted).norm();
        if (jump > kReacquireJumpM) {
          // 重新出现的位置离外推太远：可能是换板/换目标，先确认两帧一致再接受。
          if (state.has_pending_reacquire &&
              secondsBetween(target_time, state.pending_time) <= kPendingWindowSec &&
              (inputs.target->position - state.pending_target.position).norm() <=
                  kReacquireConsistencyM) {
            ++state.pending_frames;
          } else {
            state.has_pending_reacquire = true;
            state.pending_target = *inputs.target;
            state.pending_time = target_time;
            state.pending_frames = 1;
          }
          if (state.pending_frames < kReacquireConfirmFrames) {
            accept = false;
          } else {
            state.has_pending_reacquire = false;
            state.pending_frames = 0;
          }
        } else {
          state.has_pending_reacquire = false;
          state.pending_frames = 0;
        }
      } else {
        state.has_pending_reacquire = false;
        state.pending_frames = 0;
      }
    }

    if (accept) {
      // 控制线程比视觉快得多，同一个跟踪结果会被重复使用很多个节拍；
      // 预测帧计数和运动模型只在"新的结果"上更新一次。
      const bool new_result =
          !state.has_target_memory || target_time != state.last_target_time;
      state.last_target = *inputs.target;
      state.last_target_time = target_time;
      state.has_target_memory = true;
      state.lost_frames = 0;
      state.coasting = false;  // 重新拿到有效结果，退出丢靶外推
      if (new_result) {
        if (state.has_result_time) {
          const double period_ms =
              secondsBetween(target_time, state.last_result_time) * 1000.0;
          if (period_ms > 5.0 && period_ms < 500.0) {
            ema(state.frame_period_ms, period_ms, 0.2);
          }
        }
        state.last_result_time = target_time;
        state.has_result_time = true;
        if (inputs.target->predicted) {
          ++state.predicted_streak;
        } else {
          state.predicted_streak = 0;
        }
        updateMotionModel(state, *inputs.target, target_time,
                          !inputs.target->predicted);
      }
      target = *inputs.target;
      have_target = true;
    }
  }

  if (!have_target && state.has_target_memory) {
    // 跟踪已经 LOST：用最后一次速度短时外推，让云台保持预测而不是立刻松开。
    const double age = secondsBetween(now, state.last_target_time);
    if (age <= coast_limit) {
      have_target = true;
      target = state.last_target;
      target_time = state.last_target_time;
      state.coasting = true;
      ++state.predicted_streak;
      ++state.lost_frames;
      if (!state.has_motion) {
        updateMotionModel(state, target, target_time, false);
      }
    }
  }

  if (!have_target) {
    state.coasting = false;
    tel.solve_us =
        std::chrono::duration<double, std::micro>(Clock::now() - solve_start).count();
    state.solve_us = tel.solve_us;
    return command;
  }

  tel.coasting = state.coasting;
  tel.centered = target.centered;
  tel.target_predicted = target.predicted;
  tel.v_target = target.velocity.norm();
  tel.target_position = target.position;

  // 曝光时刻到解算时刻的总延迟（含图像传输、排队、推理、跟踪）。
  const double obs_latency = std::max(0.0, secondsBetween(now, target_time));
  ema(state.obs_latency_ms, obs_latency * 1000.0, kLatencyEmaAlpha);
  tel.obs_ms = state.obs_latency_ms;
  tel.target_age_ms = obs_latency * 1000.0;

  // ---- 4. 不动点迭代：t_f 取决于 p_hit，p_hit 又取决于 t_f ----
  //
  //   t_f ← 0
  //   重复：
  //     p_hit ← p_obs + v·(Δt₁ + delay + t_f)
  //     (θ, t_f_new) ← 弹道解算(v0, |p_hit.xy|, p_hit.z)
  //     若 |t_f_new − t_f| < 1 ms → 停
  //     t_f ← t_f_new
  //
  // 对横向运动的靶，两次就基本收敛；写成循环是为了把高速/远距离的情况也覆盖。
  // 通信延迟只取反馈消息的年龄：Δt₁ 已经覆盖了曝光→解算的整段。
  // 指令在仿真 Update 里的等待时间（用视觉结果周期估计）只做统计；
  // 实测把它叠加进提前量会过冲，因为目标状态本身已经是在解算时刻估计的。
  state.command_delay_ms = std::clamp(state.frame_period_ms, 0.0, 60.0);
  tel.cmd_ms = state.command_delay_ms;
  const double lead_base =
      obs_latency + kFireDelaySec + comm_latency + kExtraLeadLatencySec;

  // 预测锚点：最近一次直接观测（含二次项）；TEMP_LOST 时也继续用它外推。
  const bool motion_ready = state.has_motion;
  Eigen::Vector3d motion_position =
      motion_ready ? state.motion_position : target.position;
  // 速度优先用二次拟合（补 EKF 的相位滞后）；拟合不可信时 updateMotionModel
  // 会保留第四讲 EKF 速度作为兜底。二次项已阻尼/限幅。
  Eigen::Vector3d motion_velocity =
      motion_ready ? state.motion_velocity : target.velocity;
  Eigen::Vector3d motion_acceleration =
      motion_ready ? state.motion_acceleration : Eigen::Vector3d::Zero();
  const TimePoint motion_time = motion_ready ? state.motion_time : target_time;
  const double anchor_gap = std::max(0.0, secondsBetween(target_time, motion_time));

  // 静止/微动目标：速度死区，避免把滤波噪声外推成横向偏差
  // （静止靶的 EKF 速度本身就有几厘米/秒的抖动，外推 0.3 s 会变成好几厘米）。
  if (target.velocity.norm() < kVelocityDeadbandMps) {
    motion_velocity.setZero();
    motion_acceleration.setZero();
  }

  // ---- 绝对静止判定：用位移，不用 EKF 速度 ----
  bool measured_still = false;
  double still_span = 0.0;
  double still_disp = 0.0;
  const bool was_static = state.static_active;
  if (state.motion_samples.size() >= 4) {
    const auto& last = state.motion_samples.back();
    still_span = secondsBetween(last.time, state.motion_samples.front().time);
    // 锁定后放宽对窗口长度的要求：短暂掉帧时仍保持静止判定。
    const double min_span = was_static ? 0.20 : kStaticMinSpanSec;
    if (still_span >= min_span) {
      // 只统计"视线切向"位移：PnP 的深度噪声（远距离 0.1~0.2 m）沿视线径向，
      // 若计入 3D 位移，3~5 m 的静止靶会被误判成运动，进而放开外推。
      const Eigen::Vector3d radial =
          last.position.norm() > 1e-6 ? last.position.normalized() : Eigen::Vector3d::UnitY();
      for (const auto& sample : state.motion_samples) {
        const Eigen::Vector3d delta = sample.position - last.position;
        still_disp =
            std::max(still_disp, (delta - radial * delta.dot(radial)).norm());
      }
      // 远距离切向噪声更大：阈值随距离放大，避免 3~5 m 静止靶无法锁定。
      const double range_scale = std::clamp(last.position.norm() / 3.0, 1.0, 2.0);
      const double base_threshold = kStaticDisplacementM * range_scale;
      // 带滞回：锁定后放宽到 1.8 倍才解锁，避免在阈值附近反复 LOCK/UNLOCK。
      const double threshold = was_static ? 1.8 * base_threshold : base_threshold;
      measured_still = still_disp < threshold;
      // 低速往复靶在折返点附近 0.4 s 的切向位移也会低于阈值（0.5 m/s 时
      // 约 0.06 m），不能据此判静止。只要已收敛的正弦模型仍能解释当前量测，
      // 就保持运动状态；真换成静止靶时模型会因振幅/RMS 失效，静止判定随后生效。
      if (measured_still && state.sinusoid_valid && !state.sine_samples.empty()) {
        const Eigen::Vector3d predicted =
            predictSinusoid(state, secondsBetween(last.time, state.sinusoid_ref));
        const double range_scale = std::clamp(last.position.norm() / 3.0, 1.0, 2.0);
        if ((last.position - predicted).norm() < 0.10 * range_scale) {
          measured_still = false;
          if (sineDebugEnabled()) {
            std::fprintf(stderr, "STATIC SUPPRESS!!! reason=sine_explains disp=%.3f\n",
                         still_disp);
          }
        }
      }
    } else if (was_static) {
      measured_still = true;  // 样本不足是掉帧，不是目标开始移动
    }
  } else if (was_static) {
    measured_still = true;
  }
  if (measured_still) {
    if (!state.static_active) {
      state.static_active = true;
      state.static_since = target_time;
    }
  } else {
    state.static_active = false;
  }
  constexpr bool kEnableStaticGuard = true;
  const bool static_target =
      kEnableStaticGuard && state.static_active &&
      secondsBetween(target_time, state.static_since) >= kStaticHoldSec;
  if (static_target != state.static_reported) {
    if (sineDebugEnabled()) {
      std::fprintf(stderr, "STATIC %s!!! v=%.3f disp=%.3f span=%.2f\n",
                   static_target ? "LOCK" : "UNLOCK", target.velocity.norm(),
                   still_disp, still_span);
    }
    state.static_reported = static_target;
  }
  if (static_target) {
    // 正弦模型在静止期间不能用于预测，先置无效；但不要立刻清空历史：
    // 慢速往复靶在折返点附近会被短暂误判成静止（0.5 m/s 时约 0.5 s），
    // 清空后正弦模型要重新积累 0.65 个周期，DPS 会明显掉。只有持续静止
    // 超过 1 s 才清空，真静止靶仍然会走"重新积累"的路径。
    state.sinusoid_valid = false;
    state.has_sine_pending_jump = false;
    if (secondsBetween(target_time, state.static_since) > 1.0) {
      state.sine_samples.clear();
    }
  }
  // 正弦模型有效时进入爆发期（倾泻 + 正弦预测）。
  const bool sine_active = state.sinusoid_valid && !target.spin_valid;
  const double sine_blend =
      (sine_active && state.has_sinusoid_since)
          ? std::clamp(secondsBetween(now, state.sinusoid_valid_since) /
                           std::max(0.05, state.sinusoid_blend_sec),
                       0.0, 1.0)
          : 1.0;
  const bool cold_start = !sine_active && !target.spin_valid;
  if (cold_start) {
    if (state.motion_samples.size() >= 2 && state.motion_samples.size() < 5) {
      const auto& prev = state.motion_samples[state.motion_samples.size() - 2];
      const auto& last = state.motion_samples.back();
      const double dt = secondsBetween(last.time, prev.time);
      Eigen::Vector3d initial = Eigen::Vector3d::Zero();
      if (dt > 0.005 && dt < 0.3) initial = (last.position - prev.position) / dt;
      motion_velocity =
          initial.norm() > 0.15 ? initial : target.velocity;  // 静止靶的差分噪声不要当速度
    } else if (!state.motion_fit_trusted) {
      // 二次拟合不可信时，用最近 ~0.2 s 的量测位置差分会比直接用 EKF 速度稳：
      // EKF 被 PnP 离群带偏时会给出 2 m/s 以上的假速度，这是正弦模型暂时
      // 失效时云台"抖一下"的主要来源。
      const auto& last = state.motion_samples.back();
      const AimState::MotionSample* reference = nullptr;
      double best_gap = 1e9;
      for (const auto& sample : state.motion_samples) {
        const double dt = secondsBetween(last.time, sample.time);
        if (dt > 0.08 && std::abs(dt - 0.20) < best_gap) {
          best_gap = std::abs(dt - 0.20);
          reference = &sample;
        }
      }
      bool used_difference = false;
      if (reference != nullptr) {
        const double dt = secondsBetween(last.time, reference->time);
        const Eigen::Vector3d difference = (last.position - reference->position) / dt;
        if (difference.allFinite() && difference.norm() <= 3.0) {
          motion_velocity = difference;
          used_difference = true;
        }
      }
      if (!used_difference) motion_velocity = target.velocity;
    }
    // 不再无条件清零加速度：二次拟合可信时用它补上换向端的减速/反向，
    // 否则 CV 外推会在折返点系统性过冲（实测开局 50~95 mm）。
    // 拟合不可信时 updateMotionModel 已经把加速度置零，这里无需再动。
  }
  // 静止目标：禁止任何外推，锚点用最新量测，速度/加速度归零。
  // 这样 t_predict 里只剩弹道飞行时间（打当前坐标），EKF 的假速度不再被放大。
  if (static_target && !state.motion_samples.empty()) {
    motion_position = target.has_measured_position
                          ? target.measured_position
                          : state.motion_samples.back().position;
    motion_velocity.setZero();
    motion_acceleration.setZero();
  }
  // 地面靶没有竖直速度；EKF 的 vz 噪声不进入预测。
  motion_velocity.z() = 0.0;
  // 运动平稳性：二次拟合可信、速度足够大（不在折返点附近）、加速度小（中段匀速）。
  // 满足时说明目标在"平直段"，预测误差小，可以把开火门控放宽、射频打满；
  // 折返/急停时加速度大或速度过零，退回严格门限，只打有把握的弹。
  const bool smooth_motion =
      state.motion_fit_trusted && motion_velocity.norm() >= kSmoothMinSpeedMps &&
      motion_acceleration.norm() <= kSmoothMaxAccelMps2 && !target.centered;
  tel.v_est = motion_velocity.norm();
  tel.a_est = motion_acceleration.norm();

  BallisticSolution solution;
  Eigen::Vector3d aim_point = target.position;
  double flight_time = 0.0;
  bool solvable = true;
  int iterations = 0;

  // 速度相关的动态时间补偿：预测时刻 = now + 飞行 + 标定延迟 + K·vx + 通信。
  // 正弦靶中段速度最大、两端最小；K·vx 让提前时间随速度变化（单位 s/(m/s)）。
  // K=0 等价于原来的固定 50 ms；限幅防止折返点符号抖动带来跳变。
  const auto dynamicLeadSec = [](double vx) {
    return std::clamp(kVelocityLeadGainSecPerMps * vx, -0.010, 0.010);
  };

  // 正弦模型有效时，命中点直接由模型在"子弹到达时刻"求值：
  // 到达时刻 = now + 飞行时间 + 标定延迟 + 通信延迟。它天然包含换向端的
  // 减速/折返，不需要再依赖端点上不稳定的瞬时速度。
  const auto sinusoidAimPoint = [&](double flight) {
    const double base_dt = flight + kExtraLeadLatencySec + comm_latency;
    const double t_hit = secondsBetween(now, state.sinusoid_ref) + base_dt;
    const double w = state.sinusoid_omega;
    const double s_dot = w * (state.sinusoid_sin * std::cos(w * t_hit) -
                              state.sinusoid_cos * std::sin(w * t_hit));
    const double vx = state.sinusoid_axis.x() * s_dot;
    const TimePoint arrival =
        now + std::chrono::duration_cast<Clock::duration>(
                  std::chrono::duration<double>(base_dt + dynamicLeadSec(vx)));
    return predictSinusoid(state, secondsBetween(arrival, state.sinusoid_ref));
  };

  // 旋转靶命中点：旋转中心固定（小陀螺），车体只转不平移。
  // 命中时刻 theta_hit = theta + omega*dt，四块板在 theta_hit + k*pi/2；
  // 选命中时刻最正对视线的一块，并带滞回避免来回换板；都太侧时瞄中心不开火。
  bool spin_centered = false;
  const auto spinAimPoint = [&](double flight) -> Eigen::Vector3d {
    const TimePoint arrival =
        now + std::chrono::duration_cast<Clock::duration>(
                  std::chrono::duration<double>(flight + kExtraLeadLatencySec + comm_latency));
    const double dt = secondsBetween(arrival, target_time);
    const Eigen::Vector3d center = target.spin_center;
    const double theta_hit = target.spin_theta + target.spin_omega * dt;
    const Eigen::Vector3d offset = target.position - center;
    int current = 0;
    if (offset.head<2>().norm() > 0.5 * target.spin_radius) {
      const double angle_obs = std::atan2(offset.y(), offset.x());
      current = static_cast<int>(std::lround((angle_obs - target.spin_theta) / (kPi / 2.0)));
      current = ((current % 4) + 4) % 4;
    }
    int best = current;
    double best_facing = -2.0;
    double best_angle = theta_hit + current * kPi / 2.0;
    Eigen::Vector3d best_pos = center;
    for (int k = 0; k < 4; ++k) {
      const double angle = theta_hit + k * kPi / 2.0;
      const Eigen::Vector3d normal(std::cos(angle), std::sin(angle), 0.0);
      const Eigen::Vector3d pos = center + target.spin_radius * normal;
      const double facing = normal.dot((-pos).normalized());
      if (facing > best_facing) {
        best_facing = facing;
        best = k;
        best_angle = angle;
        best_pos = pos;
      }
    }
    if (target.centered || !(target.spin_radius >= 0.05)) {
      spin_centered = true;
      return center;
    }
    {
      const double angle0 = theta_hit + current * kPi / 2.0;
      const Eigen::Vector3d n0(std::cos(angle0), std::sin(angle0), 0.0);
      const Eigen::Vector3d p0 = center + target.spin_radius * n0;
      const double f0 = n0.dot((-p0).normalized());
      if (f0 + 0.05 >= best_facing) {
        best_facing = f0;
        best_angle = angle0;
        best_pos = p0;
      }
    }
    if (best_facing < 0.30) {
      spin_centered = true;
      return center;
    }
    spin_centered = false;
    // 沿板面切向/竖直方向的小偏移（见常量说明；用于排查仿真连续查询失败）。
    const Eigen::Vector3d tangent(-std::sin(best_angle), std::cos(best_angle), 0.0);
    Eigen::Vector3d aim = best_pos + kSpinAimTangentialOffsetM * tangent;
    aim.z() += kSpinAimVerticalOffsetM;
    return aim;
  };

  // 出膛点：来自 /tf 的 gimbal_link->muzzle（lesson04 已按当前云台姿态旋到世界系）。
  // 拿不到 TF 时退回云台原点，不再写死高度补偿。
  const Eigen::Vector3d launch_point =
      target.has_muzzle_offset ? target.muzzle_offset : Eigen::Vector3d::Zero();
  tel.has_launch_point = target.has_muzzle_offset;
  tel.launch_point = launch_point;
  // 目标相对枪口的矢量：弹道解算的水平距离/高度差必须从真实枪口起算。
  const auto relativeToMuzzle = [&](const Eigen::Vector3d& p) {
    return p - launch_point;
  };

  for (iterations = 1; iterations <= kFixpointMaxIterations; ++iterations) {
    if (sine_active) {
      const Eigen::Vector3d sine_point = sinusoidAimPoint(flight_time);
      if (sine_blend >= 0.999) {
        aim_point = sine_point;
      } else {
        const double tau = anchor_gap + lead_base + flight_time +
                          dynamicLeadSec(motion_velocity.x());
        const Eigen::Vector3d linear_point =
            motion_position + motion_velocity * tau + 0.5 * motion_acceleration * tau * tau;
        aim_point = (1.0 - sine_blend) * linear_point + sine_blend * sine_point;
      }
    } else if (target.spin_valid) {
      aim_point = spinAimPoint(flight_time);
    } else {
      const double tau = anchor_gap + lead_base + flight_time +
                          dynamicLeadSec(motion_velocity.x());
      aim_point = motion_position + motion_velocity * tau +
                  0.5 * motion_acceleration * tau * tau;
    }
    const Eigen::Vector3d relaunch = relativeToMuzzle(aim_point);
    const double horizontal = std::hypot(relaunch.x(), relaunch.y());
    // 注意：世界系原点在云台，但"前方"不一定是 +x 轴（仿真里 IMU 稳定系的前方是 -y）。
    // 这里只检查水平距离和数值有效性；目标是否在相机前方已由 PnP 的 tvec.z>0 保证，
    // 不能再按 x 轴符号判断，否则会把横向扫描的一半当成"身后"。
    if (!(horizontal >= kMinForwardM) || !std::isfinite(horizontal) ||
        !std::isfinite(relaunch.z())) {
      solvable = false;
      break;
    }
    solution = solveBallistic(v0, horizontal, relaunch.z(), state.ballistics);
    if (!solution.solvable) {
      solvable = false;
      break;
    }
    const double error = std::abs(solution.flight_time - flight_time);
    flight_time = solution.flight_time;
    if (error < kFixpointToleranceSec) break;
  }

  // ---- 输入低通：只平滑"喂给公式"的飞行时间和横向速度 ----
  // 单帧 PnP 距离/速度抖动会被 t_fly 和动态提前量放大成毫米~厘米级偏差；
  // EMA(alpha=0.2) + 20% 野值丢弃。最终下发的云台角仍由当前几何解算，
  // 只是公式输入更稳。超过 0.5 s 没有新数据（换靶/重捕）则直接重置。
  if (solvable) {
    const bool reset_filter = !state.has_lead_filter ||
                              secondsBetween(target_time, state.lead_filter_time) > 0.5;
    if (reset_filter) {
      state.filtered_flight_s = flight_time;
      state.filtered_vx = motion_velocity.x();
      state.has_lead_filter = true;
    } else {
      const double previous = state.filtered_flight_s;
      if (std::abs(flight_time - previous) <= 0.20 * std::max(previous, 0.02)) {
        state.filtered_flight_s = 0.8 * previous + 0.2 * flight_time;
      }
      state.filtered_vx = 0.8 * state.filtered_vx + 0.2 * motion_velocity.x();
    }
    state.lead_filter_time = target_time;
  }
  const double aim_flight = state.has_lead_filter ? state.filtered_flight_s : flight_time;
  const double aim_vx = state.has_lead_filter ? state.filtered_vx : motion_velocity.x();

  if (solvable) {
    // 用收敛后的 t_f 再算一次命中点；弹道对 t_f 的依赖很弱，不需要再迭代。
    if (sine_active) {
      const Eigen::Vector3d sine_point = sinusoidAimPoint(aim_flight);
      if (sine_blend >= 0.999) {
        aim_point = sine_point;
      } else {
        const double tau = anchor_gap + lead_base + aim_flight +
                          dynamicLeadSec(aim_vx);
        const Eigen::Vector3d linear_point =
            motion_position + motion_velocity * tau + 0.5 * motion_acceleration * tau * tau;
        aim_point = (1.0 - sine_blend) * linear_point + sine_blend * sine_point;
      }
    } else if (target.spin_valid) {
      aim_point = spinAimPoint(aim_flight);
    } else {
      const double tau = anchor_gap + lead_base + aim_flight +
                          dynamicLeadSec(aim_vx);
      aim_point = motion_position + motion_velocity * tau +
                  0.5 * motion_acceleration * tau * tau;
    }
    const Eigen::Vector3d relaunch = relativeToMuzzle(aim_point);
    const double horizontal = std::hypot(relaunch.x(), relaunch.y());
    const BallisticSolution final_solution =
        solveBallistic(v0, horizontal, relaunch.z(), state.ballistics);
    if (!final_solution.solvable) {
      solvable = false;
    } else {
      solution = final_solution;
      flight_time = solution.flight_time;
    }
  }

  if (target.spin_valid && spin_centered) target.centered = true;
  tel.solvable = solvable;
  tel.iterations = iterations;
  tel.flight_s = flight_time;
  tel.distance = solution.distance;
  tel.height = solution.height;
  tel.aim_point = aim_point;
  tel.lead_m = (aim_point - target.position).norm();

  if (!solvable) {
    tel.solve_us =
        std::chrono::duration<double, std::micro>(Clock::now() - solve_start).count();
    state.solve_us = tel.solve_us;
    return command;  // 明确"不控制"
  }

  // ---- 5. 世界系绝对角 ----
  // 偏航角也要按"枪口 -> 命中点"算：枪口相对云台原点有横向偏移，远距离时
  // 直接用云台原点方向的 atan2 会带来米级以外的系统性偏置。
  const Eigen::Vector3d final_relaunch = relativeToMuzzle(aim_point);
  const double desired_yaw = std::atan2(final_relaunch.y(), final_relaunch.x());
  const double desired_pitch =
      std::clamp(solution.pitch, kMinElevationRad, kMaxElevationRad);
  tel.yaw_deg = desired_yaw * 180.0 / kPi;
  tel.pitch_deg = desired_pitch * 180.0 / kPi;

  // 指令连续性：单步最多转 kMaxCommandSlewRadps，避免换板/重捕时指令剧烈跳变。
  double yaw = desired_yaw;
  double pitch = desired_pitch;
  if (state.has_command) {
    const double dt =
        std::clamp(secondsBetween(now, state.last_command_time), 0.0, 0.1);
    const double max_step = (cold_start ? kColdStartSlewRadps : kMaxCommandSlewRadps) * dt;
    yaw = state.commanded_yaw +
          std::clamp(wrapPi(desired_yaw - state.commanded_yaw), -max_step, max_step);
    pitch = state.commanded_pitch +
            std::clamp(desired_pitch - state.commanded_pitch, -max_step, max_step);
  }

  // ---- 6. 云台响应：对准误差 + 开火门控 ----
  double yaw_error = 0.0;
  double pitch_error = 0.0;
  bool aligned = inputs.assume_aligned;
  // DPS 倾泻模式（考核只计命中伤害）：正弦模型有效时不再用对准门控。
  const bool spray = !target.centered && sine_active;
  // 折返点判定用正弦模型在当前时刻的横向速度（比 EKF/短时模型更贴谱）。
  double gate_vx = motion_velocity.x();
  if (sine_active) {
    const double w = state.sinusoid_omega;
    const double t = secondsBetween(now, state.sinusoid_ref);
    gate_vx = state.sinusoid_axis.x() *
              (w * (state.sinusoid_sin * std::cos(w * t) -
                    state.sinusoid_cos * std::sin(w * t)));
  }
  const bool slow_turn = std::abs(gate_vx) < kSlowTurnVxMps;
  const double spray_gate = slow_turn ? kFireAlignSpraySlowRad : kFireAlignSprayRad;
  // 冷启动 2.5°；平稳段 1.1°；其余 0.35°；正弦爆发期由 spray 接管。
  // 这些角度是在训练场 3 m 距离上调的。考核距离未知，按 dist/3 线性缩放：
  // 远处预测/测距误差更大，放宽；近处收紧。限幅 [0.5, 2] 防止极端距离下
  // 门限离谱（0.5 倍约 0.18°，2 倍约 2.2°）。
  const double gate_scale = std::clamp(solution.distance / 3.0, 0.5, 2.0);
  const double recovery_scale = state.recovery_ticks > 0 ? 0.5 : 1.0;
  const double align_tolerance =
      (cold_start ? (2.5 * kPi / 180.0)
                  : (smooth_motion ? kFireAlignRelaxedRad : kFireAlignRad)) *
      gate_scale * recovery_scale;
  if (inputs.gimbal.valid) {
    yaw_error = wrapPi(desired_yaw - inputs.gimbal.yaw);
    pitch_error = desired_pitch - inputs.gimbal.pitch;
    // 实测：按 8 ms 角速度预测提前开火，射频只从 7.8 升到 8.3 发/s，
    // 但多出来的弹多数是在云台真正偏离 1~3°（换向段）时打出的，
    // 命中率从 94% 掉到 80%，DPS 反而下降。因此保留"当前反馈对准"判断；
    // 角速度仍保留在状态里供调试/后续前馈使用。
    const double spin_tolerance =
        (target.spin_valid && !target.centered) ? kFireAlignSpinRad * gate_scale : 0.0;
    const double tolerant =
        spray ? std::max(align_tolerance, spray_gate * gate_scale * recovery_scale)
              : std::max(align_tolerance, spin_tolerance);
    aligned = std::abs(yaw_error) <= tolerant && std::abs(pitch_error) <= tolerant;
    tel.gimbal_yaw_deg = inputs.gimbal.yaw * 180.0 / kPi;
    tel.gimbal_pitch_deg = inputs.gimbal.pitch * 180.0 / kPi;
    tel.yaw_err_deg = yaw_error * 180.0 / kPi;
    tel.pitch_err_deg = pitch_error * 180.0 / kPi;
    ema(state.gimbal_error_deg,
        (std::abs(yaw_error) + std::abs(pitch_error)) * 180.0 / kPi / 2.0,
        kLatencyEmaAlpha);
  }
  tel.aligned = aligned;

  // 旋转靶：相位模型（中心/半径固定，theta 由横向偏角锁定）在短暂丢检时仍能
  // 可靠外推；板周期性转到侧面本来就会断续。此时按"已知周期轨迹"继续开火，
  // 空枪不扣分，和正弦爆发期同理。
  const bool spin_active = target.spin_valid && !target.centered;
  const bool target_fresh =
      spray || spin_active || (!state.coasting && obs_latency <= kShootMaxTargetAgeSec);
  // 默认只有直接观测才开火；平稳段/旋转模型允许模型外推。
  const bool predicted_ok = spray || spin_active || state.predicted_streak == 0;
  tel.smooth = smooth_motion;
  const bool reacquire_ok = spray || !state.has_pending_reacquire;

  command.control = true;
  command.yaw = yaw;
  command.pitch = pitch;
  // centered = 第四讲在瞄旋转中心等待装甲板转入，此时开枪没有意义。
  command.shoot = target_fresh && predicted_ok && reacquire_ok && aligned &&
                  !target.centered;

  state.commanded_yaw = yaw;
  state.commanded_pitch = pitch;
  state.has_command = true;
  state.last_command_time = now;

  tel.control = command.control;
  tel.shoot = command.shoot;
  tel.solve_us =
      std::chrono::duration<double, std::micro>(Clock::now() - solve_start).count();
  state.solve_us = tel.solve_us;
  return command;
}

// 课业接口：每帧独立，保留原有的三参数签名。
Command lesson05_aiming(const Target& target, TimePoint timestamp, double bullet_speed) {
  AimState scratch;
  AimInputs inputs;
  inputs.target = target;
  inputs.target_time = timestamp;
  inputs.bullet_speed = bullet_speed;
  inputs.assume_aligned = true;  // 纯函数接口拿不到云台反馈
  return lesson05_aiming(inputs, Clock::now(), scratch);
}

// ===========================================================================
//  可视化
// ===========================================================================
void lesson05_draw_aiming(cv::Mat& image, const AimTelemetry& t) {
  if (image.empty()) return;

  char lines[4][256];
  std::snprintf(lines[0], sizeof(lines[0]),
                "AIM v0=%.1f(raw %.0f) dt1=%.1fms comm=%.1fms cmd=%.1fms "
                "infer=%.1fms solve=%.0fus",
                t.v0, t.v0_raw, t.obs_ms, t.comm_ms, t.cmd_ms, t.infer_ms,
                t.solve_us);
  std::snprintf(lines[1], sizeof(lines[1]),
                "    tf=%dms iter=%d d=%.2fm h=%+.2fm pitch=%+.1fdeg yaw=%+.1fdeg lead=%.0fmm",
                static_cast<int>(t.flight_s * 1000.0), t.iterations, t.distance,
                t.height, t.pitch_deg, t.yaw_deg, t.lead_m * 1000.0);
  std::snprintf(lines[2], sizeof(lines[2]),
                "    gimbal err yaw=%+.2f pitch=%+.2f deg %s %s %s",
                t.yaw_err_deg, t.pitch_err_deg, t.aligned ? "[ALIGNED]" : "[SLEWING]",
                t.control ? "[CONTROL]" : "[HOLD]", t.shoot ? "[FIRE]" : "");
  std::snprintf(lines[3], sizeof(lines[3]),
                "    %s v=%.2f a=%.2f coast=%d pred=%d center=%d age=%.0fms "
                "aim=(%.2f %.2f %.2f)",
                t.drag ? "drag" : "vacuum", t.v_est, t.a_est,
                static_cast<int>(t.coasting), static_cast<int>(t.target_predicted),
                static_cast<int>(t.centered), t.target_age_ms, t.aim_point.x(),
                t.aim_point.y(), t.aim_point.z());

  constexpr double kScale = 0.48;
  constexpr int kThickness = 1;
  constexpr int kLineHeight = 20;
  constexpr int kPadding = 8;
  int box_width = 0;
  for (const auto& line : lines) {
    int baseline = 0;
    const cv::Size size =
        cv::getTextSize(line, cv::FONT_HERSHEY_SIMPLEX, kScale, kThickness, &baseline);
    box_width = std::max(box_width, size.width);
  }
  const cv::Rect panel(kPadding, kPadding,
                       std::min(box_width + 2 * kPadding, image.cols - 2 * kPadding),
                       4 * kLineHeight + kPadding);
  cv::rectangle(image, panel, cv::Scalar(20, 20, 20), cv::FILLED);

  const cv::Scalar colors[4] = {cv::Scalar(200, 200, 200), cv::Scalar(220, 220, 0),
                                t.shoot ? cv::Scalar(0, 255, 0)
                                        : (t.aligned ? cv::Scalar(0, 220, 220)
                                                     : cv::Scalar(0, 160, 255)),
                                cv::Scalar(200, 200, 200)};
  for (int i = 0; i < 4; ++i) {
    const int baseline = panel.y + kPadding + (i + 1) * kLineHeight - 5;
    cv::putText(image, lines[i], cv::Point(panel.x + kPadding, baseline),
                cv::FONT_HERSHEY_SIMPLEX, kScale, colors[i], kThickness, cv::LINE_AA);
  }
}

}  // namespace training
