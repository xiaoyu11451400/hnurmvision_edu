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
//   TRACKING   已锁定，每帧做滤波更新
//   TEMP_LOST  锁定后暂时看不到目标：只用滤波器外推；在宽限时间内重新看到同一块
//              板子就回到 TRACKING，否则退回 LOST
// ---------------------------------------------------------------------------
enum class TrackPhase { kLost, kDetecting, kTracking, kTempLost };

// ---------------------------------------------------------------------------
// 跟踪模型（本讲的第二个维度）
//
//   kTranslation  平移靶 / 静止靶：目标只平移、不绕自身旋转。
//                 用"被观测装甲板中心"的常速度模型（PlateEkf）直接跟板心。
//   kSpin         旋转靶：目标绕车体中心原地（或边跑边）旋转。
//                 不单独跟踪每一块板，而是估计整车形态
//                     [车体中心位置, 车体平移速度, 旋转半径 r, 车体偏航角 theta, 角速度 omega]
//                 四块板固定在 theta + k*90° 的方向上，观测哪块就用哪个 k 关联。
//
// 角度约定与第三/四讲一致：板外法线（朝向相机一侧）在世界系中的方位角就是该板的
// "板方位角"；旋转靶的四块板方位角为 theta + k*pi/2（k=0..3），theta 是车体参考角。
// ---------------------------------------------------------------------------
enum class TrackModel { kTranslation, kSpin };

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
  // 这块板法线在世界系中的方位角（= 这块板的"板方位角"），rad
  double plate_yaw = 0.0;
  // 板外法线与"板心 -> 相机"视线的夹角余弦（1=正对，0=侧对）。
  // 斜视角下 PnP 的距离/位置误差会被放大，量测噪声应随它调整。
  double facing = 1.0;
};

// ---------------------------------------------------------------------------
// 平移靶滤波器：装甲板中心的常速度模型
//
//   x = [px, py, pz, vx, vy, vz]^T（世界系，m 与 m/s）
//   量测 z = 板中心世界坐标（PnP 结果，先在 PnpSmoother 里做时间平滑）
// 只跟踪"当前看到的这块板"。旋转靶不交给它：板心会绕车体中心快速摆动，
// 常速度外推会把预测框甩到车体外侧，所以旋转情况切换到 SpinEkf。
// ---------------------------------------------------------------------------
struct PlateEkf {
  using Vec6 = Eigen::Matrix<double, 6, 1>;
  using Mat6 = Eigen::Matrix<double, 6, 6>;

  Vec6 x = Vec6::Zero();
  Mat6 P = Mat6::Identity();
  bool initialized = false;

  void reset(const Eigen::Vector3d& position, const Eigen::Vector3d& velocity,
             double position_var = 0.05 * 0.05, double velocity_var = 1.0) {
    x.head<3>() = position;
    x.tail<3>() = velocity;
    P.setZero();
    P.topLeftCorner<3, 3>() = Eigen::Matrix3d::Identity() * position_var;
    P.bottomRightCorner<3, 3>() = Eigen::Matrix3d::Identity() * velocity_var;
    initialized = true;
  }

  Eigen::Vector3d position() const { return x.head<3>(); }
  Eigen::Vector3d velocity() const { return x.tail<3>(); }

  // 常速度 + 白噪声加速度
  void predict(double dt, double accel_var) {
    if (!initialized || dt <= 0.0) return;
    Mat6 F = Mat6::Identity();
    F.topRightCorner<3, 3>() = Eigen::Matrix3d::Identity() * dt;

    Mat6 Q = Mat6::Zero();
    Q.topLeftCorner<3, 3>() =
        Eigen::Matrix3d::Identity() * (0.25 * dt * dt * dt * dt * accel_var);
    Q.topRightCorner<3, 3>() =
        Eigen::Matrix3d::Identity() * (0.5 * dt * dt * dt * accel_var);
    Q.bottomLeftCorner<3, 3>() = Q.topRightCorner<3, 3>();
    Q.bottomRightCorner<3, 3>() = Eigen::Matrix3d::Identity() * (dt * dt * accel_var);

    x = F * x;
    P = F * P * F.transpose() + Q;
  }

  // 世界系位置量测。sigma 为量测标准差（m），gate_chi2 为 3 自由度马氏门限。
  // 返回 false 表示被门限拒绝（误检或换了目标）。
  bool update(const Eigen::Vector3d& z_world, double sigma, double gate_chi2) {
    if (!initialized) return false;
    Eigen::Matrix<double, 3, 6> H = Eigen::Matrix<double, 3, 6>::Zero();
    H.leftCols<3>().setIdentity();

    const Eigen::Vector3d y = z_world - x.head<3>();
    const Eigen::Matrix3d S = P.topLeftCorner<3, 3>() +
                              Eigen::Matrix3d::Identity() * (sigma * sigma);
    const double d2 = y.transpose() * S.inverse() * y;
    if (!(d2 >= 0.0) || d2 > gate_chi2) return false;

    const Eigen::Matrix<double, 6, 3> K = P * H.transpose() * S.inverse();
    x += K * y;
    const Mat6 I_KH = Mat6::Identity() - K * H;
    const Eigen::Matrix3d Rm = Eigen::Matrix3d::Identity() * (sigma * sigma);
    P = I_KH * P * I_KH.transpose() + K * Rm * K.transpose();
    return true;
  }
};

// ---------------------------------------------------------------------------
// 旋转靶滤波器：整车形态的 EKF
//
//   x = [cx, cy, cz, vx, vy, vz, r, theta, omega]^T        （共 9 维）
//     c     车体中心（旋转中心）在世界系的位置，m
//     v     车体平移速度，m/s
//     r     装甲板中心到旋转中心的水平半径，m（可估计，不写死）
//     theta 车体参考偏航角，rad
//     omega 车体角速度，rad/s
//
// 四块装甲板固定在车体四周，板 k 的板心与板方位角为
//     angle_k = theta + k*pi/2
//     p_k     = c + r * [cos(angle_k), sin(angle_k), 0]
//
// 过程模型：平移匀速 + 半径随机游走 + 偏航匀角速度
//   c += v*dt, v 不变, r 不变（小过程噪声）, theta += omega*dt, omega 不变
//
// 量测模型（强非线性，EKF 的"扩展"就在这里）：
//   z_pos   = c + r*[cos(angle_k), sin(angle_k), 0]        （世界系，PnP 板心）
//   z_yaw   = angle_k                                      （板外法线方位角）
// 雅可比：
//   dh/dc = I,  dh/dr = [cos, sin, 0],  dh/dtheta = r*[-sin, cos, 0]
//   dh_yaw/dtheta = 1
//
// 关联：每一帧对每个候选板在 k=0..3 里选预测位置最近的一格，于是换板时不需要
// 任何特殊处理——换板只是 k 变了，r/theta/omega/中心全部连续。
// ---------------------------------------------------------------------------
struct SpinEkf {
  using Vec9 = Eigen::Matrix<double, 9, 1>;
  using Mat9 = Eigen::Matrix<double, 9, 9>;

  static constexpr double kMinRadiusM = 0.08;
  static constexpr double kMaxRadiusM = 0.45;
  static constexpr double kMaxOmegaRadps = 10.0;
  // 旋转靶（小陀螺）在原地转，车体中心不移动。速度状态不可观；门限放宽到
  // 0.8 m/s 时，换板引起的位置跳变会被当成车体平移，中心在丢靶外推的
  // 一两秒里能漂出 1~2 m（实测 c 从 -3.1 跑到 -4.9）。这里压到 0.10 m/s，
  // 速度只用于吸收量测噪声，不再能解释换板跳变。
  static constexpr double kMaxCenterSpeedMps = 0.10;

  Vec9 x = Vec9::Zero();
  Mat9 P = Mat9::Identity();
  bool initialized = false;

  static double wrapPi(double a) {
    a = std::fmod(a + kPi, 2.0 * kPi);
    if (a < 0.0) a += 2.0 * kPi;
    return a - kPi;
  }

  static Eigen::Vector3d unit(double angle) {
    return Eigen::Vector3d(std::cos(angle), std::sin(angle), 0.0);
  }

  static double plateAngle(double theta, int slot) {
    return theta + static_cast<double>(slot) * (kPi / 2.0);
  }

  static Eigen::Vector3d platePosition(const Eigen::Vector3d& center, double radius,
                                       double angle) {
    return center + radius * unit(angle);
  }

  Eigen::Vector3d center() const { return x.head<3>(); }
  Eigen::Vector3d velocity() const { return x.segment<3>(3); }
  double radius() const { return x(6); }
  double theta() const { return x(7); }
  double omega() const { return x(8); }

  double plateAngle(int slot) const { return plateAngle(theta(), slot); }
  Eigen::Vector3d platePosition(int slot) const {
    return platePosition(center(), radius(), plateAngle(slot));
  }
  // 板 k 的速度 = 车体平移 + 切向速度（omega × r*u）。
  // 第五讲按 target.velocity 做线性提前量时，切向部分必须带上，
  // 否则旋转靶会系统性地少提前一个圆周位移。
  Eigen::Vector3d plateVelocity(int slot) const {
    const double a = plateAngle(slot);
    const Eigen::Vector3d tangential =
        omega() * radius() * Eigen::Vector3d(-std::sin(a), std::cos(a), 0.0);
    return velocity() + tangential;
  }

  void reset(const Eigen::Vector3d& center, const Eigen::Vector3d& velocity, double radius,
             double theta, double omega) {
    x.setZero();
    x.head<3>() = center;
    x.segment<3>(3) = velocity;
    x(6) = radius;
    x(7) = wrapPi(theta);
    x(8) = omega;
    P.setZero();
    P.topLeftCorner<3, 3>() = Eigen::Matrix3d::Identity() * (0.05 * 0.05);
    P.block<3, 3>(3, 3) = Eigen::Matrix3d::Identity() * (0.15 * 0.15);
    P(6, 6) = 0.01 * 0.01;  // 半径先验 ±1 cm
    P(7, 7) = 0.05 * 0.05;  // 偏航角由本帧观测给出
    P(8, 8) = 4.0;          // 角速度先验 ±2 rad/s
    initialized = true;
  }

  // dt 秒；accel_var (m/s^2)^2；radius_var m^2/s；yaw_accel_var (rad/s^2)^2
  void predict(double dt, double accel_var, double radius_var, double yaw_accel_var) {
    if (!initialized || dt <= 0.0) return;
    Mat9 F = Mat9::Identity();
    F.block<3, 3>(0, 3) = Eigen::Matrix3d::Identity() * dt;
    F(7, 8) = dt;

    Mat9 Q = Mat9::Zero();
    Q.block<3, 3>(0, 0) =
        Eigen::Matrix3d::Identity() * (0.25 * dt * dt * dt * dt * accel_var);
    Q.block<3, 3>(0, 3) = Eigen::Matrix3d::Identity() * (0.5 * dt * dt * dt * accel_var);
    Q.block<3, 3>(3, 0) = Q.block<3, 3>(0, 3);
    Q.block<3, 3>(3, 3) = Eigen::Matrix3d::Identity() * (dt * dt * accel_var);
    Q(6, 6) = radius_var * dt;  // 半径随机游走
    // 偏航通道：白噪声角加速度 + 角速度随机游走
    const double qy = yaw_accel_var;
    Q(7, 7) = 0.25 * dt * dt * dt * dt * qy + kOmegaRandomWalk * dt * dt * dt;
    Q(7, 8) = 0.5 * dt * dt * dt * qy;
    Q(8, 7) = Q(7, 8);
    Q(8, 8) = dt * dt * qy + kOmegaRandomWalk * dt;

    x = F * x;
    P = F * P * F.transpose() + Q;
    clampState();
  }

  // 位置 + 板方位角量测。slot 决定这块板在 theta 网格上的位置。
  // use_yaw=false 时只用量测位置（板接近侧对相机时方位角不可靠）。
  // 返回 false 表示被马氏门限拒绝。
  bool update(const Eigen::Vector3d& z_position, double z_yaw, int slot, bool use_yaw,
              double position_sigma, double yaw_sigma, double gate_chi2) {
    if (!initialized) return false;
    const double angle = plateAngle(slot);
    const Eigen::Vector3d u = unit(angle);
    const Eigen::Vector3d h_pos = center() + radius() * u;

    Eigen::Matrix<double, 4, 9> H = Eigen::Matrix<double, 4, 9>::Zero();
    H.block<3, 3>(0, 0).setIdentity();          // dh/dc
    H.block<3, 1>(0, 6) = u;                    // dh/dr
    H.block<3, 1>(0, 7) =
        radius() * Eigen::Vector3d(-std::sin(angle), std::cos(angle), 0.0);  // dh/dtheta

    Eigen::Vector4d y = Eigen::Vector4d::Zero();
    y.head<3>() = z_position - h_pos;
    Eigen::Matrix4d Rm = Eigen::Matrix4d::Zero();
    Rm.topLeftCorner<3, 3>() = Eigen::Matrix3d::Identity() * (position_sigma * position_sigma);
    Rm(3, 3) = yaw_sigma * yaw_sigma;
    if (use_yaw) {
      H(3, 7) = 1.0;
      y(3) = wrapPi(z_yaw - angle);
    }
    // use_yaw=false：H 的 yaw 行保持全零，该行对更新没有任何贡献。

    const Eigen::Matrix4d S = H * P * H.transpose() + Rm;
    const double d2 = y.transpose() * S.inverse() * y;
    if (!(d2 >= 0.0) || d2 > gate_chi2) return false;

    const Eigen::Matrix<double, 9, 4> K = P * H.transpose() * S.inverse();
    x += K * y;
    x(7) = wrapPi(x(7));
    const Mat9 I_KH = Mat9::Identity() - K * H;
    P = I_KH * P * I_KH.transpose() + K * Rm * K.transpose();
    clampState();
    return true;
  }

  void clampState() {
    if (!x.allFinite()) {
      initialized = false;
      return;
    }
    if (!(x(6) >= kMinRadiusM)) x(6) = kMinRadiusM;
    if (!(x(6) <= kMaxRadiusM)) x(6) = kMaxRadiusM;
    if (!(std::abs(x(8)) <= kMaxOmegaRadps)) {
      x(8) = std::max(-kMaxOmegaRadps, std::min(kMaxOmegaRadps, x(8)));
    }
    x(7) = wrapPi(x(7));
  }

  // 角速度随机游走强度（(rad/s)^2 每单位 s 的进程噪声系数）
  static constexpr double kOmegaRandomWalk = 4.0;
};

// ---------------------------------------------------------------------------
// PnP 结果的时间平滑（轻量预滤波）
//
// 神经网络角点逐帧有几毫米~几厘米的抖动，直接喂给 EKF 会让估计框持续"呼吸"。
// 这里在进入 EKF 之前做一次自适应指数平滑：
//   - 量测越远、重投影误差越大 -> alpha 越小（平滑越强），因为此时 PnP 更抖；
//   - 对板方位角做圆周（wrap 到 [-pi,pi]）上的指数平滑；
//   - 若新量测与平滑值相距过大（换板/换目标），直接重置为量测值，避免把两块板混在一起。
// EKF 仍然是主滤波器，这里只负责抑制高频量测噪声。
// ---------------------------------------------------------------------------
struct PnpSmoother {
  bool has = false;
  Eigen::Vector3d position = Eigen::Vector3d::Zero();
  double yaw = 0.0;
  // 上一次平滑更新对应的图像时刻。平滑器先用 EKF 速度把上一帧状态预测到本帧
  // 再对残差做指数平滑，因此不会像纯因果 EMA 那样引入约一个时间常数的滞后。
  TimePoint last_time{};

  void reset() { has = false; }
  void resetTo(const Eigen::Vector3d& p, double y, TimePoint t = TimePoint{}) {
    position = p;
    yaw = y;
    last_time = t;
    has = true;
  }
};

// 一条"n 毫秒后"的预测记录，用于真正到点后与真值/实测比对。
struct PredictionRecord {
  TimePoint due{};                                          // 目标时刻 = 观测时刻 + n
  Eigen::Vector3d position_world = Eigen::Vector3d::Zero();  // 预测的板中心（世界系）
  Eigen::Vector3d position_camera = Eigen::Vector3d::Zero(); // 预测的板中心（相机系）
  double yaw = 0.0;                                         // 预测的板方位角，rad
  cv::Vec3d rvec{};                                         // 预测的板姿态（相机系旋转向量）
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
  int lost_watchdog_frames = 0;
  // 目标硬锁（ID Lock）的超时计数：锁定后连续多少帧没有用上该 ID 的观测。
  int locked_lost_frames = 0;
  std::deque<bool> hit_window;         // DETECTING 阶段的命中历史
  TimePoint last_frame_time{};
  TimePoint last_seen_time{};
  TimePoint temp_lost_since{};
  int locked_class_id = -1;            // 锁定目标的装甲板编号（-1 表示未知）
  bool has_frame_time = false;
  TimePoint last_log_time{};
  bool has_log_time = false;

  // ---- 平移模式下的换板确认 ----
  // 单帧的位置大跳变可能是 PnP 离群/背景误检，也可能是真的换板。
  // 只有下一帧观测到"同一新位置"才确认换板并进入旋转模式；
  // 否则把这一帧当作离群值丢弃，避免平移靶被误判成旋转靶。
  bool has_pending_switch = false;
  Eigen::Vector3d pending_switch_position = Eigen::Vector3d::Zero();
  TimePoint pending_switch_time{};
  // 已确认的换板记录。第一次换板只把板心模型重锚到新板；
  // 只有在短时间内（2 s）又发生一次"位置不同"的换板，才判定为旋转靶。
  bool has_last_confirmed_switch = false;
  Eigen::Vector3d last_confirmed_switch_position = Eigen::Vector3d::Zero();
  TimePoint last_confirmed_switch_time{};
  // 上一次换板的位移向量。四板转塔的板心总在视线前 ±45° 之间跳动，连续
  // 两次换板的跳变方向/幅度几乎相同；平移靶的偶发误检跳变方向随机。
  // 用它排除"碰巧两次大跳变"造成的误进 spin。
  bool has_last_switch_delta = false;
  Eigen::Vector3d last_switch_delta = Eigen::Vector3d::Zero();
  // 连续未使用量测的帧数。允许 2~3 帧漏检不切 TEMP_LOST：
  // 视觉偶发丢帧（每场约 100 次）不应该让状态机反复横跳、触发重捕/重置计时。
  int lost_streak = 0;

  // ---- 本帧的板心直接量测（无滞后平滑后的世界坐标）----
  // 每帧开头清空；只有真正用了一帧观测（含初始化/换板）才置位。
  bool has_measured_plate = false;
  Eigen::Vector3d measured_plate_world = Eigen::Vector3d::Zero();

  // ---- 跟踪模型 ----
  TrackModel model = TrackModel::kTranslation;
  PlateEkf plate;                      // 平移靶：板心常速度
  SpinEkf spin;                        // 旋转靶：整车形态
  // 当前锁定假设的板尺寸（false=小板 135mm，true=大板 225mm）。
  // 由稳定编号投票决定；训练场的靶车全部是小板。
  bool armor_large = false;
  // 上一次检测到"换板"的时刻：旋转靶每次换板 = 车体转 90°，
  // 两次换板的间隔可以用来估计角速度大小。
  TimePoint last_switch_time{};
  bool has_last_switch_time = false;
  // 旋转模式下的角速度外部估计：跟踪一块"主装甲板"（spin_primary_slot）。
  // EKF 的 omega 单靠板位置量测不可观（可见板总在视线附近）；主板的可见性
  // 每转过 90° 切换一次，用两次切换的间隔估计 |omega| = (pi/2)/Δt，
  // 方向由槽位变化方向（+1 / -1）给出。这样不会把同一帧里另一块板的
  // 量测跳变误当成换板。
  int spin_primary_slot = 0;
  int spin_primary_lost_frames = 0;
  TimePoint spin_primary_last_seen{};
  TimePoint spin_primary_switch_time{};
  bool has_spin_primary_switch = false;
  Eigen::Vector3d spin_primary_position = Eigen::Vector3d::Zero();
  // 主板板方位角（yaw）的漂移率 EMA：用于判定真实的旋转方向（符号）并精估 |omega|。
  // 主板在同一段可见期内不会换板，它的 yaw 漂移就是车体角速度。
  bool has_spin_last_primary_yaw = false;
  double spin_last_primary_yaw = 0.0;
  TimePoint spin_last_primary_yaw_time{};
  double spin_yaw_rate_ema = 0.0;
  int spin_yaw_samples = 0;
  // 旋转靶轻量相位跟踪：可见板相对视线的横向偏角 alpha（dev=r·sinα）。
  // 换板时 alpha 跳 ~90°；相邻两次换板的间隔给出角速度。用 alpha 而不是
  // "板相对车体中心的方向角"，是因为后者依赖中心沿视线的深度估计（不可观）。
  bool has_spin_last_alpha = false;
  double spin_last_alpha = 0.0;
  TimePoint spin_last_alpha_time{};
  // 连续多少次换板方向与当前 omega 符号相反。单次噪声不翻符号，连续 2 次才翻。
  int spin_sign_disagree = 0;
  // 平移模式下平滑后的板方位角与角速度（由相邻帧方位角变化 EMA 得到）
  double plate_yaw = 0.0;
  double omega_obs = 0.0;
  // 旋转模式退出计数
  int spin_still_frames = 0;           // 连续满足"角速度足够小"的帧数
  int spin_frames = 0;                 // 进入旋转模式后的帧数

  // ---- PnP 时间平滑 ----
  // 平移模式只用 [0]；旋转模式按板槽位 k 各用一个，避免不同板的量测互相污染。
  std::array<PnpSmoother, 4> observation_filters;

  // ---- 旋转靶识别（平移模式下）----
  // 最近若干帧实际用上的板心量测（世界系）。旋转靶的可见板心围绕固定的车体
  // 中心画半径 ~0.21 m 的圆；平移靶的板心沿直线扫过远大于该半径的范围。
  // 在"垂直视线"的平面内做圆拟合即可区分两者，且不受 PnP 深度误差影响
  // （深度误差沿视线方向，投影后被去掉）。
  struct PlateHistorySample {
    TimePoint time{};
    Eigen::Vector3d position_world = Eigen::Vector3d::Zero();
    // 同一时刻云台偏航角（IMU 世界系）。
    double gimbal_yaw = 0.0;
    // 该量测的板方位角（板外法线世界方位角）。可见板心 = 车体中心 + r·u(yaw)，
    // 多条这样的射线求交可得到对 PnP 深度误差免疫的车体中心。
    double plate_yaw = 0.0;
  };
  std::deque<PlateHistorySample> plate_history;

  // ---- 选板策略（旋转靶） ----
  int aim_slot = 0;                    // 命中时刻最正对己方的板槽位 k
  bool aim_center = false;             // 旋转太快/没有可正面命中的板 -> 瞄准车体中心等待
  double aim_facing = 0.0;             // 选中板在命中时刻与视线的夹角余弦（1=正对）
  int last_observed_slot = -1;         // 上一帧实际观测到的板槽位（-1=平移模式）

  // ---- 类型一致性（编号投票） ----
  // 同一辆车的四块板编号相同。对最近若干帧成功使用的 class_id 做多数投票，
  // 避免某几帧的分类抖动改变板尺寸（大小板尺寸差 1.67 倍，会直接毁掉 PnP 距离）。
  std::deque<int> class_history;

  // ---- 上一帧有效观测（画框 / 形状对齐用） ----
  bool has_last_observation = false;
  Armor last_armor;
  cv::Vec3d last_rvec{};
  double last_half_w = 0.0;
  double last_half_h = 0.0;
  Eigen::Vector3d last_tvec_camera = Eigen::Vector3d::Zero();
  double last_plate_yaw = 0.0;

  bool prediction_valid = false;         // 本帧预测框是否可绘制
  // 侧面视角画框基准（仅显示用）
  bool has_side_view_align = false;
  double side_view_yaw_deg = 0.0;

  // ---- 旋转靶可视化（仅显示用） ----
  // 命中时刻四块板的位置投影到图像上，用于直接展示"预测各板位置并选板"。
  bool has_vehicle_center_px = false;
  cv::Point2f vehicle_center_px{};
  int spin_plate_count = 0;
  std::array<cv::Point2f, 4> spin_plate_px{};
  std::array<double, 4> spin_plate_facing{};

  // ---- 250 ms 预测历史 ----
  std::deque<PredictionRecord> predictions;
  std::deque<PendingPredictionError> pending_prediction_errors;

  // ---- 本帧误差（供画面左下角显示） ----
  bool has_pnp_error = false;
  double pnp_error_mm = 0.0;
  double pnp_range_error_mm = 0.0;
  double pnp_reprojection_px = 0.0;
  bool has_prediction_error = false;
  double prediction_error_mm = 0.0;
  double prediction_error_px = 0.0;
  double prediction_error_to_measure_mm = 0.0;
  double prediction_error_avg_mm = 0.0;
  std::deque<double> prediction_error_history;

  // ---- 本帧待绘制的框（图像坐标，左上/右上/右下/左下） ----
  bool has_estimated_box = false;
  std::array<cv::Point2f, 4> estimated_box{};
  bool has_predicted_box = false;
  std::array<cv::Point2f, 4> predicted_box{};

  // ---- 真值（仅显示误差/离线分析，不参与滤波） ----
  GroundTruth ground_truth;
  bool has_truth_bias = false;
  Eigen::Vector3d truth_bias_camera = Eigen::Vector3d::Zero();
  // 本帧 /tf 真值装甲板中心，已变换到云台世界系；供 shot_trace 事后弹道分析。
  std::vector<Eigen::Vector3d, Eigen::aligned_allocator<Eigen::Vector3d>> truth_armors_world;
  bool has_truth_world = false;
  TimePoint truth_world_time{};
};

}  // namespace training
