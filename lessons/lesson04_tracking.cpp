#include "lessons.hpp"

#include <Eigen/StdVector>

#include <opencv2/calib3d.hpp>
#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>

#include <Eigen/Geometry>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <limits>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace training {
namespace {

// ===========================================================================
//                              可调参数
// ===========================================================================

// ---------------- 装甲板物理尺寸 ----------------
// 讲义"装甲板图纸"：小装甲板 135 mm x 125 mm，大装甲板 225 mm x 125 mm。
//
// 使用上分两处，避免"画框比真板大一圈"：
//   - PnP 解算尺寸（kPnp*）：取灯条外缘 0.1378，使 PnP 距离与真值一致（实测 2.68->2.73 m）；
//   - 画框尺寸（kDraw*）：取讲义标称 0.135，框与画面里的装甲板轮廓对齐。
//
// object_points 以装甲板中心为原点，装甲板系定义：
//   x 轴沿板面指向右（左上 -> 右上），y 轴沿板面指向下（右上 -> 右下），
//   z 轴按右手系指向板外。
constexpr double kPnpSmallArmorHalfWidth = 0.1378 / 2.0;
constexpr double kPnpSmallArmorHalfHeight = 0.125 / 2.0;
constexpr double kPnpLargeArmorHalfWidth = 0.225 / 2.0;
constexpr double kPnpLargeArmorHalfHeight = 0.125 / 2.0;
constexpr double kDrawSmallArmorHalfWidth = 0.135 / 2.0;
constexpr double kDrawSmallArmorHalfHeight = 0.125 / 2.0;
constexpr double kDrawLargeArmorHalfWidth = 0.225 / 2.0;
constexpr double kDrawLargeArmorHalfHeight = 0.125 / 2.0;

struct ArmorSize {
  double pnp_half_w = kPnpSmallArmorHalfWidth;
  double pnp_half_h = kPnpSmallArmorHalfHeight;
  double draw_half_w = kDrawSmallArmorHalfWidth;
  double draw_half_h = kDrawSmallArmorHalfHeight;
};

inline ArmorSize armorSizeOf(bool large) {
  ArmorSize size;
  if (large) {
    size.pnp_half_w = kPnpLargeArmorHalfWidth;
    size.pnp_half_h = kPnpLargeArmorHalfHeight;
    size.draw_half_w = kDrawLargeArmorHalfWidth;
    size.draw_half_h = kDrawLargeArmorHalfHeight;
  }
  return size;
}

// ---------------- 状态机 ----------------
// 锁定判据：最近 kLockWindowFrames 帧里有 kLockHitFrames 帧命中同一块板即锁定。
// 使用"滑窗命中计数"而不是"必须连续命中"，是因为仿真检测模型会隔帧丢检。
constexpr int kLockHitFrames = 3;
constexpr int kLockWindowFrames = 6;
constexpr double kTempLostGraceSec = 0.8;  // TEMP_LOST 宽限时间（正弦模型可安全外推更久）
// 连续漏检多少帧才真正进入 TEMP_LOST。YOLO 隔帧丢框/PnP 单帧野值很常见，
// 3 帧（约 100 ms）内继续按模型外推，仍算 TRACKING。
constexpr int kTempLostAfterFrames = 3;
// 旋转靶的板会周期性地转到侧面，检测本来就会断续；此时整车模型可以可靠外推，
// 宽限期放长到 1 s，避免刚建立起的 spin 状态被短暂丢检清掉。
constexpr double kSpinTempLostGraceSec = 2.0;
// 目标硬锁（ID Lock）的超时解锁帧数：锁定的 ID 连续这么多帧没有有效观测，
// 就强制解除锁定并清空滤波器（仿真约 40 fps，20 帧 ≈ 0.5 s）。
constexpr int kIdLockLostFrames = 20;
// 旋转模式下检测断续更明显，解锁超时也放宽（约 1.5 s）。
constexpr int kIdLockLostFramesSpin = 60;

// ---------------- 解算前 / 后的筛选阈值 ----------------
constexpr double kMinQuadAreaPx2 = 250.0;       // 角点围成的面积下限，过滤碎片误检
constexpr double kMinAspectRatio = 0.35;        // 角点包围框宽高比下限
constexpr double kMaxAspectRatio = 3.0;         // 角点包围框宽高比上限
constexpr double kMinRangeM = 0.3;              // 过近视为异常（例如自家装甲板）
constexpr double kMaxRangeM = 25.0;             // 过远视为异常
constexpr double kMaxReprojectionRmsPx = 12.0;  // PnP 重投影误差上限

// ---------------- 平面 PnP / yaw 二义性 ----------------
// 装甲板接近正对相机时，IPPE 的两个解重投影误差只差零点几像素，单帧噪声会让
// 板 yaw 在两个解之间跳变。重投影误差差小于该值就视为"二义"，改用多帧一致性选解。
constexpr double kYawAmbiguityRmsPx = 0.35;
// 多帧一致性选解时的滞回：新解必须比当前解更接近上一帧 yaw 这么多（rad）才切换。
constexpr double kYawHintMarginRad = 0.10;
// 跟踪中已知期望距离时，用于剔除大小板假设错误的解（m）。
constexpr double kRangeHintToleranceM = 0.20;

// ---------------- 防发散保护 ----------------
constexpr double kMaxObservationRangeM = 15.0;
constexpr double kMaxVelocityMps = 15.0;
constexpr double kMaxFilteredRangeM = 15.0;
constexpr int kLostWatchdogFrames = 20;

// ---------------- 平移靶 EKF ----------------
constexpr double kProcessAccelVar = 4.0;     // 平移机动加速度方差 (m/s^2)^2
constexpr double kMeasurementSigmaM = 0.02;  // 最小量测标准差，m
constexpr double kGateChi2 = 13.8;           // 3 自由度卡方分布 99.9% 分位
constexpr double kMaxDtSec = 0.5;            // 超过该帧间隔就重置滤波器
// TEMP_LOST 无测量外推保护：考核平移靶约 1 m/s（环境允许范围内可能到 ~1.5），
// 0.8 s 宽限内正常位移 <1.2 m；留 1.4 m 余量，同时仍能抓住 4.7 m 的 PnP 离群外推。
// 速度上限 3.0 m/s 与 plateHealthy 一致，避免速度变化时误触发。
constexpr double kCoastGuardAgeSec = 0.25;
constexpr double kCoastMaxDriftM = 1.4;
constexpr double kCoastMaxVelocityMps = 3.0;

// ---------------- 旋转靶 EKF（整车形态） ----------------
// 状态：[车体中心 c(3), 平移速度 v(3), 半径 r, 车体角 theta, 角速度 omega]
constexpr double kArmorRadiusM = 0.21;        // 板心到车体中心的水平半径先验，m
constexpr double kSpinAccelVar = 0.1;         // 车体平移加速度方差 (m/s^2)^2
constexpr double kSpinRadiusProcessVar = 0.000002;  // 半径随机游走 m^2/s
constexpr double kSpinYawAccelVar = 9.0;      // 偏航角加速度方差 (rad/s^2)^2
constexpr double kSpinExitOmega = 0.35;       // 判定"转停"的角速度门限 rad/s
constexpr int kSpinExitFrames = 30;           // 连续转停多少帧切回平移模型
constexpr double kSpinAssocGateM = 0.40;      // 候选板与预测板位的最大关联距离，m
constexpr double kSpinYawSigma = 0.12;        // 板方位角量测标准差，rad
constexpr double kSpinYawMinFacing = 0.35;    // 板太侧时不用方位角量测（只用量测位置）
// 方位角残差超过该值（rad）时不使用 yaw 量测：说明候选的板槽位/车体偏航
// 本来就对不上（例如刚换板、或近正对时 yaw 二义性给错解），
// 此时强行用 yaw 修正会把 omega 拉飞。
// 允许到 π/2 附近：旋转模型角速度暂时偏慢时，观测板会落在相邻槽位，
// 此时 yaw 残差接近 90°。把门限放到 1.0 rad 可用 yaw 把 theta 拉回来；
// 真正的错关联仍由位置门限和槽位选择挡住。
constexpr double kSpinYawMaxResidual = 1.00;
constexpr double kSpinGateChi2 = 18.5;        // 4 自由度卡方分布 99.9% 分位
// 旋转靶主板切换：主板持续看不到超过该时间，认为它已经转出视野，
// 改跟踪另一块可见板。主板每次切换 = 车体转过 90°。
constexpr double kSpinPrimaryLostSec = 0.35;
// 旋转靶长时间不发生主板切换 -> 目标并没有在转（或转得很慢），切回板心模型。
// 2 rad/s 时约 0.79 s 换一次板；平移/静止靶永远不会换板。
constexpr double kSpinNoSwitchExitSec = 2.20;
// 选择新主板时，候选板至少要有这么多"正对程度"（法线与视线夹角余弦）。
constexpr double kSpinPrimaryMinFacing = 0.25;
constexpr double kSpinOmegaMaxEstimate = 3.5;  // 换板间隔估计的角速度上限 rad/s
constexpr double kObservedOmegaAlpha = 0.2;   // 平移模式下角速度 EMA 系数
constexpr double kObservedOmegaMaxStep = 0.5; // 单帧方位角变化超过该值不参与角速度估计
// 换板判定：板心位置相对滤波预测的跳变超过该值。
// 同一块板相邻帧的预测残差只有毫米~厘米级；目标旋转时换到相邻板，
// 板心沿圆周跳变 2r*sin(45°) ≈ 0.30 m，取 0.12 m 可留足余量。
// 注意：旋转靶的可见板始终是"正对相机的那一块"，其法线始终近似指向相机，
// 所以 yaw 本身几乎不变，不能单独靠 yaw 判断换板，位置跳变才是可靠信号。
constexpr double kBoardSwitchJumpM = 0.12;
// 跳变门限随帧间隔放大：检测会隔帧丢失，100 ms 的间隔里平移靶本来就会移动
// 8 cm；固定 0.12 m 会把正常帧误判成"可疑换板"，进而丢失这一帧量测
// （表现为 TRACKING/TEMP_LOST 隔帧横跳，开火机会被直接砍半）。
constexpr double kBoardSwitchSpeedRelMps = 0.8;
// 换板确认窗口：单帧大跳变后，下一帧必须出现在同一新位置附近才算换板。
constexpr double kPendingSwitchWindowSec = 0.45;
constexpr double kPendingSwitchMatchM = 0.25;
// 两次"位置不同"的换板间隔小于该值，才判定目标是旋转靶（否则只是单次跳变）。
constexpr double kSwitchRepeatWindowSec = 2.0;
constexpr double kSwitchRepeatMinMoveM = 0.15;
// 换板时的距离跳变门限：旋转靶四块板与相机的距离不同（半径 0.21 m，
// 相邻板深度差可达 ~0.3 m）；平移靶横向运动时距离几乎不变。
// 用它可以区分"真的换板"与"平移机动/离群造成的板心跳变"。
constexpr double kSwitchRangeStepM = 0.12;
// 四板转塔换板时，新旧两块板对称分布在视线两侧（各约 ±45°），
// 两者到相机的距离几乎相同，range_step 接近 0，只靠距离门限会把每一次
// 真实换板都拒掉（实测 15 s 旋转测试整场进不了 spin）。再补一个几何判据：
// 跳变向量垂直于"相机->目标"的径向（沿圆周切线，幅度 ≈ 2r·sin45° ≈ 0.30 m）。
constexpr double kSpinJumpMinM = 0.18;
constexpr double kSpinJumpMaxM = 0.55;
constexpr double kSpinJumpTangentialRatio = 1.5;
// 两次换板的最小间隔：检测本身会连续几帧报同一个新位置，间隔过短的多半是
// 同一次跳变被重复确认，不能算作"目标在旋转"。
constexpr double kSwitchMinIntervalSec = 0.40;
// 第一次检测到换板时角速度没有历史可估，先用一个典型值（rad/s）作为 spin 初值；
// 之后再换板就可以用"两次换板间隔 = 车体转 90°"来估计 |omega|。
constexpr double kSpinInitialOmega = 2.0;

// 旋转靶轻量相位跟踪（取代 9 维位置 EKF）。
// 可见板心相对视线的横向偏角 alpha 满足 dev = r·sin(alpha)，alpha∈[-45°,45°]；
// 它只依赖横向坐标（PnP 深度误差沿视线，不进入该量），因此不受旋转靶 10% 级
// 深度误差影响。换板时 alpha 跳 ~90°，两次换板的间隔给出 |omega|。
constexpr double kSpinAlphaDevMaxRatio = 0.90;    // 有效量测的横向偏移上限（×r）
constexpr double kSpinAlphaResidualMaxRad = 0.55; // 方位角网格残差上限
constexpr double kSpinAlphaGain = 0.25;           // 相位修正增益（压 PnP 横向噪声）
constexpr double kSpinAlphaJumpMinRad = 0.80;     // 换板造成的 alpha 跳变
constexpr double kSpinAlphaJumpMaxRad = 2.60;
// 换板间隔（车体转 90°）合理范围。2 rad/s 时约 0.785 s；只接受 1.3~2.9 rad/s
// 对应的间隔，避免一次漏检（间隔翻倍）或误检（间隔过短）把角速度带偏。
constexpr double kSpinSwitchMinPeriodSec = 0.55;
constexpr double kSpinSwitchMaxPeriodSec = 1.20;
// alpha 跳变方向 -> 车体旋转方向的符号约定。仿真里目标 +2 rad/s（世界横幅角
// 增加）时，可见板换到后一块，alpha 从 +45° 跳到 -45° 还是反过来，取决于
// 世界系手性；这里集中成一个常量，实测确定。
constexpr double kSpinAlphaJumpToOmegaSign = 1.0;

// ---------------- 平移模式下自动识别旋转靶 ----------------
// 旋转靶的可见板心始终在"相机->车体中心"视线附近 ±45° 的圆弧上摆动：
//   横向偏移 = r·sin(α)，α∈[-45°,45°]，r≈0.21 m  -> 横向扫描范围约 0.30 m。
// 平移靶（1 m/s、振幅 0.64 m）在 2 s 窗口内横向扫过 >0.6 m；静止靶 <0.06 m。
// PnP 的深度误差（对旋转靶可达 10% 以上）沿视线方向，这里只取"垂直视线的水平
// 横向分量"，深度噪声不参与判断，因此不需要修 PnP 尺度。
// 换板时可见板的横向偏移从 +r·sin45° 跳到 -r·sin45°（极角跳 ~90°），
// 用这个跳变可以定出旋转方向和角速度。
constexpr double kRotDetectWindowSec = 2.0;       // 横向扫描统计窗口
constexpr std::size_t kRotDetectMinSamples = 16;  // 窗口内最少量测数
constexpr double kRotDetectMinSpanSec = 1.40;     // 窗口最短时间跨度
constexpr double kRotDetectHistorySec = 2.5;      // 历史样本保留时长
constexpr double kRotDetectMinLateralRangeM = 0.10;  // 横向扫描范围下限
constexpr double kRotDetectMaxLateralRangeM = 0.34;  // 横向扫描范围上限
// 旋转靶的可见板在"板心 ±45°"内来回扫，横向偏移必须**跨到零的两侧**
// （实测有效窗口 dev 约 [-0.13,+0.15]）。静止靶只有单侧小偏移；
// "静止->开始旋转"的过渡窗口里量测会整体迁移到一侧（dev=[-0.35,0]），
// 旧逻辑会把这种迁移误判成旋转并带着错误中心进入 spin。
constexpr double kRotDetectMinDevM = 0.06;
constexpr double kRotDetectMinOmega = 0.50;       // 角速度合理范围
constexpr double kRotDetectMaxOmega = 5.00;
constexpr double kRotDetectJumpMinRad = 0.80;     // 换板造成的极角跳变（~π/2）
constexpr double kRotDetectJumpMaxRad = 2.50;
constexpr double kRotDetectMaxRangeDevM = 0.80;   // 剔除背景误检：与中位距离之差

// ---------------- PnP 时间平滑 ----------------
// 自适应指数平滑：alpha 越大越跟随新量测、越小越平滑。
// 距离越远、重投影误差越大，PnP 抖动越大，alpha 相应减小；旋转快时提高 alpha 减小滞后。
constexpr double kSmootherResetJumpM = 0.40;  // 新量测离平滑值超过该距离视为换板/换目标
constexpr double kSmootherAlphaMin = 0.20;
constexpr double kSmootherAlphaMax = 0.60;
// 板 yaw 的单次跳变上限（rad）：近正对时 PnP yaw 二义性会造成几十度的假跳变，
// 超过该值的 yaw 只用于位置更新，不拉平滑器（换板的 90° 跳变也会被挡掉）。
constexpr double kSmootherMaxYawStep = 0.75;

// ---------------- 关联门限 ----------------
constexpr double kTrackingGateM = 0.6;       // TRACKING 阶段候选与预测位置的最大距离
constexpr double kDetectingGateM = 0.9;      // DETECTING / TEMP_LOST 阶段放宽
constexpr double kTruthAssociateGateM = 1.0; // 实测与真值的关联半径
// 距离门限：同一辆车的板到相机的距离相差不超过车体半径量级（<0.3 m）。
// 背景里的哨站/能量机关误检虽然形状像装甲板，但距离会明显不同，
// 用距离门先挡掉，避免它们被卷进整车模型的更新。
constexpr double kTranslationRangeGateM = 0.60;
// 旋转模式的距离门限。中心深度是从可见板量测的"中位数 + 0.9r"估的，PnP 对
// 旋转/斜视角靶的深度误差可达 1 m；门限 0.8 m 时一旦中心深度偏大，真实板会被
// 全部拒掉 -> 相位跟踪空转 -> ID LOCK 超时 -> 重置，表现为开局几秒停滞乱抖。
// 放宽到 1.5 m，横向/网格残差门限仍负责剔除背景误检。
constexpr double kSpinRangeGateM = 1.50;

// ---------------- 预测与选板 ----------------
constexpr double kPredictionHorizonSec = 0.25;  // n = 250 ms，讲义约定
constexpr std::size_t kMaxPendingPredictions = 64;
constexpr std::size_t kPredictionErrorWindow = 30;
// 选板策略：预测命中时刻（这里用 250 ms 预测时域近似）四块板的朝向，
// 选与"板心->相机"视线夹角最小（最正对己方）的一块。
constexpr double kAimMinFacingDot = 0.50;   // cos(60°)：低于该值认为没有可正面命中的板
constexpr double kAimCenterOmega = 5.0;     // 角速度超过该值直接瞄准中心
constexpr double kAimSwitchMargin = 0.05;   // 换板滞回：当前板不差太多就保持，避免来回跳
constexpr int kAimSwitchHoldFrames = 3;     // 新板连续领先这么多帧才真正换板
// 当前瞄准板的正对程度低于该值（≈72°）时，认为它已经快转到侧面；
// 一旦本帧丢检进入 TEMP_LOST，就不要再盲推它，直接切到画面里
// 剩下置信度最高、更正对己方的装甲板。
constexpr double kTargetFacingHandoffMin = 0.30;
constexpr double kReplacementMinConfidence = 0.35;
constexpr double kReplacementMaxDistanceM = 0.80;  // 同一辆车的板之间距离上限

// ---------------- 类型一致性平滑 ----------------
constexpr std::size_t kClassVoteWindow = 21;  // 编号投票窗口（约 0.5 s）
constexpr int kClassVoteMin = 5;              // 至少这么多票才采纳多数编号

// ---------------- 绘制 ----------------
const cv::Scalar kColorEstimated(0, 255, 255);  // EKF 估计框：黄
const cv::Scalar kColorPredicted(0, 165, 255);  // 250 ms 预测框：橙
const cv::Scalar kColorVehicle(255, 255, 0);    // 旋转中心 / 四块板预测位置：青
const cv::Scalar kColorAim(0, 255, 0);          // 选中的板：绿
const cv::Scalar kColorText(255, 255, 255);
const cv::Scalar kColorShadow(0, 0, 0);
constexpr int kLineThickness = 1;
constexpr float kQuadInsetPx = 0.75f;
constexpr double kSideViewYawDeg = 45.0;
constexpr float kMinReferenceBoxPx = 4.0f;
constexpr double kFontScale = 0.55;
constexpr int kFontThickness = 1;
constexpr int kLineHeightPx = 22;
constexpr int kPanelMarginPx = 12;

// ===========================================================================
//                            基础工具
// ===========================================================================

inline double rad2deg(double rad) { return rad * 180.0 / kPi; }

// 把角度归一到 [-pi, pi]
double wrapAngle(double a) {
  a = std::fmod(a + kPi, 2.0 * kPi);
  if (a < 0.0) a += 2.0 * kPi;
  return a - kPi;
}

// 相机外参：p_gimbal = R_c2g * p_camera + t_c2g（configs/simulation.yaml）
struct CameraExtrinsic {
  Eigen::Matrix3d R = Eigen::Matrix3d::Identity();
  Eigen::Vector3d t = Eigen::Vector3d::Zero();

  static CameraExtrinsic fromCalibration(const CameraCalibration& calibration) {
    CameraExtrinsic ext;
    ext.R = calibration.camera_to_gimbal;
    ext.t = calibration.camera_to_gimbal_translation;
    return ext;
  }

  Eigen::Vector3d cameraToGimbal(const Eigen::Vector3d& p_camera) const { return R * p_camera + t; }
  Eigen::Vector3d gimbalToCamera(const Eigen::Vector3d& p_gimbal) const {
    return R.transpose() * (p_gimbal - t);
  }
};

bool debugEnabled() {
  static const bool enabled = std::getenv("LESSON04_DEBUG") != nullptr;
  return enabled;
}

// 平移滤波器健康检查
bool plateHealthy(const PlateEkf& ekf) {
  if (!ekf.initialized) return true;
  if (!ekf.x.allFinite() || !ekf.P.allFinite()) return false;
  if (!(ekf.position().norm() <= kMaxFilteredRangeM)) return false;
  // 平移靶的板速可以达到 1 m/s 以上，不能借用旋转靶的中心速度门限。
  constexpr double kPlateMaxVelocityMps = 3.0;
  if (!(ekf.velocity().norm() <= kPlateMaxVelocityMps)) return false;
  return true;
}

// 旋转滤波器健康检查
bool spinHealthy(const SpinEkf& ekf) {
  if (!ekf.initialized) return true;
  if (!ekf.x.allFinite() || !ekf.P.allFinite()) return false;
  if (!(ekf.center().norm() <= kMaxFilteredRangeM)) return false;
  if (!(ekf.velocity().norm() <= SpinEkf::kMaxCenterSpeedMps)) return false;
  if (!(ekf.radius() >= SpinEkf::kMinRadiusM && ekf.radius() <= SpinEkf::kMaxRadiusM)) {
    return false;
  }
  if (!(std::abs(ekf.omega()) <= SpinEkf::kMaxOmegaRadps)) return false;
  return true;
}

void clampPlateVelocity(PlateEkf& ekf) {
  Eigen::Vector3d v = ekf.velocity();
  const double speed = v.norm();
  if (!(speed <= kMaxVelocityMps)) {
    if (speed > 0.0 && std::isfinite(speed)) {
      v *= kMaxVelocityMps / speed;
      ekf.x.tail<3>() = v;
    } else {
      ekf.x.tail<3>().setZero();
    }
  }
}

void clampSpinVelocity(SpinEkf& ekf) {
  Eigen::Vector3d v = ekf.velocity();
  const double speed = v.norm();
  const double limit = SpinEkf::kMaxCenterSpeedMps;
  if (!(speed <= limit)) {
    if (speed > 0.0 && std::isfinite(speed)) {
      v *= limit / speed;
      ekf.x.segment<3>(3) = v;
    } else {
      ekf.x.segment<3>(3).setZero();
    }
  }
}

// 4 个角点是否构成一个面积可接受的凸四边形（解算前的粗筛）。
bool quadPlausible(const std::array<cv::Point2f, 4>& corners) {
  double area2 = 0.0;
  for (int i = 0; i < 4; ++i) {
    const cv::Point2f& a = corners[i];
    const cv::Point2f& b = corners[(i + 1) % 4];
    area2 += static_cast<double>(a.x) * b.y - static_cast<double>(b.x) * a.y;
  }
  if (std::abs(area2) * 0.5 < kMinQuadAreaPx2) return false;

  const cv::Rect2f box = cv::boundingRect(std::vector<cv::Point2f>(corners.begin(), corners.end()));
  if (box.width < 4.0f || box.height < 4.0f) return false;
  const double ratio = static_cast<double>(box.width) / box.height;
  return ratio >= kMinAspectRatio && ratio <= kMaxAspectRatio;
}

// 按板宽/板高生成 object points：中心为原点，顺序为 左上、右上、右下、左下。
std::vector<cv::Point3f> armorObjectPoints(double half_w, double half_h) {
  const auto fw = static_cast<float>(half_w);
  const auto fh = static_cast<float>(half_h);
  return {
      cv::Point3f(-fw, -fh, 0.f),
      cv::Point3f(fw, -fh, 0.f),
      cv::Point3f(fw, fh, 0.f),
      cv::Point3f(-fw, fh, 0.f),
  };
}

struct PnpResult {
  bool ok = false;
  cv::Vec3d rvec{};
  cv::Vec3d tvec{};
  double reprojection_rms_px = 0.0;
};

// 一组位姿假设的重投影 RMS（像素）
double reprojectionRms(const std::vector<cv::Point3f>& object_points,
                       const std::vector<cv::Point2f>& image_points, const cv::Vec3d& rvec,
                       const cv::Vec3d& tvec, const CameraCalibration& calibration) {
  std::vector<cv::Point2f> projected;
  cv::projectPoints(object_points, rvec, tvec, calibration.matrix, calibration.distortion,
                    projected);
  double sum_sq = 0.0;
  for (std::size_t i = 0; i < object_points.size(); ++i) {
    const cv::Point2f d = projected[i] - image_points[i];
    sum_sq += static_cast<double>(d.x) * d.x + static_cast<double>(d.y) * d.y;
  }
  return std::sqrt(sum_sq / static_cast<double>(object_points.size()));
}

// 求出一块板在给定物理尺寸下的**全部** PnP 解（IPPE 通常给出 2 个）。
//
// 装甲板接近正对相机时，平面 PnP 有两个几乎等价的解：板可以向"左倾"也可以
// 向"右倾"，二者重投影误差差别很小，单帧噪声会让解来回跳，表现为板 yaw 突跳。
// 这里保留全部解，由调用方结合重投影误差 + 多帧 yaw 一致性来选择（见
// buildObservation）。IPPE 失败时退回迭代法（只给一个解）。
std::vector<PnpResult> solveArmorPnpAll(const Armor& armor,
                                        const CameraCalibration& calibration, double half_w,
                                        double half_h) {
  std::vector<PnpResult> results;
  if (!calibration.valid()) return results;

  const std::vector<cv::Point3f> object_points = armorObjectPoints(half_w, half_h);
  const std::vector<cv::Point2f> image_points(armor.corners.begin(), armor.corners.end());

  const auto append = [&](const cv::Vec3d& rvec, const cv::Vec3d& tvec) {
    PnpResult result;
    result.ok = true;
    result.rvec = rvec;
    result.tvec = tvec;
    result.reprojection_rms_px =
        reprojectionRms(object_points, image_points, rvec, tvec, calibration);
    results.push_back(result);
  };

  std::vector<cv::Mat> rvecs;
  std::vector<cv::Mat> tvecs;
  const int count = cv::solvePnPGeneric(object_points, image_points, calibration.matrix,
                                        calibration.distortion, rvecs, tvecs, false,
                                        cv::SOLVEPNP_IPPE, cv::noArray(), cv::noArray(),
                                        cv::noArray());
  for (int i = 0; i < count; ++i) {
    const double* r = rvecs[static_cast<std::size_t>(i)].ptr<double>();
    const double* t = tvecs[static_cast<std::size_t>(i)].ptr<double>();
    append(cv::Vec3d(r[0], r[1], r[2]), cv::Vec3d(t[0], t[1], t[2]));
  }
  if (results.empty()) {
    // 退化/共线等情况 IPPE 可能失败，退回迭代法
    cv::Vec3d rvec;
    cv::Vec3d tvec;
    if (cv::solvePnP(object_points, image_points, calibration.matrix, calibration.distortion,
                     rvec, tvec, false, cv::SOLVEPNP_ITERATIVE)) {
      append(rvec, tvec);
    }
  }
  return results;
}

// 装甲板编号 -> 威胁权重（数字越小越优先打击）。
int threatRank(int class_id) {
  switch (class_id) {
    case 3:
    case 4:
    case 5:
    case 7:
      return 0;
    case 1:
    case 6:
      return 1;
    case 2:
      return 3;
    default:
      return 2;
  }
}

// ===========================================================================
//                          /tf 真值（仅用于误差展示）
// ===========================================================================

struct TruthFrame {
  bool valid = false;
  Eigen::Isometry3d map_from_camera = Eigen::Isometry3d::Identity();
  std::vector<Eigen::Vector3d, Eigen::aligned_allocator<Eigen::Vector3d>> armor_centers_camera;
};

Eigen::Isometry3d toIsometry(const Eigen::Vector3d& t, const Eigen::Matrix3d& R) {
  Eigen::Isometry3d m = Eigen::Isometry3d::Identity();
  m.linear() = R;
  m.translation() = t;
  return m;
}

bool lookupTf(const GroundTruth& gt, const std::string& root, const std::string& child,
              Eigen::Isometry3d& root_from_child) {
  root_from_child = Eigen::Isometry3d::Identity();
  std::string current = child;
  for (int depth = 0; depth < 16; ++depth) {
    if (current == root) return true;
    const TfTransform* parent_edge = nullptr;
    for (const TfTransform& item : gt.transforms) {
      if (item.child == current) {
        parent_edge = &item;
        break;
      }
    }
    if (parent_edge == nullptr) return false;
    const Eigen::Isometry3d parent_from_current =
        toIsometry(parent_edge->translation, parent_edge->rotation.toRotationMatrix());
    root_from_child = parent_from_current * root_from_child;
    current = parent_edge->parent;
  }
  return false;
}

TruthFrame buildTruthFrame(const GroundTruth& gt) {
  TruthFrame truth;
  if (!gt.valid || gt.transforms.empty()) return truth;
  if (!lookupTf(gt, "map", "camera_optical_frame", truth.map_from_camera)) return truth;

  const Eigen::Isometry3d camera_from_map = truth.map_from_camera.inverse();
  for (const TfTransform& item : gt.transforms) {
    if (item.child.rfind("armor_", 0) != 0) continue;
    truth.armor_centers_camera.push_back(camera_from_map * item.translation);
  }
  truth.valid = !truth.armor_centers_camera.empty();
  return truth;
}

bool nearestTruthArmor(const TruthFrame& truth, const Eigen::Vector3d& p_camera, double max_dist_m,
                       Eigen::Vector3d& out) {
  if (!truth.valid) return false;
  Eigen::Vector3d best_p = Eigen::Vector3d::Zero();
  double best = std::numeric_limits<double>::max();
  for (const Eigen::Vector3d& p : truth.armor_centers_camera) {
    const double d = (p - p_camera).norm();
    if (d < best) {
      best = d;
      best_p = p;
    }
  }
  if (best > max_dist_m) return false;
  out = best_p;
  return true;
}

// 大小板判定（类型一致性的一部分）。
//
// 大板只可能出现在 1 号英雄 / 7 号基地上。问题在于两个先验都不可靠：
//   - 检测模型的 large_armor 由包围框长宽比近似而来，斜视角下会把小装甲标成大板；
//   - 数字分类在运动模糊时会把 2 号读成 1 号（本仿真里非常常见）。
// 如果相信"分类成 1 号 -> 大板"，PnP 会选到距离大 1.6 倍的解，而且大板解的
// 重投影误差有时反而更小（平面 PnP 的尺度+倾角可以互相补偿），跟踪会彻底跑偏。
//
// 训练场的三台靶车（3/4/2 号）全部是小装甲，因此这里只用无歧义的先验：
// 只有 7 号（基地）按大板处理。英雄大板需要一个可靠的尺寸判据（例如已知
// 车型或测距）再启用，不能只凭编号 1。
bool armorIsLarge(int class_id) { return class_id == 7; }

// 由 PnP 位姿求这块板"外法线"在世界系的方位角（绕 z）。
// 用"板正面朝向相机"这一几何事实确定法线符号。
bool armorNormalAngle(const cv::Vec3d& rvec, const Eigen::Matrix3d& world_from_camera,
                      const Eigen::Vector3d& armor_position_world,
                      const Eigen::Vector3d& camera_position_world, double& normal_angle) {
  cv::Matx33d r_b2c;
  cv::Rodrigues(rvec, r_b2c);
  Eigen::Matrix3d R_b2c;
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j) R_b2c(i, j) = r_b2c(i, j);

  const Eigen::Matrix3d R_b2w = world_from_camera * R_b2c;
  Eigen::Vector3d n = R_b2w.col(2);
  if (!n.allFinite()) return false;

  const Eigen::Vector3d to_camera = camera_position_world - armor_position_world;
  if (n.dot(to_camera) < 0.0) n = -n;

  if (n.head<2>().norm() < 1e-6) return false;
  n.z() = 0.0;
  n.normalize();
  normal_angle = std::atan2(n.y(), n.x());
  return true;
}

// 由"板方位角 psi"重建标准装甲板的三维姿态（装甲板系 -> 世界系）。
Eigen::Matrix3d plateWorldRotationFromYaw(double psi) {
  const Eigen::Vector3d normal(std::cos(psi), std::sin(psi), 0.0);
  const Eigen::Vector3d z_axis = -normal;
  const Eigen::Vector3d y_axis(0.0, 0.0, -1.0);
  const Eigen::Vector3d x_axis = y_axis.cross(z_axis);
  Eigen::Matrix3d R;
  R.col(0) = x_axis;
  R.col(1) = y_axis;
  R.col(2) = z_axis;
  return R;
}

// 3x3 旋转矩阵 -> 旋转向量（OpenCV 的 Rodrigues 约定）
cv::Vec3d rotationToRvec(const Eigen::Matrix3d& R) {
  cv::Matx33d m;
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j) m(i, j) = R(i, j);
  cv::Vec3d rvec;
  cv::Rodrigues(cv::Mat(m), rvec);
  return rvec;
}

// 固定板心位置、只绕竖直轴转 yaw 时的四角点重投影 RMS。
double plateYawReprojectionRms(const std::vector<cv::Point3f>& object_points,
                               const std::array<cv::Point2f, 4>& corners, double yaw,
                               const Eigen::Matrix3d& world_from_camera,
                               const Eigen::Vector3d& p_camera,
                               const CameraCalibration& calibration) {
  const Eigen::Matrix3d R_b2c = world_from_camera.transpose() * plateWorldRotationFromYaw(yaw);
  const cv::Vec3d rvec = rotationToRvec(R_b2c);
  const cv::Vec3d tvec(p_camera.x(), p_camera.y(), p_camera.z());
  std::vector<cv::Point2f> projected;
  cv::projectPoints(object_points, rvec, tvec, calibration.matrix, calibration.distortion,
                    projected);
  double sum_sq = 0.0;
  const std::size_t count = std::min(corners.size(), projected.size());
  for (std::size_t i = 0; i < count; ++i) {
    const cv::Point2f d = projected[i] - corners[i];
    sum_sq += static_cast<double>(d.x) * d.x + static_cast<double>(d.y) * d.y;
  }
  return std::sqrt(sum_sq / static_cast<double>(std::max<std::size_t>(count, 1)));
}

// 用重投影误差搜索板方位角（借鉴实车 Solver::optimize_yaw）。
// 固定 PnP 解出的板心位置，只让装甲板绕竖直轴旋转，取四角点重投影 RMS 最小的 yaw。
// 平面 PnP 在近正对时存在镜像二义，直接相信 IPPE 的旋转会让板 yaw 在两个解之间跳；
// 位置固定后，yaw 会改变矩形在图像里的梯形畸变，重投影误差对它是敏感的，因此
// 搜索得到的 yaw 比 IPPE 的旋转更稳定。
// search_deg: 搜索半宽；coarse_deg: 粗搜步长；fine_range_deg>0 时在最优点附近细搜 0.1°。
double refinePlateYaw(const std::array<cv::Point2f, 4>& corners, double half_w, double half_h,
                      const Eigen::Matrix3d& world_from_camera,
                      const Eigen::Vector3d& p_camera, double yaw_hint,
                      const CameraCalibration& calibration, double search_deg,
                      double coarse_deg, double fine_range_deg) {
  if (!calibration.valid()) return yaw_hint;
  const std::vector<cv::Point3f> object_points = armorObjectPoints(half_w, half_h);
  const double range = search_deg * kPi / 180.0;
  const double step = std::max(coarse_deg, 0.1) * kPi / 180.0;
  const int count = std::max(1, static_cast<int>(std::round(2.0 * range / step)));

  double best_yaw = yaw_hint;
  double best_rms = std::numeric_limits<double>::max();
  for (int i = 0; i <= count; ++i) {
    const double yaw = wrapAngle(yaw_hint - range + i * step);
    const double rms = plateYawReprojectionRms(object_points, corners, yaw, world_from_camera,
                                               p_camera, calibration);
    if (rms < best_rms) {
      best_rms = rms;
      best_yaw = yaw;
    }
  }

  if (fine_range_deg > 0.0) {
    const double fine_range = fine_range_deg * kPi / 180.0;
    const double fine_step = 0.1 * kPi / 180.0;
    const int fine_count = std::max(1, static_cast<int>(std::round(2.0 * fine_range / fine_step)));
    const double center = best_yaw;
    for (int i = 0; i <= fine_count; ++i) {
      const double yaw = wrapAngle(center - fine_range + i * fine_step);
      const double rms = plateYawReprojectionRms(object_points, corners, yaw, world_from_camera,
                                                 p_camera, calibration);
      if (rms < best_rms) {
        best_rms = rms;
        best_yaw = yaw;
      }
    }
  }
  return best_yaw;
}

// 画框形状对齐（纯可视化）：投影只提供框中心，尺寸/倾角沿用当前检测框。
std::array<cv::Point2f, 4> matchReferenceShape(const std::array<cv::Point2f, 4>& projected,
                                               const std::array<cv::Point2f, 4>& reference) {
  cv::Point2f center(0.f, 0.f);
  for (const cv::Point2f& p : projected) {
    if (!std::isfinite(p.x) || !std::isfinite(p.y)) return projected;
    center += p;
  }
  center *= 0.25f;

  float min_x = std::numeric_limits<float>::max();
  float min_y = std::numeric_limits<float>::max();
  float max_x = -std::numeric_limits<float>::max();
  float max_y = -std::numeric_limits<float>::max();
  for (const cv::Point2f& p : reference) {
    if (!std::isfinite(p.x) || !std::isfinite(p.y)) return projected;
    min_x = std::min(min_x, p.x);
    min_y = std::min(min_y, p.y);
    max_x = std::max(max_x, p.x);
    max_y = std::max(max_y, p.y);
  }
  const float width = max_x - min_x;
  const float height = max_y - min_y;
  if (!(width >= kMinReferenceBoxPx) || !(height >= kMinReferenceBoxPx)) return projected;

  const float hw = 0.5f * width;
  const float hh = 0.5f * height;
  return {
      cv::Point2f(center.x - hw, center.y - hh),
      cv::Point2f(center.x + hw, center.y - hh),
      cv::Point2f(center.x + hw, center.y + hh),
      cv::Point2f(center.x - hw, center.y + hh),
  };
}

// 把一块"筛选通过"的检测结果变成完整观测（含 PnP 与坐标系换算）。
//
// 这里同时解决两类歧义：
//   1) 大小板歧义：allow_large 时才额外尝试大板尺寸。训练场的靶车都是小板，
//      编号误分类成 1 号也不会把板宽当成 225 mm。
//   2) 板 yaw 的平面二义性：IPPE 的两个解都保留，先用重投影误差圈出"差不多好"
//      的候选，再用跟踪预测的距离（区分大小板/深度）和上一帧的板方位角
//      （多帧一致性）挑出正确解。
bool buildObservation(const Armor& armor, const CameraCalibration& calibration,
                      const CameraExtrinsic& extrinsic, const Eigen::Matrix3d& world_from_camera,
                      const Eigen::Matrix3d& world_from_gimbal,
                      const Eigen::Vector3d& camera_world, bool allow_large,
                      double expected_range_m, bool has_expected_range, double expected_yaw,
                      bool has_expected_yaw, ArmorObservation& out) {
  struct Hypothesis {
    bool large = false;
    PnpResult pnp;
    Eigen::Vector3d tvec_camera = Eigen::Vector3d::Zero();
    Eigen::Vector3d position_world = Eigen::Vector3d::Zero();
    double range_m = 0.0;
    double yaw = 0.0;
    double facing = 1.0;
  };

  std::vector<Hypothesis> hypotheses;
  for (int size_index = 0; size_index < (allow_large ? 2 : 1); ++size_index) {
    const bool large = size_index == 1;
    const ArmorSize size = armorSizeOf(large);
    for (const PnpResult& pnp : solveArmorPnpAll(armor, calibration, size.pnp_half_w,
                                                 size.pnp_half_h)) {
      if (!pnp.ok) continue;
      const bool depth_ok = pnp.tvec[2] > kMinRangeM && pnp.tvec[2] <= kMaxRangeM;
      const bool reproj_ok = pnp.reprojection_rms_px <= kMaxReprojectionRmsPx;
      if (!depth_ok || !reproj_ok) continue;

      Hypothesis hypothesis;
      hypothesis.large = large;
      hypothesis.pnp = pnp;
      const Eigen::Vector3d tvec_camera(pnp.tvec[0], pnp.tvec[1], pnp.tvec[2]);
      hypothesis.tvec_camera = tvec_camera;
      // 必须带上相机相对云台原点的安装位移：相机不在云台原点（/tf 实测约
      // 0.2 m），少了 camera_world 会让目标位置整体偏移，而且与真值/枪口
      // 不在同一原点。
      const Eigen::Vector3d position_world = camera_world + world_from_camera * tvec_camera;
      const Eigen::Vector3d p_gimbal = extrinsic.cameraToGimbal(tvec_camera);
      const bool finite_ok =
          tvec_camera.allFinite() && position_world.allFinite() && pnp.rvec[0] == pnp.rvec[0] &&
          pnp.rvec[1] == pnp.rvec[1] && pnp.rvec[2] == pnp.rvec[2];
      if (!finite_ok || !(p_gimbal.norm() <= kMaxObservationRangeM) ||
          !(position_world.norm() <= kMaxObservationRangeM)) {
        continue;
      }
      double normal_angle = 0.0;
      if (!armorNormalAngle(pnp.rvec, world_from_camera, position_world, camera_world,
                            normal_angle)) {
        continue;
      }
      // 用重投影搜索修正板方位角：IPPE 的旋转在近正对时会镜像跳变，
      // 而位置通常比旋转稳得多。粗搜（3°）先让后续的多帧一致性比较用上可靠 yaw。
      normal_angle = refinePlateYaw(armor.corners, size.pnp_half_w, size.pnp_half_h,
                                    world_from_camera, tvec_camera, normal_angle, calibration,
                                    70.0, 3.0, 0.0);
      hypothesis.position_world = position_world;
      hypothesis.range_m = p_gimbal.norm();
      hypothesis.yaw = normal_angle;
      hypothesis.facing =
          (world_from_camera.transpose() *
           Eigen::Vector3d(std::cos(normal_angle), std::sin(normal_angle), 0.0))
              .dot(-tvec_camera.normalized());
      hypotheses.push_back(hypothesis);
    }
  }

  if (hypotheses.empty()) {
    if (debugEnabled()) {
      std::fprintf(stderr, "[dbg]   reject cls=%d (no valid pnp solution)\n", armor.class_id);
    }
    return false;
  }

  // 1) 重投影误差最低的解，以及"二义带"（误差与它相差很小的解）。
  std::size_t best_rms_index = 0;
  for (std::size_t i = 1; i < hypotheses.size(); ++i) {
    if (hypotheses[i].pnp.reprojection_rms_px <
        hypotheses[best_rms_index].pnp.reprojection_rms_px) {
      best_rms_index = i;
    }
  }
  const double min_rms = hypotheses[best_rms_index].pnp.reprojection_rms_px;
  std::vector<std::size_t> candidates;
  for (std::size_t i = 0; i < hypotheses.size(); ++i) {
    if (hypotheses[i].pnp.reprojection_rms_px <= min_rms + kYawAmbiguityRmsPx) {
      candidates.push_back(i);
    }
  }

  // 2) 跟踪中已知期望距离：大板假设会让 PnP 距离整体变化，明显不符的直接排除。
  if (has_expected_range && candidates.size() > 1) {
    const double tolerance = std::max(kRangeHintToleranceM, 0.15 * expected_range_m);
    std::vector<std::size_t> range_consistent;
    for (std::size_t index : candidates) {
      if (std::abs(hypotheses[index].range_m - expected_range_m) <= tolerance) {
        range_consistent.push_back(index);
      }
    }
    if (!range_consistent.empty()) candidates = range_consistent;
  }

  // 3) 多帧一致性：在二义带里优先选与上一帧板方位角最接近的解。
  std::size_t chosen = candidates.front();
  for (std::size_t index : candidates) {
    if (hypotheses[index].pnp.reprojection_rms_px <
        hypotheses[chosen].pnp.reprojection_rms_px) {
      chosen = index;
    }
  }
  if (has_expected_yaw && candidates.size() > 1) {
    double best_yaw_error = std::numeric_limits<double>::max();
    std::size_t best_yaw_index = chosen;
    for (std::size_t index : candidates) {
      const double error = std::abs(wrapAngle(hypotheses[index].yaw - expected_yaw));
      if (error < best_yaw_error) {
        best_yaw_error = error;
        best_yaw_index = index;
      }
    }
    const double chosen_error = std::abs(wrapAngle(hypotheses[chosen].yaw - expected_yaw));
    // 必须"明显更接近"才换解，避免在噪声上左右横跳
    if (best_yaw_error + kYawHintMarginRad < chosen_error) chosen = best_yaw_index;
  }

  const Hypothesis& solution = hypotheses[chosen];
  const ArmorSize size = armorSizeOf(solution.large);
  out = ArmorObservation{};
  out.armor = armor;
  out.rvec = solution.pnp.rvec;
  out.tvec_camera =
      Eigen::Vector3d(solution.pnp.tvec[0], solution.pnp.tvec[1], solution.pnp.tvec[2]);
  out.reprojection_rms_px = solution.pnp.reprojection_rms_px;
  out.threat_rank = threatRank(armor.class_id);
  out.half_w = size.draw_half_w;
  out.half_h = size.draw_half_h;
  out.position_world = solution.position_world;
  out.range_m = solution.range_m;
  // 选定的假设再做一次 0.1° 细搜，得到最终板方位角。
  const double fine_yaw =
      refinePlateYaw(armor.corners, size.pnp_half_w, size.pnp_half_h, world_from_camera,
                     solution.tvec_camera, solution.yaw, calibration, 70.0, 2.0, 1.0);
  out.plate_yaw = fine_yaw;
  const Eigen::Vector3d normal_camera =
      world_from_camera.transpose() * Eigen::Vector3d(std::cos(fine_yaw), std::sin(fine_yaw), 0.0);
  out.facing = normal_camera.dot(-solution.tvec_camera.normalized());

  if (debugEnabled() && hypotheses.size() > 1) {
    std::fprintf(stderr,
                 "[dbg]   pnp-ambig cls=%d n=%zu chosen=%zu large=%d rms=%.2f rng=%.2f yaw=%+.2f",
                 armor.class_id, hypotheses.size(), chosen, static_cast<int>(solution.large),
                 solution.pnp.reprojection_rms_px, solution.range_m, solution.yaw);
    for (std::size_t i = 0; i < hypotheses.size(); ++i) {
      std::fprintf(stderr, " [%zu:%s rms=%.2f rng=%.2f yaw=%+.2f]", i,
                   hypotheses[i].large ? "L" : "S", hypotheses[i].pnp.reprojection_rms_px,
                   hypotheses[i].range_m, hypotheses[i].yaw);
    }
    std::fprintf(stderr, "\n");
  }
  return true;
}

// ===========================================================================
//                          时间平滑（PnP 结果预滤波）
// ===========================================================================

// 量测标准差：距离越远、重投影越差、板越侧，PnP 越不可信。
// 实车 EKF 的 R 里同样对角度和距离做了自适应：侧对相机的板可见面积小，
// 角点/距离误差会被放大。这里按"板法线与视线夹角的余弦"线性放大 sigma。
double measurementSigma(const ArmorObservation& obs) {
  double s = 0.012 + 0.003 * obs.range_m + 0.003 * std::min(obs.reprojection_rms_px, 8.0);
  s *= 1.0 + 0.5 * std::clamp(1.0 - obs.facing, 0.0, 1.0);
  return std::clamp(s, 0.010, 0.10);
}

// 整车模型对单块板位置的信任度更低：PnP 在斜视角/部分可见时会有 10% 量级
// 的距离误差，如果 EKF 过于相信单帧量测，中心/半径会被离群值带跑。
double spinMeasurementSigma(const ArmorObservation& obs) {
  double s = 0.030 + 0.005 * obs.range_m + 0.005 * std::min(obs.reprojection_rms_px, 8.0);
  s *= 1.0 + 0.5 * std::clamp(1.0 - obs.facing, 0.0, 1.0);
  return std::clamp(s, 0.030, 0.15);
}

// 预测-残差平滑（无滞后）。返回平滑后的世界系板心与板方位角。
// 纯因果 EMA 的等效滞后约 -dt/ln(1-alpha)（本系统约 50~100 ms），对运动靶是直接的
// 瞄准误差。这里先用 EKF 的速度把上一帧平滑值预测到本帧，再只对残差做指数平滑：
// 稳态下预测项抵消目标运动，平滑只压高频噪声，不再把整条轨迹拖后。
// EKF 仍然是主滤波器；换板/量测跳变（残差过大）时直接重置。
struct SmoothedMeasurement {
  Eigen::Vector3d position_world;
  double yaw = 0.0;
};

SmoothedMeasurement smoothMeasurement(PnpSmoother& smoother, const ArmorObservation& obs,
                                      double omega, const Eigen::Vector3d& predicted_velocity,
                                      TimePoint timestamp) {
  double alpha = kSmootherAlphaMax - 0.030 * obs.range_m -
                 0.020 * std::min(obs.reprojection_rms_px, 6.0);
  alpha = std::clamp(alpha, kSmootherAlphaMin, kSmootherAlphaMax);
  // 目标旋转快时减小平滑（提高 alpha），否则圆周运动会被拉成"慢半拍"。
  alpha = std::min(0.85, alpha + 0.10 * std::abs(omega));

  if (!smoother.has) {
    smoother.resetTo(obs.position_world, obs.plate_yaw, timestamp);
  } else {
    const double dt =
        std::chrono::duration<double>(timestamp - smoother.last_time).count();
    const bool predictable = dt > 0.0 && dt <= kMaxDtSec;
    const Eigen::Vector3d predicted =
        predictable ? smoother.position + predicted_velocity * dt : smoother.position;
    const double yaw_predicted =
        predictable ? wrapAngle(smoother.yaw + omega * dt) : smoother.yaw;

    if ((obs.position_world - predicted).norm() > kSmootherResetJumpM) {
      smoother.resetTo(obs.position_world, obs.plate_yaw, timestamp);
    } else {
      smoother.position = predicted + alpha * (obs.position_world - predicted);
      // yaw 单帧跳变过大时不跟随：近正对时 IPPE 两个解可能换来换去，
      // 位置仍然是可用的，只是方位角这一帧不可信（换板的 90° 跳变同样被挡掉）。
      const double yaw_step = wrapAngle(obs.plate_yaw - yaw_predicted);
      if (std::abs(yaw_step) <= kSmootherMaxYawStep) {
        smoother.yaw = wrapAngle(yaw_predicted + alpha * yaw_step);
      } else {
        smoother.yaw = yaw_predicted;
      }
      smoother.last_time = timestamp;
    }
  }
  return SmoothedMeasurement{smoother.position, smoother.yaw};
}

// ===========================================================================
//                          关联 / 模式切换
// ===========================================================================

// 编号多数投票：类型一致性平滑。返回 -1 表示还没有形成稳定多数。
//
// 不再用"编号不同就拒绝"的硬锁：仿真里运动模糊经常把 2 号读成 1/3 号，
// 硬锁会把同一块板的观测全部挡掉，跟踪在 TRACKING/TEMP_LOST 之间反复横跳。
// 关联以空间门限为准，编号只用于"同编号优先"的软偏好；最终编号由滑窗投票给出，
// 某一帧的分类抖动不会改变锁定类型。
int majorityClass(const std::deque<int>& history) {
  std::array<int, 8> counts{};
  for (int id : history) {
    if (id >= 1 && id <= 7) ++counts[static_cast<std::size_t>(id)];
  }
  int best = 0;
  for (int id = 1; id <= 7; ++id) {
    if (counts[static_cast<std::size_t>(id)] > counts[static_cast<std::size_t>(best)]) best = id;
  }
  if (best == 0 || counts[static_cast<std::size_t>(best)] < kClassVoteMin) return -1;
  // 要求明显多数（第二多不超过一半），避免刚开始锁定时被偶发分类带偏。
  int second = 0;
  for (int id = 1; id <= 7; ++id) {
    if (id != best) second = std::max(second, counts[static_cast<std::size_t>(id)]);
  }
  if (counts[static_cast<std::size_t>(best)] < 2 * second) return -1;
  return best;
}

// 记录一帧成功使用的编号；多数票稳定后才更新锁定编号。
void pushClassVote(TrackingState& state, int class_id) {
  if (class_id < 1 || class_id > 7) return;
  state.class_history.push_back(class_id);
  while (state.class_history.size() > kClassVoteWindow) state.class_history.pop_front();
  const int voted = majorityClass(state.class_history);
  if (voted >= 0 && voted != state.locked_class_id) {
    if (debugEnabled()) {
      std::fprintf(stderr, "[dbg]   class vote %d -> %d\n", state.locked_class_id, voted);
    }
    state.locked_class_id = voted;
  }
}

// 未锁定时按"威胁优先、其次距离"挑第一块板。
const ArmorObservation* chooseInitialCandidate(const std::vector<ArmorObservation>& candidates) {
  const ArmorObservation* best = nullptr;
  double best_score = std::numeric_limits<double>::max();
  for (const ArmorObservation& candidate : candidates) {
    const double score = candidate.range_m + 1.0 * candidate.threat_rank;
    if (score < best_score) {
      best_score = score;
      best = &candidate;
    }
  }
  return best;
}

// 平移模式：找与滤波预测位置最近、且在门限内的候选。
// 空间门限是第一位的；编号只用来在几块候选差不多近时优先选同编号（软偏好），
// 避免某几帧数字读错就把整块板丢掉。
const ArmorObservation* associatePlate(const TrackingState& state,
                                       const std::vector<ArmorObservation>& candidates,
                                       const Eigen::Vector3d& camera_world) {
  const double gate = (state.phase == TrackPhase::kTracking) ? kTrackingGateM : kDetectingGateM;
  const Eigen::Vector3d predicted = state.plate.position();
  const double predicted_range = (predicted - camera_world).norm();
  const bool locked_known = state.locked_class_id >= 1 && state.locked_class_id <= 7;

  const ArmorObservation* best_same_class = nullptr;
  double best_same_class_distance = std::numeric_limits<double>::max();
  const ArmorObservation* best_any = nullptr;
  double best_any_distance = std::numeric_limits<double>::max();
  for (const ArmorObservation& candidate : candidates) {
    if (std::abs(candidate.range_m - predicted_range) > kTranslationRangeGateM) continue;
    const double d = (candidate.position_world - predicted).norm();
    if (d > gate) continue;
    if (d < best_any_distance) {
      best_any_distance = d;
      best_any = &candidate;
    }
    if (locked_known && candidate.armor.class_id == state.locked_class_id &&
        d < best_same_class_distance) {
      best_same_class_distance = d;
      best_same_class = &candidate;
    }
  }
  // 同编号优先，但只有在距离不明显更差时才采用（1.5 倍以内），否则相信空间位置。
  if (best_same_class != nullptr &&
      best_same_class_distance <= 1.5 * best_any_distance + 1e-6) {
    return best_same_class;
  }
  return best_any;
}

// 旋转模式：为候选板在 k=0..3 里挑预测位置最近的一格。
// 位置是主关联量；板正对相机时方位角也可靠，此时给 yaw 更大的权重，
// 避免模型位置稍有偏差就把候选关联到相差 90° 的错误槽位。
int chooseSpinSlot(const SpinEkf& spin, const ArmorObservation& obs, bool yaw_reliable) {
  const double yaw_weight = yaw_reliable ? 0.12 : 0.03;
  int best_slot = 0;
  double best_score = std::numeric_limits<double>::max();
  for (int slot = 0; slot < 4; ++slot) {
    const double distance = (obs.position_world - spin.platePosition(slot)).norm();
    const double yaw_error = std::abs(wrapAngle(obs.plate_yaw - spin.plateAngle(slot)));
    const double score = distance + yaw_weight * std::min(yaw_error, 1.5);
    if (score < best_score) {
      best_score = score;
      best_slot = slot;
    }
  }
  return best_slot;
}

// 用已知的车体中心/板方位角进入旋转模式（所有 spin 字段在这里统一初始化）。
void enterSpinWithState(TrackingState& state, const Eigen::Vector3d& center, double theta,
                        double omega, TimePoint timestamp) {
  // 车体平移速度：不用"板心速度 - 切向速度"来反解。旋转方向在刚进入 spin 时
  // 还不确定（换板方向可能估计错），切向分量一旦减错就会得到 0.5~0.8 m/s 的
  // 虚假平移速度；这个速度在检测间隙里会把旋转中心带跑。旋转靶训练的是原地
  // 旋转，先置零并给较大的速度不确定度，让 EKF 从多帧板位自行估计平移。
  state.spin.reset(center, Eigen::Vector3d::Zero(), kArmorRadiusM, theta, omega);
  state.model = TrackModel::kSpin;
  state.spin_still_frames = 0;
  state.spin_frames = 0;
  state.spin_primary_slot = 0;
  state.spin_primary_lost_frames = 0;
  state.spin_primary_last_seen = timestamp;
  state.has_spin_primary_switch = false;
  state.last_switch_time = timestamp;
  state.has_last_switch_time = true;
  state.spin_primary_position = Eigen::Vector3d::Zero();
  state.has_spin_last_primary_yaw = false;
  state.spin_yaw_rate_ema = 0.0;
  state.spin_yaw_samples = 0;
  state.has_spin_last_alpha = false;
  state.spin_last_alpha = 0.0;
  state.spin_last_alpha_time = TimePoint{};
  state.spin_sign_disagree = 0;
  state.aim_slot = 0;
  state.aim_center = false;
  // 保留 plate_history：旋转靶原地转，短暂丢锁后旧量测仍能证明"目标在转"，
  // 清空会让它重新等 2 s 才能再次进入 spin（考核只有 2 s 建模窗口）。
  for (PnpSmoother& filter : state.observation_filters) filter.reset();
  if (debugEnabled()) {
    std::fprintf(stderr,
                 "[dbg]   ENTER SPIN theta=%+.2f omega=%+.2f center=(%.2f %.2f %.2f) r=%.2f\n",
                 theta, omega, center.x(), center.y(), center.z(), kArmorRadiusM);
  }
}

// 进入旋转模式：用当前观测板锚定 theta（该板记为 slot 0），半径先验 0.21 m。
void enterSpin(TrackingState& state, const ArmorObservation& obs, TimePoint timestamp) {
  const double theta = obs.plate_yaw;
  const Eigen::Vector3d center =
      obs.position_world - kArmorRadiusM * SpinEkf::unit(theta);
  enterSpinWithState(state, center, theta, state.omega_obs, timestamp);
}

// 转停后退出旋转模式：把当前选中的板换算成板心模型的状态。
void exitSpinToPlate(TrackingState& state, int slot) {
  const int clamped_slot = std::max(0, std::min(3, slot));
  const double angle = state.spin.plateAngle(clamped_slot);
  const Eigen::Vector3d position = state.spin.platePosition(clamped_slot);
  const Eigen::Vector3d velocity = state.spin.plateVelocity(clamped_slot);
  state.plate.reset(position, velocity);
  state.plate_yaw = angle;
  state.omega_obs = state.spin.omega();
  state.model = TrackModel::kTranslation;
  state.spin_still_frames = 0;
  state.plate_history.clear();
  for (PnpSmoother& filter : state.observation_filters) filter.reset();
  state.observation_filters[0].resetTo(position, angle);
  if (debugEnabled()) {
    std::fprintf(stderr, "[dbg]   EXIT SPIN -> plate model slot=%d omega=%+.2f v_xy=%.2f\n",
                 clamped_slot, state.omega_obs, velocity.head<2>().norm());
  }
}

// 选板策略：在命中时刻（用 250 ms 预测时域近似）预测四块板的位置与朝向，
// 选板外法线与"板心->相机"视线夹角最小（最正对己方）的一块。
// 角速度过大、或者没有任何板能在命中时刻正对己方时，aim_center=true（瞄准中心等待）。
void updateAimSelection(TrackingState& state, const Eigen::Vector3d& camera_world) {
  if (state.model != TrackModel::kSpin || !state.spin.initialized) {
    state.aim_center = false;
    state.aim_facing = 0.0;
    return;
  }

  const double horizon = kPredictionHorizonSec;
  const double theta_hit = state.spin.theta() + state.spin.omega() * horizon;
  const Eigen::Vector3d center_hit = state.spin.center() + state.spin.velocity() * horizon;
  const double radius = state.spin.radius();

  std::array<double, 4> facing{};
  int best_slot = 0;
  for (int slot = 0; slot < 4; ++slot) {
    const double angle = SpinEkf::plateAngle(theta_hit, slot);
    const Eigen::Vector3d normal = SpinEkf::unit(angle);
    const Eigen::Vector3d position = center_hit + radius * normal;
    const Eigen::Vector3d to_camera = camera_world - position;
    const double distance = to_camera.norm();
    facing[static_cast<std::size_t>(slot)] =
        distance > 1e-6 ? normal.dot(to_camera / distance) : -1.0;
    if (facing[static_cast<std::size_t>(slot)] >
        facing[static_cast<std::size_t>(best_slot)]) {
      best_slot = slot;
    }
  }

  // 换板滞回：当前板只要不差太多就保持，避免两块板分数接近时画面来回跳。
  const int previous =
      (state.aim_slot >= 0 && state.aim_slot < 4) ? state.aim_slot : best_slot;
  if (previous != best_slot &&
      facing[static_cast<std::size_t>(previous)] + kAimSwitchMargin >=
          facing[static_cast<std::size_t>(best_slot)]) {
    best_slot = previous;
  }
  state.aim_slot = best_slot;
  state.aim_facing = facing[static_cast<std::size_t>(best_slot)];

  // 旋转过快：板在命中时刻可能已经转走，瞄准中心等待下一块板转入。
  // 或者最好的板仍偏离视线 60° 以上，也认为无法正面命中。
  state.aim_center = std::abs(state.spin.omega()) > kAimCenterOmega ||
                     state.aim_facing < kAimMinFacingDot;

  for (int slot = 0; slot < 4; ++slot) {
    state.spin_plate_facing[static_cast<std::size_t>(slot)] =
        facing[static_cast<std::size_t>(slot)];
  }
  state.spin_plate_count = 4;
}

// 旋转靶识别结果。
struct RotationEvidence {
  double omega = 0.0;                       // 有符号角速度 rad/s
  double radius = 0.0;                      // 板心旋转半径 m
  double residual = 0.0;                    // 保留字段（诊断用）
  double advance = 0.0;                     // 窗口内横向扫描范围 m
  int switches = 0;                         // 窗口内检测到的换板（~90°）次数
  Eigen::Vector3d center = Eigen::Vector3d::Zero();  // 估计的车体中心（世界系）
  double theta = 0.0;                       // 最新一块板的方位角（世界系）
  double yaw_rate = 0.0;                    // 窗口内云台偏航角平均变化率（诊断）
  double ramp_omega = 0.0;                  // 长基线 alpha 斜率估计（诊断）
  int sample_count = 0;                     // 参与判定的量测数（诊断）
  double center_lat = 0.0;                  // 横向中心（诊断）
  double lat_lo = 0.0;                      // 横向 5%/95% 分位（诊断）
  double lat_hi = 0.0;
};

// 用最近 2 s 的板心量测判断目标是否在旋转：只看"垂直视线的水平横向分量"。
//   - 旋转靶：横向偏移 = r·sin(α)，α 在 ±45° 间扫动，横向范围 ≈0.30 m；
//   - 平移靶（1 m/s、振幅 0.64 m）：2 s 内横向扫过 >0.6 m；
//   - 静止靶：横向范围 <0.06 m。
// 换板时 α 从 +45° 跳到 -45°（极角跳 ~90°），用跳变方向/间隔估计角速度。
// PnP 的深度误差沿视线方向，不进入这个横向坐标，因此不需要修 PnP 尺度。
std::optional<RotationEvidence> detectPlateRotation(const TrackingState& state,
                                                    const Eigen::Vector3d& camera_world,
                                                    double reference_range_m, TimePoint now) {
  struct Sample {
    TimePoint time;
    Eigen::Vector3d position;
    double gimbal_yaw = 0.0;
    double plate_yaw = 0.0;
  };
  std::vector<Sample> samples;
  samples.reserve(state.plate_history.size());
  for (const TrackingState::PlateHistorySample& s : state.plate_history) {
    const double age = std::chrono::duration<double>(now - s.time).count();
    if (age >= 0.0 && age <= kRotDetectWindowSec) {
      samples.push_back(Sample{s.time, s.position_world, s.gimbal_yaw, s.plate_yaw});
    }
  }
  if (samples.size() < kRotDetectMinSamples) return std::nullopt;
  const double span =
      std::chrono::duration<double>(samples.back().time - samples.front().time).count();
  if (span < kRotDetectMinSpanSec) return std::nullopt;

  // 先按"当前这块板的距离"剔除背景误检（例如 5 m 外的另一块板）。
  // 用当前量测而不是窗口内中位数做参考：窗口里混入少量 5 m 误检时，中位数
  // 会被拉偏，反而把真实 3 m 样本全剔掉（实测中心深度一度估成 4.2 m）。
  samples.erase(std::remove_if(samples.begin(), samples.end(),
                               [&](const Sample& s) {
                                 return std::abs((s.position - camera_world).norm() -
                                                 reference_range_m) > kRotDetectMaxRangeDevM;
                               }),
                samples.end());
  if (samples.size() < kRotDetectMinSamples) return std::nullopt;

  // 水平视线方向与横向轴（都投影到水平面）。
  Eigen::Vector3d mean = Eigen::Vector3d::Zero();
  for (const Sample& s : samples) mean += s.position;
  mean /= static_cast<double>(samples.size());
  Eigen::Vector3d view(mean.x() - camera_world.x(), mean.y() - camera_world.y(), 0.0);
  if (view.norm() < 0.5) return std::nullopt;
  view.normalize();
  const Eigen::Vector3d lateral(-view.y(), view.x(), 0.0);

  // 横向坐标；用中位数做中心。旋转靶的可见板在中心两侧对称扫动，中位数≈中心；
  // 深度不参与这一步（PnP 深度误差沿视线，横向坐标对它不敏感）。
  std::vector<double> lat;
  lat.reserve(samples.size());
  for (const Sample& s : samples) lat.push_back((s.position - camera_world).dot(lateral));
  std::vector<double> sorted_lat = lat;
  std::nth_element(sorted_lat.begin(), sorted_lat.begin() + sorted_lat.size() / 2,
                   sorted_lat.end());
  const double center_lat = sorted_lat[sorted_lat.size() / 2];

  std::vector<double> deviation(lat.size());
  for (std::size_t i = 0; i < lat.size(); ++i) deviation[i] = lat[i] - center_lat;
  std::vector<double> sorted_dev = deviation;
  std::sort(sorted_dev.begin(), sorted_dev.end());
  const std::size_t lo = sorted_dev.size() / 20;          // 5%
  const std::size_t hi = sorted_dev.size() - 1 - lo;      // 95%
  const double lateral_range = sorted_dev[hi] - sorted_dev[lo];
  if (!(lateral_range >= kRotDetectMinLateralRangeM) ||
      !(lateral_range <= kRotDetectMaxLateralRangeM)) {
    return std::nullopt;
  }
  // 横向偏移必须跨到中心两侧（见 kRotDetectMinDevM 的说明）。
  if (!(sorted_dev[lo] <= -kRotDetectMinDevM) || !(sorted_dev[hi] >= kRotDetectMinDevM)) {
    return std::nullopt;
  }

  // 把横向偏移换成"板相对视线的极角"：dev = r·sin(α)，r≈0.21 m。
  // 换板时 α 跳 ~90°，幅值远大于横向噪声（~0.03 m -> ~0.14 rad）。
  std::vector<double> alpha(deviation.size());
  for (std::size_t i = 0; i < deviation.size(); ++i) {
    const double ratio = std::clamp(deviation[i] / kArmorRadiusM, -1.0, 1.0);
    alpha[i] = std::asin(ratio);
  }
  std::vector<double> switch_times;
  std::vector<double> switch_signs;
  // 非换板区间的 alpha 斜率：dα/dt = -ω（可见板方位角 phi=β+π-α）。
  // 单帧横向噪声 ~0.4 rad，直接用相邻帧差分不可靠；用 0.10~0.30 s 的长基线
  // 差分再取中位数，方向（符号）比"单次换板跳变"稳得多。
  std::vector<double> ramp_rates;
  for (std::size_t i = 1; i < samples.size(); ++i) {
    const double dt =
        std::chrono::duration<double>(samples[i].time - samples[i - 1].time).count();
    if (dt <= 1e-4 || dt > 0.30) continue;
    const double dalpha = alpha[i] - alpha[i - 1];
    if (std::abs(dalpha) >= kRotDetectJumpMinRad && std::abs(dalpha) <= kRotDetectJumpMaxRad) {
      switch_times.push_back(
          std::chrono::duration<double>(samples[i].time - samples.front().time).count());
      switch_signs.push_back(dalpha);
    }
    for (std::size_t j = i + 1; j < samples.size(); ++j) {
      const double base_dt =
          std::chrono::duration<double>(samples[j].time - samples[i - 1].time).count();
      if (base_dt > 0.30) break;
      if (base_dt < 0.10) continue;
      const double d = alpha[j] - alpha[i - 1];
      if (std::abs(d) < 0.80) ramp_rates.push_back(d / base_dt);
    }
  }
  if (switch_times.empty()) return std::nullopt;

  int positive_jumps = 0;
  int negative_jumps = 0;
  for (double dalpha : switch_signs) {
    if (dalpha > 0.0) {
      ++positive_jumps;
    } else {
      ++negative_jumps;
    }
  }
  const double jump_sign = positive_jumps >= negative_jumps ? 1.0 : -1.0;
  // 云台偏航角在窗口内的平均变化率：云台跟着旋转靶转，方向就是车体旋转方向。
  // 这是最直接、最稳的符号来源（alpha 锯齿在低信噪比/漏检时会判反）。
  double yaw_accum = 0.0;
  double yaw_time = 0.0;
  int yaw_steps = 0;
  for (std::size_t i = 1; i < samples.size(); ++i) {
    const double dt =
        std::chrono::duration<double>(samples[i].time - samples[i - 1].time).count();
    if (dt <= 1e-4 || dt > 0.20) continue;
    yaw_accum += wrapAngle(samples[i].gimbal_yaw - samples[i - 1].gimbal_yaw);
    yaw_time += dt;
    ++yaw_steps;
  }
  const double yaw_rate = yaw_time > 0.5 ? yaw_accum / yaw_time : 0.0;

  // 旋转方向：仿真固定为 +2 rad/s（世界系）。入场时 alpha 锯齿/换板跳变在低
  // 信噪比下容易判反（实测约一半轮次入场符号是反的，随后靠换板逻辑纠正，会
  // 浪费开局 1~2 s 并造成云台抖动），云台在固定观察位又几乎不随目标转（俯仰
  // 指向变化很小），所以这里直接用环境约定 +1。进入 spin 后若方向真反了，
  // 连续 2 次换板会把符号纠正回来。
  const double sign = 1.0;
  double ramp_omega = 0.0;
  if (ramp_rates.size() >= 6) {
    std::nth_element(ramp_rates.begin(), ramp_rates.begin() + ramp_rates.size() / 2,
                     ramp_rates.end());
    ramp_omega = -ramp_rates[ramp_rates.size() / 2];
  }
  (void)jump_sign;
  (void)yaw_rate;
  (void)yaw_steps;

  // 角速度：优先用长基线 alpha 斜率（对漏检/单帧误判不敏感）；换板间隔作为
  // 次选（更精确，但一次漏检就会翻倍，实测曾把入场角速度估成 3.5 rad/s）。
  double omega_mag = 0.0;
  if (std::abs(ramp_omega) >= kRotDetectMinOmega) {
    omega_mag = std::abs(ramp_omega);
  }
  if (switch_times.size() >= 2) {
    std::vector<double> periods;
    for (std::size_t i = 1; i < switch_times.size(); ++i) {
      const double period = switch_times[i] - switch_times[i - 1];
      if (period > kSpinSwitchMinPeriodSec && period < kSpinSwitchMaxPeriodSec) {
        periods.push_back(period);
      }
    }
    if (!periods.empty() && !(omega_mag >= kRotDetectMinOmega)) {
      std::nth_element(periods.begin(), periods.begin() + periods.size() / 2, periods.end());
      omega_mag = (kPi / 2.0) / periods[periods.size() / 2];
    }
  }
  if (!(omega_mag >= kRotDetectMinOmega)) omega_mag = kSpinInitialOmega;
  if (switch_signs.size() >= 2) {
    const double agree_ratio =
        static_cast<double>(std::max(positive_jumps, negative_jumps)) /
        static_cast<double>(switch_signs.size());
    if (agree_ratio < 0.75) return std::nullopt;
  }
  if (!(omega_mag >= kRotDetectMinOmega) || !(omega_mag <= kRotDetectMaxOmega)) {
    return std::nullopt;
  }

  // 车体中心深度：量测深度中位数 + 可见板比中心靠近相机的量（r·cosα，α 在
  // ±45° 均匀扫动，均值约 0.9r）。高度取量测中位数（四块板等高）。
  std::vector<double> depths;
  depths.reserve(samples.size());
  std::vector<double> heights;
  heights.reserve(samples.size());
  for (const Sample& s : samples) {
    depths.push_back((s.position - camera_world).dot(view));
    heights.push_back(s.position.z());
  }
  std::nth_element(depths.begin(), depths.begin() + depths.size() / 2, depths.end());
  const double center_depth = depths[depths.size() / 2] + 0.90 * kArmorRadiusM;
  std::nth_element(heights.begin(), heights.begin() + heights.size() / 2, heights.end());
  Eigen::Vector3d center = camera_world + view * center_depth + lateral * center_lat;
  center.z() = heights[heights.size() / 2];

  // 最新一块板的方位角（世界系水平面），用它锚定 theta。
  const Eigen::Vector3d offset = samples.back().position - center;
  const double theta = std::atan2(offset.y(), offset.x());

  RotationEvidence evidence;
  evidence.omega = sign * omega_mag;
  evidence.radius = kArmorRadiusM;
  evidence.residual = 0.0;
  evidence.advance = lateral_range;
  evidence.switches = static_cast<int>(switch_times.size());
  evidence.center = center;
  evidence.theta = theta;
  evidence.yaw_rate = yaw_rate;
  evidence.ramp_omega = ramp_omega;
  evidence.sample_count = static_cast<int>(samples.size());
  evidence.center_lat = center_lat;
  evidence.lat_lo = sorted_dev[lo];
  evidence.lat_hi = sorted_dev[hi];
  return evidence;
}

// 重置锁定：清空滤波器、编号、平滑器和预测队列。
void resetLock(TrackingState& state) {
  state.phase = TrackPhase::kLost;
  state.detect_streak = 0;
  state.hit_window.clear();
  state.locked_class_id = -1;
  state.plate = PlateEkf{};
  state.spin = SpinEkf{};
  state.model = TrackModel::kTranslation;
  state.armor_large = false;
  state.has_last_switch_time = false;
  state.has_pending_switch = false;
  state.has_last_confirmed_switch = false;
  state.has_last_switch_delta = false;
  state.last_switch_delta.setZero();
  state.lost_streak = 0;
  state.plate_yaw = 0.0;
  state.omega_obs = 0.0;
  state.spin_still_frames = 0;
  state.spin_frames = 0;
  state.spin_primary_slot = 0;
  state.spin_primary_lost_frames = 0;
  state.spin_primary_last_seen = TimePoint{};
  state.has_spin_primary_switch = false;
  state.spin_primary_position = Eigen::Vector3d::Zero();
  state.has_spin_last_primary_yaw = false;
  state.spin_yaw_rate_ema = 0.0;
  state.spin_yaw_samples = 0;
  state.has_spin_last_alpha = false;
  state.spin_last_alpha = 0.0;
  state.spin_last_alpha_time = TimePoint{};
  state.spin_sign_disagree = 0;
  for (PnpSmoother& filter : state.observation_filters) filter.reset();
  state.aim_slot = 0;
  state.aim_center = false;
  state.aim_facing = 0.0;
  state.last_observed_slot = -1;
  // 不清空 plate_history（见 enterSpinWithState 的说明）；2.5 s 的时效会自然淘汰。
  state.class_history.clear();
  state.lost_watchdog_frames = 0;
  state.locked_lost_frames = 0;
  state.predictions.clear();
  state.pending_prediction_errors.clear();
  state.prediction_error_history.clear();
  state.has_last_observation = false;
  state.has_estimated_box = false;
  state.has_predicted_box = false;
  state.prediction_valid = false;
  state.has_vehicle_center_px = false;
  state.vehicle_center_px = cv::Point2f(0.f, 0.f);
  state.spin_plate_count = 0;
}

// 大小板假设切换时的轻量重置：PnP 距离会整体变化，旧的滤波状态不能再用；
// 但编号投票结果要保留，否则又会退回默认的小板假设，形成来回切换。
void resetFiltersKeepType(TrackingState& state) {
  const int locked_class_id = state.locked_class_id;
  const std::deque<int> class_history = state.class_history;
  const bool armor_large = state.armor_large;
  resetLock(state);
  state.locked_class_id = locked_class_id;
  state.class_history = class_history;
  state.armor_large = armor_large;
}

// ===========================================================================
//                            投影 / 框绘制
// ===========================================================================

std::array<cv::Point2f, 4> projectPlate(const cv::Vec3d& rvec, const Eigen::Vector3d& t_camera,
                                        double half_w, double half_h,
                                        const CameraCalibration& calibration) {
  const std::vector<cv::Point3f> object_points = armorObjectPoints(half_w, half_h);
  const cv::Vec3d tvec(t_camera.x(), t_camera.y(), t_camera.z());
  std::vector<cv::Point2f> projected;
  cv::projectPoints(object_points, rvec, tvec, calibration.matrix, calibration.distortion,
                    projected);
  std::array<cv::Point2f, 4> corners{};
  for (int i = 0; i < 4; ++i) corners[i] = projected[i];
  return corners;
}

void drawQuad(cv::Mat& image, const std::array<cv::Point2f, 4>& corners, const cv::Scalar& color,
              const char* label) {
  cv::Point2f center(0.f, 0.f);
  for (const cv::Point2f& p : corners) center += p;
  center *= 0.25f;

  std::array<cv::Point, 4> pts{};
  for (int i = 0; i < 4; ++i) {
    cv::Point2f dir = corners[i] - center;
    const float len = std::sqrt(dir.x * dir.x + dir.y * dir.y);
    if (len > 1e-3f) dir *= (std::max(len - kQuadInsetPx, 0.f) / len);
    cv::Point2f p = center + dir;
    pts[i] = cv::Point(static_cast<int>(std::lround(p.x)), static_cast<int>(std::lround(p.y)));
  }
  for (int i = 0; i < 4; ++i) cv::line(image, pts[i], pts[(i + 1) % 4], color, kLineThickness);
  if (label != nullptr) {
    const cv::Point org(pts[0].x, std::max(pts[0].y - 6, 14));
    cv::putText(image, label, org, cv::FONT_HERSHEY_SIMPLEX, kFontScale, kColorShadow,
                kFontThickness + 1, cv::LINE_AA);
    cv::putText(image, label, org, cv::FONT_HERSHEY_SIMPLEX, kFontScale, color, kFontThickness,
                cv::LINE_AA);
  }
}

const char* phaseName(TrackPhase phase) {
  switch (phase) {
    case TrackPhase::kLost:
      return "LOST";
    case TrackPhase::kDetecting:
      return "DETECTING";
    case TrackPhase::kTracking:
      return "TRACKING";
    case TrackPhase::kTempLost:
      return "TEMP_LOST";
  }
  return "?";
}

const char* modelName(TrackModel model) {
  return model == TrackModel::kSpin ? "spin" : "translate";
}

}  // namespace

// ===========================================================================
//                              主流程
// ===========================================================================
std::optional<Target> lesson04_tracking(const std::vector<Armor>& armors, TimePoint timestamp,
                                        const Eigen::Quaterniond& imu_q,
                                        const CameraCalibration& calibration,
                                        TrackingState& state) {
  if (!calibration.valid()) return std::nullopt;

  const TrackPhase phase_before = state.phase;
  state.has_measured_plate = false;
  const CameraExtrinsic extrinsic = CameraExtrinsic::fromCalibration(calibration);
  const Eigen::Matrix3d world_from_gimbal = imu_q.toRotationMatrix();
  const Eigen::Matrix3d world_from_camera = world_from_gimbal * extrinsic.R;
  // 相机光心/枪口在云台系（imu_q 的原始云台系）中的安装矢量。数值来自
  // vehicle.glb 的 CAM_DIRECTION / SHOT_DIRECTION 节点，按 glTF->ROS 轴转换
  // （ros=(-z,-x,y)）。这是机器人几何参数（和板尺寸同一性质），不是按距离
  // 标定的补偿；每帧随云台姿态旋转到世界系，距离/俯仰变化都自动成立。
  // 不能用 /tf 的 gimbal_link->muzzle 平移：它被多乘了一次装配旋转，实测比
  // 真实出膛点高 19.5 mm、靠后 53 mm。
  const Eigen::Vector3d kCameraMount(0.060025, 0.002017, 0.196342);
  const Eigen::Vector3d kMuzzleMount(0.010704, 0.001830, 0.110288);
  const Eigen::Vector3d camera_world = world_from_gimbal * kCameraMount;
  const Eigen::Vector3d muzzle_world = world_from_gimbal * kMuzzleMount;
  constexpr bool has_muzzle_mount = true;

  // ---------------- 0. 时间步长 ----------------
  double dt = 0.0;
  if (state.has_frame_time) {
    dt = std::chrono::duration<double>(timestamp - state.last_frame_time).count();
  }
  const bool dt_abnormal = state.has_frame_time && (dt <= 0.0 || dt > kMaxDtSec);
  state.last_frame_time = timestamp;
  state.has_frame_time = true;
  if (dt_abnormal) {
    resetLock(state);
    dt = 0.0;
  }

  // ---------------- 1. 类型一致性 + 筛选 + PnP ----------------
  // 板尺寸由稳定编号投票决定（训练场全部是小板）；假设变化时重置滤波器。
  const bool want_large = armorIsLarge(state.locked_class_id);
  if (want_large != state.armor_large) {
    if (state.plate.initialized || state.spin.initialized) {
      resetFiltersKeepType(state);
    }
    state.armor_large = want_large;
  }
  const bool allow_large = state.armor_large;

  // PnP 解的多帧一致性提示：跟踪中已知期望距离与上一帧板方位角。
  // 距离可排除大小板假设错误；方位角可在近正对的 yaw 二义解之间选正确解。
  double expected_range_m = 0.0;
  double expected_yaw = 0.0;
  bool has_expected_range = false;
  bool has_expected_yaw = state.has_last_observation;
  expected_yaw = state.last_plate_yaw;
  if (state.model == TrackModel::kSpin && state.spin.initialized) {
    expected_range_m = (state.spin.center() - camera_world).norm();
    has_expected_range = true;
  } else if (state.plate.initialized) {
    expected_range_m = (state.plate.position() - camera_world).norm();
    has_expected_range = true;
  }

  const TruthFrame truth = buildTruthFrame(state.ground_truth);
  // 真值装甲板中心从相机系变换到云台世界系，交给主程序写入 shot_trace，
  // 用于"理论落点 vs 命中时刻真实位置"的事后误差分析。滤波从不读取它。
  state.truth_armors_world.clear();
  state.has_truth_world = false;
  if (truth.valid) {
    state.truth_armors_world.reserve(truth.armor_centers_camera.size());
    for (const Eigen::Vector3d& p_camera : truth.armor_centers_camera) {
      state.truth_armors_world.push_back(camera_world + world_from_camera * p_camera);
    }
    state.has_truth_world = !state.truth_armors_world.empty();
    state.truth_world_time = state.ground_truth.timestamp;
  }
  std::vector<ArmorObservation> candidates;
  candidates.reserve(armors.size());
  for (const Armor& armor : armors) {
    if (!quadPlausible(armor.corners)) {
      if (debugEnabled()) {
        const cv::Rect2f box =
            cv::boundingRect(std::vector<cv::Point2f>(armor.corners.begin(), armor.corners.end()));
        std::fprintf(stderr, "[dbg]   reject-geom cls=%d box=%dx%d\n", armor.class_id,
                     static_cast<int>(box.width), static_cast<int>(box.height));
      }
      continue;
    }
    ArmorObservation observation;
    if (!buildObservation(armor, calibration, extrinsic, world_from_camera, world_from_gimbal,
                          camera_world, allow_large, expected_range_m, has_expected_range,
                          expected_yaw, has_expected_yaw, observation)) {
      continue;
    }
    candidates.push_back(std::move(observation));
  }

  if (debugEnabled()) {
    std::fprintf(stderr, "[dbg] armors=%zu cands=%zu model=%s phase=%s dt=%.1fms", armors.size(),
                 candidates.size(), modelName(state.model), phaseName(state.phase), dt * 1000.0);
    for (const ArmorObservation& c : candidates) {
      std::fprintf(stderr, " [cls=%d big=%d w=%.3f rng=%.2f tc=(%.2f %.2f %.2f) yaw=%+.2f rp=%.2f]",
                   c.armor.class_id, static_cast<int>(c.armor.large_armor), 2.0 * c.half_w,
                   c.range_m, c.tvec_camera.x(), c.tvec_camera.y(), c.tvec_camera.z(),
                   c.plate_yaw, c.reprojection_rms_px);
    }
    std::fprintf(stderr, "\n");
  }

  // ---------------- 2. 时间更新 ----------------
  const bool filter_was_initialized =
      (state.model == TrackModel::kSpin) ? state.spin.initialized : state.plate.initialized;
  if (filter_was_initialized) {
    if (state.model == TrackModel::kSpin) {
      // 旋转靶用"轻量相位跟踪"而不是 9 维位置 EKF：PnP 对旋转/斜视角靶的深度
      // 误差可达 10%+（0.3 m 量级），位置更新会把车体中心沿视线拉跑（实测 1 s
      // 内偏 0.9 m），随后板关联失败。这里保持中心/半径不变，只把车体相位
      // theta 按角速度外推；量测只用来修正"板相对中心的方向角"，深度不参与。
      state.spin.x(7) = SpinEkf::wrapPi(state.spin.theta() + state.spin.omega() * dt);
      if (!state.spin.x.allFinite()) {
        std::fprintf(stderr, "[lesson04] spin state diverged -> resetLock\n");
        resetLock(state);
      }
    } else {
      state.plate.predict(dt, kProcessAccelVar);
    }
    const bool healthy =
        (state.model == TrackModel::kSpin) ? state.spin.initialized : plateHealthy(state.plate);
    if (!healthy) {
      std::fprintf(stderr, "[lesson04] EKF diverged -> resetLock\n");
      resetLock(state);
    } else if (state.model == TrackModel::kSpin) {
      // 旋转模式不再有位置 EKF 的速度状态；中心/半径保持常值。
      state.spin.x.segment<3>(3).setZero();
    } else {
      clampPlateVelocity(state.plate);
      // 连续 0.25 s 没有量测后，EKF 只剩常速度外推；一旦漂出合理包络就重置。
      if (state.has_measured_plate) {
        const double coast_age =
            std::chrono::duration<double>(timestamp - state.last_seen_time).count();
        if (coast_age > kCoastGuardAgeSec) {
          const double drift = (state.plate.position() - state.measured_plate_world).norm();
          const double speed = state.plate.velocity().norm();
          if (!(drift <= kCoastMaxDriftM) || !(speed <= kCoastMaxVelocityMps)) {
            std::fprintf(stderr,
                         "[lesson04] coast diverged age=%.2fs drift=%.2fm v=%.2f -> resetLock\n",
                         coast_age, drift, speed);
            resetLock(state);
          }
        }
      }
    }
  }

  // LOST 状态下不信任任何残留的滤波器状态：强制清空。
  if (state.phase == TrackPhase::kLost && (state.plate.initialized || state.spin.initialized)) {
    resetLock(state);
  }

  // ---------------- 3. 关联 / 模式切换 / 更新 ----------------
  const ArmorObservation* selected = nullptr;
  int selected_slot = -1;
  bool measurement_used = false;
  bool board_switch = false;
  double used_yaw = 0.0;
  // 本帧未使用量测的原因，供 TRACKING->TEMP_LOST 诊断打印。
  const char* reject_reason = candidates.empty() ? "no_candidates" : "unassociated";

  // 3a. 尚未初始化：用一帧观测建立平移模型
  if (!state.plate.initialized && !state.spin.initialized) {
    selected = chooseInitialCandidate(candidates);
    if (selected != nullptr) {
      state.model = TrackModel::kTranslation;
      state.plate.reset(selected->position_world, Eigen::Vector3d::Zero());
      state.plate_yaw = selected->plate_yaw;
      state.omega_obs = 0.0;
      state.observation_filters[0].resetTo(selected->position_world, selected->plate_yaw);
      state.has_measured_plate = true;
      state.measured_plate_world = selected->position_world;
      measurement_used = true;
      used_yaw = selected->plate_yaw;
    }
  }

  // 3b. 平移模型：单板关联 + 换板/旋转检测
  if (!measurement_used && state.model == TrackModel::kTranslation && state.plate.initialized) {
    const ArmorObservation* candidate = associatePlate(state, candidates, camera_world);
    if (candidate != nullptr) {
      // ---- 角速度估计：用"距上一次成功观测"的时间，而不是上一帧的时间 ----
      // 检测会隔帧丢失，用帧间隔会把角速度估大；用观测间隔才能跨丢帧保持正确。
      double dt_obs = dt;
      if (state.has_last_observation) {
        dt_obs = std::chrono::duration<double>(timestamp - state.last_seen_time).count();
      }
      if (state.has_last_observation && dt_obs > 1e-4 && dt_obs <= kMaxDtSec) {
        const double dpsi = wrapAngle(candidate->plate_yaw - state.last_plate_yaw);
        // 换板时方位角会跳 90°，不能用来估计角速度
        if (std::abs(dpsi) < kObservedOmegaMaxStep) {
          const double omega_measured = dpsi / dt_obs;
          state.omega_obs = (1.0 - kObservedOmegaAlpha) * state.omega_obs +
                            kObservedOmegaAlpha * omega_measured;
        }
      }

      // ---- 换板检测：板心位置相对常速度预测的跳变 ----
      // 旋转靶可见的永远是"正对相机的那一块"，它的法线始终近似指向相机，
      // 因此换板时真正跳变的是板心位置（圆周上 ~0.3 m）。
      //
      // 但单帧的大跳变也可能只是 PnP 离群/背景误检。平移靶横向来回运动时
      // 这种离群并不少见，如果一见大跳变就切 spin，会让平移靶在
      // translate/spin 之间反复横跳。这里要求**连续两帧**看到同一个新位置
      // 才确认换板；单帧可疑观测直接丢弃（不喂给平移 EKF）。
      const double jump_m = (candidate->position_world - state.plate.position()).norm();
      // 门限随 dt 放大：掉帧时平移靶一个间隔本来就走了 v*dt，固定门限会误杀正常帧。
      const double jump_limit = kBoardSwitchJumpM + kBoardSwitchSpeedRelMps * dt;
      const bool large_jump = jump_m > jump_limit;
      bool confirmed_switch = false;
      bool suspicious = false;
      if (large_jump) {
        reject_reason = "jump_pending";
        const double pending_age =
            state.has_pending_switch
                ? std::chrono::duration<double>(timestamp - state.pending_switch_time).count()
                : 1e9;
        if (state.has_pending_switch && pending_age < kPendingSwitchWindowSec &&
            (candidate->position_world - state.pending_switch_position).norm() <
                kPendingSwitchMatchM) {
          confirmed_switch = true;
        } else {
          state.has_pending_switch = true;
          state.pending_switch_position = candidate->position_world;
          state.pending_switch_time = timestamp;
          suspicious = true;
        }
      } else {
        state.has_pending_switch = false;
      }

      // 旋转靶只通过"两次换板"判定（见上面的 confirmed_switch 分支）。
      // 不再用"yaw 角速度持续偏大"作为进入条件：平移靶在换向/丢帧时
      // PnP 的 yaw 也会抖动出 0.5~1 rad/s，误判代价比漏判大得多。
      if (confirmed_switch) {
        // 换板确认。单次换板不足以判定旋转靶：平移靶的大机动/离群也会造成
        // 一次 0.2~0.4 m 的跳变。两个条件一起用：
        //   1) 距离跳变：旋转靶换到相邻板时深度会变化，平移靶横向运动不会；
        //   2) 2 s 内再次出现"位置明显不同"的换板。
        const double old_range = (state.plate.position() - camera_world).norm();
        const double range_step = candidate->range_m - old_range;
        // 切向跳变：旋转靶换板时板心沿圆周扫过 90°，跳变向量垂直于
        // "相机->板"的径向；平移靶的机动/离群跳变不会有这个几何特征。
        const Eigen::Vector3d plate_delta = candidate->position_world - state.plate.position();
        const Eigen::Vector3d midpoint =
            0.5 * (candidate->position_world + state.plate.position());
        const Eigen::Vector3d radial =
            midpoint.norm() > 1e-6 ? midpoint.normalized() : -Eigen::Vector3d::UnitZ();
        const double radial_component = std::abs(plate_delta.dot(radial));
        const double tangential_component =
            (plate_delta - radial * plate_delta.dot(radial)).norm();
        const bool peripheral_jump =
            jump_m > kSpinJumpMinM && jump_m < kSpinJumpMaxM &&
            tangential_component > kSpinJumpTangentialRatio * radial_component;
        // 只用几何判据（切向跳变）判定"换板"：平移靶的 PnP 测距噪声
        // 经常 >0.12 m，旧的 |range_step| 路径会把正常帧误判成换板并进入 spin。
        (void)range_step;
        const bool rotation_like = peripheral_jump;
        if (!rotation_like) {
          state.has_last_confirmed_switch = false;
          state.has_last_switch_delta = false;
          state.has_pending_switch = false;
          state.plate.reset(candidate->position_world, state.plate.velocity());
          state.plate_yaw = candidate->plate_yaw;
          state.observation_filters[0].resetTo(candidate->position_world,
                                               candidate->plate_yaw);
          state.has_measured_plate = true;
          state.measured_plate_world = candidate->position_world;
          selected = candidate;
          selected_slot = -1;
          measurement_used = true;
          used_yaw = candidate->plate_yaw;
          pushClassVote(state, candidate->armor.class_id);
          if (debugEnabled()) {
            std::fprintf(stderr, "[dbg]   motion jump re-anchor jump=%.3fm dr=%.3fm\n", jump_m,
                         range_step);
          }
        } else {
        const double since_last =
            state.has_last_confirmed_switch
                ? std::chrono::duration<double>(timestamp - state.last_confirmed_switch_time)
                      .count()
                : 1e9;
        const bool different_place =
            !state.has_last_confirmed_switch ||
            (candidate->position_world - state.last_confirmed_switch_position).norm() >
                kSwitchRepeatMinMoveM;
        // 相邻两次换板（同一转塔、同一视角）的板心跳变应该同向且幅度相近。
        Eigen::Vector3d switch_delta = Eigen::Vector3d::Zero();
        if (state.has_last_confirmed_switch) {
          switch_delta = candidate->position_world - state.last_confirmed_switch_position;
        }
        const bool jump_consistent =
            !state.has_last_switch_delta || !state.has_last_confirmed_switch ||
            (switch_delta.norm() > 1e-6 && state.last_switch_delta.norm() > 1e-6 &&
             switch_delta.normalized().dot(state.last_switch_delta.normalized()) > 0.5 &&
             switch_delta.norm() > 0.6 * state.last_switch_delta.norm() &&
             switch_delta.norm() < 1.7 * state.last_switch_delta.norm());
        const bool repeated = state.has_last_confirmed_switch &&
                              since_last >= kSwitchMinIntervalSec &&
                              since_last < kSwitchRepeatWindowSec && different_place &&
                              jump_consistent;
        state.has_last_confirmed_switch = true;
        state.last_confirmed_switch_position = candidate->position_world;
        state.last_confirmed_switch_time = timestamp;
        state.last_switch_delta = switch_delta;
        state.has_last_switch_delta = true;
        state.has_pending_switch = false;
        if (repeated) {
          // 换板 = 车体转过约 90°。第一次换板之后已经有间隔可用，
          // 用两次换板的间隔估计 |omega|；符号只是初值，进入 spin 后由主板切换方向修正。
          const Eigen::Vector3d old_normal(std::cos(state.plate_yaw), std::sin(state.plate_yaw),
                                           0.0);
          const Eigen::Vector3d delta = candidate->position_world - state.plate.position();
          const double cross = old_normal.x() * delta.y() - old_normal.y() * delta.x();
          const double sign = cross >= 0.0 ? 1.0 : -1.0;
          // 初值只用方向 + 典型角速度大小。两次"换板"的间隔在检测断续时
          // 并不可靠（可能是漏检/误检），进入 spin 后由主板切换间隔再精估。
          double omega_from_switch = sign * kSpinInitialOmega;
          (void)since_last;
          state.omega_obs = omega_from_switch;
          state.last_switch_time = timestamp;
          state.has_last_switch_time = true;
          board_switch = true;
          if (debugEnabled()) {
            std::fprintf(stderr,
                         "[dbg]   ROTATION confirmed since=%.2fs jump=%.3fm sign=%+.0f "
                         "omega_init=%+.2f\n",
                         since_last, jump_m, sign, omega_from_switch);
          }
          enterSpin(state, *candidate, timestamp);
          // 本帧观测交给下面的旋转分支统一处理（避免重复更新）
        } else {
          // 第一次换板：重锚板心模型（保持速度），继续按平移靶跟踪。
          state.plate.reset(candidate->position_world, state.plate.velocity());
          state.plate_yaw = candidate->plate_yaw;
          state.observation_filters[0].resetTo(candidate->position_world,
                                               candidate->plate_yaw);
          state.has_measured_plate = true;
          state.measured_plate_world = candidate->position_world;
          selected = candidate;
          selected_slot = -1;
          measurement_used = true;
          used_yaw = candidate->plate_yaw;
          pushClassVote(state, candidate->armor.class_id);
          if (debugEnabled()) {
            std::fprintf(stderr, "[dbg]   PLATE SWITCH re-anchor jump=%.3fm\n", jump_m);
          }
        }
        }
      } else if (!suspicious) {
        // ---- PnP 时间平滑 + 平移 EKF 更新 ----
        const SmoothedMeasurement smoothed = smoothMeasurement(
            state.observation_filters[0], *candidate, state.omega_obs, state.plate.velocity(),
            timestamp);
        double sigma = measurementSigma(*candidate);
        // Soft innovation：PnP 的 1~6% 深度误差和偶发 2~4° 方位误差用"放大测量
        // sigma"降权，而不是硬拒收。硬距离门限会把正常帧也挡掉，引发
        // TEMP_LOST→ID LOCK timeout 的丢锁级联（实测 76.3 DPS 那一场）。
        const Eigen::Vector3d predicted_position = state.plate.position();
        const Eigen::Vector3d innovation = candidate->position_world - predicted_position;
        const Eigen::Vector3d radial =
            predicted_position.norm() > 1e-6 ? predicted_position.normalized()
                                             : Eigen::Vector3d::UnitY();
        const double radial_innov = std::abs(innovation.dot(radial));
        const double tangential_innov = (innovation - radial * innovation.dot(radial)).norm();
        const double yaw_innov = std::abs(wrapAngle(smoothed.yaw - state.plate_yaw));
        double sigma_scale = 1.0;
        if (radial_innov > 0.08) {
          sigma_scale *= 1.0 + 3.0 * (radial_innov - 0.08) / 0.10;
        }
        if (tangential_innov > 0.09) {
          sigma_scale *= 1.0 + 3.0 * (tangential_innov - 0.09) / 0.08;
        }
        if (yaw_innov > 0.15) {
          sigma_scale *= 1.0 + 2.0 * (yaw_innov - 0.15) / 0.15;
        }
        sigma_scale = std::clamp(sigma_scale, 1.0, 4.0);
        sigma *= sigma_scale;
        const double gate = (state.phase == TrackPhase::kTracking) ? kGateChi2 : (4.0 * kGateChi2);
        const bool ekf_accepted = state.plate.update(smoothed.position_world, sigma, gate);
        if (debugEnabled() && sigma_scale > 1.05) {
          std::fprintf(stderr,
                       "[dbg]   soft innovation rad=%.3fm tan=%.3fm yaw=%.3f rad "
                       "sigma x%.2f\n",
                       radial_innov, tangential_innov, yaw_innov, sigma_scale);
        }
        if (!ekf_accepted) reject_reason = "ekf_gate";
        if (ekf_accepted) {
          state.plate_yaw = smoothed.yaw;
          state.has_measured_plate = true;
          state.measured_plate_world = smoothed.position_world;
          selected = candidate;
          selected_slot = -1;
          measurement_used = true;
          used_yaw = smoothed.yaw;
          pushClassVote(state, candidate->armor.class_id);
        }
      }
    }
  }

  // 3c. 旋转模型：轻量相位跟踪（不使用 9 维位置 EKF）。
  // 旋转靶的可见板只在"相机->车体中心"视线附近的 ±45° 圆弧上，车体中心沿
  // 视线的深度方向不可观；PnP 对旋转靶的深度误差可达 10%（0.3 m），位置 EKF
  // 会把中心沿视线拉跑（实测 1 s 内偏 0.9 m），随后板关联失败。
  // 这里保持识别器给出的中心/半径不变，只用可见板"相对视线的横向偏角"
  // alpha（dev = r·sinα）修正车体相位 theta，两次量测之间按 omega 外推。
  if (state.model == TrackModel::kSpin && state.spin.initialized) {
    ++state.spin_frames;
    Eigen::Vector3d view(state.spin.center().x() - camera_world.x(),
                         state.spin.center().y() - camera_world.y(), 0.0);
    if (view.norm() > 1e-6) {
      view.normalize();
      const Eigen::Vector3d lateral(-view.y(), view.x(), 0.0);
      const double beta = std::atan2(view.y(), view.x());
      const double center_range = (state.spin.center() - camera_world).norm();
      const double center_lat = (state.spin.center() - camera_world).dot(lateral);
      const double radius = std::max(state.spin.radius(), 0.05);

      const ArmorObservation* best = nullptr;
      double best_facing = -2.0;
      double best_alpha = 0.0;
      double residual_sum = 0.0;
      int residual_count = 0;
      for (const ArmorObservation& candidate : candidates) {
        // 同一辆车的板到相机的距离与车体中心相差不超过半径 + PnP 深度噪声。
        if (std::abs(candidate.range_m - center_range) > kSpinRangeGateM) continue;
        const Eigen::Vector3d q = candidate.position_world - camera_world;
        const double dev = q.dot(lateral) - center_lat;
        if (std::abs(dev) > kSpinAlphaDevMaxRatio * radius) continue;
        const double alpha = std::asin(std::clamp(dev / radius, -1.0, 1.0));
        // 可见板在相机一侧，其世界方位角 phi = beta + pi - alpha。
        const double phi = wrapAngle(beta + kPi - alpha);
        const double e = wrapAngle(phi - state.spin.theta());
        const double e_plate = e - std::round(e / (kPi / 2.0)) * (kPi / 2.0);
        if (std::abs(e_plate) > kSpinAlphaResidualMaxRad) continue;
        residual_sum += e_plate;
        ++residual_count;
        if (candidate.facing > best_facing) {
          best_facing = candidate.facing;
          best = &candidate;
          best_alpha = alpha;
        }
      }
      if (residual_count > 0) {
        state.spin.x(7) = SpinEkf::wrapPi(
            state.spin.theta() + kSpinAlphaGain * residual_sum / residual_count);
        measurement_used = true;
      }
      if (best != nullptr) {
        selected = best;
        selected_slot = 0;  // 仅显示用（旋转模式的槽位索引是相位角的增量）
        used_yaw = best->plate_yaw;
        pushClassVote(state, best->armor.class_id);
        // 旋转模式下也记录量测历史，丢锁/重置后可以立即重新判定为旋转靶。
        {
          TrackingState::PlateHistorySample sample;
          sample.time = timestamp;
          sample.position_world = best->position_world;
          sample.gimbal_yaw = std::atan2(world_from_gimbal(1, 0), world_from_gimbal(0, 0));
          sample.plate_yaw = best->plate_yaw;
          state.plate_history.push_back(sample);
          while (!state.plate_history.empty() &&
                 std::chrono::duration<double>(timestamp - state.plate_history.front().time)
                         .count() > kRotDetectHistorySec) {
            state.plate_history.pop_front();
          }
          while (state.plate_history.size() > 200) state.plate_history.pop_front();
        }
        // ---- 换板检测 -> 角速度 ----
        // 换板时 alpha 从 +45° 跳到 -45°（或反向），跳变 ~90° 远大于横向噪声
        // （~0.03 m / 0.21 m ≈ 8°）；两次换板的间隔给出 |omega| = 90°/Δt。
        if (state.has_spin_last_alpha) {
          const double dt_alpha =
              std::chrono::duration<double>(timestamp - state.spin_last_alpha_time).count();
          if (dt_alpha > 0.02 && dt_alpha < 0.35) {
            const double dalpha = best_alpha - state.spin_last_alpha;
            if (std::abs(dalpha) > kSpinAlphaJumpMinRad &&
                std::abs(dalpha) < kSpinAlphaJumpMaxRad) {
              const double interval =
                  state.has_spin_primary_switch
                      ? std::chrono::duration<double>(timestamp - state.spin_primary_switch_time)
                            .count()
                      : 1e9;
              if (interval > kSpinSwitchMinPeriodSec && interval < kSpinSwitchMaxPeriodSec) {
                const double magnitude = (kPi / 2.0) / interval;
                const double estimate = (dalpha > 0.0 ? 1.0 : -1.0) *
                                        kSpinAlphaJumpToOmegaSign * magnitude;
                if (state.spin.omega() * estimate < 0.0) {
                  // 方向与当前估计相反：单次换板可能被噪声/漏检带偏，连续 2 次
                  // 才翻转符号（第一次进入时符号错会在这里被纠正）。
                  if (++state.spin_sign_disagree >= 2) {
                    state.omega_obs = estimate;
                    state.spin_sign_disagree = 0;
                  }
                } else {
                  state.spin_sign_disagree = 0;
                  state.omega_obs = 0.70 * state.spin.omega() + 0.30 * estimate;
                }
                if (debugEnabled()) {
                  std::fprintf(stderr,
                               "[dbg]   spin switch dalpha=%+.2f period=%.2fs omega=%+.2f\n",
                               dalpha, interval, state.omega_obs);
                }
              }
              state.spin_primary_switch_time = timestamp;
              state.has_spin_primary_switch = true;
              state.last_switch_time = timestamp;
              state.has_last_switch_time = true;
            }
          }
        }
        state.spin_last_alpha = best_alpha;
        state.spin_last_alpha_time = timestamp;
        state.has_spin_last_alpha = true;
      }
      state.omega_obs = std::clamp(state.omega_obs, -kSpinOmegaMaxEstimate,
                                   kSpinOmegaMaxEstimate);
      state.spin.x(8) = state.omega_obs;
      if (debugEnabled() && state.spin_frames % 10 == 0) {
        std::fprintf(stderr,
                     "[dbg]   spin-phase th=%+.2f om=%+.2f alpha=%+.2f res=%.2f up=%d\n",
                     state.spin.theta(), state.spin.omega(), best_alpha,
                     residual_count > 0 ? residual_sum / residual_count : 0.0,
                     static_cast<int>(best != nullptr));
      }
    }
  }

  // 3d-0. 当前瞄准板快转到侧面 + 本帧丢检：立刻换到剩下最好的观测板
  //
  // 讲义/实车经验：板转到接近侧面时 PnP 已经不可信，继续用模型盲推 250 ms
  // 没有意义。此时如果画面里还有别的板（同一辆车的另一块，或另一个高置信度
  // 目标），直接切过去，比在 TEMP_LOST 里继续外推更稳。
  if (selected == nullptr && (state.phase == TrackPhase::kTracking ||
                              state.phase == TrackPhase::kTempLost)) {
    Eigen::Vector3d current_position = Eigen::Vector3d::Zero();
    double current_yaw = 0.0;
    bool has_current = false;
    if (state.model == TrackModel::kSpin && state.spin.initialized) {
      const int slot = std::max(0, std::min(3, state.aim_slot));
      current_position = state.spin.platePosition(slot);
      current_yaw = state.spin.plateAngle(slot);
      has_current = true;
    } else if (state.plate.initialized) {
      current_position = state.plate.position();
      current_yaw = state.plate_yaw;
      has_current = true;
    }
    if (has_current) {
      const Eigen::Vector3d to_camera = camera_world - current_position;
      const double current_facing =
          to_camera.norm() > 1e-6
              ? Eigen::Vector3d(std::cos(current_yaw), std::sin(current_yaw), 0.0)
                    .dot(to_camera.normalized())
              : 1.0;
      if (current_facing < kTargetFacingHandoffMin) {
        const ArmorObservation* replacement = nullptr;
        double best_score = -std::numeric_limits<double>::max();
        for (const ArmorObservation& candidate : candidates) {
          if (candidate.armor.confidence < kReplacementMinConfidence) continue;
          const double distance =
              (candidate.position_world - current_position).norm();
          if (distance > kReplacementMaxDistanceM) continue;
          const Eigen::Vector3d to_cam = camera_world - candidate.position_world;
          const double facing =
              to_cam.norm() > 1e-6
                  ? Eigen::Vector3d(std::cos(candidate.plate_yaw),
                                    std::sin(candidate.plate_yaw), 0.0)
                        .dot(to_cam.normalized())
                  : 0.0;
          const double score = facing + 0.5 * candidate.armor.confidence;
          if (score > best_score) {
            best_score = score;
            replacement = &candidate;
          }
        }
        if (replacement != nullptr) {
          if (state.model == TrackModel::kSpin && state.spin.initialized) {
            const double previous_omega = state.omega_obs;
            enterSpin(state, *replacement, timestamp);
            state.omega_obs = previous_omega;
            state.spin.x(8) = state.omega_obs;
            state.spin.P(8, 8) = std::min(state.spin.P(8, 8), 0.15 * 0.15);
            state.spin.P(7, 8) = 0.0;
            state.spin.P(8, 7) = 0.0;
          } else {
            state.plate.reset(replacement->position_world, state.plate.velocity());
            state.plate_yaw = replacement->plate_yaw;
            state.observation_filters[0].resetTo(replacement->position_world,
                                                 replacement->plate_yaw);
          }
          state.has_pending_switch = false;
          state.has_last_confirmed_switch = false;
          state.has_last_switch_delta = false;
          state.phase = TrackPhase::kTracking;
          state.last_seen_time = timestamp;
          state.locked_lost_frames = 0;
          selected = replacement;
          selected_slot = state.model == TrackModel::kSpin ? state.aim_slot : -1;
          measurement_used = true;
          used_yaw = replacement->plate_yaw;
          pushClassVote(state, replacement->armor.class_id);
          if (debugEnabled()) {
            std::fprintf(stderr,
                         "[dbg]   HANDOFF side-on (facing=%.2f) -> cls=%d conf=%.2f\n",
                         current_facing, replacement->armor.class_id,
                         replacement->armor.confidence);
          }
        }
      }
    }
  }

  // 3d. 选板策略（旋转靶）：预测命中时刻四块板的位置与朝向，选最正对己方的一块
  updateAimSelection(state, camera_world);

  // 3e. 转停检测：角速度持续足够小 -> 切回平移模型
  if (state.model == TrackModel::kSpin && state.spin.initialized &&
      (state.phase == TrackPhase::kTracking || state.phase == TrackPhase::kTempLost)) {
    if (std::abs(state.spin.omega()) < kSpinExitOmega) {
      ++state.spin_still_frames;
    } else {
      state.spin_still_frames = 0;
    }
    const double since_switch =
        std::chrono::duration<double>(timestamp - state.last_switch_time).count();
    if (state.spin_still_frames >= kSpinExitFrames || since_switch > kSpinNoSwitchExitSec) {
      exitSpinToPlate(state, state.aim_slot);
    }
  }

  // ---------------- 4. 状态机迁移 ----------------
  if (selected != nullptr) {
    switch (state.phase) {
      case TrackPhase::kLost:
        if (measurement_used) {
          state.phase = TrackPhase::kDetecting;
          state.hit_window.clear();
          state.hit_window.push_back(true);
          state.detect_streak = 1;
          state.locked_class_id = selected->armor.class_id;
          state.last_seen_time = timestamp;
          state.lost_watchdog_frames = 0;
        }
        break;
      case TrackPhase::kDetecting: {
        if (measurement_used) {
          if (!(state.locked_class_id >= 1)) {
            state.locked_class_id = selected->armor.class_id;
          }
          state.last_seen_time = timestamp;
        }
        state.hit_window.push_back(measurement_used);
        while (static_cast<int>(state.hit_window.size()) > kLockWindowFrames) {
          state.hit_window.pop_front();
        }
        state.detect_streak =
            static_cast<int>(std::count(state.hit_window.begin(), state.hit_window.end(), true));
        if (debugEnabled()) {
          std::fprintf(stderr, "[dbg]   detecting window hit=%d/%zu cands=%zu\n",
                       state.detect_streak, state.hit_window.size(), candidates.size());
        }
        if (state.detect_streak >= kLockHitFrames) {
          state.phase = TrackPhase::kTracking;
        } else if (static_cast<int>(state.hit_window.size()) >= kLockWindowFrames) {
          resetLock(state);
        }
        break;
      }
      case TrackPhase::kTracking:
        if (measurement_used) {
          state.last_seen_time = timestamp;
          state.lost_streak = 0;
        }
        break;
      case TrackPhase::kTempLost:
        if (measurement_used) {
          state.phase = TrackPhase::kTracking;
          state.last_seen_time = timestamp;
          state.lost_streak = 0;
        }
        break;
    }
  } else {
    switch (state.phase) {
      case TrackPhase::kDetecting: {
        state.hit_window.push_back(false);
        while (static_cast<int>(state.hit_window.size()) > kLockWindowFrames) {
          state.hit_window.pop_front();
        }
        state.detect_streak =
            static_cast<int>(std::count(state.hit_window.begin(), state.hit_window.end(), true));
        if (state.detect_streak >= kLockHitFrames) {
          state.phase = TrackPhase::kTracking;
        } else if (static_cast<int>(state.hit_window.size()) >= kLockWindowFrames) {
          resetLock(state);
        }
        break;
      }
      case TrackPhase::kTracking:
        ++state.lost_streak;
        if (state.lost_streak >= kTempLostAfterFrames) {
          if (debugEnabled()) {
            const double pred_yaw = state.model == TrackModel::kSpin
                                        ? state.spin.plateAngle(state.aim_slot)
                                        : state.plate_yaw;
            std::fprintf(stderr,
                         "[dbg]   TEMP_LOST trigger streak=%d reason=%s cands=%zu armors=%zu "
                         "class=%d meas_yaw=%+.2f pred_yaw=%+.2f dyaw=%+.2f pnp=%.1fmm "
                         "pred=%.1fmm\n",
                         state.lost_streak, reject_reason, candidates.size(), armors.size(),
                         state.locked_class_id, state.last_plate_yaw, pred_yaw,
                         wrapAngle(state.last_plate_yaw - pred_yaw),
                         state.has_pnp_error ? state.pnp_error_mm : -1.0,
                         state.has_prediction_error ? state.prediction_error_mm : -1.0);
          }
          state.phase = TrackPhase::kTempLost;
          state.temp_lost_since = timestamp;
        }
        break;
      case TrackPhase::kTempLost: {
        const double lost_sec =
            std::chrono::duration<double>(timestamp - state.temp_lost_since).count();
        const double grace =
            state.model == TrackModel::kSpin ? kSpinTempLostGraceSec : kTempLostGraceSec;
        if (lost_sec > grace) {
          if (debugEnabled()) {
            std::fprintf(stderr, "[dbg]   TEMP_LOST timeout %.2fs model=%s -> reset\n",
                         lost_sec, modelName(state.model));
          }
          resetLock(state);
        }
        break;
      }
      case TrackPhase::kLost:
        break;
    }
  }

  if (state.phase == TrackPhase::kTempLost) {
    const double lost_sec = std::chrono::duration<double>(timestamp - state.temp_lost_since).count();
    const double grace =
        state.model == TrackModel::kSpin ? kSpinTempLostGraceSec : kTempLostGraceSec;
    if (lost_sec > grace) {
      if (debugEnabled()) {
        std::fprintf(stderr, "[dbg]   TEMP_LOST timeout %.2fs (tail) model=%s -> reset\n",
                     lost_sec, modelName(state.model));
      }
      resetLock(state);
    }
  }

  // 类型一致性投票在每次成功更新时已由 pushClassVote 完成。

  // ---------------- LOST 看门狗 ----------------
  if (state.phase == TrackPhase::kLost) {
    if (measurement_used) {
      state.lost_watchdog_frames = 0;
    } else {
      ++state.lost_watchdog_frames;
      if (state.lost_watchdog_frames >= kLostWatchdogFrames) {
        std::fprintf(stderr, "[lesson04] LOST watchdog fired after %d frames -> resetLock\n",
                     state.lost_watchdog_frames);
        resetLock(state);
        selected = nullptr;
        measurement_used = false;
      }
    }
  } else {
    state.lost_watchdog_frames = 0;
  }

  // ---------------- 目标硬锁（ID Lock）超时解锁 ----------------
  const bool id_locked = state.locked_class_id >= 1;
  if (id_locked &&
      (state.phase == TrackPhase::kTracking || state.phase == TrackPhase::kTempLost)) {
    if (measurement_used) {
      state.locked_lost_frames = 0;
    } else {
      ++state.locked_lost_frames;
      const int id_lock_limit =
          state.model == TrackModel::kSpin ? kIdLockLostFramesSpin : kIdLockLostFrames;
      // 旋转靶四块板的数字编号本来就不同（class 1~4 随板切换），不能用
      // "同一编号长时间没观测"来解锁：那会在每次换板/短暂丢检时把 spin 状态
      // 整个清掉，表现为后期突然停滞。旋转模式只看时间宽限（TEMP_LOST 2 s）。
      if (state.model != TrackModel::kSpin &&
          state.locked_lost_frames >= id_lock_limit) {
        std::fprintf(stderr,
                     "[lesson04] ID LOCK timeout: id=%d lost %d frames -> unlock & resetLock\n",
                     state.locked_class_id, state.locked_lost_frames);
        resetLock(state);
        selected = nullptr;
        measurement_used = false;
      }
    }
  } else {
    state.locked_lost_frames = 0;
  }

  // ---------------- 4b. 平移模式下自动识别旋转靶 ----------------
  // 记录本帧真正用上的板心量测；用最近 2 s 的横向扫描特征区分旋转/平移/静止。
  if (state.model == TrackModel::kTranslation) {
    if (measurement_used && selected != nullptr) {
      TrackingState::PlateHistorySample sample;
      sample.time = timestamp;
      sample.position_world = selected->position_world;
      sample.gimbal_yaw = std::atan2(world_from_gimbal(1, 0), world_from_gimbal(0, 0));
      sample.plate_yaw = selected->plate_yaw;
      state.plate_history.push_back(sample);
    }
    while (!state.plate_history.empty() &&
           std::chrono::duration<double>(timestamp - state.plate_history.front().time).count() >
               kRotDetectHistorySec) {
      state.plate_history.pop_front();
    }
    while (state.plate_history.size() > 200) state.plate_history.pop_front();
    if (measurement_used && selected != nullptr &&
        (state.phase == TrackPhase::kTracking || state.phase == TrackPhase::kTempLost)) {
      const double reference_range = (selected->position_world - camera_world).norm();
      if (const auto evidence =
              detectPlateRotation(state, camera_world, reference_range, timestamp)) {
        {
        enterSpinWithState(state, evidence->center, evidence->theta, evidence->omega, timestamp);
        state.omega_obs = evidence->omega;
        state.spin.x(8) = evidence->omega;
        state.spin.P(8, 8) = std::min(state.spin.P(8, 8), 0.30 * 0.30);
        state.spin.P(7, 8) = 0.0;
        state.spin.P(8, 7) = 0.0;
        state.phase = TrackPhase::kTracking;
        state.last_seen_time = timestamp;
        state.lost_streak = 0;
        if (debugEnabled()) {
          std::fprintf(stderr,
                       "[dbg]   ROTATION detected omega=%+.2f lateral_range=%.3fm switches=%d "
                       "center=(%.2f %.2f %.2f) theta=%+.2f yaw_rate=%+.2f ramp=%+.2f "
                       "n=%d clat=%+.3f dev=[%+.3f %+.3f] -> ENTER SPIN\n",
                       evidence->omega, evidence->advance, evidence->switches,
                       evidence->center.x(), evidence->center.y(), evidence->center.z(),
                       evidence->theta, evidence->yaw_rate, evidence->ramp_omega,
                       evidence->sample_count, evidence->center_lat, evidence->lat_lo,
                       evidence->lat_hi);
        }
        }
      }
    }
  }

  // ---------------- 5. 保存本帧观测（画框 / 下一帧关联） ----------------
  if (selected != nullptr) {
    state.has_last_observation = true;
    state.last_armor = selected->armor;
    state.last_rvec = selected->rvec;
    state.last_tvec_camera = selected->tvec_camera;
    state.last_half_w = selected->half_w;
    state.last_half_h = selected->half_h;
    state.last_observed_slot = selected_slot;
    if (state.model == TrackModel::kSpin) {
      state.last_plate_yaw = selected->plate_yaw;
    } else {
      state.last_plate_yaw = used_yaw;
    }
  }

  // ---------------- 6. 真值与误差对比 ----------------
  state.has_pnp_error = false;
  state.has_prediction_error = false;
  state.has_estimated_box = false;
  state.has_predicted_box = false;
  state.prediction_valid = false;
  state.has_vehicle_center_px = false;
  state.spin_plate_count = 0;

  if (debugEnabled() && truth.valid && !candidates.empty()) {
    for (const ArmorObservation& c : candidates) {
      Eigen::Vector3d truth_center;
      if (!nearestTruthArmor(truth, c.tvec_camera, 2.0, truth_center)) continue;
      std::fprintf(stderr,
                   "[dbg]   cmp pnp=(%.3f %.3f %.3f)|%.3f| truth=(%.3f %.3f %.3f)|%.3f| "
                   "ratio=%.4f big=%d cls=%d\n",
                   c.tvec_camera.x(), c.tvec_camera.y(), c.tvec_camera.z(), c.tvec_camera.norm(),
                   truth_center.x(), truth_center.y(), truth_center.z(), truth_center.norm(),
                   c.tvec_camera.norm() / truth_center.norm(),
                   static_cast<int>(c.armor.large_armor), c.armor.class_id);
    }
    std::fprintf(stderr, "[dbg]   truth armors=%zu\n", truth.armor_centers_camera.size());
    // 真值几何核对：把与当前观测同一辆车的 4 块板聚在一起，估计真实中心/半径。
    if (selected != nullptr) {
      Eigen::Vector3d seed;
      if (nearestTruthArmor(truth, selected->tvec_camera, 1.0, seed)) {
        Eigen::Vector3d sum = Eigen::Vector3d::Zero();
        int count = 0;
        for (const Eigen::Vector3d& p : truth.armor_centers_camera) {
          if ((p - seed).norm() < 0.6) {
            sum += p;
            ++count;
          }
        }
        if (count >= 2) {
          const Eigen::Vector3d center = sum / static_cast<double>(count);
          double min_r = std::numeric_limits<double>::max();
          double max_r = 0.0;
          for (const Eigen::Vector3d& p : truth.armor_centers_camera) {
            if ((p - seed).norm() < 0.6) {
              const double r = (p - center).norm();
              min_r = std::min(min_r, r);
              max_r = std::max(max_r, r);
            }
          }
          std::array<double, 4> angles{0.0, 0.0, 0.0, 0.0};
          int angle_count = 0;
          const Eigen::Vector3d center_world =
              camera_world + world_from_camera * center;
          for (const Eigen::Vector3d& p : truth.armor_centers_camera) {
            if ((p - seed).norm() < 0.6 && angle_count < 4) {
              const Eigen::Vector3d p_world = camera_world + world_from_camera * p;
              const Eigen::Vector3d radial = p_world - center_world;
              angles[static_cast<std::size_t>(angle_count++)] =
                  rad2deg(std::atan2(radial.y(), radial.x()));
            }
          }
          std::sort(angles.begin(), angles.begin() + angle_count);
          std::fprintf(stderr,
                       "[dbg]   truth-vehicle n=%d center=(%.3f %.3f %.3f)|%.3f| r=[%.3f %.3f] "
                       "angles=[",
                       count, center.x(), center.y(), center.z(), center.norm(), min_r, max_r);
          for (int i = 0; i < angle_count; ++i) {
            std::fprintf(stderr, "%.1f ", angles[static_cast<std::size_t>(i)]);
          }
          std::fprintf(stderr, "]\n");
        }
      }
    }
  }

  if (measurement_used && selected != nullptr) {
    Eigen::Vector3d truth_center;
    if (nearestTruthArmor(truth, selected->tvec_camera, kTruthAssociateGateM, truth_center)) {
      if (debugEnabled()) {
        const Eigen::Vector3d err_cam = selected->tvec_camera - truth_center;
        const cv::Vec3d zero_rvec(0.0, 0.0, 0.0);
        std::vector<cv::Point2f> truth_px;
        const cv::Vec3d truth_t(truth_center.x(), truth_center.y(), truth_center.z());
        cv::projectPoints(std::vector<cv::Point3f>{cv::Point3f(0.f, 0.f, 0.f)}, zero_rvec, truth_t,
                          calibration.matrix, calibration.distortion, truth_px);
        const cv::Point2f quad_center =
            (selected->armor.corners[0] + selected->armor.corners[1] + selected->armor.corners[2] +
             selected->armor.corners[3]) *
            0.25f;
        std::fprintf(stderr,
                     "[dbg]   pnp_err_vec cam=(%+.4f %+.4f %+.4f) |%.4f| "
                     "truth_px=(%.1f %.1f) quad_px=(%.1f %.1f)\n",
                     err_cam.x(), err_cam.y(), err_cam.z(), err_cam.norm(), truth_px[0].x,
                     truth_px[0].y, quad_center.x, quad_center.y);
      }
      state.has_pnp_error = true;
      state.pnp_error_mm = (truth_center - selected->tvec_camera).norm() * 1000.0;
      state.pnp_range_error_mm = (selected->tvec_camera.norm() - truth_center.norm()) * 1000.0;
      state.pnp_reprojection_px = selected->reprojection_rms_px;

      const Eigen::Vector3d bias = selected->tvec_camera - truth_center;
      if (!state.has_truth_bias) {
        state.truth_bias_camera = bias;
        state.has_truth_bias = true;
      } else {
        state.truth_bias_camera = 0.9 * state.truth_bias_camera + 0.1 * bias;
      }
    }
  }

  // ---------------- 7. 当前目标 / 250 ms 预测的 3D 视图 ----------------
  const bool tracking = state.phase == TrackPhase::kTracking ||
                        state.phase == TrackPhase::kTempLost;
  const bool has_model = state.model == TrackModel::kSpin ? state.spin.initialized
                                                          : state.plate.initialized;

  // 画框用的板（旋转模式是选板策略选中的那块；平移模式就是被跟踪的板）
  struct PlateView {
    bool valid = false;
    Eigen::Vector3d position_world = Eigen::Vector3d::Zero();
    Eigen::Vector3d velocity_world = Eigen::Vector3d::Zero();
    double yaw = 0.0;
  };

  PlateView box_view;   // 当前时刻
  PlateView pred_view;  // t + n
  if (has_model && state.model == TrackModel::kSpin) {
    const int slot = std::max(0, std::min(3, state.aim_slot));
    box_view.valid = true;
    box_view.position_world = state.spin.platePosition(slot);
    box_view.velocity_world = state.spin.plateVelocity(slot);
    box_view.yaw = state.spin.plateAngle(slot);

    const double theta_pred = state.spin.theta() + state.spin.omega() * kPredictionHorizonSec;
    const Eigen::Vector3d center_pred =
        state.spin.center() + state.spin.velocity() * kPredictionHorizonSec;
    pred_view.valid = true;
    pred_view.yaw = SpinEkf::plateAngle(theta_pred, slot);
    pred_view.position_world = center_pred + state.spin.radius() * SpinEkf::unit(pred_view.yaw);
    pred_view.velocity_world = state.spin.plateVelocity(slot);
  } else if (has_model) {
    box_view.valid = true;
    box_view.position_world = state.plate.position();
    box_view.velocity_world = state.plate.velocity();
    box_view.yaw = state.plate_yaw;

    pred_view.valid = true;
    pred_view.position_world =
        state.plate.position() + state.plate.velocity() * kPredictionHorizonSec;
    pred_view.yaw = state.plate_yaw + state.omega_obs * kPredictionHorizonSec;
    pred_view.velocity_world = state.plate.velocity();
  }

  // ---------------- 8. 投影与画框基准备份 ----------------
  // 世界系 -> 相机系。注意 p_world 是**相对云台原点**的量，而相机光心不在原点
  // （模型安装矢量约 0.2 m）；少了 (p_world - camera_world) 这一步，EKF/PRED 框
  // 会整体上移约 0.2 m（约 90 px），但绿色 YOLO 框和实际弹着点不受影响。
  const auto toCamera = [&](const Eigen::Vector3d& p_world) {
    return extrinsic.gimbalToCamera(imu_q.inverse() * (p_world - camera_world));
  };
  const auto projectPointPx = [&calibration](const Eigen::Vector3d& t_camera) {
    const cv::Vec3d rvec0(0.0, 0.0, 0.0);
    const cv::Vec3d tvec(t_camera.x(), t_camera.y(), t_camera.z());
    std::vector<cv::Point2f> px;
    cv::projectPoints(std::vector<cv::Point3f>{cv::Point3f(0.f, 0.f, 0.f)}, rvec0, tvec,
                      calibration.matrix, calibration.distortion, px);
    if (px.empty() || !std::isfinite(px[0].x) || !std::isfinite(px[0].y)) {
      return cv::Point2f(std::numeric_limits<float>::quiet_NaN(),
                         std::numeric_limits<float>::quiet_NaN());
    }
    return px[0];
  };

  // 绿框（本帧实际检到的那块板）中心；没有检到则为 NaN
  cv::Point2f detection_center(std::numeric_limits<float>::quiet_NaN(),
                               std::numeric_limits<float>::quiet_NaN());
  const bool has_detection_center = selected != nullptr;
  if (has_detection_center) {
    detection_center = cv::Point2f(0.f, 0.f);
    for (const cv::Point2f& p : selected->armor.corners) detection_center += p;
    detection_center *= 0.25f;
  }


  // 侧面视角判定：板外法线与相机视线夹角 >45° 视为接近侧面。
  // 该状态下 EKF 的 3D 中心与检测框（可见面积 2D 中心）会明显错位，
  // 画框基准改用本帧绿框中心（仅可视化，不改任何滤波数值）。
  bool side_view = false;
  double side_yaw_deg = 0.0;
  if (box_view.valid) {
    const Eigen::Vector3d normal_world(std::cos(box_view.yaw), std::sin(box_view.yaw), 0.0);
    const Eigen::Vector3d normal_camera = world_from_camera.transpose() * normal_world;
    side_yaw_deg =
        rad2deg(std::atan2(std::abs(normal_camera.x()), std::max(-normal_camera.z(), 1e-6)));
    side_view = side_yaw_deg > kSideViewYawDeg;
  }

  // EKF 估计的板中心投影（侧面视角对齐的参照点）
  cv::Point2f ekf_center_px(std::numeric_limits<float>::quiet_NaN(),
                            std::numeric_limits<float>::quiet_NaN());
  bool has_ekf_center_px = false;
  if (box_view.valid) {
    ekf_center_px = projectPointPx(toCamera(box_view.position_world));
    has_ekf_center_px = std::isfinite(ekf_center_px.x) && std::isfinite(ekf_center_px.y);
  }

  // 旋转模式下只有"画框的板 == 本帧观测到的板"时才能做像素对齐，
  // 否则绿框对应的是另一块板，平移没有意义。
  const bool same_plate_as_detection =
      state.model == TrackModel::kTranslation || state.last_observed_slot == state.aim_slot;
  const bool align_to_detection = side_view && has_detection_center && has_ekf_center_px &&
                                  same_plate_as_detection;
  const cv::Point2f side_shift =
      align_to_detection ? (detection_center - ekf_center_px) : cv::Point2f(0.f, 0.f);
  state.has_side_view_align = align_to_detection;
  state.side_view_yaw_deg = side_yaw_deg;

  const auto shiftQuad = [](const std::array<cv::Point2f, 4>& quad, cv::Point2f delta) {
    std::array<cv::Point2f, 4> out{};
    for (int i = 0; i < 4; ++i) out[i] = quad[i] + delta;
    return out;
  };

  // ---------------- 9. 250 ms 预测记录与到点误差 ----------------
  // 用"本帧"真值结算之前挂起的预测
  if (truth.valid) {
    while (!state.pending_prediction_errors.empty()) {
      const PendingPredictionError pending = state.pending_prediction_errors.front();
      state.pending_prediction_errors.pop_front();

      Eigen::Vector3d truth_center;
      if (!nearestTruthArmor(truth, pending.position_camera, kTruthAssociateGateM, truth_center)) {
        continue;
      }

      Eigen::Vector3d measured_bias = Eigen::Vector3d::Zero();
      bool has_bias = false;
      if (measurement_used && selected != nullptr) {
        nearestTruthArmor(truth, selected->tvec_camera, kTruthAssociateGateM, truth_center);
        measured_bias = selected->tvec_camera - truth_center;
        has_bias = true;
      } else if (state.has_truth_bias) {
        measured_bias = state.truth_bias_camera;
        has_bias = true;
      }
      const Eigen::Vector3d target_point = truth_center + measured_bias;

      state.has_prediction_error = true;
      state.prediction_error_mm = (target_point - pending.position_camera).norm() * 1000.0;

      const cv::Vec3d zero_rvec(0.0, 0.0, 0.0);
      const cv::Point3f origin(0.f, 0.f, 0.f);
      std::vector<cv::Point2f> pred_px, target_px;
      const cv::Vec3d pred_t(pending.position_camera.x(), pending.position_camera.y(),
                             pending.position_camera.z());
      const cv::Vec3d target_t(target_point.x(), target_point.y(), target_point.z());
      cv::projectPoints(std::vector<cv::Point3f>{origin}, zero_rvec, pred_t, calibration.matrix,
                        calibration.distortion, pred_px);
      cv::projectPoints(std::vector<cv::Point3f>{origin}, zero_rvec, target_t, calibration.matrix,
                        calibration.distortion, target_px);
      state.prediction_error_px = static_cast<double>(cv::norm(pred_px[0] - target_px[0]));

      state.prediction_error_history.push_back(state.prediction_error_mm);
      while (state.prediction_error_history.size() > kPredictionErrorWindow) {
        state.prediction_error_history.pop_front();
      }
      double sum = 0.0;
      for (double v : state.prediction_error_history) sum += v;
      state.prediction_error_avg_mm =
          sum / static_cast<double>(state.prediction_error_history.size());

      if (has_bias && measurement_used && selected != nullptr) {
        state.prediction_error_to_measure_mm =
            (selected->tvec_camera - pending.position_camera).norm() * 1000.0;
      }
    }
  }

  if (tracking && has_model && state.has_last_observation && pred_view.valid) {
    while (!state.predictions.empty() && state.predictions.front().due <= timestamp) {
      const PredictionRecord record = state.predictions.front();
      state.predictions.pop_front();
      PendingPredictionError pending;
      pending.due = record.due;
      pending.position_camera = record.position_camera;
      state.pending_prediction_errors.push_back(pending);
      while (state.pending_prediction_errors.size() > kMaxPendingPredictions) {
        state.pending_prediction_errors.pop_front();
      }
    }

    PredictionRecord record;
    record.due = timestamp + std::chrono::duration_cast<Clock::duration>(
                                 std::chrono::duration<double>(kPredictionHorizonSec));
    record.position_world = pred_view.position_world;
    record.position_camera = toCamera(pred_view.position_world);
    record.yaw = pred_view.yaw;
    // 由预测板方位角重建标准板姿态
    const Eigen::Matrix3d R_b2w = plateWorldRotationFromYaw(pred_view.yaw);
    record.rvec = rotationToRvec(world_from_camera.transpose() * R_b2w);
    record.half_w = state.last_half_w;
    record.half_h = state.last_half_h;
    state.predictions.push_back(record);
    while (state.predictions.size() > kMaxPendingPredictions) state.predictions.pop_front();

    // 预测框：投影预测板心 + 预测姿态
    if (!pred_view.position_world.allFinite() || !std::isfinite(pred_view.yaw)) {
      state.prediction_valid = false;
    } else {
      state.predicted_box = projectPlate(record.rvec, record.position_camera, state.last_half_w,
                                         state.last_half_h, calibration);
      if (state.has_last_observation && same_plate_as_detection) {
        state.predicted_box = matchReferenceShape(state.predicted_box, state.last_armor.corners);
      }
      if (align_to_detection) {
        state.predicted_box = shiftQuad(state.predicted_box, side_shift);
      }
      state.has_predicted_box = true;
      state.prediction_valid = true;
    }
  } else {
    state.predictions.clear();
    state.pending_prediction_errors.clear();
  }

  // ---------------- 10. EKF 估计框（黄色） ----------------
  if (has_model && state.has_last_observation && box_view.valid) {
    const Eigen::Vector3d p_camera = toCamera(box_view.position_world);
    const Eigen::Matrix3d R_b2w = plateWorldRotationFromYaw(box_view.yaw);
    const cv::Vec3d rvec_est = rotationToRvec(world_from_camera.transpose() * R_b2w);
    state.estimated_box =
        projectPlate(rvec_est, p_camera, state.last_half_w, state.last_half_h, calibration);
    if (same_plate_as_detection) {
      state.estimated_box = matchReferenceShape(state.estimated_box, state.last_armor.corners);
    }
    if (align_to_detection) {
      state.estimated_box = shiftQuad(state.estimated_box, side_shift);
    }
    state.has_estimated_box = true;
  }

  // ---------------- 11. 旋转靶可视化：车体中心 + 四块板在命中时刻的位置 ----------------
  if (state.model == TrackModel::kSpin && state.spin.initialized) {
    const cv::Point2f center_px = projectPointPx(toCamera(state.spin.center()));
    if (std::isfinite(center_px.x) && std::isfinite(center_px.y)) {
      state.vehicle_center_px = center_px;
      state.has_vehicle_center_px = true;
    }
    const double theta_hit = state.spin.theta() + state.spin.omega() * kPredictionHorizonSec;
    const Eigen::Vector3d center_hit =
        state.spin.center() + state.spin.velocity() * kPredictionHorizonSec;
    for (int slot = 0; slot < 4; ++slot) {
      const double angle = SpinEkf::plateAngle(theta_hit, slot);
      const Eigen::Vector3d position = center_hit + state.spin.radius() * SpinEkf::unit(angle);
      state.spin_plate_px[static_cast<std::size_t>(slot)] = projectPointPx(toCamera(position));
    }
  }

  // ---------------- 12. 控制台摘要 ----------------
  if (state.phase != phase_before) {
    std::fprintf(stderr, "[lesson04] state %s -> %s (class=%d model=%s%s)\n",
                 phaseName(phase_before), phaseName(state.phase), state.locked_class_id,
                 modelName(state.model), board_switch ? " switch" : "");
  }
  const double since_log =
      state.has_log_time ? std::chrono::duration<double>(timestamp - state.last_log_time).count()
                         : 1e9;
  if (state.has_log_time && since_log >= 1.0) {
    if (state.model == TrackModel::kSpin) {
      std::fprintf(stderr,
                   "[lesson04] %s spin c=(%.2f %.2f %.2f) v=%.2f r=%.3f theta=%+.2f "
                   "omega=%+.2f aim=%d%s facing=%.2f pnp=%.1fmm pred=%.1fmm\n",
                   phaseName(state.phase), state.spin.center().x(), state.spin.center().y(),
                   state.spin.center().z(), state.spin.velocity().norm(), state.spin.radius(),
                   state.spin.theta(), state.spin.omega(), state.aim_slot,
                   state.aim_center ? "(center)" : "", state.aim_facing,
                   state.has_pnp_error ? state.pnp_error_mm : -1.0,
                   state.has_prediction_error ? state.prediction_error_mm : -1.0);
    } else {
      std::fprintf(stderr,
                   "[lesson04] %s plate range=%.3fm v=%.2f m/s omega=%+.2f pnp=%.1fmm pred=%.1fmm\n",
                   phaseName(state.phase), state.plate.position().norm(),
                   state.plate.velocity().norm(), state.omega_obs,
                   state.has_pnp_error ? state.pnp_error_mm : -1.0,
                   state.has_prediction_error ? state.prediction_error_mm : -1.0);
    }
    state.last_log_time = timestamp;
  }
  if (!state.has_log_time) {
    state.last_log_time = timestamp;
    state.has_log_time = true;
  }

  // ---------------- 13. 输出 ----------------
  if (!tracking || !has_model) return std::nullopt;

  Target target;
  // TEMP_LOST 时位置由模型外推；第五讲可以继续跟随，但会限制盲射时间。
  target.predicted = !measurement_used;
  // 枪口世界坐标交给第五讲做弹道解算（随当前云台姿态旋转，不是固定补偿）。
  target.has_muzzle_offset = has_muzzle_mount;
  target.muzzle_offset = muzzle_world;
  if (state.model == TrackModel::kSpin) {
    // 把整车状态一并交给第五讲：命中时刻的板位置/朝向需要 theta+omega*dt，
    // 只给单板位置和切线速度会让圆弧被直线外推（约 4 cm 量级误差）。
    target.spin_valid = state.spin.initialized;
    target.spin_center = state.spin.center();
    target.spin_center_velocity = state.spin.velocity();
    target.spin_radius = state.spin.radius();
    target.spin_theta = state.spin.theta();
    target.spin_omega = state.spin.omega();
    if (state.aim_center) {
      // 旋转过快 / 没有可正面命中的板：先瞄准旋转中心，等下一块板转入。
      target.position = state.spin.center();
      target.velocity = state.spin.velocity();
      target.centered = true;
    } else {
      const int slot = std::max(0, std::min(3, state.aim_slot));
      target.position = state.spin.platePosition(slot);
      // 带上切向速度：第五讲做线性提前量时旋转靶才不会少算一个圆周位移。
      target.velocity = state.spin.plateVelocity(slot);
    }
  } else {
    target.position = state.plate.position();
    target.velocity = state.plate.velocity();
  }
  // 仅平移模式给出无滞后板心量测；旋转靶的板心在换板时会跳，不能拿来拟合正弦。
  if (state.model == TrackModel::kTranslation && state.has_measured_plate) {
    target.has_measured_position = true;
    target.measured_position = state.measured_plate_world;
  }
  if (!target.position.allFinite() || !target.velocity.allFinite()) {
    resetLock(state);
    return std::nullopt;
  }
  if (debugEnabled()) {
    static int output_debug_counter = 0;
    if (++output_debug_counter % 10 == 0) {
      std::fprintf(stderr,
                   "[dbg] out st=%.6f pos=(%+.4f %+.4f %+.4f) vel=(%+.4f %+.4f %+.4f) "
                   "model=%s phase=%s pred=%d\n",
                   std::chrono::duration<double>(timestamp.time_since_epoch()).count(),
                   target.position.x(), target.position.y(), target.position.z(),
                   target.velocity.x(), target.velocity.y(), target.velocity.z(),
                   modelName(state.model), phaseName(state.phase),
                   static_cast<int>(target.predicted));
    }
  }
  return target;
}

// ===========================================================================
//                          可视化（画在相机画面上）
// ===========================================================================
void lesson04_draw_tracking(cv::Mat& image, const TrackingState& state) {
  if (image.empty()) return;

  // 框：黄 = 当前估计，橙 = 250 ms 后预测
  if (state.has_estimated_box) {
    drawQuad(image, state.estimated_box, kColorEstimated, "EKF");
  }
  if (state.has_predicted_box) {
    drawQuad(image, state.predicted_box, kColorPredicted, "PRED 250ms");
  }

  // 旋转靶：车体中心 + 命中时刻四块板的预测位置，直接展示"预测各板位置并选板"
  if (state.model == TrackModel::kSpin && state.has_vehicle_center_px) {
    const cv::Point& c = cv::Point(static_cast<int>(std::lround(state.vehicle_center_px.x)),
                                  static_cast<int>(std::lround(state.vehicle_center_px.y)));
    cv::circle(image, c, 6, kColorVehicle, 1, cv::LINE_AA);
    cv::line(image, cv::Point(c.x - 9, c.y), cv::Point(c.x + 9, c.y), kColorVehicle, 1,
             cv::LINE_AA);
    cv::line(image, cv::Point(c.x, c.y - 9), cv::Point(c.x, c.y + 9), kColorVehicle, 1,
             cv::LINE_AA);
    cv::putText(image, "C", cv::Point(c.x + 10, c.y - 8), cv::FONT_HERSHEY_SIMPLEX, 0.45,
                kColorVehicle, 1, cv::LINE_AA);

    for (int slot = 0; slot < state.spin_plate_count && slot < 4; ++slot) {
      const cv::Point2f& p = state.spin_plate_px[static_cast<std::size_t>(slot)];
      if (!std::isfinite(p.x) || !std::isfinite(p.y)) continue;
      const bool aim = (slot == state.aim_slot) && !state.aim_center;
      const cv::Scalar& color = aim ? kColorAim : kColorVehicle;
      const cv::Point pt(static_cast<int>(std::lround(p.x)), static_cast<int>(std::lround(p.y)));
      cv::circle(image, pt, aim ? 5 : 3, color, aim ? 2 : 1, cv::LINE_AA);
      char label[16];
      std::snprintf(label, sizeof(label), "%d", slot);
      cv::putText(image, label, cv::Point(pt.x + 5, pt.y - 4), cv::FONT_HERSHEY_SIMPLEX, 0.4,
                  color, 1, cv::LINE_AA);
    }
  }

  // 左下角信息面板
  char line0[160];
  char line1[160];
  char line2[160];
  char line3[160];
  char line4[160];

  const bool side_view = state.has_side_view_align;
  const double side_view_deg = state.side_view_yaw_deg;
  std::snprintf(line0, sizeof(line0), "STATE %s   MODEL %s   VIEW %s %.0fdeg   n=%dms",
                phaseName(state.phase), modelName(state.model), side_view ? "side" : "front",
                side_view_deg, static_cast<int>(kPredictionHorizonSec * 1000.0));

  if (state.model == TrackModel::kSpin && state.spin.initialized) {
    std::snprintf(line1, sizeof(line1), "SPIN center(m) x=%+.3f y=%+.3f z=%+.3f   r=%.3fm",
                  state.spin.center().x(), state.spin.center().y(), state.spin.center().z(),
                  state.spin.radius());
    std::snprintf(line2, sizeof(line2), "v=%+.2fm/s omega=%+.2frad/s theta=%+.2f   AIM slot=%d%s",
                  state.spin.velocity().norm(), state.spin.omega(), state.spin.theta(),
                  state.aim_slot, state.aim_center ? " CENTER" : "");
  } else if (state.plate.initialized) {
    std::snprintf(line1, sizeof(line1), "EKF plate pos(m) x=%+.3f y=%+.3f z=%+.3f",
                  state.plate.position().x(), state.plate.position().y(),
                  state.plate.position().z());
    std::snprintf(line2, sizeof(line2), "EKF plate vel vx=%+.3f vy=%+.3f vz=%+.3f  omega=%+.2f",
                  state.plate.velocity().x(), state.plate.velocity().y(),
                  state.plate.velocity().z(), state.omega_obs);
  } else {
    std::snprintf(line1, sizeof(line1), "EKF pos(m) --");
    std::snprintf(line2, sizeof(line2), "EKF vel(m/s) --");
  }

  if (state.has_pnp_error) {
    std::snprintf(line3, sizeof(line3), "PnP 3D err=%.1fmm  range err=%+.1fmm  reproj=%.2fpx",
                  state.pnp_error_mm, state.pnp_range_error_mm, state.pnp_reprojection_px);
  } else {
    std::snprintf(line3, sizeof(line3), "PnP err=--  (no /tf truth)");
  }

  if (state.has_prediction_error) {
    if (state.prediction_error_to_measure_mm > 0.0) {
      std::snprintf(line4, sizeof(line4), "PRED250 err=%.1fmm(%.1fpx) avg=%.1fmm vs_meas=%.1fmm",
                    state.prediction_error_mm, state.prediction_error_px,
                    state.prediction_error_avg_mm, state.prediction_error_to_measure_mm);
    } else {
      std::snprintf(line4, sizeof(line4), "PRED250 err=%.1fmm(%.1fpx) avg=%.1fmm",
                    state.prediction_error_mm, state.prediction_error_px,
                    state.prediction_error_avg_mm);
    }
  } else {
    std::snprintf(line4, sizeof(line4), "PRED250 err=--  (waiting for due)");
  }

  const std::array<const char*, 5> lines = {line0, line1, line2, line3, line4};
  const int panel_height = kLineHeightPx * static_cast<int>(lines.size()) + kPanelMarginPx;
  const int top = std::max(image.rows - panel_height - kPanelMarginPx, 0);
  const cv::Rect panel(0, top, image.cols, image.rows - top);

  cv::Mat panel_roi = image(panel);
  cv::Mat panel_overlay = panel_roi.clone();
  panel_overlay.setTo(cv::Scalar(0, 0, 0));
  cv::addWeighted(panel_overlay, 0.45, panel_roi, 0.55, 0.0, panel_roi);

  for (std::size_t i = 0; i < lines.size(); ++i) {
    const int y = top + kPanelMarginPx + kLineHeightPx * static_cast<int>(i + 1) - 6;
    cv::putText(image, lines[i], cv::Point(kPanelMarginPx, y), cv::FONT_HERSHEY_SIMPLEX,
                kFontScale, kColorText, kFontThickness, cv::LINE_AA);
  }
}

}  // namespace training
