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
#include <limits>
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
// 这里使用讲义的标称尺寸（与讲义要求一致）。此前为了补偿仿真里灯条外缘
// （±0.0689 m，即 0.1378 宽）而用了 0.1378，会让 PnP 解算与画框都系统性地略大。
//
// 使用上分两处，避免"画框比真板大一圈"：
//   - PnP 解算尺寸（kPnp*）：取灯条外缘 0.1378，使 PnP 距离与真值一致（实测 2.68->2.73 m）；
//   - 画框尺寸（kDraw*）：取讲义标称 0.135，框与画面里的装甲板轮廓对齐。
//
// object_points 以装甲板中心为原点，装甲板系定义：
//   x 轴沿板面指向右（左上 -> 右上），y 轴沿板面指向下（右上 -> 右下），
//   z 轴按右手系指向板外。
// 相机光学系同样是 x 右、y 下、z 前，因此板正对相机时两者之间的旋转接近单位阵。
// ---- PnP 解算用尺寸 ----
constexpr double kPnpSmallArmorHalfWidth = 0.1378 / 2.0;
constexpr double kPnpSmallArmorHalfHeight = 0.125 / 2.0;
constexpr double kPnpLargeArmorHalfWidth = 0.225 / 2.0;
constexpr double kPnpLargeArmorHalfHeight = 0.125 / 2.0;
// ---- 画框用尺寸（讲义标称） ----
constexpr double kDrawSmallArmorHalfWidth = 0.135 / 2.0;
constexpr double kDrawSmallArmorHalfHeight = 0.125 / 2.0;
constexpr double kDrawLargeArmorHalfWidth = 0.225 / 2.0;
constexpr double kDrawLargeArmorHalfHeight = 0.125 / 2.0;

// 由 class_id 先验 + 检测框宽高比决定"大/小板"（见 armorIsLarge 的说明），
// 再分别给出 PnP 尺寸与画框尺寸。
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
// 使用"滑窗命中计数"而不是"必须连续命中"，是因为仿真检测模型会隔帧丢检
// （光照/阈值原因），强制连续命中会导致永远无法进入 TRACKING。
// 讲义允许这种阈值自定义："detecting 和 temp_lost 的时间阈值也可以自己设置"。
constexpr int kLockHitFrames = 3;
constexpr int kLockWindowFrames = 6;
constexpr double kTempLostGraceSec = 0.5;  // TEMP_LOST 宽限时间
// 目标硬锁（ID Lock）的超时解锁帧数：锁定的 ID 连续这么多帧没有有效观测，
// 就强制解除锁定并清空滤波器，允许重新挑选目标（防止目标跑掉后死锁）。
// 仿真约 40 fps，20 帧 ≈ 0.5 s。
constexpr int kIdLockLostFrames = 20;

// ---------------- 解算前 / 后的筛选阈值 ----------------
constexpr double kMinQuadAreaPx2 = 250.0;       // 角点围成的面积下限，过滤碎片误检
constexpr double kMinAspectRatio = 0.35;        // 角点包围框宽高比下限
constexpr double kMaxAspectRatio = 3.0;         // 角点包围框宽高比上限
constexpr double kMinRangeM = 0.3;              // 过近视为异常（例如自家装甲板）
constexpr double kMaxRangeM = 25.0;             // 过远视为异常
constexpr double kMaxReprojectionRmsPx = 12.0;  // PnP 重投影误差上限
constexpr double kPlateSizeTolerance = 0.45;    // 反投影板宽/高与实物尺寸的最大相对误差

// ---------------- 防发散保护 ----------------
// 观测坐标限幅：解算出的板中心到云台原点的距离超过该值直接丢弃（m）。
// 比赛场地上目标不会超过 15 m；远处的"观测"基本是误检或 PnP 病态解，
// 一旦喂给 EKF 会把位置/速度拉到一个非物理的量级，导致滤波器发散且状态机再也回不来。
constexpr double kMaxObservationRangeM = 15.0;
// 速度限幅：EKF 平移速度超过该值视为发散并钳制（m/s）。
constexpr double kMaxVelocityMps = 15.0;
// 状态健康检查的坐标上限：滤波后的位置超过该距离说明已经发散，强制重置（m）。
constexpr double kMaxFilteredRangeM = 15.0;
// LOST 状态看门狗：连续这么多帧没有成功用上任何观测，就强制 resetLock 清空滤波器。
constexpr int kLostWatchdogFrames = 20;

// ---------------- EKF ----------------
constexpr double kProcessAccelVar = 4.0;     // 平移机动加速度方差 (m/s^2)^2
constexpr double kYawAccelVar = 25.0;        // 偏航角加速度方差 (rad/s^2)^2
constexpr double kMeasurementSigmaM = 0.02;  // PnP 位置量测标准差，m
// 换板时"lever 方向未知"造成的额外量测标准差（m）：换板瞬间 psi 与真实板位可能差 90°，
// 该量只影响门限判断的宽容度，不改变滤波器对位置的更新。
constexpr double kLeverSwitchSigmaM = 0.02;
// 判定"换板"的角度容差（rad）：候选方位角与当前 psi 的余角小于该值则视为同一块板。
constexpr double kSwitchBoardTolerance = 0.45;
// 位置跳变判定阈值（m）：同一块板在相邻帧之间只有毫米级偏差；
// 换到相邻板时板中心沿圆周跳变 ~2r*sin(45°) ≈ 0.30 m。
// 这里取 0.30 m，避免把正常的角点噪声/斜视角 PnP 抖动误判成换板。
constexpr double kBoardSwitchJumpM = 0.30;
// 换板处理约定（不要在换板时屏蔽观测或清空速度）：
//   换板时只把偏航角按 90° 整数倍重锚到新板，然后把状态基准从"板中心"换算到"车体中心"，
//   之后照常把观测喂给 EKF。位置、平移速度 vx/vy、角速度 omega 全部连续，
//   250 ms 预测既能跟着目标平移，也能跟着目标旋转。
// 进入车体中心模型后至少保持这么多帧（目标持续旋转时每次换板都会重置，
// 因此旋转期间会一直保持），避免刚重锚就切回去导致预测框又线性外推。
constexpr int kVehicleModelHoldFrames = 20;
// 切回板中心模型的角速度门限（rad/s）：目标基本停转才切回，
// 否则旋转中的板中心预测仍需要车体中心 + 偏航角模型。
constexpr double kVehicleModelExitOmega = 0.3;
// 板中心模式下，用相邻帧板方位角变化估计角速度时的 EMA 系数。
constexpr double kObservedOmegaAlpha = 0.2;
// 只有方位角单帧变化小于该值（rad）才用来估计角速度：换板跳变（约 90°）不参与估计。
constexpr double kObservedOmegaMaxStep = 0.5;
constexpr double kGateChi2 = 13.8;           // 3 自由度卡方分布 99.9% 分位
constexpr double kMaxDtSec = 0.5;            // 超过该帧间隔就重置滤波器

// ---------------- 关联门限 ----------------
constexpr double kTrackingGateM = 0.6;       // TRACKING 阶段候选与预测位置的最大距离
constexpr double kDetectingGateM = 0.9;      // DETECTING / TEMP_LOST 阶段放宽
constexpr double kTruthAssociateGateM = 1.0; // 实测与真值的关联半径

// ---------------- 预测 ----------------
constexpr double kPredictionHorizonSec = 0.25;  // n = 250 ms，讲义约定
constexpr std::size_t kMaxPendingPredictions = 64;
constexpr std::size_t kPredictionErrorWindow = 30;  // 误差平均的样本数

// ---------------- 绘制 ----------------
const cv::Scalar kColorEstimated(0, 255, 255);  // EKF 估计框：黄
const cv::Scalar kColorPredicted(0, 165, 255);  // 250 ms 预测框：橙
const cv::Scalar kColorText(255, 255, 255);
const cv::Scalar kColorShadow(0, 0, 0);
// 跟踪框画线：细线（1 px）能让框紧贴装甲板轮廓，不会因为笔画宽度"长大一圈"。
// kQuadInsetPx 把四角向内收一点，抵消笔画以折线为中心向两侧展开的半个线宽。
constexpr int kLineThickness = 1;
constexpr float kQuadInsetPx = 0.75f;
// 侧面视角判定角度（°）：板外法线与相机视线的夹角超过该值即视为接近侧面，
// 此时 EKF 的 3D 中心投影与检测框（可见面积的 2D 中心）会明显错位，
// 画框基准改为直接对齐本帧绿框中心。
constexpr double kSideViewYawDeg = 45.0;
// 参考（绿框）尺寸小于该像素数时不做形状替换：太远的板检测框只有几个像素，
// 用它去缩放 EKF/预测框只会放大噪声。
constexpr float kMinReferenceBoxPx = 4.0f;
constexpr double kFontScale = 0.55;
constexpr int kFontThickness = 1;
constexpr int kLineHeightPx = 22;
constexpr int kPanelMarginPx = 12;

// ===========================================================================
//                            基础工具
// ===========================================================================

inline double rad2deg(double rad) { return rad * 180.0 / kPi; }

// 云台姿态四元数。约定与第二讲 IO 构造 SensorData::imu_q 完全一致：
//     q = Rz(yaw) * Ry(pitch) * Rx(-roll)
// 这里只在画真值误差时用它把相机系换算回云台系，保证与解算链路一致。
Eigen::Quaterniond gimbalQuat(double roll_rad, double pitch_rad, double yaw_rad) {
  return Eigen::AngleAxisd(yaw_rad, Eigen::Vector3d::UnitZ()) *
         Eigen::AngleAxisd(pitch_rad, Eigen::Vector3d::UnitY()) *
         Eigen::AngleAxisd(-roll_rad, Eigen::Vector3d::UnitX());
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

// 控制台摘要（每帧不做，避免刷屏拖慢演示）。
// 设置环境变量 LESSON04_DEBUG=1 可额外打印每帧候选与关联细节，便于现场调参。
bool debugEnabled() {
  static const bool enabled = std::getenv("LESSON04_DEBUG") != nullptr;
  return enabled;
}

// EKF 状态健康检查：任何 NaN/Inf，或者位置/速度超出物理极限，
// 都视为滤波器已经发散，需要强制 resetLock 重新开始。
bool filterHealthy(const TargetEkf& ekf) {
  if (!ekf.initialized) return true;
  if (!ekf.x.allFinite() || !ekf.P.allFinite()) return false;
  const Eigen::Vector3d c = ekf.x.head<3>();
  const Eigen::Vector3d v = ekf.x.segment<3>(3);
  if (!(c.norm() <= kMaxFilteredRangeM)) return false;
  if (!(v.norm() <= kMaxVelocityMps)) return false;
  return true;
}

// 速度限幅：把平移速度钳制在物理极限内（只处理已经有限的向量）。
void clampVelocity(TargetEkf& ekf) {
  Eigen::Vector3d v = ekf.x.segment<3>(3);
  const double speed = v.norm();
  if (!(speed <= kMaxVelocityMps)) {
    if (speed > 0.0 && std::isfinite(speed)) {
      v *= kMaxVelocityMps / speed;
      ekf.x.segment<3>(3) = v;
    } else {
      ekf.x.segment<3>(3).setZero();
    }
  }
}

// 4 个角点是否构成一个面积可接受的凸四边形（解算前的粗筛）。
bool quadPlausible(const std::array<cv::Point2f, 4>& corners) {
  // 面积（shoelace）
  double area2 = 0.0;
  for (int i = 0; i < 4; ++i) {
    const cv::Point2f& a = corners[i];
    const cv::Point2f& b = corners[(i + 1) % 4];
    area2 += static_cast<double>(a.x) * b.y - static_cast<double>(b.x) * a.y;
  }
  if (std::abs(area2) * 0.5 < kMinQuadAreaPx2) return false;

  // 包围框宽高比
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
      cv::Point3f(-fw, -fh, 0.f),  // 左上
      cv::Point3f(fw, -fh, 0.f),   // 右上
      cv::Point3f(fw, fh, 0.f),    // 右下
      cv::Point3f(-fw, fh, 0.f),   // 左下
  };
}

// PnP 解算结果。rvec 为装甲板系到相机光学系的旋转向量，tvec 为板中心在相机系的位置。
struct PnpResult {
  bool ok = false;
  cv::Vec3d rvec{};
  cv::Vec3d tvec{};
  double reprojection_rms_px = 0.0;
};

// 讲义第 1 项的 PnP：
//   solvePnP(object_points, armor.points, K, D, rvec, tvec)
// 得到装甲板坐标系到相机的旋转 rvec，以及装甲板系原点（板中心）在相机系下的位置 tvec。
// half_w / half_h 是当前假设的装甲板半宽/半高（尺寸歧义见上方说明）。
PnpResult solveArmorPnp(const Armor& armor, const CameraCalibration& calibration, double half_w,
                        double half_h) {
  PnpResult result;
  if (!calibration.valid()) return result;

  const std::vector<cv::Point3f> object_points = armorObjectPoints(half_w, half_h);
  std::vector<cv::Point2f> image_points(armor.corners.begin(), armor.corners.end());

  // 4 个共面点优先用 IPPE（专为平面标定板设计，对平面二义性更稳），失败再退回迭代法。
  bool ok = cv::solvePnP(object_points, image_points, calibration.matrix, calibration.distortion,
                         result.rvec, result.tvec, false, cv::SOLVEPNP_IPPE);
  if (!ok) {
    ok = cv::solvePnP(object_points, image_points, calibration.matrix, calibration.distortion,
                      result.rvec, result.tvec, false, cv::SOLVEPNP_ITERATIVE);
  }
  if (!ok) return result;

  // 重投影误差：位姿好坏的直接度量，也是筛选误检的重要依据。
  std::vector<cv::Point2f> projected;
  cv::projectPoints(object_points, result.rvec, result.tvec, calibration.matrix,
                    calibration.distortion, projected);
  double sum_sq = 0.0;
  for (int i = 0; i < 4; ++i) {
    const cv::Point2f d = projected[i] - image_points[i];
    sum_sq += static_cast<double>(d.x) * d.x + static_cast<double>(d.y) * d.y;
  }
  result.reprojection_rms_px = std::sqrt(sum_sq / 4.0);
  result.ok = true;
  return result;
}

// 装甲板编号 -> 威胁权重（数字越小越优先打击）。
// 讲义："优先排威胁比较大的……3、4 号步兵和 7 号哨兵会打你；2 号工程有时候是无敌的，不要打它"。
// 模型输出的 class_id 即装甲板编号，无法识别时为 -1。
int threatRank(int class_id) {
  switch (class_id) {
    case 3:  // 步兵
    case 4:  // 步兵
    case 5:  // 步兵
    case 7:  // 哨兵
      return 0;
    case 1:  // 英雄
    case 6:  // 备用步兵编号
      return 1;
    case 2:  // 工程（可能无敌）
      return 3;
    default:
      return 2;  // 0 号 / 未知编号，中性
  }
}

// ===========================================================================
//                          /tf 真值（仅用于误差展示）
// ===========================================================================

// 把 GroundTruth（一张 tf 树）解析成"装甲板中心在相机光学系下的位置"。
struct TruthFrame {
  bool valid = false;
  Eigen::Isometry3d map_from_camera = Eigen::Isometry3d::Identity();
  // 4 字节对齐的固定尺寸 Eigen 类型不能放进普通 std::vector（对齐要求），
  // 因此这里显式指定 Eigen 的对齐分配器。
  std::vector<Eigen::Vector3d, Eigen::aligned_allocator<Eigen::Vector3d>> armor_centers_camera;
};

Eigen::Isometry3d toIsometry(const Eigen::Vector3d& t, const Eigen::Matrix3d& R) {
  Eigen::Isometry3d m = Eigen::Isometry3d::Identity();
  m.linear() = R;
  m.translation() = t;
  return m;
}

// 求 root 系下 child 的位姿（root_from_child）。tf 树可能缺少节点，失败返回 false。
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
    if (item.child.rfind("armor_", 0) != 0) continue;  // 只看 armor_* 坐标系
    truth.armor_centers_camera.push_back(camera_from_map * item.translation);
  }
  truth.valid = !truth.armor_centers_camera.empty();
  return truth;
}

// 在真值装甲板里找与给定相机系位置最近的一块（同一车型的 4 块板之间距离约 0.2 m，
// 与 mm 级解算误差相比是明显可分的）。max_dist_m 用来避免张冠李戴。
bool nearestTruthArmor(const TruthFrame& truth, const Eigen::Vector3d& p_camera, double max_dist_m,
                       Eigen::Vector3d& out) {
  if (!truth.valid) return false;

  // 注意：tf 里的 "armor_*" 是仿真装甲节点（CENTER）的坐标，它不是检测网络
  // 四个关键点所围成的"灯条几何中心"。两者之间存在一个固定偏置：实测在 2.7 m
  // 处约 38 mm，方向沿装甲板竖直方向（真值节点比灯条中心更靠下）。
  // 因此本程序同时显示三组误差：
  //   - 3D 位姿误差：含该固定偏置，是最严格的整体误差；
  //   - 测距误差：只比距离，偏置沿视线方向影响很小，能反映 PnP 的真实测距精度；
  //   - 重投影误差：完全不含真值口径问题，反映位姿与图像角点的自洽程度。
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

// 大小板判定。
//
// 检测模型给的 large_armor 由角点包围框的长宽比近似而来（见第三讲），在斜视角下
// 不可靠：本场景的 3 号 / 4 号小装甲板会被判成"大板"，若信它会直接让 PnP 距离偏大
// 1.67 倍。这里改用编号先验：英雄（1 号）与基地大装甲（7 号）用大板，其余用小装甲。
// 编号未知（-1）时才退回检测模型的比例判断。
bool armorIsLarge(int class_id, bool detector_large_flag) {
  if (class_id < 0) return detector_large_flag;
  return class_id == 1 || class_id == 7;
}

// ---------------------------------------------------------------------------
// 装甲板的圆周偏差（lever）与"板方位角"
//
// 讲义图纸与 vehicle.glb 都表明：4 块装甲板分布在车体四周，板中心到车体中心的水平
// 半径约 0.21 m，板面朝外、按 90° 等间隔布置。因此"板中心 = 车体中心 + Rz(psi)*lever"，
// 其中 psi 就是**当前这块板法线在世界系中的方位角**，lever 取 (r, 0, 0)。
//
// 把 psi 理解成"车体偏航角（模 90°）"是等价的：目标原地旋转时 psi 以车体角速度变化，
// 板中心便沿圆周运动。这样做的好处是不需要知道当前看到的是四块板中的第几块，
// 也不需要把编号和板位绑定；换板时 psi 会跳 90° 的整数倍，见 reanchor 的处理。
constexpr double kArmorRadiusM = 0.21;  // 板中心到车体中心的水平半径，m
constexpr double kPlateNormalSign = 1.0;

// 从 PnP 位姿求这块板"外法线"在世界系的方位角（绕 z）。
// rvec 是"装甲板系 -> 相机系"的旋转。装甲板系的 z 轴只保证与板面垂直，
// 其符号取决于 object points 的绕向约定；而"外法线"必须指向观测者（相机），
// 所以这里用"板正面朝向相机"这一几何事实来确定符号：
//   dot(n, camera - plate_position) > 0
bool armorNormalAngle(const cv::Vec3d& rvec, const Eigen::Matrix3d& world_from_camera,
                      const Eigen::Vector3d& armor_position_world,
                      const Eigen::Vector3d& camera_position_world, double& normal_angle) {
  cv::Matx33d r_b2c;
  cv::Rodrigues(rvec, r_b2c);
  Eigen::Matrix3d R_b2c;
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j) R_b2c(i, j) = r_b2c(i, j);

  const Eigen::Matrix3d R_b2w = world_from_camera * R_b2c;
  Eigen::Vector3d n = R_b2w.col(2) * kPlateNormalSign;  // 装甲板系 z 轴 -> 板面法线
  if (!n.allFinite()) return false;

  // 外法线应指向相机
  const Eigen::Vector3d to_camera = camera_position_world - armor_position_world;
  if (n.dot(to_camera) < 0.0) n = -n;

  if (n.head<2>().norm() < 1e-6) return false;
  n.z() = 0.0;
  n.normalize();
  normal_angle = std::atan2(n.y(), n.x());
  return true;
}

// 由"板法线方位角 psi"重建标准装甲板的三维姿态（装甲板系 -> 世界系）。
// 约定与 object points 一致：
//   板系 z 轴 = 板面法线（指向板内，与 armNormal 的符号约定配合）
//   板系 y 轴 = 板面竖直向下（世界 -z）
//   板系 x 轴 = y × z（右手系，沿板面水平）
// 由这三个轴组成列向量即得到 R_b2w。
Eigen::Matrix3d plateWorldRotationFromYaw(double psi) {
  const Eigen::Vector3d normal(std::cos(psi), std::sin(psi), 0.0);  // 板外法线
  const Eigen::Vector3d z_axis = -normal;                          // 板系 z 指向板内
  const Eigen::Vector3d y_axis(0.0, 0.0, -1.0);                    // 板系 y 朝下
  const Eigen::Vector3d x_axis = y_axis.cross(z_axis);             // 板系 x 沿板面水平
  Eigen::Matrix3d R;
  R.col(0) = x_axis;
  R.col(1) = y_axis;
  R.col(2) = z_axis;
  return R;
}

// 画框形状对齐（纯可视化，不参与任何滤波/预测计算）：
// 3D 模型投影出的四边形只用来提供"框中心"（板中心的准确位置），
// 框的尺寸与倾角直接复用神经网络检测框（绿框）的 2D 形状。
// 这样黄框/橙框的尺寸与长宽比必然和绿框一致，不会因为 3D 模型重建的
// 透视/偏航误差把小板画成"瘦长型"。
std::array<cv::Point2f, 4> matchReferenceShape(const std::array<cv::Point2f, 4>& projected,
                                               const std::array<cv::Point2f, 4>& reference) {
  // 注意：这里刻意不用 cv::minAreaRect / cv::boxPoints。
  // 它们内部会按点集创建 cv::Mat，一旦点集退化（全 0、NaN 或尺寸为 0）就会触发
  // OpenCV 的 "(-215:Assertion failed) d == 2 || sizes[0]*sizes[1] == 0" 崩溃。
  // 改用纯算术：所有输入先做有限性检查，输出直接用四个角拼出来。

  // 1) 投影框中心 = 四角均值；出现非有限值就放弃替换。
  cv::Point2f center(0.f, 0.f);
  for (const cv::Point2f& p : projected) {
    if (!std::isfinite(p.x) || !std::isfinite(p.y)) return projected;
    center += p;
  }
  center *= 0.25f;

  // 2) 参考框（绿框）的轴对齐宽高；同样做有限性检查。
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
  // 板太远、绿框只有几个像素（或退化）时不做替换，避免噪声放大和零尺寸矩阵。
  if (!(width >= kMinReferenceBoxPx) || !(height >= kMinReferenceBoxPx)) return projected;

  // 3) 以投影中心为心、绿框宽高为尺寸，生成轴对齐的四角（左上、右上、右下、左下）。
  const float hw = 0.5f * width;
  const float hh = 0.5f * height;
  return {
      cv::Point2f(center.x - hw, center.y - hh),
      cv::Point2f(center.x + hw, center.y - hh),
      cv::Point2f(center.x + hw, center.y + hh),
      cv::Point2f(center.x - hw, center.y + hh),
  };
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

// 把一块"筛选通过"的检测结果变成完整观测（含 PnP 与坐标系换算）。
// 步骤：图像角点 -> PnP（解出板位姿） -> 世界系位置 -> 板法线方位角（EKF 的偏航状态）。
bool buildObservation(const Armor& armor, const CameraCalibration& calibration,
                      const CameraExtrinsic& extrinsic, const Eigen::Matrix3d& world_from_camera,
                      const Eigen::Matrix3d& world_from_gimbal, ArmorObservation& out) {
  // 大小板：按编号先验决定物理尺寸（见 armorIsLarge 的说明）。
  // PnP 用灯条外缘尺寸、画框用讲义标称尺寸，两者分开。
  const bool large = armorIsLarge(armor.class_id, armor.large_armor);
  const ArmorSize size = armorSizeOf(large);

  const PnpResult pnp =
      solveArmorPnp(armor, calibration, size.pnp_half_w, size.pnp_half_h);
  if (!pnp.ok) return false;

  // 解算后筛选：深度与重投影。重投影误差直接反映角点与位姿是否自洽，
  // 是拒绝"形状不像装甲板"的误检最有效的一道关。
  const bool depth_ok = pnp.tvec[2] > kMinRangeM && pnp.tvec[2] <= kMaxRangeM;
  const bool reproj_ok = pnp.reprojection_rms_px <= kMaxReprojectionRmsPx;
  if (!depth_ok || !reproj_ok) {
    if (debugEnabled()) {
      std::fprintf(stderr,
                   "[dbg]   reject cls=%d big=%d w=%.3f depth=%s(%.2f) reproj=%s(%.2f)\n",
                   armor.class_id, static_cast<int>(large), 2.0 * size.pnp_half_w,
                   depth_ok ? "ok" : "BAD", pnp.tvec[2], reproj_ok ? "ok" : "BAD",
                   pnp.reprojection_rms_px);
    }
    return false;
  }

  out = ArmorObservation{};
  out.armor = armor;
  out.rvec = pnp.rvec;
  out.tvec_camera = Eigen::Vector3d(pnp.tvec[0], pnp.tvec[1], pnp.tvec[2]);
  out.reprojection_rms_px = pnp.reprojection_rms_px;
  out.threat_rank = threatRank(armor.class_id);
  out.half_w = size.draw_half_w;
  out.half_h = size.draw_half_h;

  // 相机系 -> 云台系 -> IMU 稳定系（讲义"*坐标系变换（外参）"）
  const Eigen::Vector3d p_gimbal = extrinsic.cameraToGimbal(out.tvec_camera);
  out.position_world = world_from_gimbal * p_gimbal;  // imu_q：云台系 -> IMU 稳定系
  out.range_m = p_gimbal.norm();

  // 坐标限幅：PnP 病态解/误检可能解出非物理的坐标，必须在进入 EKF 之前丢掉。
  // 检查解算结果与换算后的世界坐标是否都是有限值，并且距离不超过物理极限。
  const bool finite_ok = out.tvec_camera.allFinite() && out.position_world.allFinite() &&
                         out.rvec[0] == out.rvec[0] && out.rvec[1] == out.rvec[1] &&
                         out.rvec[2] == out.rvec[2];
  if (!finite_ok || !(out.range_m <= kMaxObservationRangeM) ||
      !(out.position_world.norm() <= kMaxObservationRangeM)) {
    if (debugEnabled()) {
      std::fprintf(stderr, "[dbg]   reject-range cls=%d finite=%d range=%.2f wnorm=%.2f\n",
                   armor.class_id, static_cast<int>(finite_ok), out.range_m,
                   out.position_world.norm());
    }
    return false;
  }

  // 由板位姿求这块板外法线在世界系中的方位角 psi（即 EKF 的偏航状态）。
  // 板中心 = 车体中心 + Rz(psi) * (r, 0, 0)，所以 psi = 方位角，lever 恒为 (r, 0, 0)。
  // 相机在世界系中的位置为 -R_wc * t_c2g（t_c2g 是相机光心在云台系的平移）。
  const Eigen::Vector3d camera_world = -world_from_camera * extrinsic.t;
  double normal_angle = 0.0;
  if (!armorNormalAngle(out.rvec, world_from_camera, out.position_world, camera_world,
                        normal_angle)) {
    return false;
  }
  out.plate_yaw = normal_angle;
  return true;
}

// ===========================================================================
//                            投影 / 框绘制
// ===========================================================================

// 给定板位姿（相机系）把板的 4 个角点投影到图像上。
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

// 把角度归一到 [-pi, pi]
double wrapAngle(double a) {
  a = std::fmod(a + kPi, 2.0 * kPi);
  if (a < 0.0) a += 2.0 * kPi;
  return a - kPi;
}

void drawQuad(cv::Mat& image, const std::array<cv::Point2f, 4>& corners, const cv::Scalar& color,
              const char* label) {
  // OpenCV 画线的笔画以折线为中心向两侧各展开 thickness/2 像素，
  // 直接画在真实边沿上会让视觉尺寸比真实板大一圈（厚度 2 时每边多 1 px）。
  // 这里把四个角沿"指向四边形中心"的方向内缩 kQuadInsetPx，让笔画外沿恰好压住真实边沿。
  cv::Point2f center(0.f, 0.f);
  for (const cv::Point2f& p : corners) center += p;
  center *= 0.25f;

  std::array<cv::Point, 4> pts{};
  for (int i = 0; i < 4; ++i) {
    cv::Point2f dir = corners[i] - center;
    const float len = std::sqrt(dir.x * dir.x + dir.y * dir.y);
    if (len > 1e-3f) dir *= (std::max(len - kQuadInsetPx, 0.f) / len);
    cv::Point2f p = center + dir;
    pts[i] = cv::Point(cvRound(p.x), cvRound(p.y));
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

// 重置锁定：清空滤波器、编号和预测队列。
void resetLock(TrackingState& state) {
  state.phase = TrackPhase::kLost;
  state.detect_streak = 0;
  state.hit_window.clear();
  state.locked_class_id = -1;
  state.ekf = TargetEkf{};
  state.vehicle_center_model = false;
  state.vehicle_model_hold_frames = 0;
  state.omega_obs = 0.0;
  state.lost_watchdog_frames = 0;
  state.locked_lost_frames = 0;
  state.predictions.clear();
  state.pending_prediction_errors.clear();
  state.has_estimated_box = false;
  state.has_predicted_box = false;
}

// 同一辆车 4 块装甲板的编号相同（仿真/实车都是如此），因此锁定时优先要求编号一致；
// 编号读不到（-1）时放宽。
bool classCompatible(int locked_class_id, int candidate_class_id) {
  // 模型类别索引偶尔会给出训练集之外的分数（例如 12），这类编号不可信，
  // 一律当作"未知"，避免因为一次误分类而永久拒绝正确的板子。
  const auto known = [](int id) { return id >= 1 && id <= 7; };
  // ---- 目标硬锁（ID Lock）----
  // 已经锁定了某个编号（>=1）时，只接受同一编号的候选：
  // 即使神经网络在同一帧里看到别的编号且置信度更高，也直接丢弃，绝不进入 EKF。
  // 锁定编号未知（-1，检测器没读出编号）时无法做硬锁，退回"空间关联"。
  if (known(locked_class_id)) {
    if (!known(candidate_class_id)) return false;  // 锁定期内编号未知的候选一律不收
    return locked_class_id == candidate_class_id;
  }
  return true;
}

}  // namespace

// ===========================================================================
//                              主流程
// ===========================================================================
// 输入格式：
//   armors     : const std::vector<Armor>&，第三讲输出的本帧装甲板观测。
//   timestamp  : TimePoint，本帧图像时刻；只能与其他 TimePoint 求时间差。
//   imu_q      : const Eigen::Quaterniond&，图像时刻的归一化姿态四元数。
//   calibration: const CameraCalibration&：
//                matrix=3x3 CV_64F 相机内参；distortion=1x5 CV_64F 畸变；
//                camera_to_gimbal=相机到云台的 3x3 旋转矩阵；
//                camera_to_gimbal_translation=相机到云台平移，单位 m。
//   state      : TrackingState&，仅本讲使用的跨帧状态；函数需要原地更新。
//               main 会在调用前把本帧 /tf 真值写进 state.ground_truth（只用于误差展示）。
// 输出格式：
//   std::optional<Target>。有目标时：
//   - position : IMU 稳定参考系中、相对云台原点的目标向量，单位 m；
//   - velocity : 同一参考坐标系中的目标速度，单位 m/s。
//   本课程统一使用 x 向前、y 向左、z 向上的右手坐标系。
//   无有效观测、PnP 失败或跟踪未建立时返回 std::nullopt。
std::optional<Target> lesson04_tracking(const std::vector<Armor>& armors, TimePoint timestamp,
                                        const Eigen::Quaterniond& imu_q,
                                        const CameraCalibration& calibration,
                                        TrackingState& state) {
  if (!calibration.valid()) return std::nullopt;

  const TrackPhase phase_before = state.phase;
  const CameraExtrinsic extrinsic = CameraExtrinsic::fromCalibration(calibration);
  // 世界系（IMU 稳定系）<- 相机光学系 的旋转：先相机->云台，再云台姿态->世界
  const Eigen::Matrix3d world_from_gimbal = imu_q.toRotationMatrix();
  const Eigen::Matrix3d world_from_camera = world_from_gimbal * extrinsic.R;
  // 相机系下的观测函数 h(x) = A * p_world + b（EKF 的雅可比来源）
  const Eigen::Matrix3d A = world_from_camera.transpose();
  const Eigen::Vector3d b = -extrinsic.R.transpose() * extrinsic.t;

  // ---------------- 0. 时间步长 ----------------
  double dt = 0.0;
  if (state.has_frame_time) {
    dt = std::chrono::duration<double>(timestamp - state.last_frame_time).count();
  }
  const bool dt_abnormal = state.has_frame_time && (dt <= 0.0 || dt > kMaxDtSec);
  state.last_frame_time = timestamp;
  state.has_frame_time = true;
  if (dt_abnormal) {
    // 时间戳跳变或长时间停帧：滤波器状态已经不可信，重新开始锁定。
    resetLock(state);
    dt = 0.0;
  }

  // ---------------- 1. 筛选 + PnP ----------------
  // 讲义顺序：先筛选，再把筛出来的那块板拿去 PnP。
  // 这里把候选全部解算出来（一帧最多几个检测框），解算后再做几何校验，
  // 校验不过的直接丢弃——这就是防误检的第一道关。
  const TruthFrame truth = buildTruthFrame(state.ground_truth);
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
                          observation)) {
      continue;
    }
    candidates.push_back(std::move(observation));
  }

  if (debugEnabled()) {
    std::fprintf(stderr, "[dbg] armors=%zu cands=%zu truth=%d dt=%.1fms", armors.size(),
                 candidates.size(), static_cast<int>(truth.valid), dt * 1000.0);
    for (const ArmorObservation& c : candidates) {
      std::fprintf(stderr, " [cls=%d big=%d w=%.3f rng=%.2f tc=(%.2f %.2f %.2f) reproj=%.2f]",
                   c.armor.class_id, static_cast<int>(c.armor.large_armor), 2.0 * c.half_w,
                   c.range_m, c.tvec_camera.x(), c.tvec_camera.y(), c.tvec_camera.z(),
                   c.reprojection_rms_px);
    }
    std::fprintf(stderr, "\n");
  }

  // ---------------- 2. 时间更新 ----------------
  const bool filter_was_initialized = state.ekf.initialized;  // 重置后为 false
  if (filter_was_initialized) state.ekf.predict(dt, kProcessAccelVar, kYawAccelVar);
  // 时间更新后立刻做健康检查 + 速度钳制：
  // 发散（NaN/Inf 或位置/速度超出物理极限）时，滤波器状态已经不可信，
  // 直接 resetLock 回到 LOST，让状态机从下一帧的观测重新开始锁定；
  // 否则本帧不再做任何关联/更新（下面 filter_was_initialized 会失效，走"无观测"分支）。
  const bool ekf_healthy = !filter_was_initialized || filterHealthy(state.ekf);
  if (filter_was_initialized && !ekf_healthy) {
    std::fprintf(stderr, "[lesson04] EKF diverged (pos=%.2f vel=%.2f) -> resetLock\n",
                 state.ekf.x.head<3>().norm(), state.ekf.x.segment<3>(3).norm());
    resetLock(state);
  } else if (filter_was_initialized) {
    clampVelocity(state.ekf);
  }

  // LOST 状态下不信任任何残留的滤波器状态：强制清空。
  // 这是"永远卡在 LOST 出不来"的最终兜底——只要神经网络再看到目标，
  // 下一段代码就会用这一帧的观测重新初始化 EKF 并进入 DETECTING。
  if (state.phase == TrackPhase::kLost && state.ekf.initialized) {
    resetLock(state);
  }

  // 当前状态：车体中心 c、偏航角 psi、角速度 omega
  Eigen::Vector3d center_world = Eigen::Vector3d::Zero();
  if (state.ekf.initialized) center_world = state.ekf.x.head<3>();
  const double yaw_now = state.ekf.initialized ? state.ekf.x(6) : 0.0;
  const double omega_now = state.ekf.initialized ? state.ekf.x(7) : 0.0;

  // 由"车体中心 + 偏航角"反推板中心：p_armor = c + Rz(psi) * (r, 0, 0)
  const Eigen::Vector3d lever_body(kArmorRadiusM, 0.0, 0.0);
  const auto armorWorldAt = [&lever_body](const Eigen::Vector3d& center, double yaw) {
    return TargetEkf::armorPosition(center, yaw, lever_body);
  };

  // ---------------- 3. 选板 / 关联 ----------------
  // 已锁定：优先找与 EKF 预测位置最近、且编号一致的候选（时间一致性 + 空间一致性）。
  // 关联量在"相机系"下比较，且允许板方位角相差 90°（换板），因为目标旋转时
  // 看到的那块板可能变化：候选的方位角 psi_i 必须与预测方位角同余（模 90°），
  // 否则认为不是同一辆车。
  // 未锁定：按"威胁优先、其次距离"给候选打分。
  const ArmorObservation* selected = nullptr;
  // 注意用"当前"是否已初始化来判断：上面的健康检查可能已经把发散的滤波器重置掉，
  // 此时必须走"未锁定"分支重新挑板，否则会拿着空状态做关联永远选不出目标。
  if (state.ekf.initialized) {
    // 预测的"当前偏航"可能已经落到另一块板上：取与 psi 同余的 90° 网格点，
    // 用它来预测候选板中心的位置。
    // 板中心模式下 c 本身就是被跟踪板的中心，不需要再叠加 lever（否则会引入
    // 0.21 m 的横向拉扯，这正是"平移时 EKF 框偏移到车体一侧"的来源）。
    const auto predictedCameraForCandidate = [&](const ArmorObservation& candidate) {
      Eigen::Vector3d p_world = center_world;
      if (state.vehicle_center_model) {
        const double quarter = kPi / 2.0;
        const double psi_pred = state.ekf.x(6);
        const double k = std::round((candidate.plate_yaw - psi_pred) / quarter);
        const double aligned_yaw = psi_pred + k * quarter;
        p_world = armorWorldAt(center_world, aligned_yaw);
      }
      const Eigen::Vector3d p_gimbal = imu_q.inverse() * p_world;
      return extrinsic.gimbalToCamera(p_gimbal);
    };
    const double gate =
        (state.phase == TrackPhase::kTracking) ? kTrackingGateM : kDetectingGateM;
    double best = std::numeric_limits<double>::max();
    for (const ArmorObservation& candidate : candidates) {
      if (!classCompatible(state.locked_class_id, candidate.armor.class_id)) continue;
      const double d = (candidate.tvec_camera - predictedCameraForCandidate(candidate)).norm();
      if (d < best && d <= gate) {
        best = d;
        selected = &candidate;
      }
    }
  } else {
    double best_score = std::numeric_limits<double>::max();
    for (const ArmorObservation& candidate : candidates) {
      // 1 m 的威胁等级差值：离得稍远但威胁更大的目标仍会被优先选中
      const double score = candidate.range_m + 1.0 * candidate.threat_rank;
      if (score < best_score) {
        best_score = score;
        selected = &candidate;
      }
    }
  }

  // ---------------- 4. 状态机迁移 ----------------
  bool measurement_used = false;
  bool switch_occurred = false;  // 本帧是否发生换板（供状态机区分"重捕获"与"换板"）
  if (selected != nullptr) {
    const double gate = (state.phase == TrackPhase::kTracking) ? kGateChi2 : (4.0 * kGateChi2);
    if (!state.ekf.initialized) {
      // 初始化：默认进入"板中心模型"，状态量 c 直接就是被观测装甲板的中心，
      // offset 置零——平移跟踪时不做任何 lever 拉扯。
      state.vehicle_center_model = false;
      state.vehicle_model_hold_frames = 0;
      state.omega_obs = 0.0;
      state.ekf.reset(selected->position_world, Eigen::Vector3d::Zero());
      state.ekf.x(6) = selected->plate_yaw;  // 偏航初值取观测板的方位角
      measurement_used = true;
    } else {
      // ---------------- 4a. 换板检测 ----------------
      // 目标旋转时会在相邻两块板之间切换。换板瞬间"板中心"本身是真的跳变（圆周上 ~0.3 m），
      // 但此时观测的板朝向也同时换了 90°，若直接把新观测塞进 EKF，会出现
      //   1) 位置观测与旧偏航互相矛盾（雅可比按旧 psi 计算）；
      //   2) 用新观测去更新还会把 omega 估歪，
      // 表现为预测框突然变形、乱飞。
      // 因此换板那一帧只做"偏航 90° 整数倍重锚 + 状态基准换算"，然后照常更新。
      const double quarter = kPi / 2.0;
      const double diff = wrapAngle(selected->plate_yaw - state.ekf.x(6));
      const double k = std::round(diff / quarter);
      const double residual = std::abs(wrapAngle(diff - k * quarter));

      // (1) 偏航跳变：候选板方位角与当前 psi 相差"接近 90°"（而不是任意 90° 整数倍）。
      //     这样能排除平面 PnP 的 180° 翻转二义性（那种情况位置并不会跳变），
      //     只有在 yaw 差确实落在 90° 附近时才考虑换板。
      const double yaw_gap_abs = std::abs(wrapAngle(diff));
      const bool yaw_jump =
          residual < kSwitchBoardTolerance && yaw_gap_abs > 1.0 && yaw_gap_abs < 2.2;
      // (2) 位置跳变：候选板中心与"模型预测的当前板中心"相距过远
      //     （>kBoardSwitchJumpM；同板正常帧的偏差只有毫米级）。
      //     板中心模式下模型预测位置就是状态量 c 本身；车体中心模式下是 c + Rz(psi)*lever。
      const Eigen::Vector3d predicted_plate_world =
          state.vehicle_center_model
              ? armorWorldAt(state.ekf.x.head<3>(), state.ekf.x(6))
              : state.ekf.x.head<3>();
      const double jump_m =
          (selected->tvec_camera -
           extrinsic.gimbalToCamera(imu_q.inverse() * predicted_plate_world))
              .norm();

      // 两个条件同时满足才算换板：只差偏航角不跳位置，多半是法线翻转而不是换板。
      const bool switching = yaw_jump && jump_m > kBoardSwitchJumpM;
      if (switching) {
        switch_occurred = true;
        // ---------------- 换板瞬间的处理 ----------------
        // 问题：换板时神经网络看到的是圆周上另一块板，板中心位置真实跳变 ~0.3 m。
        //      若不处理直接更新，滤波器会把这次跳变解释成"目标在极短时间内平移了
        //      0.3 m"，从而算出极大的平移速度，预测框沿着虚假速度飞出去。
        //
        // 处理：
        //   1) 把偏航角按 90° 整数倍重锚到新板上（psi += k*90°）；
        //   2) 若当前还是板中心模型，切换成车体中心模型，并用本帧新观测反推车体中心：
        //        c_vehicle = p_obs(new plate) - Rz(psi_new) * lever
        //      这样观测模型 h(x) = A*(c + Rz(psi)*lever) + b 与本帧观测完全一致，
        //      位置残差≈0，既不会产生虚假平移速度，也不会丢掉这一帧观测；
        //   3) 角速度取板中心模式下由相邻帧方位角变化估计出的 omega_obs，
        //      让预测框能立即沿圆周推进；
        //   4) **绝对不清空平移速度** vx/vy，目标边跑边转时预测框继续跟着跑。
        const double psi_new = wrapAngle(state.ekf.x(6) + k * quarter);
        if (!state.vehicle_center_model) {
          const Eigen::Vector3d center_world_new =
              selected->position_world - TargetEkf::rz(psi_new) * lever_body;
          state.ekf.x.head<3>() = center_world_new;
          state.ekf.x(7) = state.omega_obs;
          state.vehicle_center_model = true;
        }
        state.ekf.x(6) = psi_new;
        state.vehicle_model_hold_frames = kVehicleModelHoldFrames;
        // 换板后预测对象已经是另一块板，旧的误差样本不可比，清空平滑窗口
        state.prediction_error_history.clear();
        if (debugEnabled()) {
          std::fprintf(stderr,
                       "[dbg]   BOARD SWITCH yaw_jump=%d jump=%.3fm k=%+.0f psi=%+.2f "
                       "omega=%+.2f v_xy=%.2f model=%s\n",
                       static_cast<int>(yaw_jump), jump_m, k, state.ekf.x(6), state.ekf.x(7),
                       state.ekf.x.segment<2>(3).norm(),
                       state.vehicle_center_model ? "vehicle-center" : "plate-center");
        }
      }

      // 本帧观测对应的效 lever：
      //   板中心模型 -> 0（EKF 直接跟踪神经网络给出的装甲板中心）
      //   车体中心模型 -> (r,0,0)（由车体中心 + 偏航角反推板位）
      const Eigen::Vector3d lever_eff =
          state.vehicle_center_model ? lever_body : Eigen::Vector3d::Zero();

      // 只要看到装甲板就立刻喂给 EKF 更新（换板那一帧也一样）：
      // 偏航角已在上面按 90° 整数倍重锚，观测模型与本帧板位一致，
      // 换板引起的板中心跳变会被正确地解释成"偏航转了 90°"，而不是虚假的平移。
      // 马氏距离门限：超出则认为这块候选与当前目标不是同一块板（误检或换了目标），
      // 本帧不使用它，交给下面按丢帧处理，避免滤波器被带偏。
      measurement_used = state.ekf.update(selected->tvec_camera, A, b, lever_eff,
                                          kMeasurementSigmaM, gate, kLeverSwitchSigmaM,
                                          selected->tvec_camera);
      // 更新后的健康检查：数值病态（NaN/Inf）或位置发散时立即丢弃这次更新结果，
      // 回到 LOST 等下一帧重新初始化，避免"无穷大观测把滤波器锁死"。
      if (!filterHealthy(state.ekf)) {
        std::fprintf(stderr, "[lesson04] EKF update diverged (pos=%.2f) -> resetLock\n",
                     state.ekf.x.head<3>().norm());
        resetLock(state);
        selected = nullptr;
        measurement_used = false;
      } else if (measurement_used) {
        clampVelocity(state.ekf);  // 速度限幅
      }

      if (selected != nullptr && !state.vehicle_center_model) {
        // ---------------- 板中心模式：psi/omega 只作记录，不参与位置更新 ----------------
        // 位置由观测直接给出（lever=0），不会被偏航角误差横向拉扯。
        // psi 直接跟随观测板的方位角，用于画框时重建板姿态；
        // omega 用相邻帧同一块板的方位角变化做 EMA，作为将来换板时的初值。
        const double dpsi = wrapAngle(selected->plate_yaw - state.last_plate_yaw);
        if (state.has_last_observation && dt > 1e-4 &&
            std::abs(dpsi) < kObservedOmegaMaxStep) {
          const double omega_meas = dpsi / dt;
          state.omega_obs = (1.0 - kObservedOmegaAlpha) * state.omega_obs +
                            kObservedOmegaAlpha * omega_meas;
        }
        state.ekf.x(6) = selected->plate_yaw;
        state.ekf.x(7) = state.omega_obs;
        state.ekf.P(6, 6) = 0.05 * 0.05;  // 偏航由观测直接给出，视为高置信
      } else if (selected != nullptr) {
        // ---------------- 车体中心模型：目标是否已经转停 ----------------
        if (switch_occurred) {
          state.vehicle_model_hold_frames = kVehicleModelHoldFrames;
        } else if (state.vehicle_model_hold_frames > 0) {
          --state.vehicle_model_hold_frames;
        } else if (std::abs(state.ekf.x(7)) < kVehicleModelExitOmega) {
          // 保持帧数用完且角速度已很小：切回板中心模型。
          // 状态量 c 从"车体中心"换算成"当前被跟踪板的中心"：c = c + Rz(psi)*lever。
          state.ekf.x.head<3>() =
              TargetEkf::armorPosition(state.ekf.x.head<3>(), state.ekf.x(6), lever_body);
          state.vehicle_center_model = false;
          state.omega_obs = state.ekf.x(7);
          if (debugEnabled()) {
            std::fprintf(stderr, "[dbg]   back to plate-center model (omega=%.2f)\n",
                         state.ekf.x(7));
          }
        }
      }
    }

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
        // 看到板子但没被采用的情况由下面的 LOST 看门狗统一计数
        break;
      case TrackPhase::kDetecting: {
        // 滑窗命中计数：命中记 1、丢帧记 0，窗口内命中数达标即锁定。
        // 目标硬锁：编号一旦确定就不再改动；只有当前编号未知时才从本帧观测采纳。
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
          // 整个窗口都没有达到锁定条件：放弃这次候选，回到 LOST 重新挑板。
          // 直接 resetLock，保证回到 LOST 时滤波器一定是干净的。
          resetLock(state);
        }
        break;
      }
      case TrackPhase::kTracking:
        if (measurement_used) {
          state.last_seen_time = timestamp;
        } else {
          // 门限拒绝：大概率是误检，保持 TRACKING，不污染滤波器
        }
        break;
      case TrackPhase::kTempLost:
        // 重新看到并成功用上了观测就立刻回到 TRACKING，不做任何额外等待，
        // 避免明明能看到板子却卡在 TEMP_LOST（cond=0）。
        if (measurement_used) {
          state.phase = TrackPhase::kTracking;
          state.last_seen_time = timestamp;
        }
        break;
    }
  } else {
    // 本帧没有任何可用观测
    switch (state.phase) {
      case TrackPhase::kDetecting: {
        // 没看到任何板：同样记入滑窗；窗口内命中够多仍可锁定（用 EKF 外推），
        // 否则退回 LOST 重新挑板。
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
        state.phase = TrackPhase::kTempLost;
        state.temp_lost_since = timestamp;
        // 进入 TEMP_LOST：只用 EKF 外推；一旦重新看到同一块板就立刻恢复观测更新。
        break;
      case TrackPhase::kTempLost: {
        const double lost_sec =
            std::chrono::duration<double>(timestamp - state.temp_lost_since).count();
        if (lost_sec > kTempLostGraceSec) resetLock(state);
        break;
      }
      case TrackPhase::kLost:
        // 一帧都没看到：交给下面的 LOST 看门狗计数
        break;
    }
  }

  // TEMP_LOST 超时也可能在本帧走到（上一帧已进入 TEMP_LOST 且本帧仍未观测到）
  if (state.phase == TrackPhase::kTempLost) {
    const double lost_sec = std::chrono::duration<double>(timestamp - state.temp_lost_since).count();
    if (lost_sec > kTempLostGraceSec) resetLock(state);
  }

  // ---------------- LOST 看门狗 ----------------
  // 无论本帧是"没看到板"还是"看到了但没用上"，只要处于 LOST 且没有有效观测就累加；
  // 连续 kLostWatchdogFrames 帧没有有效观测时强制清空滤波器。
  // 这样即使有某种残留的病态状态（NaN、发散、错误的锁定编号）让选板一直失败，
  // 也会在固定帧数内被彻底清掉，回到干净的 LOST -> DETECTING -> TRACKING 路径。
  if (state.phase == TrackPhase::kLost) {
    if (measurement_used) {
      state.lost_watchdog_frames = 0;
    } else {
      ++state.lost_watchdog_frames;
      if (state.lost_watchdog_frames >= kLostWatchdogFrames) {
        std::fprintf(stderr, "[lesson04] LOST watchdog fired after %d frames -> resetLock\n",
                     state.lost_watchdog_frames);
        resetLock(state);
      }
    }
  } else {
    state.lost_watchdog_frames = 0;
  }

  // ---------------- 目标硬锁（ID Lock）超时解锁 ----------------
  // 处于锁定态（TRACKING / TEMP_LOST）且锁定编号已知时：
  //   - 本帧成功用上了该编号观测  -> 计数清零；
  //   - 本帧没有用上（丢检，或被硬锁挡掉的其他编号观测）-> 累加；
  // 连续 kIdLockLostFrames 帧都没有用上，说明目标确实跑掉了：
  // 强制解除锁定（清空 locked_class_id）并 resetLock，下一帧即可重新挑选目标。
  // 注意：短暂丢检期间锁定的 ID 保持不变，即使视野里出现别的编号也不会更新 EKF。
  const bool id_locked = state.locked_class_id >= 1;
  if (id_locked && (state.phase == TrackPhase::kTracking ||
                    state.phase == TrackPhase::kTempLost)) {
    if (measurement_used) {
      state.locked_lost_frames = 0;
    } else {
      ++state.locked_lost_frames;
      if (state.locked_lost_frames >= kIdLockLostFrames) {
        std::fprintf(stderr,
                     "[lesson04] ID LOCK timeout: id=%d lost %d frames -> unlock & resetLock\n",
                     state.locked_class_id, state.locked_lost_frames);
        resetLock(state);  // 内部会把 locked_class_id 清成 -1，即解除硬锁
      }
    }
  } else {
    state.locked_lost_frames = 0;
  }

  // ---------------- 5. 保存本帧观测（画框 / 下一帧关联） ----------------
  // 只要本帧有合法观测就保存，即使它没有被 EKF 采用（例如换板盲推期）。
  // 这样画框用的板朝向、尺寸、板心位置始终是最新的，盲推期间框也不会被拉歪。
  if (selected != nullptr) {
    state.has_last_observation = true;
    state.last_armor = selected->armor;
    state.last_rvec = selected->rvec;
    state.last_tvec_camera = selected->tvec_camera;
    state.last_half_w = selected->half_w;
    state.last_half_h = selected->half_h;
    state.last_lever_body = lever_body;
    state.last_plate_yaw = selected->plate_yaw;
  }

  // ---------------- 6. 真值与误差对比 ----------------
  // truth 已在第 1 步构建（用于大小板尺寸判定），这里直接复用。
  if (debugEnabled() && truth.valid && !candidates.empty()) {
    for (const ArmorObservation& c : candidates) {
      Eigen::Vector3d truth_center;
      if (!nearestTruthArmor(truth, c.tvec_camera, 2.0, truth_center)) continue;
      std::fprintf(stderr,
                   "[dbg]   cmp pnp=(%.3f %.3f %.3f)|%.3f| truth=(%.3f %.3f %.3f)|%.3f| "
                   "ratio=%.4f big=%d cls=%d\n",
                   c.tvec_camera.x(), c.tvec_camera.y(), c.tvec_camera.z(), c.tvec_camera.norm(),
                   truth_center.x(), truth_center.y(), truth_center.z(), truth_center.norm(),
                   c.tvec_camera.norm() / truth_center.norm(), static_cast<int>(c.armor.large_armor),
                   c.armor.class_id);
    }
    std::fprintf(stderr, "[dbg]   truth armors=%zu\n", truth.armor_centers_camera.size());
  }
  if (debugEnabled() && !truth.valid) {
    std::fprintf(stderr, "[dbg] truth invalid: gt.valid=%d frames=%zu\n",
                 static_cast<int>(state.ground_truth.valid), state.ground_truth.transforms.size());
    for (const TfTransform& item : state.ground_truth.transforms) {
      std::fprintf(stderr, "[dbg]   tf %s <- %s\n", item.parent.c_str(), item.child.c_str());
    }
  }
  state.has_pnp_error = false;
  state.has_prediction_error = false;
  state.has_estimated_box = false;
  state.has_predicted_box = false;
  state.prediction_valid = false;
  // 注意：suppress_prediction_box 只在换板那一帧被置位，由下面的预测分支消费后复位。

  if (measurement_used && selected != nullptr) {
    Eigen::Vector3d truth_center;
    if (nearestTruthArmor(truth, selected->tvec_camera, kTruthAssociateGateM, truth_center)) {
      if (debugEnabled()) {
        const Eigen::Vector3d err_cam = selected->tvec_camera - truth_center;
        // 同时比较"真值投影到图像的中心"与"检测四点中心"，区分是图像口径还是 tf 口径的问题
        const cv::Vec3d zero_rvec(0.0, 0.0, 0.0);
        std::vector<cv::Point2f> truth_px;
        const cv::Vec3d truth_t(truth_center.x(), truth_center.y(), truth_center.z());
        cv::projectPoints(std::vector<cv::Point3f>{cv::Point3f(0.f, 0.f, 0.f)}, zero_rvec, truth_t,
                          calibration.matrix, calibration.distortion, truth_px);
        const cv::Point2f quad_center = (selected->armor.corners[0] + selected->armor.corners[1] +
                                         selected->armor.corners[2] + selected->armor.corners[3]) * 0.25f;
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

      // 维护"真值节点偏置"的滑动平均估计（相机系）。它只是一个几何口径修正，
      // 用于把预测误差里的固定偏置剥掉；滤波器完全不知道它的存在。
      const Eigen::Vector3d bias = selected->tvec_camera - truth_center;
      if (!state.has_truth_bias) {
        state.truth_bias_camera = bias;
        state.has_truth_bias = true;
      } else {
        state.truth_bias_camera = 0.9 * state.truth_bias_camera + 0.1 * bias;
      }
    }
  }

  // ---------------- 7. 250 ms 预测与到点比对 ----------------
  const bool tracking = state.phase == TrackPhase::kTracking ||
                        state.phase == TrackPhase::kTempLost;

  // 画框前的一致性检查：投影框用的板朝向来自"上一次有效观测"，而预测/估计位置来自
  // 当前偏航状态。若两者相差过大（例如刚换板、或目标在 TEMP_LOST 期间持续旋转而
  // 没有新观测），继续用旧朝向投影就会得到一个被拉歪的框，因此直接不画。
  // 这里不再据此禁画：一致性差时最多框略歪，仍然比完全不画更有用。
  const bool plate_orientation_consistent = state.has_last_observation;

  // ---------------- 7-0. 侧面视角的框基准切换（纯可视化） ----------------
  // 问题：EKF 推算的是装甲板（车体）的 3D 几何中心，而神经网络绿框是"可见面积"的
  // 2D 图像中心。目标转到接近侧面时透视形变很大，两者在画面上会明显错位。
  // 处理：用当前偏航角判断视角。板外法线相对相机视线的夹角超过 45° 即视为侧面，
  //   - 侧面（|yaw| > 45°）：黄框/橙框的基准点直接用本帧绿框中心（强行对齐），
  //   - 正面/小角度（|yaw| <= 45°）：继续用 EKF 的 3D 投影点，保留平滑预测的连贯性。
  // 只影响画框位置，不改任何滤波/预测数值；侧面时橙框相对绿框中心的偏移
  // 取"预测板中心投影 - 估计板中心投影"的像素位移，保证仍能看出 250 ms 的预测方向。
  bool side_view = false;
  double side_yaw_deg = 0.0;
  if (state.ekf.initialized) {
    // 板外法线在世界系：Rz(psi) * (1,0,0)；转到相机系后与视线（相机 +z 轴反向）比较。
    //   n_cam ≈ (0,0,-1) -> 正对相机，夹角 0°
    //   n_cam ≈ (±1,0,0) -> 侧对相机，夹角 90°
    const Eigen::Vector3d normal_world(std::cos(state.ekf.x(6)), std::sin(state.ekf.x(6)), 0.0);
    const Eigen::Vector3d normal_camera = world_from_camera.transpose() * normal_world;
    side_yaw_deg =
        rad2deg(std::atan2(std::abs(normal_camera.x()), std::max(-normal_camera.z(), 1e-6)));
    side_view = side_yaw_deg > kSideViewYawDeg;
  }
  // 绿框（本帧是否检到）中心；没检到时为 NaN，下面按不可用处理
  cv::Point2f detection_center(std::numeric_limits<float>::quiet_NaN(),
                               std::numeric_limits<float>::quiet_NaN());
  const bool has_detection_center = selected != nullptr;
  if (has_detection_center) {
    detection_center = cv::Point2f(0.f, 0.f);
    for (const cv::Point2f& p : selected->armor.corners) detection_center += p;
    detection_center *= 0.25f;
  }

  // 把一组四边形角点整体平移（侧面对齐用）
  const auto shiftQuad = [](const std::array<cv::Point2f, 4>& quad, cv::Point2f delta) {
    std::array<cv::Point2f, 4> out{};
    for (int i = 0; i < 4; ++i) out[i] = quad[i] + delta;
    return out;
  };
  // 把相机系下的单个 3D 点投影到像素（用于求 EKF 板中心的图像位置）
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
  // EKF 估计的板中心在图像上的投影位置（侧面视角对齐的参照点）
  cv::Point2f ekf_center_px(std::numeric_limits<float>::quiet_NaN(),
                            std::numeric_limits<float>::quiet_NaN());
  bool has_ekf_center_px = false;
  if (state.ekf.initialized) {
    const Eigen::Vector3d p_armor_world =
        state.vehicle_center_model
            ? TargetEkf::armorPosition(state.ekf.x.head<3>(), state.ekf.x(6),
                                       state.last_lever_body)
            : state.ekf.x.head<3>();
    const Eigen::Vector3d p_camera = extrinsic.gimbalToCamera(imu_q.inverse() * p_armor_world);
    ekf_center_px = projectPointPx(p_camera);
    has_ekf_center_px = std::isfinite(ekf_center_px.x) && std::isfinite(ekf_center_px.y);
  }
  // 侧面视角对齐的整体像素位移：把 EKF 估计中心挪到本帧绿框中心上。
  // EKF 黄框与 PRED 橙框都套用同一个位移，因此橙框相对黄框的"预测位移"完全保留。
  const bool align_to_detection =
      side_view && has_detection_center && has_ekf_center_px;
  const cv::Point2f side_shift =
      align_to_detection ? (detection_center - ekf_center_px) : cv::Point2f(0.f, 0.f);
  // 记录给左下角面板显示（只读，不参与任何计算）
  state.has_side_view_align = align_to_detection;
  state.side_view_yaw_deg = side_yaw_deg;

  // 7a. 用"本帧"的真值结算上一帧刚挂起的预测。
  // 预测是在 t0 时刻算出的 t0+n 位置，而它到点时（due <= t）当前帧的真值对应的是 t，
  // 因此只有等到 due 的那个图像帧（本帧）拿到真值后比较，才是"n 毫秒后的预测 vs 真值"。
  if (truth.valid) {
    while (!state.pending_prediction_errors.empty()) {
      const PendingPredictionError pending = state.pending_prediction_errors.front();
      state.pending_prediction_errors.pop_front();

      Eigen::Vector3d truth_center;
      if (!nearestTruthArmor(truth, pending.position_camera, kTruthAssociateGateM, truth_center)) {
        continue;  // 真值里找不到对应板（可能已被移出视野），跳过
      }

      // 真值装甲节点相对检测关键点中心存在一个固定偏置（见 nearestTruthArmor 的说明），
      // 若直接用三维距离，预测误差会被这个常数"淹没"。因此这里把误差扣掉偏置：
      // 用本帧实测观测（同一块板的 PnP 位置）作为偏置的实时估计，
      // 再比较"预测位置"与"真值位置 + 偏置"。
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

      // 像素误差：预测中心与"真值+偏置"都投影到图像上（点投影与 rvec 无关）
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

      // 平滑：最近 kPredictionErrorWindow 次预测误差的均值，更稳定
      state.prediction_error_history.push_back(state.prediction_error_mm);
      while (state.prediction_error_history.size() > kPredictionErrorWindow) {
        state.prediction_error_history.pop_front();
      }
      double sum = 0.0;
      for (double v : state.prediction_error_history) sum += v;
      state.prediction_error_avg_mm = sum / static_cast<double>(state.prediction_error_history.size());

      // 与到点时的实测比较（若本帧也检到了同一块板），作为自洽检查
      if (has_bias && measurement_used && selected != nullptr) {
        state.prediction_error_to_measure_mm =
            (selected->tvec_camera - pending.position_camera).norm() * 1000.0;
      }
    }
  }

  if (tracking && state.ekf.initialized && state.has_last_observation) {
    // 7b. 本帧到点的预测移到"待结算"队列（下一帧拿到 due 时刻真值后计算误差）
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

    // 生成新预测（旋转模型）：
    //   1) 平移通道匀速外推车体中心：c_pred = c + v * n
    //   2) 偏航通道匀角速度外推板方位角：psi_pred = psi + omega * n
    //   3) 再由"车体中心 + 偏航角"反推 250 ms 后同一块板的位置：
    //        p_armor_pred = c_pred + Rz(psi_pred) * lever
    //   不要直接外推板中心，否则目标原地旋转时板中心会被线性外推甩到车体外侧。
    PredictionRecord record;
    record.due = timestamp + std::chrono::duration_cast<Clock::duration>(
                                 std::chrono::duration<double>(kPredictionHorizonSec));
    const Eigen::Vector3d c_pred =
        state.ekf.x.head<3>() + state.ekf.x.segment<3>(3) * kPredictionHorizonSec;
    double psi_pred = state.ekf.x(6) + state.ekf.x(7) * kPredictionHorizonSec;
    record.center_world = c_pred;
    // 板中心模式：状态量 c 就是板中心，预测直接 c + v*n，lever 置零；
    // 偏航角只按 omega_obs 外推用于重建板姿态（目标基本不转时框不会歪）。
    // 车体中心模式：c 是车体中心，板位由 c_pred + Rz(psi_pred)*lever 反推，
    // 目标原地旋转时框沿圆周推进，不会甩到车体外侧。
    Eigen::Vector3d lever_pred = Eigen::Vector3d::Zero();
    if (state.vehicle_center_model) {
      lever_pred = state.last_lever_body;
    } else {
      psi_pred = state.ekf.x(6) + state.omega_obs * kPredictionHorizonSec;
    }
    record.yaw = psi_pred;
    record.position_world = TargetEkf::armorPosition(c_pred, psi_pred, lever_pred);
    record.position_camera = extrinsic.gimbalToCamera(imu_q.inverse() * record.position_world);
    // ---------------- 预测时刻的板姿态：按预测 Yaw 重新生成标准 3D 模型 ----------------
    // 不要直接把上一帧的 rvec 套用到预测位置：那个旋转对应的是"上一帧的板姿态"，
    // 目标平移/旋转后，板在相机中的透视朝向已经变了，硬套会把框拉长、压扁。
    //
    // 正确做法：由预测偏航角 psi_pred 重建一个"标准装甲板"的 3D 姿态：
    //   - 板外法线方向 = Rz(psi_pred) * (1,0,0)（psi 就是板法线方位角）
    //   - 板面竖直：板坐标系 y 轴朝下（世界 -z）
    //   - 由右手系得到板坐标系 x 轴，组成 R_b2w，再换算到相机系投影
    // 这样框的长宽比恒为真实板尺寸，透视只由预测位置/姿态决定，不会被拉变形。
    const Eigen::Matrix3d R_b2w = plateWorldRotationFromYaw(psi_pred);
    const Eigen::Matrix3d R_b2c = world_from_camera.transpose() * R_b2w;
    record.rvec = rotationToRvec(R_b2c);
    record.half_w = state.last_half_w;
    record.half_h = state.last_half_h;

    state.predictions.push_back(record);
    while (state.predictions.size() > kMaxPendingPredictions) state.predictions.pop_front();

    // 预测框：用"按预测 Yaw 重建的板姿态"与"反推出来的板中心"投影
    state.has_predicted_box = false;
    state.prediction_valid = false;
    if (!state.suppress_prediction_box) {
      state.predicted_box = projectPlate(record.rvec, record.position_camera, state.last_half_w,
                                         state.last_half_h, calibration);
      // 形状/长宽比对齐绿框：投影只负责给出框中心（预测板中心），
      // 尺寸与倾角直接沿用当前检测框，保证与画面里的装甲板尺寸一致。
      if (state.has_last_observation) {
        state.predicted_box =
            matchReferenceShape(state.predicted_box, state.last_armor.corners);
      }
      // 侧面视角：整体平移到绿框中心（黄框、橙框用同一个位移，预测位移不变）
      if (align_to_detection) {
        state.predicted_box = shiftQuad(state.predicted_box, side_shift);
      }
      state.has_predicted_box = true;
      state.prediction_valid = true;
    }
    state.suppress_prediction_box = false;
  } else {
    // 不跟踪时清空预测队列，避免下次锁定拿旧记录去比对
    state.predictions.clear();
    state.pending_prediction_errors.clear();
    state.suppress_prediction_box = false;
  }

  // EKF 估计框（黄色）：把滤波后的"车体中心 + 偏航角"反推成板位置，再投影回图像。
  // 注意这里同样不能直接用状态里的位置当作板中心。
  if (state.ekf.initialized && plate_orientation_consistent) {
    // 板中心模式：状态量 c 即板中心；车体中心模式：由 c + Rz(psi)*lever 反推板中心。
    const Eigen::Vector3d p_armor_world =
        state.vehicle_center_model
            ? TargetEkf::armorPosition(state.ekf.x.head<3>(), state.ekf.x(6),
                                       state.last_lever_body)
            : state.ekf.x.head<3>();
    const Eigen::Vector3d p_camera = extrinsic.gimbalToCamera(imu_q.inverse() * p_armor_world);
    // 与预测框保持一致：姿态也由当前偏航状态重建标准 3D 板模型，而不是套用观测 rvec，
    // 这样两个框的形状都由真实板尺寸决定，不会因为观测角点的透视差异而形状不一致。
    const Eigen::Matrix3d R_b2w_est = plateWorldRotationFromYaw(state.ekf.x(6));
    const cv::Vec3d rvec_est = rotationToRvec(world_from_camera.transpose() * R_b2w_est);
    state.estimated_box =
        projectPlate(rvec_est, p_camera, state.last_half_w, state.last_half_h, calibration);
    // 与绿框同形状：投影只给出框中心（EKF 估计的板中心），尺寸/倾角沿用检测框。
    if (state.has_last_observation) {
      state.estimated_box = matchReferenceShape(state.estimated_box, state.last_armor.corners);
    }
    // 侧面视角：整体平移到绿框中心（与橙框共用同一个位移，保证两框相对位置不变）
    if (align_to_detection) {
      state.estimated_box = shiftQuad(state.estimated_box, side_shift);
    }
    state.has_estimated_box = true;
  }

  // ---------------- 8. 控制台摘要（每帧不做，避免刷屏拖慢演示） ----------------
  if (state.phase != phase_before) {
    std::fprintf(stderr, "[lesson04] state %s -> %s (class=%d)\n", phaseName(phase_before),
                 phaseName(state.phase), state.locked_class_id);
    state.has_log_time = false;
  }
  const double since_log =
      state.has_log_time ? std::chrono::duration<double>(timestamp - state.last_log_time).count()
                         : 1e9;
  if (state.has_log_time && since_log >= 1.0) {
    std::fprintf(stderr,
                 "[lesson04] %s range=%.3fm v=%.2f m/s pnp_3d=%.1fmm pnp_range=%+.1fmm "
                 "pred=%.1fmm\n",
                 phaseName(state.phase), state.ekf.x.head<3>().norm(),
                 state.ekf.x.segment<3>(3).norm(), state.has_pnp_error ? state.pnp_error_mm : -1.0,
                 state.has_pnp_error ? state.pnp_range_error_mm : 0.0,
                 state.has_prediction_error ? state.prediction_error_mm : -1.0);
    state.last_log_time = timestamp;
  }
  if (!state.has_log_time) {
    state.last_log_time = timestamp;
    state.has_log_time = true;
  }

  // ---------------- 9. 输出 ----------------
  if (!tracking || !state.ekf.initialized) return std::nullopt;

  Target target;
  // 对第五讲（瞄准）而言，需要打的是"装甲板中心"而不是"车体中心"：
  // 板中心模式下状态量 c 就是板中心；车体中心模式下用 c + Rz(psi)*lever 反推。
  target.position =
      state.vehicle_center_model
          ? TargetEkf::armorPosition(state.ekf.x.head<3>(), state.ekf.x(6),
                                     state.last_lever_body)
          : state.ekf.x.head<3>();
  // 速度取车体平移速度；旋转带来的切向速度在短飞行时间内由瞄准时刻的位置补偿即可。
  target.velocity = state.ekf.x.segment<3>(3);
  if (!target.position.allFinite() || !target.velocity.allFinite()) {
    resetLock(state);
    return std::nullopt;
  }
  return target;
}

// ===========================================================================
//                          可视化（画在相机画面上）
// ===========================================================================
void lesson04_draw_tracking(cv::Mat& image, const TrackingState& state) {
  if (image.empty()) return;

  // 框：黄 = EKF 当前估计，橙 = 250 ms 后预测
  if (state.has_estimated_box) {
    drawQuad(image, state.estimated_box, kColorEstimated, "EKF");
  }
  if (state.has_predicted_box) {
    drawQuad(image, state.predicted_box, kColorPredicted, "PRED 250ms");
  }

  // 左下角信息面板
  char line0[128];
  char line1[160];
  char line2[160];
  char line3[160];
  char line4[160];

  // MODEL 告诉演示者当前用的是哪种状态基准：
  //   plate      = 板中心模型（常态平移，框直接咬住检测到的装甲板中心）
  //   vehicle    = 车体中心模型（旋转换板态，板位由车体中心 + 偏航角反推）
  // VIEW 显示当前画框基准：front = EKF 3D 投影点；side = 已对齐到检测框中心。
  const bool side_view = state.has_side_view_align;
  const double side_view_deg = state.side_view_yaw_deg;
  std::snprintf(line0, sizeof(line0), "STATE %s   MODEL %s   VIEW %s %.0fdeg   n=%dms",
                phaseName(state.phase), state.vehicle_center_model ? "vehicle" : "plate",
                side_view ? "side" : "front", side_view_deg,
                static_cast<int>(kPredictionHorizonSec * 1000.0));

  if (state.ekf.initialized) {
    std::snprintf(line1, sizeof(line1), "EKF pos(m) x=%+.3f y=%+.3f z=%+.3f",
                  state.ekf.x(0), state.ekf.x(1), state.ekf.x(2));
    std::snprintf(line2, sizeof(line2), "EKF vel(m/s) vx=%+.3f vy=%+.3f vz=%+.3f",
                  state.ekf.x(3), state.ekf.x(4), state.ekf.x(5));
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
    // 第一项：扣掉真值节点固定偏置后的预测误差（主指标）
    // 第二项：预测位置与"到点时刻实测位置"的差（不含任何真值口径问题，自洽检查）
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

  // 半透明黑底，保证白字在亮场上也能看清。
  // 只对面板区域做副本混合，避免每帧拷贝整张图像。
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
