#include "lessons.hpp"
#include "io_context.hpp"
#include <opencv2/highgui.hpp>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <optional>
#include <thread>
#include <utility>

namespace {
volatile std::sig_atomic_t interrupted = 0;
void on_signal(int) { interrupted = 1; }

// 第二讲的相机显示窗口：检测框和置信度直接画在这张画面的 Mat 上再输出
constexpr const char* kViewWindowName = "RoboMaster training";
constexpr int kKeyEsc = 27;

// 控制/通信线程的节拍。视觉只有 ~30 Hz，但云台指令和开火门控需要更高的更新率，
// 这样解算始终使用最新的云台反馈，而不是等下一帧图像。
constexpr auto kControlPeriod = std::chrono::microseconds(2000);  // 500 Hz
constexpr auto kIdleSleep = std::chrono::milliseconds(1);

// 只保留最新一份数据的线程间信箱：生产慢/消费快时丢掉旧值，绝不排队，
// 保证每一级拿到的都是"最新"而不是"最旧"。
template <typename T>
class LatestSlot {
 public:
  void put(T value) {
    std::lock_guard<std::mutex> lock(mutex_);
    value_ = std::move(value);
    has_value_ = true;
    ++sequence_;
  }

  bool take_new(std::uint64_t& seen, T& out) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (!has_value_ || sequence_ == seen) return false;
    seen = sequence_;
    out = std::move(*value_);
    value_.reset();
    has_value_ = false;
    return true;
  }

 private:
  std::mutex mutex_;
  std::optional<T> value_;
  bool has_value_ = false;
  std::uint64_t sequence_ = 0;
};

// 推理线程交给控制线程的结果。target 为 nullopt 表示第四讲本帧判定丢失。
struct TrackingResult {
  std::optional<training::Target> target;
  training::TimePoint timestamp{};
  double bullet_speed = 0.0;
  double inference_ms = 0.0;
};

double msBetween(training::TimePoint later, training::TimePoint earlier) {
  return std::chrono::duration<double, std::milli>(later - earlier).count();
}
}  // namespace

int main(int argc, char** argv) {
  std::signal(SIGINT, on_signal);
  std::signal(SIGTERM, on_signal);

  const auto config = training::load_config(argc > 1 ? argv[1] : "configs/simulation.yaml");
  const auto calibration = training::load_calibration(config);

  training::io::IoContext devices{config};
  training::TrackingState tracking;
  training::AimState aim;
  aim.ballistics.gravity = config.ballistics_gravity;
  aim.ballistics.drag_enabled = config.ballistics_drag;
  aim.ballistics.drag_k = config.ballistics_drag_k;

  devices.open();

  // 取图 -> 推理 -> 解算/通信 三级流水线。每一级通过 LatestSlot 只交换最新数据。
  LatestSlot<training::SensorData> frames;      // 取图线程 -> 推理线程
  LatestSlot<TrackingResult> results;           // 推理线程 -> 控制线程
  LatestSlot<cv::Mat> displays;                 // 推理线程 -> 显示线程(main)

  std::mutex telemetry_mutex;
  training::AimTelemetry telemetry;
  std::atomic<bool> stop{false};

  // ---------------- 1. 取图线程：持续 spin，保证 /image_raw 和反馈都不积压 ----------------
  std::thread capture_thread([&] {
    bool debug = std::getenv("LESSON05_DEBUG") != nullptr;
    auto last_log = training::Clock::now();
    int frames_seen = 0;
    double age_sum_ms = 0.0;
    while (!stop.load(std::memory_order_relaxed)) {
      auto input = devices.read();
      if (input) {
        const double age_ms = msBetween(training::Clock::now(), input->timestamp);
        ++frames_seen;
        age_sum_ms += age_ms;
        frames.put(std::move(*input));  // 只保留最新帧，推理慢时自动丢旧帧
        if (debug && msBetween(training::Clock::now(), last_log) >= 1000.0) {
          std::fprintf(stderr, "[capture] fps=%d avg_age=%.1fms\n", frames_seen,
                       age_sum_ms / std::max(frames_seen, 1));
          last_log = training::Clock::now();
          frames_seen = 0;
          age_sum_ms = 0.0;
        }
      } else {
        std::this_thread::sleep_for(kIdleSleep);
      }
    }
  });

  // ---------------- 2. 推理线程：第三讲检测 + 第四讲跟踪 ----------------
  std::thread inference_thread([&] {
    std::uint64_t seen = 0;
    training::SensorData input;
    while (!stop.load(std::memory_order_relaxed)) {
      if (!frames.take_new(seen, input)) {
        std::this_thread::sleep_for(kIdleSleep);
        continue;
      }

      // 第 4 讲的 /tf 真值只用于"解算值 / 预测值 vs 真值"的误差展示，
      // 先交给跨帧状态，再由 lesson04_tracking 内部读取。
      tracking.ground_truth = input.ground_truth;

      const auto started = training::Clock::now();
      const auto armors = training::lesson03_detection(input.image);
      // 先跟踪：PnP 使用未绘制的原始图像，绘制不会影响解算
      const auto target = training::lesson04_tracking(
          armors, input.timestamp, input.imu_q, calibration, tracking);
      const double inference_ms = msBetween(training::Clock::now(), started);

      // 检测框/置信度直接画在第二讲订阅得到的原始相机图像上（原地绘制）
      training::lesson03_draw_armors(input.image, armors);
      // 第 4 讲：EKF 估计框、250ms 预测框与左下角误差信息
      training::lesson04_draw_tracking(input.image, tracking);

      results.put(TrackingResult{target, input.timestamp, input.bullet_speed, inference_ms});
      displays.put(std::move(input.image));
    }
  });

  // ---------------- 3. 解算/通信线程：弹道 + 开火 + 发送 ----------------
  // 它按固定节拍运行，而不是跟着图像帧走：即使推理这一帧还没出结果，
  // 也会用上一帧目标和最新云台反馈继续预测，避免云台在等图时"停一下、动一下"。
  std::thread control_thread([&] {
    std::uint64_t seen = 0;
    TrackingResult latest;
    bool has_result = false;
    bool debug = std::getenv("LESSON05_DEBUG") != nullptr;
    auto last_log = training::Clock::now();
    auto next_tick = training::Clock::now();
    // 每秒钟统计一次开火门控各条件的通过率，用于判断"打不出去"卡在哪一环。
    int gate_ticks = 0;
    int gate_control = 0;
    int gate_aligned = 0;
    int gate_predicted = 0;
    int gate_coast = 0;
    int gate_shoot = 0;

    while (!stop.load(std::memory_order_relaxed)) {
      TrackingResult fresh;
      if (results.take_new(seen, fresh)) {
        latest = std::move(fresh);
        has_result = true;
      }

      training::AimInputs inputs;
      if (has_result) {
        inputs.target = latest.target;
        inputs.target_time = latest.timestamp;
        inputs.bullet_speed = latest.bullet_speed;
        inputs.inference_ms = latest.inference_ms;
      }
      inputs.gimbal = devices.gimbal_state();

      const auto now = training::Clock::now();
      const training::Command command = training::lesson05_aiming(inputs, now, aim);
      devices.write(command);

      {
        std::lock_guard<std::mutex> lock(telemetry_mutex);
        telemetry = aim.telemetry;
      }

      ++gate_ticks;
      if (aim.telemetry.control) ++gate_control;
      if (aim.telemetry.aligned) ++gate_aligned;
      if (aim.telemetry.target_predicted) ++gate_predicted;
      if (aim.telemetry.coasting) ++gate_coast;
      if (aim.telemetry.shoot) ++gate_shoot;

      if (debug && msBetween(now, last_log) >= 1000.0) {
        last_log = now;
        std::fprintf(stderr,
                     "[gate] ticks=%d ctrl=%d aligned=%d pred=%d coast=%d shoot=%d\n",
                     gate_ticks, gate_control, gate_aligned, gate_predicted, gate_coast,
                     gate_shoot);
        gate_ticks = gate_control = gate_aligned = gate_predicted = gate_coast = gate_shoot = 0;
        const double wall = std::chrono::duration<double>(
                                std::chrono::system_clock::now().time_since_epoch())
                                .count();
        std::fprintf(stderr,
                     "[lesson05] t=%.3f v0=%.1f dt1=%.1fms comm=%.1fms cmd=%.1fms "
                     "inf=%.1fms tf=%.0fms d=%.2fm h=%+.2fm vest=%.2f aest=%.2f "
                     "vekf=%.2f "
                     "pitch=%+.1f yaw=%+.1f gerr=%.2f/%.2fdeg ctrl=%d fire=%d "
                     "aligned=%d coast=%d pred=%d centered=%d "
                     "tgt=(%.2f %.2f %.2f) aim=(%.2f %.2f %.2f)\n",
                     wall, aim.telemetry.v0, aim.telemetry.obs_ms,
                     aim.telemetry.comm_ms, aim.telemetry.cmd_ms,
                     aim.telemetry.infer_ms,
                     aim.telemetry.flight_s * 1000.0,
                     aim.telemetry.distance, aim.telemetry.height,
                     aim.telemetry.v_est, aim.telemetry.a_est,
                     aim.telemetry.v_target,
                     aim.telemetry.pitch_deg, aim.telemetry.yaw_deg,
                     aim.telemetry.yaw_err_deg, aim.telemetry.pitch_err_deg,
                     static_cast<int>(aim.telemetry.control),
                     static_cast<int>(aim.telemetry.shoot),
                     static_cast<int>(aim.telemetry.aligned),
                     static_cast<int>(aim.telemetry.coasting),
                     static_cast<int>(aim.telemetry.target_predicted),
                     static_cast<int>(aim.telemetry.centered),
                     aim.telemetry.target_position.x(),
                     aim.telemetry.target_position.y(),
                     aim.telemetry.target_position.z(),
                     aim.telemetry.aim_point.x(), aim.telemetry.aim_point.y(),
                     aim.telemetry.aim_point.z());
      }

      next_tick += kControlPeriod;
      const auto after = training::Clock::now();
      if (next_tick > after) {
        std::this_thread::sleep_until(next_tick);
      } else {
        next_tick = after;
      }
    }
  });

  // ---------------- 4. 主线程：显示 + 键盘 ----------------
  cv::Mat display;
  std::uint64_t display_seen = 0;
  bool quit = false;

  while (!quit && !interrupted) {
    cv::Mat fresh;
    if (displays.take_new(display_seen, fresh)) {
      training::AimTelemetry snapshot;
      {
        std::lock_guard<std::mutex> lock(telemetry_mutex);
        snapshot = telemetry;
      }
      training::lesson05_draw_aiming(fresh, snapshot);
      display = std::move(fresh);
    }

    if (!display.empty() && config.display) {
      cv::imshow(kViewWindowName, display);
    }

    const int key = cv::waitKey(1);
    if (key == kKeyEsc || key == 'q' || key == 'Q') {
      quit = true;
    } else if (display.empty() || !config.display) {
      std::this_thread::sleep_for(kIdleSleep);
    }
  }

  stop.store(true);
  if (capture_thread.joinable()) capture_thread.join();
  if (inference_thread.joinable()) inference_thread.join();
  if (control_thread.joinable()) control_thread.join();

  // 干净退出：销毁所有 OpenCV 窗口（包括用户点 'X' 留下的僵尸窗口）
  cv::destroyAllWindows();
  devices.close();
  return 0;
}
