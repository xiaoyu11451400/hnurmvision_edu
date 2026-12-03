#include "lessons.hpp"
#include "io_context.hpp"
#include "shot_trace_logger.hpp"
#include <opencv2/highgui.hpp>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <pthread.h>
#include <sched.h>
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
  // /tf 真值装甲板中心（世界系），只交给 shot_trace 做离线误差分析。
  bool has_truth_world = false;
  training::TimePoint truth_time{};
  std::vector<Eigen::Vector3d, Eigen::aligned_allocator<Eigen::Vector3d>> truth_world;
};

double msBetween(training::TimePoint later, training::TimePoint earlier) {
  return std::chrono::duration<double, std::milli>(later - earlier).count();
}

double secondsBetween(training::TimePoint later, training::TimePoint earlier) {
  return std::chrono::duration<double>(later - earlier).count();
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

  // 逐发瞄准快照 + 事后弹道误差；SHOT_TRACE=1 时写 logs/shot_trace.csv。
  training::ShotTraceLogger shot_trace(training::shot_trace_enabled(), "logs/shot_trace.csv");

  // ---------------- 1. 取图线程：持续 spin，保证 /image_raw 和反馈都不积压 ----------------
  std::thread capture_thread([&] {
    while (!stop.load(std::memory_order_relaxed)) {
      auto input = devices.read();
      if (input) {
        frames.put(std::move(*input));  // 只保留最新帧，推理慢时自动丢旧帧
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

      TrackingResult out;
      out.target = target;
      out.timestamp = input.timestamp;
      out.bullet_speed = input.bullet_speed;
      out.inference_ms = inference_ms;
      out.has_truth_world = tracking.has_truth_world;
      out.truth_time = tracking.truth_world_time;
      out.truth_world = tracking.truth_armors_world;
      results.put(std::move(out));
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
    auto next_tick = training::Clock::now();

    // 控制线程稳定性：尝试实时优先级（无 CAP_SYS_NICE 时自动放弃），
    // CONTROL_JITTER=1 时每秒打印单拍耗时，定位"卡一下"的来源。
    const bool measure_jitter = std::getenv("CONTROL_JITTER") != nullptr;
    if (std::getenv("CONTROL_RT") != nullptr) {
      sched_param sp{};
      sp.sched_priority = 10;
      if (pthread_setschedparam(pthread_self(), SCHED_FIFO, &sp) != 0 && measure_jitter) {
        std::fprintf(stderr, "[control] RT priority unavailable (need CAP_SYS_NICE)\n");
      }
    }
    auto last_tick = training::Clock::now();
    auto jitter_since = last_tick;
    double jitter_max_ms = 0.0;
    int jitter_over10 = 0;
    int jitter_ticks = 0;

    while (!stop.load(std::memory_order_relaxed)) {
      TrackingResult fresh;
      if (results.take_new(seen, fresh)) {
        latest = std::move(fresh);
        has_result = true;
        if (latest.has_truth_world) {
          shot_trace.add_truth(latest.truth_time, latest.truth_world);
        }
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
      if (measure_jitter) {
        const double tick_ms = msBetween(now, last_tick);
        last_tick = now;
        jitter_max_ms = std::max(jitter_max_ms, tick_ms);
        if (tick_ms > 10.0) ++jitter_over10;
        ++jitter_ticks;
        if (secondsBetween(now, jitter_since) >= 1.0) {
          std::fprintf(stderr, "[control] ticks=%d max=%.1fms over10ms=%d\n", jitter_ticks,
                       jitter_max_ms, jitter_over10);
          jitter_since = now;
          jitter_max_ms = 0.0;
          jitter_over10 = 0;
          jitter_ticks = 0;
        }
      }
      const training::Command command = training::lesson05_aiming(inputs, now, aim);
      devices.write(command);

      // 预测速度优先用正弦模型在当前时刻的导数；否则用短时运动模型速度。
      Eigen::Vector3d predicted_velocity = aim.motion_velocity;
      if (aim.sinusoid_valid) {
        const double w = aim.sinusoid_omega;
        const double t = secondsBetween(now, aim.sinusoid_ref);
        predicted_velocity =
            aim.sinusoid_axis *
            (w * (aim.sinusoid_sin * std::cos(w * t) - aim.sinusoid_cos * std::sin(w * t)));
      }
      shot_trace.update(now, command, aim.telemetry, inputs.gimbal, predicted_velocity,
                        aim.sinusoid_valid ? aim.sinusoid_rms
                                           : std::numeric_limits<double>::quiet_NaN());

      {
        std::lock_guard<std::mutex> lock(telemetry_mutex);
        telemetry = aim.telemetry;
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
