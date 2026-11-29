#pragma once
#include "config.hpp"
#include "types.hpp"

#include <builtin_interfaces/msg/time.hpp>
#include <hnurm_interfaces/msg/vision_recv_data.hpp>
#include <hnurm_interfaces/msg/vision_send_data.hpp>
#include <opencv2/core.hpp>
#include <rclcpp/context.hpp>
#include <rclcpp/executors/single_threaded_executor.hpp>
#include <rclcpp/node.hpp>
#include <rclcpp/publisher.hpp>
#include <rclcpp/subscription.hpp>
#include <sensor_msgs/msg/image.hpp>
#include <tf2_msgs/msg/tf_message.hpp>

#include <cstdint>
#include <deque>
#include <memory>
#include <mutex>
#include <optional>
#include <utility>
#include <vector>

namespace training::io {
struct IoContext {
  explicit IoContext(Config cfg) : config(std::move(cfg)) {}

  Config config;
  void open();
  std::optional<SensorData> read();
  void write(const Command& command);
  void close();

  // 最新云台反馈（线程安全）。第五讲控制线程用它做云台响应/对准门控；
  // 时间戳用于估计通信延迟。
  GimbalState gimbal_state() const;

 private:
  using ImageMsg = sensor_msgs::msg::Image;
  using RecvMsg = hnurm_interfaces::msg::VisionRecvData;
  using SendMsg = hnurm_interfaces::msg::VisionSendData;
  using TfMsg = tf2_msgs::msg::TFMessage;

  void on_image(ImageMsg::ConstSharedPtr msg);
  void on_feedback(RecvMsg::ConstSharedPtr msg);
  void on_tf(TfMsg::ConstSharedPtr msg);
  void publish_stop();

  // 云台反馈历史。图像时间戳与反馈时间戳各自独立，`read()` 里按图像时刻
  // 插值取姿态，而不是直接用"最新"反馈：云台跟踪目标时一直在转，若用比
  // 图像晚 30~50 ms 的姿态去把相机系观测转到世界系，会让运动目标的世界位置
  // 被额外旋转几度（3 m 处可达十几厘米），在换向/大幅机动时会污染 EKF 速度。
  struct GimbalSample {
    TimePoint time{};
    double yaw_deg = 0.0;
    double pitch_deg = 0.0;
    double roll_deg = 0.0;
  };
  bool gimbalAt(TimePoint t, double& yaw_deg, double& pitch_deg, double& roll_deg) const;
  std::deque<GimbalSample> gimbal_history_;

  rclcpp::Context::SharedPtr context_;
  rclcpp::Node::SharedPtr node_;
  std::unique_ptr<rclcpp::executors::SingleThreadedExecutor> executor_;
  rclcpp::Subscription<ImageMsg>::SharedPtr image_sub_;
  rclcpp::Subscription<RecvMsg>::SharedPtr recv_sub_;
  rclcpp::Subscription<TfMsg>::SharedPtr tf_sub_;
  rclcpp::Publisher<SendMsg>::SharedPtr send_pub_;

  mutable std::mutex mutex_;
  TimePoint feedback_time_{};
  cv::Mat latest_image_;  // CV_8UC3 BGR，像素内存与 ROS 消息无关
  TimePoint latest_image_time_{};
  std::uint64_t image_seq_ = 0;
  std::uint64_t delivered_seq_ = 0;

  // /tf 真值：仿真器每帧发布整棵树，这里只保留最新一条并记录其 ROS 时间戳。
  std::vector<TfTransform> latest_tf_;
  TimePoint latest_tf_time_{};
  bool tf_valid_ = false;

  bool feedback_valid_ = false;
  double gimbal_yaw_deg_ = 0.0;
  double gimbal_pitch_deg_ = 0.0;
  double gimbal_roll_deg_ = 0.0;
  double bullet_speed_mps_ = 0.0;
  std::uint8_t work_mode_ = 0;
  double mount_pitch_deg_ = 25.0;  // 由 camera_to_gimbal 推得，仿真车模为 25
};
}  // namespace training::io

//main.cpp 里是 IoContext devices{config};，显式构造函数接受 Config，花括号初始化仍然可用。
