#include <memory>

#include "rclcpp/rclcpp.hpp"
#include "people_tracker/people_tracker.hpp"
#include <tf2_geometry_msgs/tf2_geometry_msgs.h>
#include <pcl_conversions/pcl_conversions.h>
#include <pcl/point_cloud.h>
#include <pcl/point_types.h>
#include <rclcpp/rclcpp.hpp>
#include "tf2_ros/transform_listener.h"
#include <tf2/transform_datatypes.h>
#include <tf2_ros/buffer.h>
#include <geometry_msgs/msg/pose.hpp>
#include <geometry_msgs/msg/transform_stamped.hpp>
#include <visualization_msgs/msg/marker_array.hpp>
#include <visualization_msgs/msg/marker.hpp>
#include "sensor_msgs/msg/point_cloud2.hpp"
#include "universal_point_cloud_tracker/obstacle_detector.hpp"
#include "people_tracker/people_tracker.hpp"
#include <functional>


using std::placeholders::_1;

class ObstacleTracker : public rclcpp::Node
{
  public:
    ObstacleTracker()
    : Node("obstacle_tracker")
    {
      auto qos = rclcpp::SensorDataQoS();
      subscription_ = this->create_subscription<sensor_msgs::msg::PointCloud2>(
      "obstacle_detector/coud_clusters", qos, std::bind(&ObstacleTracker::topic_callback, this, _1));
      tracker.reset(new hdl_people_tracking::PeopleTracker());
    }

  private:
    void topic_callback(const sensor_msgs::msg::PointCloud2::SharedPtr msg) const
    {
    //   RCLCPP_INFO(this->get_logger(), "I heard: '%s'", msg->data.c_str());
    pcl::PointCloud<pcl::PointXYZ>::Ptr raw_cloud(
      new pcl::PointCloud<pcl::PointXYZ>);
    pcl::fromROSMsg(*msg, *raw_cloud);

    tracker->predict(msg->header.stamp);
    tracker->correct(msg->header.stamp, cloudToBox(raw_cloud, 0));
    }
    rclcpp::Subscription<sensor_msgs::msg::PointCloud2>::SharedPtr subscription_;
    std::unique_ptr<hdl_people_tracking::PeopleTracker> tracker;
};

int main(int argc, char * argv[])
{
  rclcpp::init(argc, argv);
  rclcpp::spin(std::make_shared<ObstacleTracker>());
  rclcpp::shutdown();
  return 0;
}