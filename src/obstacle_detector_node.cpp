/* obstacle_detector_node.cpp

 * Copyright (C) 2021 SS47816

 * ROS Node for 3D LiDAR Obstacle Detection & Tracking Algorithms

**/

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
#include <geometry_msgs/msg/point.hpp>
#include "sensor_msgs/msg/point_cloud2.hpp"
#include "universal_point_cloud_tracker/obstacle_detector.hpp"
#include "people_tracker/people_tracker.hpp"
#include <functional>

namespace lidar_obstacle_detector {

// Pointcloud Filtering Parameters
bool USE_PCA_BOX = false;
bool USE_TRACKING = true;
float VOXEL_GRID_SIZE = 0.2;
Eigen::Vector4f ROI_MAX_POINT(70.0f, 30.0f, 1.0f, 0.0f);
Eigen::Vector4f ROI_MIN_POINT(-30.0f, -30.0f, -2.5f, 0.0f);
float GROUND_THRESH = 0.3;
float CLUSTER_THRESH = 0.6;
int CLUSTER_MAX_SIZE = 250;
int CLUSTER_MIN_SIZE = 10;
float DISPLACEMENT_THRESH = 1.0; 
float IOU_THRESH = 1.0;

class ObstacleDetectorNode : public rclcpp::Node {
 public:
  ObstacleDetectorNode();
  virtual ~ObstacleDetectorNode() {}

 private:
  size_t obstacle_id_;
  std::string bbox_target_frame_, bbox_source_frame_;
  std::vector<Box> prev_boxes_, curr_boxes_;
  std::shared_ptr<ObstacleDetector<pcl::PointXYZ>> obstacle_detector;
  std::shared_ptr<tf2_ros::Buffer> tf2_buffer;
//   tf2_ros::Buffer tf2_buffer = tf2_ros::Buffer(rclcpp::get_clock());
  std::shared_ptr<tf2_ros::TransformListener> tf2_listener;
//   tf2_ros::TransformListener tf2_listener;

  rclcpp::Subscription<sensor_msgs::msg::PointCloud2>::SharedPtr  sub_lidar_points;
  rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr pub_cloud_ground;
  rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr pub_cloud_clusters;
  rclcpp::Publisher<visualization_msgs::msg::MarkerArray>::SharedPtr marker_array_pub_;
  rclcpp::Publisher<visualization_msgs::msg::MarkerArray>::SharedPtr tracks_publisher;
  rclcpp::Publisher<visualization_msgs::msg::MarkerArray>::SharedPtr lost_tracks_publisher;
  std::unique_ptr<hdl_people_tracking::PeopleTracker> tracker;
  geometry_msgs::msg::Point other_pos_;
  double radius_;

visualization_msgs::msg::MarkerArray::ConstSharedPtr create_tracked_people_marker(const std_msgs::msg::Header& header);
  void lidarPointsCallback(
      const sensor_msgs::msg::PointCloud2::SharedPtr lidar_points);
  void publishClouds(
      const std::pair<pcl::PointCloud<pcl::PointXYZ>::Ptr,
                      pcl::PointCloud<pcl::PointXYZ>::Ptr> &&segmented_clouds,
      const std_msgs::msg::Header &header);
  // Method to transform boxes to marker arrays
  visualization_msgs::msg::Marker transformToMarkerArray(
      const Box &box, const std_msgs::msg::Header &header,
      const geometry_msgs::msg::PoseStamped &pose_transformed);  
  void publishDetectedObjects(
      std::vector<pcl::PointCloud<pcl::PointXYZ>::Ptr> &&cloud_clusters,
      const std_msgs::msg::Header &header);
  visualization_msgs::msg::MarkerArray::ConstSharedPtr create_lost_tracks_marker(const std_msgs::msg::Header &header);    
};

ObstacleDetectorNode::ObstacleDetectorNode() : Node("obstacle_detector_node") {
    // ---- declare the transform parameter with default value: [tx, ty, tz, roll, pitch, yaw] ----
    this->declare_parameter<std::vector<double>>("other_lidar.transform", {0.0, 0.0, 0.0, 0.0, 0.0, 0.0});
    // Radius parameter.
    this->declare_parameter<double>("other_lidar.radius", 10.0);
    // ---- read the transform parameter once at start-up ----
    std::vector<double> tf_param = this->get_parameter("other_lidar.transform").as_double_array();
    Eigen::Isometry3d transform = Eigen::Isometry3d::Identity();
    if (tf_param.size() == 6) {
         transform.translate(Eigen::Vector3d(tf_param[0], tf_param[1], tf_param[2]));
         transform.rotate(
             Eigen::AngleAxisd(tf_param[5], Eigen::Vector3d::UnitZ()) *
             Eigen::AngleAxisd(tf_param[4], Eigen::Vector3d::UnitY()) *
             Eigen::AngleAxisd(tf_param[3], Eigen::Vector3d::UnitX())
         );
    } else {
         RCLCPP_WARN(get_logger(), "Parameter 'other_lidar.transform' does not have 6 elements. Using identity transform.");
    }

     // Read the radius parameter.
    radius_ = this->get_parameter("other_lidar.radius").as_double();

    RCLCPP_INFO(get_logger(),
                "Using transform: tx: %.2f, ty: %.2f, tz: %.2f, roll: %.2f, pitch: %.2f, yaw: %.2f",
                transform.translation().x(), transform.translation().y(),
                transform.translation().z(),
                std::atan2(transform.rotation().z(), transform.rotation().w()),
                std::asin(-transform.rotation().x()),
                std::atan2(transform.rotation().y(), transform.rotation().w()));   
  auto qos = rclcpp::SensorDataQoS();              
  sub_lidar_points = this->create_subscription<sensor_msgs::msg::PointCloud2>(
      "/ouster/points", qos, std::bind(&ObstacleDetectorNode::lidarPointsCallback, this, std::placeholders::_1));
  pub_cloud_ground =
      this->create_publisher<sensor_msgs::msg::PointCloud2>("obstacle_detector/cloud_ground", 1);
  pub_cloud_clusters =
      this->create_publisher<sensor_msgs::msg::PointCloud2>("obstacle_detector/coud_clusters", 1);
  marker_array_pub_ = this->create_publisher<visualization_msgs::msg::MarkerArray>("/marker_array", 1);
  tracks_publisher = this->create_publisher<visualization_msgs::msg::MarkerArray>("/tracks", 1);
  lost_tracks_publisher = this->create_publisher<visualization_msgs::msg::MarkerArray>("/lost_tracks", 1);
  tracker.reset(new hdl_people_tracking::PeopleTracker());

  std::shared_ptr<rclcpp::Clock> clock = std::make_shared<rclcpp::Clock>(RCL_ROS_TIME);

  tf2_buffer = std::make_shared<tf2_ros::Buffer>(clock);
  tf2_listener = std::make_shared<tf2_ros::TransformListener>(*tf2_buffer);

  // Create point processor
  obstacle_detector = std::make_shared<ObstacleDetector<pcl::PointXYZ>>();
  obstacle_id_ = 0;
  bbox_target_frame_ = "hesai_lidar";
}

visualization_msgs::msg::MarkerArray::ConstSharedPtr ObstacleDetectorNode::create_lost_tracks_marker(
  const std_msgs::msg::Header &header
) {
   auto markers_ptr = std::make_shared<visualization_msgs::msg::MarkerArray>();
    visualization_msgs::msg::MarkerArray& markers = *markers_ptr;

    markers.markers.reserve(tracker->removed_people.size() + 1);
    markers.markers.resize(1);

    visualization_msgs::msg::Marker& boxes = markers.markers[0];
    boxes.header = header;
    boxes.action = visualization_msgs::msg::Marker::ADD;
    boxes.lifetime = rclcpp::Duration::from_seconds(1.0);  // ✅ ROS 2 duration

    boxes.ns = "boxes";
    boxes.type = visualization_msgs::msg::Marker::CUBE_LIST;
    boxes.colors.reserve(tracker->removed_people.size());
    boxes.points.reserve(tracker->removed_people.size());

    boxes.pose.position.z = 0.0f;
    boxes.pose.orientation.w = 1.0f;

    boxes.scale.x = 0.5;
    boxes.scale.y = 0.5;
    boxes.scale.z = 1.2;

    for (int i = 0; i < tracker->removed_people.size(); i++) {
        const auto& person = tracker->removed_people[i];
        // const auto& color = color_palette[person->id() % color_palette.size()];

        if (person->correctionCount() < 5) {
            continue;
        }

        if (person->in_other_fov(radius_)) {
          RCLCPP_DEBUG(rclcpp::get_logger("obstacle_detector_logger"), "handed person to the other sensor");
          continue;
        }

        std_msgs::msg::ColorRGBA rgba;
        rgba.r = 0.0;
        rgba.g = 1.0;
        rgba.b = 0.0;
        rgba.a = 0.6f;
        markers.markers[0].colors.push_back(rgba);

        geometry_msgs::msg::Point point;

        point.x = person->position().x();
        point.y = person->position().y();
        point.z = person->position().z();
        markers.markers[0].points.push_back(point);

        visualization_msgs::msg::Marker text;
        text.header = markers.markers[0].header;
        text.action = visualization_msgs::msg::Marker::ADD;
        text.lifetime = rclcpp::Duration::from_seconds(1.0);  // ✅ ROS 2 duration

        std::ostringstream ns_stream;
        ns_stream << "text" << person->id();
        text.ns = ns_stream.str();

        text.type = visualization_msgs::msg::Marker::TEXT_VIEW_FACING;
        text.scale.z = 0.5;

        text.pose.position = point;
        text.pose.position.z += 0.7;
        text.color.r = text.color.g = text.color.b = text.color.a = 1.0;

        std::ostringstream text_stream;
        text_stream << "id:" << person->id();
        text.text = text_stream.str();

        markers.markers.push_back(text);
    }

    return markers_ptr;
}

void ObstacleDetectorNode::lidarPointsCallback(
    const sensor_msgs::msg::PointCloud2::SharedPtr lidar_points) {
  RCLCPP_DEBUG(rclcpp::get_logger("obstacle_detector_logger"), "lidar points recieved");
  // Time the whole process
  const auto start_time = std::chrono::steady_clock::now();
  const auto pointcloud_header = lidar_points->header;
  bbox_source_frame_ = lidar_points->header.frame_id;

  pcl::PointCloud<pcl::PointXYZ>::Ptr raw_cloud(
      new pcl::PointCloud<pcl::PointXYZ>);
  pcl::fromROSMsg(*lidar_points, *raw_cloud);

  // Downsampleing, ROI, and removing the car roof
  auto filtered_cloud = obstacle_detector->filterCloud(
      raw_cloud, VOXEL_GRID_SIZE, ROI_MIN_POINT, ROI_MAX_POINT);

  // Segment the groud plane and obstacles
  auto segmented_clouds =
      obstacle_detector->segmentPlane(filtered_cloud, 30, GROUND_THRESH);

  // Cluster objects
  auto cloud_clusters =
      obstacle_detector->clustering(segmented_clouds.first, CLUSTER_THRESH,
                                    CLUSTER_MIN_SIZE, CLUSTER_MAX_SIZE);

  // Publish ground cloud and obstacle cloud
  publishClouds(std::move(segmented_clouds), pointcloud_header);
  // Publish Obstacles

  std::vector<Box> tracking_boxes; 
  for (auto &cluster : cloud_clusters) {
    // Create Bounding Boxes
    Box box = cloudToBox(cluster, 0);
    tracking_boxes.emplace_back(box);
  }

  publishDetectedObjects(std::move(cloud_clusters), pointcloud_header);
  for (auto &cluster : cloud_clusters) {
    // Create Bounding Boxes
    Box box =
        USE_PCA_BOX
            ? obstacle_detector->pcaBoundingBox(cluster, obstacle_id_)
            : obstacle_detector->axisAlignedBoundingBox(cluster, obstacle_id_);

    obstacle_id_ = (obstacle_id_ < SIZE_MAX) ? ++obstacle_id_ : 0;
    curr_boxes_.emplace_back(box);
  }

  RCLCPP_INFO(rclcpp::get_logger("obstacle_detector_logger"), "Starting the tracker");

  tracker->predict(lidar_points->header.stamp);
  tracker->correct(lidar_points->header.stamp, tracking_boxes);

  // Time the whole process
  const auto end_time = std::chrono::steady_clock::now();
  const auto elapsed_time =
      std::chrono::duration_cast<std::chrono::milliseconds>(end_time -
                                                            start_time);
  RCLCPP_INFO(rclcpp::get_logger("obstacle_detector_logger"), "The obstacle_detector_node found %d obstacles in %.3f second",
           static_cast<int>(prev_boxes_.size()),
           static_cast<float>(elapsed_time.count() / 1000.0));
}

void ObstacleDetectorNode::publishClouds(
    const std::pair<pcl::PointCloud<pcl::PointXYZ>::Ptr,
                    pcl::PointCloud<pcl::PointXYZ>::Ptr> &&segmented_clouds,
    const std_msgs::msg::Header &header) {
  sensor_msgs::msg::PointCloud2::Ptr ground_cloud(new sensor_msgs::msg::PointCloud2);
  pcl::toROSMsg(*(segmented_clouds.second), *ground_cloud);
  ground_cloud->header = header;

  sensor_msgs::msg::PointCloud2::Ptr obstacle_cloud(new sensor_msgs::msg::PointCloud2);
  pcl::toROSMsg(*(segmented_clouds.first), *obstacle_cloud);
  obstacle_cloud->header = header;

  pub_cloud_ground->publish(*ground_cloud);
  pub_cloud_clusters->publish(*obstacle_cloud);
}

visualization_msgs::msg::Marker ObstacleDetectorNode::transformToMarkerArray(
    const Box &box, const std_msgs::msg::Header &header,
    const geometry_msgs::msg::PoseStamped &pose_transformed) {
  visualization_msgs::msg::Marker marker;
  // Set the frame ID and timestamp
  marker.header = header;
  // Assign a unique ID for each marker
  marker.id = box.id;
  // Set the marker type to CUBE
  marker.type = visualization_msgs::msg::Marker::CUBE;
  // Set the position to the center of the bounding box
  marker.pose = pose_transformed.pose;
  // Set the scale to the size of the bounding box
  marker.scale.x = box.dimension(0);
  marker.scale.y = box.dimension(1);
  marker.scale.z = box.dimension(2);
  // Set the marker color (example: red bounding boxes with some transparency)
  marker.color.r = 1.0;
  marker.color.g = 0.0;
  marker.color.b = 0.0;
  marker.color.a = 0.5; // Set to less than 1 for transparency
  // Set the marker lifetime
  marker.lifetime = rclcpp::Duration(0.1); // 0 means it will persist until manually removed
  return std::move(marker);
}

visualization_msgs::msg::MarkerArray::ConstSharedPtr ObstacleDetectorNode::create_tracked_people_marker(const std_msgs::msg::Header& header) {
    auto markers_ptr = std::make_shared<visualization_msgs::msg::MarkerArray>();
    visualization_msgs::msg::MarkerArray& markers = *markers_ptr;

    markers.markers.reserve(tracker->people.size() + 1);
    markers.markers.resize(1);

    visualization_msgs::msg::Marker& boxes = markers.markers[0];
    boxes.header = header;
    boxes.action = visualization_msgs::msg::Marker::ADD;
    boxes.lifetime = rclcpp::Duration::from_seconds(1.0);  // ✅ ROS 2 duration

    boxes.ns = "boxes";
    boxes.type = visualization_msgs::msg::Marker::CUBE_LIST;
    boxes.colors.reserve(tracker->people.size());
    boxes.points.reserve(tracker->people.size());

    boxes.pose.position.z = 0.0f;
    boxes.pose.orientation.w = 1.0f;

    boxes.scale.x = 0.5;
    boxes.scale.y = 0.5;
    boxes.scale.z = 1.2;

    for (int i = 0; i < tracker->people.size(); i++) {
        const auto& person = tracker->people[i];
        // const auto& color = color_palette[person->id() % color_palette.size()];

        if (person->correctionCount() < 5) {
            continue;
        }

        std_msgs::msg::ColorRGBA rgba;
        rgba.r = 1.0;
        rgba.g = 0.0;
        rgba.b = 0.0;
        rgba.a = 0.6f;
        markers.markers[0].colors.push_back(rgba);

        geometry_msgs::msg::Point point;
        point.x = person->position().x();
        point.y = person->position().y();
        point.z = person->position().z();
        markers.markers[0].points.push_back(point);

        visualization_msgs::msg::Marker text;
        text.header = markers.markers[0].header;
        text.action = visualization_msgs::msg::Marker::ADD;
        text.lifetime = rclcpp::Duration::from_seconds(1.0);  // ✅ ROS 2 duration

        std::ostringstream ns_stream;
        ns_stream << "text" << person->id();
        text.ns = ns_stream.str();

        text.type = visualization_msgs::msg::Marker::TEXT_VIEW_FACING;
        text.scale.z = 0.5;

        text.pose.position = point;
        text.pose.position.z += 0.7;
        text.color.r = text.color.g = text.color.b = text.color.a = 1.0;

        std::ostringstream text_stream;
        text_stream << "id:" << person->id();
        text.text = text_stream.str();

        markers.markers.push_back(text);
    }

    return markers_ptr;
}

void ObstacleDetectorNode::publishDetectedObjects(
    std::vector<pcl::PointCloud<pcl::PointXYZ>::Ptr> &&cloud_clusters,
    const std_msgs::msg::Header &header) {
  for (auto &cluster : cloud_clusters) {
    // Create Bounding Boxes
    Box box =
        USE_PCA_BOX
            ? obstacle_detector->pcaBoundingBox(cluster, obstacle_id_)
            : obstacle_detector->axisAlignedBoundingBox(cluster, obstacle_id_);

    obstacle_id_ = (obstacle_id_ < SIZE_MAX) ? ++obstacle_id_ : 0;
    curr_boxes_.emplace_back(box);
  }

  // Re-assign Box ids based on tracking result
  if (USE_TRACKING)
    obstacle_detector->obstacleTracking(prev_boxes_, &curr_boxes_,
                                        DISPLACEMENT_THRESH, IOU_THRESH);

  // Lookup for frame transform between the lidar frame and the target frame
  auto bbox_header = header;
  bbox_header.frame_id = bbox_target_frame_;
  geometry_msgs::msg::TransformStamped transform_stamped;
  try {
    transform_stamped = tf2_buffer->lookupTransform(
        bbox_target_frame_, bbox_source_frame_, rclcpp::Time(0));
  } catch (tf2::TransformException &ex) {
    RCLCPP_WARN(rclcpp::get_logger("obstacle_detector_logger"), "%s", ex.what());
    RCLCPP_WARN(
        rclcpp::get_logger("obstacle_detector_logger"),
        "Frame Transform Given Up! Outputing obstacles in the original "
        "LiDAR frame %s instead...",
        bbox_source_frame_.c_str());
    bbox_header.frame_id = bbox_source_frame_;
    try {
      transform_stamped = tf2_buffer->lookupTransform(
          bbox_source_frame_, bbox_source_frame_, rclcpp::Time(0));
    } catch (tf2::TransformException &ex2) {
      RCLCPP_ERROR(rclcpp::get_logger("obstacle_detector_logger"), "%s", ex2.what());
      return;
    }
  }

  // Markers array
  visualization_msgs::msg::MarkerArray marker_array;

  // Transform boxes from lidar frame to base_link frame, and convert to jsk and
  // autoware msg formats
  for (auto &box : curr_boxes_) {
    geometry_msgs::msg::PoseStamped pose, pose_transformed;
    pose.pose.position.x = box.position(0);
    pose.pose.position.y = box.position(1);
    pose.pose.position.z = box.position(2);
    pose.pose.orientation.w = box.quaternion.w();
    pose.pose.orientation.x = box.quaternion.x();
    pose.pose.orientation.y = box.quaternion.y();
    pose.pose.orientation.z = box.quaternion.z();
    tf2::doTransform(pose, pose_transformed, transform_stamped);

    // RCLCPP_INFO(rclcpp::get_logger("obstacle_detector_logger"), "Id of the object %d ",
    //       box.id);

    marker_array.markers.emplace_back(
        transformToMarkerArray(box, bbox_header, pose_transformed));    
  }


 RCLCPP_INFO(rclcpp::get_logger("obstacle_detector_logger"), "Current size of marker_array is %d ",
          marker_array.markers.size());
  // Publish the marker array
  marker_array_pub_->publish(marker_array);

  tracks_publisher->publish(*(create_tracked_people_marker(header)));
  lost_tracks_publisher->publish(*(create_lost_tracks_marker(header)));

  // Update previous bounding boxes
  prev_boxes_.swap(curr_boxes_);
  curr_boxes_.clear();
}

}  // namespace lidar_obstacle_detector

int main(int argc, char **argv) {
  rclcpp::init(argc, argv);
  auto obstacle_detector_node = std::make_shared<lidar_obstacle_detector::ObstacleDetectorNode>();
  rclcpp::spin(obstacle_detector_node);
  return 0;
}
