/* obstacle_detector_node.cpp

 * Copyright (C) 2021 SS47816

 * ROS Node for 3D LiDAR Obstacle Detection & Tracking Algorithms

**/

#include <tf2_geometry_msgs/tf2_geometry_msgs.hpp>
#include <pcl_conversions/pcl_conversions.h>
#include <pcl/point_cloud.h>
#include <pcl/point_types.h>
#include <rclcpp/rclcpp.hpp>
#include "tf2_ros/transform_listener.h"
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
#include <fstream>
#include <iomanip>
#include <sstream>

namespace lidar_obstacle_detector {

// Pointcloud Filtering Parameters
bool USE_PCA_BOX = false;
bool USE_TRACKING = true;
bool USE_ADAPTIVE_FILTERING = true;
float VOXEL_GRID_SIZE = 0.2;
float NEAR_VOXEL_SIZE = 0.2;
float FAR_VOXEL_SIZE = 0.25;
float FILTER_TRANSITION_DISTANCE = 15.0;
Eigen::Vector4f ROI_MAX_POINT(70.0f, 30.0f, 1.0f, 0.0f);
Eigen::Vector4f ROI_MIN_POINT(-30.0f, -30.0f, -2.5f, 0.0f);
float GROUND_THRESH = 0.3;
float CLUSTER_THRESH = 2.0;
float NEAR_CLUSTER_TOLERANCE = 2.0;
float FAR_CLUSTER_TOLERANCE = 3.0;
float CLUSTER_TRANSITION_DISTANCE = 15.0;
int CLUSTER_MAX_SIZE = 10000;
int CLUSTER_MIN_SIZE = 3;
int NEAR_CLUSTER_MIN_SIZE = 3;
int FAR_CLUSTER_MIN_SIZE = 3;
float DISPLACEMENT_THRESH = 1.0;
float IOU_THRESH = 1.0;

class ObstacleDetectorNode : public rclcpp::Node {
 public:
  ObstacleDetectorNode();
  virtual ~ObstacleDetectorNode() {}

 private:
  size_t obstacle_id_;
  std::string bbox_source_frame_;
  std::vector<Box> prev_boxes_, curr_boxes_;
  std::shared_ptr<ObstacleDetector<pcl::PointXYZ>> obstacle_detector;
  std::shared_ptr<tf2_ros::Buffer> tf2_buffer;
//   tf2_ros::Buffer tf2_buffer = tf2_ros::Buffer(rclcpp::get_clock());
  std::shared_ptr<tf2_ros::TransformListener> tf2_listener;
//   tf2_ros::TransformListener tf2_listener;

  rclcpp::Subscription<sensor_msgs::msg::PointCloud2>::SharedPtr  sub_lidar_points;
  rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr pub_cloud_ground;
  rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr pub_cloud_obstacles;
  rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr pub_cloud_clusters;
  rclcpp::Publisher<visualization_msgs::msg::MarkerArray>::SharedPtr marker_array_pub_;
  rclcpp::Publisher<visualization_msgs::msg::MarkerArray>::SharedPtr tracks_publisher;
  rclcpp::Publisher<visualization_msgs::msg::MarkerArray>::SharedPtr lost_tracks_publisher;
  std::unique_ptr<hdl_people_tracking::PeopleTracker> tracker;
  geometry_msgs::msg::Point other_pos_;
  double radius_;
  std::string handover_output_file_;
  std::string handover_input_file_;
  std::string other_lidar_frame_id_;
  std::string point_cloud_topic_;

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
  struct AvailableTrack {
    long id;
    Eigen::Vector3d position;
    double timestamp;
  };
  
  visualization_msgs::msg::MarkerArray::ConstSharedPtr create_lost_tracks_marker(const std_msgs::msg::Header &header);
  void writeTrackHandover(long track_id, const Eigen::Vector3d& position, const rclcpp::Time& timestamp);
  std::vector<AvailableTrack> readAvailableTracksWithPositions();
  void logTrackDetection(const hdl_people_tracking::KalmanTracker::Ptr& tracker, const rclcpp::Time& timestamp, const std::string& event);
  std::string track_log_file_;
};

ObstacleDetectorNode::ObstacleDetectorNode() : Node("obstacle_detector_node") {
    // ---- declare parameters ----
    this->declare_parameter<std::string>("other_lidar.frame_id", "");
    this->declare_parameter<double>("other_lidar.radius", 10.0);
    this->declare_parameter<std::string>("other_lidar.handover_output_file", "/tmp/track_handovers.txt");
    this->declare_parameter<std::string>("other_lidar.handover_input_file", "/tmp/track_handovers_input.txt");
    this->declare_parameter<std::string>("track_log_file", "/tmp/track_detections.csv");
    this->declare_parameter<std::string>("point_cloud_topic", "/ouster/points");

    // Read point cloud topic FIRST (needed for log filename)
    point_cloud_topic_ = this->get_parameter("point_cloud_topic").as_string();

    // Read the other LiDAR frame ID
    other_lidar_frame_id_ = this->get_parameter("other_lidar.frame_id").as_string();

    // Read the radius parameter
    radius_ = this->get_parameter("other_lidar.radius").as_double();

    // Read the output file parameter
    handover_output_file_ = this->get_parameter("other_lidar.handover_output_file").as_string();

    // Read the input file parameter
    handover_input_file_ = this->get_parameter("other_lidar.handover_input_file").as_string();

    // Read the track log file parameter
    std::string base_log_file = this->get_parameter("track_log_file").as_string();

    // Extract topic name for filename (replace slashes with underscores)
    std::string topic_name = point_cloud_topic_;
    std::replace(topic_name.begin(), topic_name.end(), '/', '_');

    // Insert topic name into log filename
    size_t dot_pos = base_log_file.find_last_of('.');
    if (dot_pos != std::string::npos) {
      track_log_file_ = base_log_file.substr(0, dot_pos) + topic_name + base_log_file.substr(dot_pos);
    } else {
      track_log_file_ = base_log_file + topic_name;
    }

    RCLCPP_INFO(this->get_logger(), "Track log file: '%s'", track_log_file_.c_str());

    // Initialize track log file with header
    std::ofstream log_file(track_log_file_, std::ios::trunc);
    if (log_file.is_open()) {
      log_file << "timestamp,track_id,event,pos_x,pos_y,pos_z,vel_x,vel_y,vel_z,"
               << "avg_vel_x,avg_vel_y,avg_vel_z,speed,avg_speed,total_distance,"
               << "correction_count,age,cov_trace,from_other_lidar,was_handed_over\n";
      log_file.close();
    }

    RCLCPP_INFO(this->get_logger(), "Subscribing to topic: '%s'", point_cloud_topic_.c_str());
    RCLCPP_INFO(this->get_logger(), "Other LiDAR frame: '%s'", other_lidar_frame_id_.c_str());

    if (point_cloud_topic_.empty()) {
        RCLCPP_ERROR(this->get_logger(), "Topic name is empty!");
        throw std::runtime_error("Invalid topic name");
    }

    auto qos = rclcpp::QoS(10)
        .best_effort()
        .durability_volatile();
    
    // Create all topic names BEFORE creating publishers/subscribers
    std::string marker_array_topic = point_cloud_topic_ + "/marker_array";
    std::string tracks_topic = point_cloud_topic_ + "/tracks";
    std::string lost_tracks_topic = point_cloud_topic_ + "/lost_tracks";

    // Now create publishers and subscribers with the stored strings
    sub_lidar_points = this->create_subscription<sensor_msgs::msg::PointCloud2>(
        point_cloud_topic_, qos, 
        std::bind(&ObstacleDetectorNode::lidarPointsCallback, this, std::placeholders::_1));
    
    pub_cloud_ground = this->create_publisher<sensor_msgs::msg::PointCloud2>(
        "obstacle_detector/cloud_ground", 1);

    pub_cloud_obstacles = this->create_publisher<sensor_msgs::msg::PointCloud2>(
        "obstacle_detector/cloud_obstacles", 1);

    pub_cloud_clusters = this->create_publisher<sensor_msgs::msg::PointCloud2>(
        "obstacle_detector/coud_clusters", 1);
    
    marker_array_pub_ = this->create_publisher<visualization_msgs::msg::MarkerArray>(
        marker_array_topic, 1);
    
    tracks_publisher = this->create_publisher<visualization_msgs::msg::MarkerArray>(
        tracks_topic, 1);
    
    lost_tracks_publisher = this->create_publisher<visualization_msgs::msg::MarkerArray>(
        lost_tracks_topic, 1);

    tracker.reset(new hdl_people_tracking::PeopleTracker());

    // Initialize TF2 buffer and listener
    std::shared_ptr<rclcpp::Clock> clock = std::make_shared<rclcpp::Clock>(RCL_ROS_TIME);
    tf2_buffer = std::make_shared<tf2_ros::Buffer>(clock);
    tf2_listener = std::make_shared<tf2_ros::TransformListener>(*tf2_buffer);

    obstacle_detector = std::make_shared<ObstacleDetector<pcl::PointXYZ>>();
    obstacle_id_ = 0;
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

        if (person->correctionCount() < 2) {
            continue;
        }

        // Check if track is in other LiDAR's FOV and hasn't been handed over yet
        if (person->in_other_fov(radius_) && !person->wasHandedOver()) {
          RCLCPP_INFO(rclcpp::get_logger("obstacle_detector_logger"),
                      "Handing over track %ld to other sensor", person->id());
          person->setWasHandedOver(true);
          writeTrackHandover(person->id(), person->position(), header.stamp);
          logTrackDetection(person, header.stamp, "handover");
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

  // Lookup transform to other LiDAR if frame_id is specified
  if (!other_lidar_frame_id_.empty()) {
    try {
      auto transform_stamped = tf2_buffer->lookupTransform(
          bbox_source_frame_, other_lidar_frame_id_, rclcpp::Time(0));

      // Convert geometry_msgs::TransformStamped to Eigen::Isometry3d
      Eigen::Isometry3d other_lidar_transform = Eigen::Isometry3d::Identity();
      other_lidar_transform.translate(Eigen::Vector3d(
          transform_stamped.transform.translation.x,
          transform_stamped.transform.translation.y,
          transform_stamped.transform.translation.z));

      Eigen::Quaterniond q(
          transform_stamped.transform.rotation.w,
          transform_stamped.transform.rotation.x,
          transform_stamped.transform.rotation.y,
          transform_stamped.transform.rotation.z);
      other_lidar_transform.rotate(q);

      // Update tracker with the latest transform
      tracker->setOtherLidarTransform(other_lidar_transform);

    } catch (tf2::TransformException &ex) {
      RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 5000,
                           "Could not get transform from %s to %s: %s",
                           bbox_source_frame_.c_str(), other_lidar_frame_id_.c_str(), ex.what());
    }
  }

  pcl::PointCloud<pcl::PointXYZ>::Ptr raw_cloud(
      new pcl::PointCloud<pcl::PointXYZ>);
  pcl::fromROSMsg(*lidar_points, *raw_cloud);

  // Downsampleing, ROI, and removing the car roof
  auto filtered_cloud = USE_ADAPTIVE_FILTERING
      ? obstacle_detector->adaptiveFilterCloud(raw_cloud, NEAR_VOXEL_SIZE,
          FAR_VOXEL_SIZE, FILTER_TRANSITION_DISTANCE, ROI_MIN_POINT, ROI_MAX_POINT)
      : obstacle_detector->filterCloud(raw_cloud, VOXEL_GRID_SIZE, ROI_MIN_POINT, ROI_MAX_POINT);

  // Segment the groud plane and obstacles
  auto segmented_clouds =
      obstacle_detector->segmentPlane(filtered_cloud, 30, GROUND_THRESH);

  // Cluster objects
  auto cloud_clusters = USE_ADAPTIVE_FILTERING
      ? obstacle_detector->adaptiveClustering(segmented_clouds.first, NEAR_CLUSTER_TOLERANCE,
          FAR_CLUSTER_TOLERANCE, CLUSTER_TRANSITION_DISTANCE, NEAR_CLUSTER_MIN_SIZE,
          FAR_CLUSTER_MIN_SIZE, CLUSTER_MAX_SIZE)
      : obstacle_detector->clustering(segmented_clouds.first, CLUSTER_THRESH,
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

  // Read available tracks from other sensors and set them in the tracker
  auto available_tracks = readAvailableTracksWithPositions();
  
  // Convert AvailableTrack structs to PeopleTracker's format
  std::vector<hdl_people_tracking::PeopleTracker::AvailableTrack> tracker_available_tracks;
  for (const auto& track : available_tracks) {
    hdl_people_tracking::PeopleTracker::AvailableTrack tracker_track;
    tracker_track.id = track.id;
    tracker_track.position = track.position;
    tracker_track.timestamp = track.timestamp;
    tracker_available_tracks.push_back(tracker_track);
  }
  
  tracker->setAvailableTracks(tracker_available_tracks);

  tracker->predict(lidar_points->header.stamp);
  tracker->correct(lidar_points->header.stamp, tracking_boxes);

  // Log first detection for new tracks (correction_count > threshold indicates established track)
  for (const auto& person : tracker->people) {
    if (!person->hasLoggedFirstDetection() && person->correctionCount() >= 5) {
      logTrackDetection(person, lidar_points->header.stamp, "first_detected");
      person->setLoggedFirstDetection(true);
    }
  }

  // Log lost event once when track is removed
  for (const auto& person : tracker->removed_people) {
    if (!person->hasLoggedLost()) {
      logTrackDetection(person, lidar_points->header.stamp, "lost");
      person->setLoggedLost(true);
    }
  }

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
  pub_cloud_obstacles->publish(*obstacle_cloud);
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
  marker.lifetime = rclcpp::Duration::from_seconds(0.1); // 0 means it will persist until manually removed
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

  // Publish bounding boxes in the source frame (point cloud frame)
  auto bbox_header = header;

  // Markers array
  visualization_msgs::msg::MarkerArray marker_array;

  // Convert boxes to markers - no transformation needed, publish in source frame
  for (auto &box : curr_boxes_) {
    geometry_msgs::msg::PoseStamped pose;
    pose.pose.position.x = box.position(0);
    pose.pose.position.y = box.position(1);
    pose.pose.position.z = box.position(2);
    pose.pose.orientation.w = box.quaternion.w();
    pose.pose.orientation.x = box.quaternion.x();
    pose.pose.orientation.y = box.quaternion.y();
    pose.pose.orientation.z = box.quaternion.z();

    marker_array.markers.emplace_back(
        transformToMarkerArray(box, bbox_header, pose));
  }


//  RCLCPP_INFO(rclcpp::get_logger("obstacle_detector_logger"), "Current size of marker_array is %d ",
//           marker_array.markers.size());
  // Publish the marker array
  marker_array_pub_->publish(marker_array);

  tracks_publisher->publish(*(create_tracked_people_marker(header)));
  lost_tracks_publisher->publish(*(create_lost_tracks_marker(header)));

  // Update previous bounding boxes
  prev_boxes_.swap(curr_boxes_);
  curr_boxes_.clear();
}

void ObstacleDetectorNode::writeTrackHandover(long track_id, const Eigen::Vector3d& position, const rclcpp::Time& timestamp) {
  std::ofstream file(handover_output_file_, std::ios::app);
  if (file.is_open()) {
    Eigen::Vector3d transformed_position = position;

    // Transform position to the other LiDAR's coordinate frame if frame_id is specified
    if (!other_lidar_frame_id_.empty()) {
      try {
        auto transform_stamped = tf2_buffer->lookupTransform(
            other_lidar_frame_id_, bbox_source_frame_, rclcpp::Time(0));

        // Convert to Eigen::Isometry3d
        Eigen::Isometry3d transform = Eigen::Isometry3d::Identity();
        transform.translate(Eigen::Vector3d(
            transform_stamped.transform.translation.x,
            transform_stamped.transform.translation.y,
            transform_stamped.transform.translation.z));

        Eigen::Quaterniond q(
            transform_stamped.transform.rotation.w,
            transform_stamped.transform.rotation.x,
            transform_stamped.transform.rotation.y,
            transform_stamped.transform.rotation.z);
        transform.rotate(q);

        transformed_position = transform * position;

      } catch (tf2::TransformException &ex) {
        RCLCPP_WARN(get_logger(), "Could not transform position for handover: %s", ex.what());
      }
    }

    // Write timestamp, track ID, and coordinates (in other LiDAR frame)
    file << std::fixed << std::setprecision(6)
         << timestamp.seconds() << ","
         << track_id << ","
         << transformed_position.x() << ","
         << transformed_position.y() << ","
         << transformed_position.z() << ","
         << position.x() << ","
         << position.y() << ","
         << position.z() << std::endl;

    file.close();

    RCLCPP_INFO(get_logger(), "Track %ld handed over at position [%.2f, %.2f, %.2f] -> [%.2f, %.2f, %.2f]",
                track_id,
                position.x(), position.y(), position.z(),
                transformed_position.x(), transformed_position.y(), transformed_position.z());
  } else {
    RCLCPP_ERROR(get_logger(), "Failed to open handover output file: %s", handover_output_file_.c_str());
  }
}

std::vector<ObstacleDetectorNode::AvailableTrack> ObstacleDetectorNode::readAvailableTracksWithPositions() {
  std::vector<AvailableTrack> available_tracks;
  std::vector<std::string> all_lines;
  std::ifstream file(handover_input_file_);

  if (!file.is_open()) {
    RCLCPP_DEBUG(get_logger(), "Could not open handover input file: %s", handover_input_file_.c_str());
    return available_tracks;
  }

  double current_time = this->now().seconds();
  const double max_age = 15.0;  // Keep tracks available for 15 seconds

  std::string line;
  while (std::getline(file, line)) {
    if (line.empty()) continue;

    // Parse CSV format: timestamp,track_id,transformed_x,transformed_y,transformed_z,orig_x,orig_y,orig_z
    std::stringstream ss(line);
    std::string timestamp_str, track_id_str, tx_str, ty_str, tz_str, ox_str, oy_str, oz_str;

    if (std::getline(ss, timestamp_str, ',') &&
        std::getline(ss, track_id_str, ',') &&
        std::getline(ss, tx_str, ',') &&
        std::getline(ss, ty_str, ',') &&
        std::getline(ss, tz_str, ',') &&
        std::getline(ss, ox_str, ',') &&
        std::getline(ss, oy_str, ',') &&
        std::getline(ss, oz_str, ',')) {
      try {
        double timestamp = std::stod(timestamp_str);
        double age = current_time - timestamp;

        // Keep this line if it's not too old
        if (age < max_age) {
          all_lines.push_back(line);

          AvailableTrack track;
          track.timestamp = timestamp;
          track.id = std::stol(track_id_str);
          // Use the transformed position (in our coordinate frame)
          track.position = Eigen::Vector3d(std::stod(tx_str), std::stod(ty_str), std::stod(tz_str));
          available_tracks.push_back(track);
        }
      } catch (const std::exception& e) {
        RCLCPP_WARN(get_logger(), "Failed to parse track from line: %s", line.c_str());
      }
    }
  }

  file.close();

  // Rewrite the file with only non-expired tracks
  std::ofstream outfile(handover_input_file_, std::ios::trunc);
  for (const auto& valid_line : all_lines) {
    outfile << valid_line << "\n";
  }
  outfile.close();

  if (!available_tracks.empty()) {
    RCLCPP_INFO(get_logger(), "Read %zu available tracks with positions from handover file", available_tracks.size());
  }

  return available_tracks;
}

void ObstacleDetectorNode::logTrackDetection(
    const hdl_people_tracking::KalmanTracker::Ptr& tracker,
    const rclcpp::Time& timestamp,
    const std::string& event) {

  std::ofstream log_file(track_log_file_, std::ios::app);
  if (!log_file.is_open()) {
    RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 5000,
                         "Failed to open track log file: %s", track_log_file_.c_str());
    return;
  }

  Eigen::Vector3d pos = tracker->position();
  Eigen::Vector3d vel = tracker->velocity();
  Eigen::Vector3d avg_vel = tracker->averageVelocity();
  double speed = vel.norm();
  double avg_speed = avg_vel.norm();
  double age = (timestamp - tracker->initTime()).seconds();
  double cov_trace = tracker->positionCov().trace();

  log_file << std::fixed << std::setprecision(6)
           << timestamp.seconds() << ","
           << tracker->id() << ","
           << event << ","
           << pos.x() << "," << pos.y() << "," << pos.z() << ","
           << vel.x() << "," << vel.y() << "," << vel.z() << ","
           << avg_vel.x() << "," << avg_vel.y() << "," << avg_vel.z() << ","
           << speed << "," << avg_speed << ","
           << tracker->totalDistanceTraveled() << ","
           << tracker->correctionCount() << ","
           << age << ","
           << cov_trace << ","
           << (tracker->isFromOtherLidar() ? "true" : "false") << ","
           << (tracker->wasHandedOver() ? "true" : "false")
           << "\n";

  log_file.close();
}

}  // namespace lidar_obstacle_detector

int main(int argc, char **argv) {
  rclcpp::init(argc, argv);

  // Use default node name - can be remapped via __node:= or --ros-args -r __node:=
  auto obstacle_detector_node = std::make_shared<lidar_obstacle_detector::ObstacleDetectorNode>();
  rclcpp::spin(obstacle_detector_node);
  return 0;
}
