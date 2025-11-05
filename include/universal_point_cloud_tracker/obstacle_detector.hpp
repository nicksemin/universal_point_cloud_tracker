/* obstacle_detector.hpp

 * Copyright (C) 2021 SS47816

 * Implementation of 3D LiDAR Obstacle Detection & Tracking Algorithms

**/

#pragma once

#include <pcl/common/common.h>
#include <pcl/common/pca.h>
#include <pcl/common/transforms.h>
#include <pcl/filters/crop_box.h>
#include <pcl/filters/extract_indices.h>
#include <pcl/filters/voxel_grid.h>
#include <pcl/kdtree/kdtree.h>
#include <pcl/segmentation/extract_clusters.h>
#include <pcl/segmentation/sac_segmentation.h>
#include <pcl/filters/radius_outlier_removal.h>
#include <pcl/point_types.h>
#include <pcl/search/search.h>
#include <pcl/search/kdtree.h>
#include <pcl/features/normal_3d.h>
#include <pcl/visualization/cloud_viewer.h>
#include <pcl/filters/filter_indices.h> // for pcl::removeNaNFromPointCloud

#include <pcl/segmentation/region_growing.h>

#include <algorithm>
#include <ctime>
#include <iostream>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

#include "universal_point_cloud_tracker/box.hpp"

namespace lidar_obstacle_detector {
template <typename PointT>
class ObstacleDetector {
 public:
  ObstacleDetector();
  virtual ~ObstacleDetector();

  // ****************** Detection ***********************

  typename pcl::PointCloud<PointT>::Ptr filterCloud(
      const typename pcl::PointCloud<PointT>::ConstPtr &cloud,
      const float filter_res, const Eigen::Vector4f &min_pt,
      const Eigen::Vector4f &max_pt);

  typename pcl::PointCloud<PointT>::Ptr adaptiveFilterCloud(
      const typename pcl::PointCloud<PointT>::ConstPtr &cloud,
      const float near_filter_res, const float far_filter_res,
      const float transition_distance, const Eigen::Vector4f &min_pt,
      const Eigen::Vector4f &max_pt);

  std::pair<typename pcl::PointCloud<PointT>::Ptr,
            typename pcl::PointCloud<PointT>::Ptr>
  segmentPlane(const typename pcl::PointCloud<PointT>::ConstPtr &cloud,
               const int max_iterations, const float distance_thresh);

  std::vector<typename pcl::PointCloud<PointT>::Ptr> clustering(
      const typename pcl::PointCloud<PointT>::ConstPtr &cloud,
      const float cluster_tolerance, const int min_size, const int max_size);

  std::vector<typename pcl::PointCloud<PointT>::Ptr> adaptiveClustering(
      const typename pcl::PointCloud<PointT>::ConstPtr &cloud,
      const float near_tolerance, const float far_tolerance,
      const float transition_distance, const int near_min_size,
      const int far_min_size, const int max_size);

  bool isValidCluster(const typename pcl::PointCloud<PointT>::Ptr &cluster,
                      const float min_volume, const float min_dimension,
                      const float max_flatness_ratio);

  Box axisAlignedBoundingBox(
      const typename pcl::PointCloud<PointT>::ConstPtr &cluster, const int id);

  Box pcaBoundingBox(const typename pcl::PointCloud<PointT>::Ptr &cluster,
                     const int id);

  // ****************** Tracking ***********************
  void obstacleTracking(const std::vector<Box> &prev_boxes,
                        std::vector<Box> *curr_boxes,
                        const float displacement_thresh,
                        const float iou_thresh);

 private:
  // ****************** Detection ***********************
  std::pair<typename pcl::PointCloud<PointT>::Ptr,
            typename pcl::PointCloud<PointT>::Ptr>
  separateClouds(const std::vector<pcl::PointIndices> inliers,
                 const typename pcl::PointCloud<PointT>::ConstPtr &cloud);

  // ****************** Tracking ***********************
  bool compareBoxes(const Box &a, const Box &b, const float displacement_thresh,
                    const float iou_thresh);

  // Link nearby bounding boxes between the previous and previous frame
  std::vector<std::vector<int>> associateBoxes(
      const std::vector<Box> &prev_boxes, const std::vector<Box> &curr_boxes,
      const float displacement_thresh, const float iou_thresh);

  // Connection Matrix
  std::vector<std::vector<int>> connectionMatrix(
      const std::vector<std::vector<int>> &connection_pairs,
      std::vector<int> *left, std::vector<int> *right);

  // Helper function for Hungarian Algorithm
  bool hungarianFind(const int i,
                     const std::vector<std::vector<int>> &connection_matrix,
                     std::vector<bool> *right_connected,
                     std::vector<int> *right_pair);

  // Customized Hungarian Algorithm
  std::vector<int> hungarian(
      const std::vector<std::vector<int>> &connection_matrix);

  // Helper function for searching the box index in boxes given an id
  int searchBoxIndex(const std::vector<Box> &Boxes, const int id);
};

// constructor:
template <typename PointT>
ObstacleDetector<PointT>::ObstacleDetector() {}

// de-constructor:
template <typename PointT>
ObstacleDetector<PointT>::~ObstacleDetector() {}

template <typename PointT>
typename pcl::PointCloud<PointT>::Ptr ObstacleDetector<PointT>::filterCloud(
    const typename pcl::PointCloud<PointT>::ConstPtr &cloud,
    const float filter_res, const Eigen::Vector4f &min_pt,
    const Eigen::Vector4f &max_pt) {
  // Time segmentation process
  // const auto start_time = std::chrono::steady_clock::now();

  // Create the filtering object: downsample the dataset using a leaf size
  pcl::VoxelGrid<PointT> vg;
  typename pcl::PointCloud<PointT>::Ptr cloud_filtered(
      new pcl::PointCloud<PointT>);
  vg.setInputCloud(cloud);
  vg.setLeafSize(filter_res, filter_res, filter_res);
  vg.filter(*cloud_filtered);

  // Cropping the ROI
  typename pcl::PointCloud<PointT>::Ptr cloud_roi(new pcl::PointCloud<PointT>);
  pcl::CropBox<PointT> region(true);
  region.setMin(min_pt);
  region.setMax(max_pt);
  region.setInputCloud(cloud_filtered);
  region.filter(*cloud_roi);

  // Removing the car roof region
  std::vector<int> indices;
  pcl::CropBox<PointT> roof(true);
  roof.setMin(Eigen::Vector4f(-1.5, -1.7, -1, 1));
  roof.setMax(Eigen::Vector4f(2.6, 1.7, -0.4, 1));
  roof.setInputCloud(cloud_roi);
  roof.filter(indices);

  pcl::PointIndices::Ptr inliers(new pcl::PointIndices);
  for (auto &point : indices) inliers->indices.push_back(point);

  pcl::ExtractIndices<PointT> extract;
  extract.setInputCloud(cloud_roi);
  extract.setIndices(inliers);
  extract.setNegative(true);
  extract.filter(*cloud_roi);

  // const auto end_time = std::chrono::steady_clock::now();
  // const auto elapsed_time =
  // std::chrono::duration_cast<std::chrono::milliseconds>(end_time -
  // start_time); std::cout << "filtering took " << elapsed_time.count() << "
  // milliseconds" << std::endl;

  return cloud_roi;
}

template <typename PointT>
typename pcl::PointCloud<PointT>::Ptr ObstacleDetector<PointT>::adaptiveFilterCloud(
    const typename pcl::PointCloud<PointT>::ConstPtr &cloud,
    const float near_filter_res, const float far_filter_res,
    const float transition_distance, const Eigen::Vector4f &min_pt,
    const Eigen::Vector4f &max_pt) {

  // Separate cloud into near and far regions
  typename pcl::PointCloud<PointT>::Ptr near_cloud(new pcl::PointCloud<PointT>);
  typename pcl::PointCloud<PointT>::Ptr far_cloud(new pcl::PointCloud<PointT>);

  for (const auto& point : cloud->points) {
    float distance = std::sqrt(point.x * point.x + point.y * point.y + point.z * point.z);
    if (distance < transition_distance) {
      near_cloud->points.push_back(point);
    } else {
      far_cloud->points.push_back(point);
    }
  }

  near_cloud->width = near_cloud->points.size();
  near_cloud->height = 1;
  near_cloud->is_dense = true;

  far_cloud->width = far_cloud->points.size();
  far_cloud->height = 1;
  far_cloud->is_dense = true;

  // Apply different voxel grid sizes
  typename pcl::PointCloud<PointT>::Ptr near_filtered(new pcl::PointCloud<PointT>);
  typename pcl::PointCloud<PointT>::Ptr far_filtered(new pcl::PointCloud<PointT>);

  if (!near_cloud->empty()) {
    pcl::VoxelGrid<PointT> vg_near;
    vg_near.setInputCloud(near_cloud);
    vg_near.setLeafSize(near_filter_res, near_filter_res, near_filter_res);
    vg_near.filter(*near_filtered);
  }

  if (!far_cloud->empty()) {
    pcl::VoxelGrid<PointT> vg_far;
    vg_far.setInputCloud(far_cloud);
    vg_far.setLeafSize(far_filter_res, far_filter_res, far_filter_res);
    vg_far.filter(*far_filtered);
  }

  // Combine filtered clouds
  typename pcl::PointCloud<PointT>::Ptr cloud_filtered(new pcl::PointCloud<PointT>);
  *cloud_filtered = *near_filtered + *far_filtered;

  // Cropping the ROI
  typename pcl::PointCloud<PointT>::Ptr cloud_roi(new pcl::PointCloud<PointT>);
  pcl::CropBox<PointT> region(true);
  region.setMin(min_pt);
  region.setMax(max_pt);
  region.setInputCloud(cloud_filtered);
  region.filter(*cloud_roi);

  // Removing the car roof region
  std::vector<int> indices;
  pcl::CropBox<PointT> roof(true);
  roof.setMin(Eigen::Vector4f(-1.5, -1.7, -1, 1));
  roof.setMax(Eigen::Vector4f(2.6, 1.7, -0.4, 1));
  roof.setInputCloud(cloud_roi);
  roof.filter(indices);

  pcl::PointIndices::Ptr inliers(new pcl::PointIndices);
  for (auto &point : indices) inliers->indices.push_back(point);

  pcl::ExtractIndices<PointT> extract;
  extract.setInputCloud(cloud_roi);
  extract.setIndices(inliers);
  extract.setNegative(true);
  extract.filter(*cloud_roi);

  return cloud_roi;
}

template <typename PointT>
std::pair<typename pcl::PointCloud<PointT>::Ptr,
          typename pcl::PointCloud<PointT>::Ptr>
ObstacleDetector<PointT>::separateClouds(
    const std::vector<pcl::PointIndices> inliers,
    const typename pcl::PointCloud<PointT>::ConstPtr &cloud) {
  typename pcl::PointCloud<PointT>::Ptr obstacle_cloud(
      new pcl::PointCloud<PointT>());
  typename pcl::PointCloud<PointT>::Ptr ground_cloud(
      new pcl::PointCloud<PointT>());
  pcl::PointIndices::Ptr inliers_combined(new pcl::PointIndices);
    

for (auto inlier: inliers) { 
  inliers_combined->indices.insert(
    inliers_combined->indices.end(),
    inlier.indices.begin(),
    inlier.indices.end()
  );
  // Pushback all the inliers into the ground_cloud
  for (int index : inlier.indices) {
    ground_cloud->points.push_back(cloud->points[index]);
  }
}

  // Extract the points that are not in the inliers to obstacle_cloud
  pcl::ExtractIndices<PointT> extract;
  extract.setInputCloud(cloud);
  // Move all indices to one variable and pass it here!
  extract.setIndices(inliers_combined);
  extract.setNegative(true);
  extract.filter(*obstacle_cloud);

  return std::pair<typename pcl::PointCloud<PointT>::Ptr,
                   typename pcl::PointCloud<PointT>::Ptr>(obstacle_cloud,
                                                          ground_cloud);
}

template <typename PointT>
std::pair<typename pcl::PointCloud<PointT>::Ptr,
          typename pcl::PointCloud<PointT>::Ptr>
ObstacleDetector<PointT>::segmentPlane(
    const typename pcl::PointCloud<PointT>::ConstPtr &cloud,
    const int max_iterations, const float distance_thresh) {
  // Time segmentation process
  // const auto start_time = std::chrono::steady_clock::now();

  // Find inliers for the cloud.
  pcl::SACSegmentation<PointT> seg;
  pcl::PointIndices::Ptr inliers{new pcl::PointIndices};
  pcl::ModelCoefficients::Ptr coefficients(new pcl::ModelCoefficients);

  seg.setOptimizeCoefficients(true);
  seg.setModelType(pcl::SACMODEL_PLANE);
  seg.setMethodType(pcl::SAC_RANSAC);
  seg.setMaxIterations(max_iterations);
  seg.setDistanceThreshold(distance_thresh);

  // Segment the largest planar component from the input cloud
  seg.setInputCloud(cloud);
  seg.segment(*inliers, *coefficients);
  if (inliers->indices.empty()) {
    std::cout << "Could not estimate a planar model for the given dataset."
              << std::endl;
  }

/**
 * Here starts the implementation of using Region Growing for filtering plains.
 */
  typename pcl::search::Search<PointT>::Ptr tree (new pcl::search::KdTree<PointT>);

  pcl::PointCloud <pcl::Normal>::Ptr normals (new pcl::PointCloud <pcl::Normal>);

  typename pcl::NormalEstimation<PointT, pcl::Normal> normal_estimator;

  normal_estimator.setSearchMethod (tree);

  normal_estimator.setInputCloud (cloud);

  normal_estimator.setKSearch (20);

  normal_estimator.compute (*normals);


  pcl::IndicesPtr indices (new std::vector <int>);

  pcl::removeNaNFromPointCloud(*cloud, *indices);


  pcl::RegionGrowing<PointT, pcl::Normal> reg;

  reg.setMinClusterSize (30);

  reg.setMaxClusterSize (1000000);

  reg.setSearchMethod (tree);

// Decrease number of neighbours bc of sparsity
  reg.setNumberOfNeighbours (10);

  reg.setInputCloud (cloud);

  reg.setIndices (indices);

  reg.setInputNormals (normals);

  reg.setSmoothnessThreshold (25.0 / 180.0 * M_PI);

  reg.setCurvatureThreshold (5.0);


  std::vector <pcl::PointIndices> clusters;

  reg.extract (clusters);

// Bring back if needed for debugging 
  // RCLCPP_INFO(rclcpp::get_logger("obstacle_detector_logger"), "Number of clusters is equal to  %d ",
  //          static_cast<int>(clusters.size ()));

  // std::cout << "Number of clusters is equal to " << clusters.size () << std::endl;

  // std::cout << "First cluster has " << clusters[0].indices.size () << " points." << std::endl;

  // std::cout << "These are the indices of the points of the initial" <<

  //   std::endl << "cloud that belong to the first cluster:" << std::endl;

  // std::size_t counter = 0;

  // while (counter < clusters[0].indices.size ())

  // {

  //   std::cout << clusters[0].indices[counter] << ", ";

  //   counter++;

  //   if (counter % 10 == 0)

  //     std::cout << std::endl;

  // }

  // std::cout << std::endl;


  // pcl::PointCloud <pcl::PointXYZRGB>::Ptr colored_cloud = reg.getColoredCloud ();

  // const auto end_time = std::chrono::steady_clock::now();
  // const auto elapsed_time =
  // std::chrono::duration_cast<std::chrono::milliseconds>(end_time -
  // start_time); std::cout << "plane segmentation took " <<
  // elapsed_time.count() << " milliseconds" << std::endl;

  return separateClouds(clusters, cloud);
}

template <typename PointT>
std::vector<typename pcl::PointCloud<PointT>::Ptr>
ObstacleDetector<PointT>::clustering(
    const typename pcl::PointCloud<PointT>::ConstPtr &cloud,
    const float cluster_tolerance, const int min_size, const int max_size) {
  // Time clustering process
  // const auto start_time = std::chrono::steady_clock::now();

  std::vector<typename pcl::PointCloud<PointT>::Ptr> clusters;

  // Perform euclidean clustering to group detected obstacles
  typename pcl::search::KdTree<PointT>::Ptr tree(
      new pcl::search::KdTree<PointT>);
  tree->setInputCloud(cloud);

  std::vector<pcl::PointIndices> cluster_indices;
  pcl::EuclideanClusterExtraction<PointT> ec;
  ec.setClusterTolerance(cluster_tolerance);
  ec.setMinClusterSize(min_size);
  ec.setMaxClusterSize(max_size);
  ec.setSearchMethod(tree);
  ec.setInputCloud(cloud);
  ec.extract(cluster_indices);

  for (auto &getIndices : cluster_indices) {
    typename pcl::PointCloud<PointT>::Ptr cluster(new pcl::PointCloud<PointT>);
    typename pcl::PointCloud<PointT>::Ptr cloud_filtered(new pcl::PointCloud<PointT>);

    for (auto &index : getIndices.indices)
      cluster->points.push_back(cloud->points[index]);

    cluster->width = cluster->points.size();
    cluster->height = 1;
    cluster->is_dense = true;

    pcl::RadiusOutlierRemoval<pcl::PointXYZ> outrem;
    // build the filter
    outrem.setInputCloud(cluster);
    outrem.setRadiusSearch(0.5);
    outrem.setMinNeighborsInRadius(10);
    outrem.setKeepOrganized(true);
     // apply filter
    outrem.filter(*cloud_filtered);

    clusters.push_back(cloud_filtered);
  }

  // const auto end_time = std::chrono::steady_clock::now();
  // const auto elapsed_time =
  // std::chrono::duration_cast<std::chrono::milliseconds>(end_time -
  // start_time); std::cout << "clustering took " << elapsed_time.count() << "
  // milliseconds and found " << clusters.size() << " clusters" << std::endl;

  return clusters;
}

template <typename PointT>
std::vector<typename pcl::PointCloud<PointT>::Ptr>
ObstacleDetector<PointT>::adaptiveClustering(
    const typename pcl::PointCloud<PointT>::ConstPtr &cloud,
    const float near_tolerance, const float far_tolerance,
    const float transition_distance, const int near_min_size,
    const int far_min_size, const int max_size) {

  std::vector<typename pcl::PointCloud<PointT>::Ptr> clusters;

  // Separate cloud into near and far regions
  typename pcl::PointCloud<PointT>::Ptr near_cloud(new pcl::PointCloud<PointT>);
  typename pcl::PointCloud<PointT>::Ptr far_cloud(new pcl::PointCloud<PointT>);
  std::vector<int> near_indices, far_indices;

  for (size_t i = 0; i < cloud->points.size(); ++i) {
    const auto& point = cloud->points[i];
    float distance = std::sqrt(point.x * point.x + point.y * point.y);
    if (distance < transition_distance) {
      near_cloud->points.push_back(point);
      near_indices.push_back(i);
    } else {
      far_cloud->points.push_back(point);
      far_indices.push_back(i);
    }
  }

  near_cloud->width = near_cloud->points.size();
  near_cloud->height = 1;
  near_cloud->is_dense = true;

  far_cloud->width = far_cloud->points.size();
  far_cloud->height = 1;
  far_cloud->is_dense = true;

  // Cluster near region with tighter tolerance
  if (!near_cloud->empty()) {
    typename pcl::search::KdTree<PointT>::Ptr tree_near(new pcl::search::KdTree<PointT>);
    tree_near->setInputCloud(near_cloud);

    std::vector<pcl::PointIndices> cluster_indices_near;
    pcl::EuclideanClusterExtraction<PointT> ec_near;
    ec_near.setClusterTolerance(near_tolerance);
    ec_near.setMinClusterSize(near_min_size);
    ec_near.setMaxClusterSize(max_size);
    ec_near.setSearchMethod(tree_near);
    ec_near.setInputCloud(near_cloud);
    ec_near.extract(cluster_indices_near);

    for (auto &getIndices : cluster_indices_near) {
      typename pcl::PointCloud<PointT>::Ptr cluster(new pcl::PointCloud<PointT>);
      for (auto &index : getIndices.indices) {
        cluster->points.push_back(near_cloud->points[index]);
      }
      cluster->width = cluster->points.size();
      cluster->height = 1;
      cluster->is_dense = true;

      // Apply moderate outlier removal for near objects (closer to original)
      typename pcl::PointCloud<PointT>::Ptr cloud_filtered(new pcl::PointCloud<PointT>);
      pcl::RadiusOutlierRemoval<PointT> outrem;
      outrem.setInputCloud(cluster);
      outrem.setRadiusSearch(0.45);
      outrem.setMinNeighborsInRadius(8);
      outrem.setKeepOrganized(false);
      outrem.filter(*cloud_filtered);

      // Remove NaN points if any
      std::vector<int> indices;
      pcl::removeNaNFromPointCloud(*cloud_filtered, *cloud_filtered, indices);

      // Validate cluster dimensions to filter junk
      if (cloud_filtered->points.size() >= near_min_size &&
          !cloud_filtered->points.empty() &&
          isValidCluster(cloud_filtered, 0.01, 0.2, 0.05)) {
        clusters.push_back(cloud_filtered);
      }
    }
  }

  // Cluster far region with looser tolerance
  if (!far_cloud->empty()) {
    typename pcl::search::KdTree<PointT>::Ptr tree_far(new pcl::search::KdTree<PointT>);
    tree_far->setInputCloud(far_cloud);

    std::vector<pcl::PointIndices> cluster_indices_far;
    pcl::EuclideanClusterExtraction<PointT> ec_far;
    ec_far.setClusterTolerance(far_tolerance);
    ec_far.setMinClusterSize(far_min_size);
    ec_far.setMaxClusterSize(max_size);
    ec_far.setSearchMethod(tree_far);
    ec_far.setInputCloud(far_cloud);
    ec_far.extract(cluster_indices_far);

    for (auto &getIndices : cluster_indices_far) {
      typename pcl::PointCloud<PointT>::Ptr cluster(new pcl::PointCloud<PointT>);
      for (auto &index : getIndices.indices) {
        cluster->points.push_back(far_cloud->points[index]);
      }
      cluster->width = cluster->points.size();
      cluster->height = 1;
      cluster->is_dense = true;

      // Lenient outlier removal for far objects
      typename pcl::PointCloud<PointT>::Ptr cloud_filtered(new pcl::PointCloud<PointT>);
      pcl::RadiusOutlierRemoval<PointT> outrem;
      outrem.setInputCloud(cluster);
      outrem.setRadiusSearch(0.8);
      outrem.setMinNeighborsInRadius(4);
      outrem.setKeepOrganized(false);
      outrem.filter(*cloud_filtered);

      // Remove NaN points if any
      std::vector<int> indices;
      pcl::removeNaNFromPointCloud(*cloud_filtered, *cloud_filtered, indices);

      // More lenient validation for far objects (smaller min dimension, volume)
      if (cloud_filtered->points.size() >= far_min_size &&
          !cloud_filtered->points.empty() &&
          isValidCluster(cloud_filtered, 0.005, 0.15, 0.03)) {
        clusters.push_back(cloud_filtered);
      }
    }
  }

  return clusters;
}

template <typename PointT>
bool ObstacleDetector<PointT>::isValidCluster(
    const typename pcl::PointCloud<PointT>::Ptr &cluster,
    const float min_volume, const float min_dimension,
    const float max_flatness_ratio) {

  if (cluster->points.empty()) {
    return false;
  }

  // Get bounding box dimensions
  PointT min_pt, max_pt;
  pcl::getMinMax3D(*cluster, min_pt, max_pt);

  float dx = max_pt.x - min_pt.x;
  float dy = max_pt.y - min_pt.y;
  float dz = max_pt.z - min_pt.z;

  // Check minimum dimensions - filter out tiny debris
  if (dx < min_dimension && dy < min_dimension && dz < min_dimension) {
    return false;
  }

  // Check volume - filter out very small objects
  float volume = dx * dy * dz;
  if (volume < min_volume) {
    return false;
  }

  // Check aspect ratio to filter out flat ground patches that slipped through
  // Calculate flatness as ratio of smallest dimension to largest
  float min_dim = std::min({dx, dy, dz});
  float max_dim = std::max({dx, dy, dz});

  if (max_dim > 0.0f && (min_dim / max_dim) < max_flatness_ratio) {
    // Too flat - likely ground noise or wall
    return false;
  }

  return true;
}

template <typename PointT>
Box ObstacleDetector<PointT>::axisAlignedBoundingBox(
    const typename pcl::PointCloud<PointT>::ConstPtr &cluster, const int id) {
  // Find bounding box for one of the clusters
  PointT min_pt, max_pt;
  pcl::getMinMax3D(*cluster, min_pt, max_pt);

  const Eigen::Vector3f position((max_pt.x + min_pt.x) / 2,
                                 (max_pt.y + min_pt.y) / 2,
                                 (max_pt.z + min_pt.z) / 2);
  const Eigen::Vector3f dimension((max_pt.x - min_pt.x), (max_pt.y - min_pt.y),
                                  (max_pt.z - min_pt.z));

  return Box(id, position, dimension);
}

template <typename PointT>
Box ObstacleDetector<PointT>::pcaBoundingBox(
    const typename pcl::PointCloud<PointT>::Ptr &cluster, const int id) {
  // Compute the bounding box height (to be used later for recreating the box)
  PointT min_pt, max_pt;
  pcl::getMinMax3D(*cluster, min_pt, max_pt);
  const float box_height = max_pt.z - min_pt.z;
  // const float box_z = (max_pt.z + min_pt.z) / 2;

  // Compute the cluster centroid
  Eigen::Vector4f pca_centroid;
  pcl::compute3DCentroid(*cluster, pca_centroid);

  // Squash the cluster to x-y plane with z = centroid z
  for (size_t i = 0; i < cluster->size(); ++i) {
    cluster->points[i].z = pca_centroid(2);
  }

  // Compute principal directions & Transform the original cloud to PCA
  // coordinates
  pcl::PointCloud<pcl::PointXYZ>::Ptr pca_projected_cloud(
      new pcl::PointCloud<pcl::PointXYZ>);
  pcl::PCA<pcl::PointXYZ> pca;
  pca.setInputCloud(cluster);
  pca.project(*cluster, *pca_projected_cloud);

  const auto eigen_vectors = pca.getEigenVectors();

  // Get the minimum and maximum points of the transformed cloud.
  pcl::getMinMax3D(*pca_projected_cloud, min_pt, max_pt);
  const Eigen::Vector3f meanDiagonal =
      0.5f * (max_pt.getVector3fMap() + min_pt.getVector3fMap());

  // Final transform
  const Eigen::Quaternionf quaternion(
      eigen_vectors);  // Quaternions are a way to do rotations
                       // https://www.youtube.com/watch?v=mHVwd8gYLnI
  const Eigen::Vector3f position =
      eigen_vectors * meanDiagonal + pca_centroid.head<3>();
  const Eigen::Vector3f dimension((max_pt.x - min_pt.x), (max_pt.y - min_pt.y),
                                  box_height);

  return Box(id, position, dimension, quaternion);
}

// ************************* Tracking ***************************
template <typename PointT>
void ObstacleDetector<PointT>::obstacleTracking(
    const std::vector<Box> &prev_boxes, std::vector<Box> *curr_boxes,
    const float displacement_thresh, const float iou_thresh) {
  // Tracking (based on the change in size and displacement between frames)

  if (curr_boxes->empty() || prev_boxes.empty()) {
    return;
  } else {
    // vectors containing the id of boxes in left and right sets
    std::vector<int> pre_ids;
    std::vector<int> cur_ids;
    std::vector<int> matches;

    // Associate Boxes that are similar in two frames
    auto connection_pairs = associateBoxes(prev_boxes, *curr_boxes,
                                           displacement_thresh, iou_thresh);

    if (connection_pairs.empty()) return;

    // Construct the connection matrix for Hungarian Algorithm's use
    auto connection_matrix =
        connectionMatrix(connection_pairs, &pre_ids, &cur_ids);

    // Use Hungarian Algorithm to solve for max-matching
    matches = hungarian(connection_matrix);

    for (int j = 0; j < matches.size(); ++j) {
      // find the index of the previous box that the current box corresponds to
      const auto pre_id = pre_ids[matches[j]];
      const auto pre_index = searchBoxIndex(prev_boxes, pre_id);

      // find the index of the current box that needs to be changed
      const auto cur_id = cur_ids[j];  // right and matches has the same size
      const auto cur_index = searchBoxIndex(*curr_boxes, cur_id);

      if (pre_index > -1 && cur_index > -1) {
        // change the id of the current box to the same as the previous box
        (*curr_boxes)[cur_index].id = prev_boxes[pre_index].id;
      }
    }
  }
}

template <typename PointT>
bool ObstacleDetector<PointT>::compareBoxes(const Box &a, const Box &b,
                                            const float displacement_thresh,
                                            const float iou_thresh) {
  // Percetage Displacements ranging between [0.0, +oo]
  const float dis =
      sqrt((a.position[0] - b.position[0]) * (a.position[0] - b.position[0]) +
           (a.position[1] - b.position[1]) * (a.position[1] - b.position[1]) +
           (a.position[2] - b.position[2]) * (a.position[2] - b.position[2]));

  const float a_max_dim =
      std::max(a.dimension[0], std::max(a.dimension[1], a.dimension[2]));
  const float b_max_dim =
      std::max(b.dimension[0], std::max(b.dimension[1], b.dimension[2]));
  const float ctr_dis = dis / std::min(a_max_dim, b_max_dim);

  // Dimension similiarity values between [0.0, 1.0]
  const float x_dim =
      2 * (a.dimension[0] - b.dimension[0]) / (a.dimension[0] + b.dimension[0]);
  const float y_dim =
      2 * (a.dimension[1] - b.dimension[1]) / (a.dimension[1] + b.dimension[1]);
  const float z_dim =
      2 * (a.dimension[2] - b.dimension[2]) / (a.dimension[2] + b.dimension[2]);

  if (ctr_dis <= displacement_thresh && x_dim <= iou_thresh &&
      y_dim <= iou_thresh && z_dim <= iou_thresh) {
    return true;
  } else {
    return false;
  }
}

template <typename PointT>
std::vector<std::vector<int>> ObstacleDetector<PointT>::associateBoxes(
    const std::vector<Box> &prev_boxes, const std::vector<Box> &curr_boxes,
    const float displacement_thresh, const float iou_thresh) {
  std::vector<std::vector<int>> connection_pairs;

  for (auto &prev_box : prev_boxes) {
    for (auto &curBox : curr_boxes) {
      // Add the indecies of a pair of similiar boxes to the matrix
      if (this->compareBoxes(curBox, prev_box, displacement_thresh,
                             iou_thresh)) {
        connection_pairs.push_back({prev_box.id, curBox.id});
      }
    }
  }

  return connection_pairs;
}

template <typename PointT>
std::vector<std::vector<int>> ObstacleDetector<PointT>::connectionMatrix(
    const std::vector<std::vector<int>> &connection_pairs,
    std::vector<int> *left, std::vector<int> *right) {
  // Hash the box ids in the connection_pairs to two vectors(sets), left and
  // right
  for (auto &pair : connection_pairs) {
    const bool left_found = std::any_of(left->begin(), left->end(),
                                        [pair](int i) { return i == pair[0]; });
    if (!left_found) left->push_back(pair[0]);
    const bool right_found = std::any_of(
        right->begin(), right->end(), [pair](int j) { return j == pair[1]; });
    if (!right_found) right->push_back(pair[1]);
  }

  std::vector<std::vector<int>> connection_matrix(
      left->size(), std::vector<int>(right->size(), 0));

  for (auto &pair : connection_pairs) {
    int left_index = -1;
    for (int i = 0; i < left->size(); ++i) {
      if ((*left)[i] == pair[0]) left_index = i;
    }

    int right_index = -1;
    for (int i = 0; i < right->size(); ++i) {
      if ((*right)[i] == pair[1]) right_index = i;
    }

    if (left_index != -1 && right_index != -1)
      connection_matrix[left_index][right_index] = 1;
  }

  return connection_matrix;
}

template <typename PointT>
bool ObstacleDetector<PointT>::hungarianFind(
    const int i, const std::vector<std::vector<int>> &connection_matrix,
    std::vector<bool> *right_connected, std::vector<int> *right_pair) {
  for (int j = 0; j < connection_matrix[0].size(); ++j) {
    if (connection_matrix[i][j] == 1 && (*right_connected)[j] == false) {
      (*right_connected)[j] = true;

      if ((*right_pair)[j] == -1 ||
          hungarianFind((*right_pair)[j], connection_matrix, right_connected,
                        right_pair)) {
        (*right_pair)[j] = i;
        return true;
      }
    }
  }

  return false;
}

template <typename PointT>
std::vector<int> ObstacleDetector<PointT>::hungarian(
    const std::vector<std::vector<int>> &connection_matrix) {
  std::vector<bool> right_connected(connection_matrix[0].size(), false);
  std::vector<int> right_pair(connection_matrix[0].size(), -1);

  int count = 0;
  for (int i = 0; i < connection_matrix.size(); ++i) {
    if (hungarianFind(i, connection_matrix, &right_connected, &right_pair))
      count++;
  }

// bring the log back here
  RCLCPP_INFO(rclcpp::get_logger("obstacle_detector_logger"), "For: %d current frame bounding boxes, found: %d matches in previous frame", right_pair.size(), count);

  return right_pair;
}

template <typename PointT>
int ObstacleDetector<PointT>::searchBoxIndex(const std::vector<Box> &boxes,
                                             const int id) {
  for (int i = 0; i < boxes.size(); i++) {
    if (boxes[i].id == id) return i;
  }

  return -1;
}

}  // namespace lidar_obstacle_detector
