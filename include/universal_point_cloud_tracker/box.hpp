/* box.hpp

 * Copyright (C) 2021 SS47816

 * Implementation of the Box and BoxQ class

**/

#pragma once

#include <Eigen/Geometry>
#include <pcl_conversions/pcl_conversions.h>
#include <pcl/point_cloud.h>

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
#include <pcl/point_types.h>

struct Box {
 public:
  int id;
  Eigen::Vector3f position;
  Eigen::Vector3f dimension;
  Eigen::Quaternionf quaternion;

  Box() {}

  Box(int id, Eigen::Vector3f position, Eigen::Vector3f dimension)
      : id(id),
        position(position),
        dimension(dimension),
        quaternion(Eigen::Quaternionf(1, 0, 0, 0)) {}

  Box(int id, Eigen::Vector3f position, Eigen::Vector3f dimension,
      Eigen::Quaternionf quaternion)
      : id(id),
        position(position),
        dimension(dimension),
        quaternion(quaternion) {}
};

Box cloudToBox(
  const pcl::PointCloud<pcl::PointXYZ>::ConstPtr &cluster, const int id) {
  // Find bounding box for one of the clusters
  pcl::PointXYZ min_pt, max_pt;
  pcl::getMinMax3D(*cluster, min_pt, max_pt);

  const Eigen::Vector3f position((max_pt.x + min_pt.x) / 2,
                                 (max_pt.y + min_pt.y) / 2,
                                 (max_pt.z + min_pt.z) / 2);
  const Eigen::Vector3f dimension((max_pt.x - min_pt.x), (max_pt.y - min_pt.y),
                                  (max_pt.z - min_pt.z));

  return Box(id, position, dimension);
}