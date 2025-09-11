# Universal Point Cloud Tracker

A ROS2 package for 3D LiDAR obstacle detection and tracking with multi-sensor track handover capabilities.

## Requirements

- **Ubuntu:** 20.04 LTS (Focal Fossa)
- **ROS2:** Foxy Fitzroy
- **Dependencies:** PCL, Eigen3, tf2

## Building

```bash
cd ~/ros2_ws
colcon build --packages-select universal_point_cloud_tracker
```

## Running

```bash
# Source the workspace
source ~/ros2_ws/install/setup.bash

# Run the detector node with configuration
ros2 run universal_point_cloud_tracker detector_node --ros-args --params-file src/universal_point_cloud_tracker/config/other_lidar.yaml
```

## Configuration

Edit `config/other_lidar.yaml` to configure:
- Other LiDAR transform parameters
- Detection radius
- Track handover file paths

## Features

- 3D obstacle detection and tracking
- Multi-sensor track handover
- Proximity-based track ID assignment
- Real-time visualization markers