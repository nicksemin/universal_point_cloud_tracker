# launch/universal_detector.launch.py
from launch import LaunchDescription
from launch_ros.actions import Node
from ament_index_python.packages import get_package_share_directory
import os

def generate_launch_description():
    pkg_share = get_package_share_directory('universal_point_cloud_tracker')
    param_file = os.path.join(pkg_share, 'config', 'other_lidar.yaml')

    return LaunchDescription([
        Node(
            package='universal_point_cloud_tracker',
            executable='detector_node',
            name='detector_node',
            parameters=[param_file]
        )
    ])