"""Face interaction (voice) + robot task nodes (start sim.launch.py or the real UR driver + MoveIt first)."""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    params = os.path.join(get_package_share_directory('ur3_face_pick'), 'config', 'face_pick_params.yaml')
    use_sim_time = LaunchConfiguration('use_sim_time')
    return LaunchDescription([
        DeclareLaunchArgument('camera_id', default_value='0'),
        DeclareLaunchArgument('use_sim_time', default_value='true'),
        DeclareLaunchArgument('sim_carry', default_value='false'),
        DeclareLaunchArgument('sim_backend', default_value='classic', choices=['classic', 'ignition']),
        Node(package='ur3_face_pick', executable='interaction_node', name='interaction_node', output='screen',
             parameters=[params, {'camera_id': LaunchConfiguration('camera_id')}]),
        Node(package='ur3_face_pick', executable='pick_node', name='pick_node', output='screen',
             parameters=[params, {'use_sim_time': use_sim_time,
                                  'sim_carry': LaunchConfiguration('sim_carry'),
                                  'sim_backend': LaunchConfiguration('sim_backend')}]),
    ])
