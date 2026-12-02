"""Gazebo + MoveIt with a UR3e + Robotiq 2F-85, coloured blocks on the floor, robot at the ready pose."""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (AppendEnvironmentVariable, DeclareLaunchArgument, ExecuteProcess,
                            IncludeLaunchDescription, TimerAction)
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    # Let Gazebo resolve package://robotiq_description and package://ur_description meshes
    resource_dirs = os.pathsep.join(
        os.path.dirname(get_package_share_directory(p)) for p in ('robotiq_description', 'ur_description'))

    sim = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            PathJoinSubstitution([FindPackageShare('ur_simulation_gz'), 'launch', 'ur_sim_moveit.launch.py'])),
        launch_arguments={
            'ur_type': LaunchConfiguration('ur_type'),
            'launch_rviz': LaunchConfiguration('launch_rviz'),
            'launch_servo': 'false',
            'description_package': 'ur3_face_pick',
            'description_file': 'ur_robotiq.urdf.xacro',
            'runtime_config_package': 'ur3_face_pick',
            'controllers_file': 'ur_robotiq_controllers.yaml',
        }.items(),
    )
    gripper_spawner = Node(
        package='controller_manager', executable='spawner', output='screen',
        arguments=['robotiq_gripper_controller', '-c', '/controller_manager',
                   '--controller-manager-timeout', '120'])
    ready = ExecuteProcess(
        cmd=['ros2', 'action', 'send_goal', '/joint_trajectory_controller/follow_joint_trajectory',
             'control_msgs/action/FollowJointTrajectory',
             '{trajectory: {joint_names: [shoulder_pan_joint, shoulder_lift_joint, elbow_joint, '
             'wrist_1_joint, wrist_2_joint, wrist_3_joint], points: [{positions: '
             '[0.0, -1.57, 1.2, -1.2, -1.57, 0.0], time_from_start: {sec: 3}}]}}'],
        output='screen')
    open_gripper = ExecuteProcess(
        cmd=['ros2', 'action', 'send_goal', '/robotiq_gripper_controller/gripper_cmd',
             'control_msgs/action/GripperCommand', '{command: {position: 0.0, max_effort: 50.0}}'],
        output='screen')
    spawn = Node(package='ur3_face_pick', executable='spawn_blocks', output='screen')
    return LaunchDescription([
        DeclareLaunchArgument('ur_type', default_value='ur3e', choices=['ur3', 'ur3e']),
        DeclareLaunchArgument('launch_rviz', default_value='true'),
        AppendEnvironmentVariable('IGN_GAZEBO_RESOURCE_PATH', resource_dirs),
        sim,
        gripper_spawner,
        TimerAction(period=12.0, actions=[spawn]),
        TimerAction(period=15.0, actions=[ready, open_gripper]),
    ])
