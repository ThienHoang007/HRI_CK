"""
Gazebo Classic + MoveIt with a UR3e + force-driven parallel gripper (physical grasping), coloured
blocks on the floor, robot at the ready pose. Lighter than sim.launch.py (Gazebo Fortress).

    ros2 launch ur3_face_pick sim_classic.launch.py [gazebo_gui:=false] [launch_rviz:=true]
"""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (AppendEnvironmentVariable, DeclareLaunchArgument, ExecuteProcess,
                            IncludeLaunchDescription, RegisterEventHandler, SetEnvironmentVariable,
                            TimerAction)
from launch.event_handlers import OnProcessExit
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import Command, FindExecutable, LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    pkg = get_package_share_directory('ur3_face_pick')
    ur_type = LaunchConfiguration('ur_type')
    # Let Gazebo resolve package://robotiq_description and package://ur_description meshes
    model_dirs = os.pathsep.join(
        os.path.dirname(get_package_share_directory(p)) for p in ('robotiq_description', 'ur_description'))

    robot_description = ParameterValue(Command([
        PathJoinSubstitution([FindExecutable(name='xacro')]), ' ',
        os.path.join(pkg, 'urdf', 'ur_parallel.urdf.xacro'),
        ' name:=ur ur_type:=', ur_type,
        ' sim_gazebo:=true',
        ' simulation_controllers:=', os.path.join(pkg, 'config', 'ur_parallel_controllers_classic.yaml'),
    ]), value_type=str)

    gazebo = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            PathJoinSubstitution([FindPackageShare('gazebo_ros'), 'launch', 'gazebo.launch.py'])),
        launch_arguments={
            'world': PathJoinSubstitution([pkg, 'worlds', LaunchConfiguration('world_file')]),
            'gui': LaunchConfiguration('gazebo_gui'),
        }.items(),
    )
    robot_state_publisher = Node(
        package='robot_state_publisher', executable='robot_state_publisher', output='both',
        parameters=[{'use_sim_time': True, 'robot_description': robot_description}])
    spawn_robot = Node(
        package='gazebo_ros', executable='spawn_entity.py', output='screen',
        arguments=['-entity', 'ur', '-topic', 'robot_description'])

    def spawner(name):
        return Node(package='controller_manager', executable='spawner', output='screen',
                    arguments=[name, '-c', '/controller_manager', '--controller-manager-timeout', '120'])

    moveit = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            PathJoinSubstitution([FindPackageShare('ur_moveit_config'), 'launch', 'ur_moveit.launch.py'])),
        launch_arguments={
            'ur_type': ur_type,
            'description_package': 'ur3_face_pick',
            'description_file': 'ur_parallel.urdf.xacro',
            # SRDF with the gripper: MoveIt checks arm and gripper self-collisions
            'moveit_config_package': 'ur3_face_pick',
            'moveit_config_file': 'ur_parallel.srdf.xacro',
            'use_sim_time': 'true',
            'launch_rviz': LaunchConfiguration('launch_rviz'),
        }.items(),
    )
    spawn_blocks = Node(package='ur3_face_pick', executable='spawn_blocks', output='screen',
                        arguments=['--classic'])
    ready = ExecuteProcess(
        cmd=['ros2', 'action', 'send_goal', '/joint_trajectory_controller/follow_joint_trajectory',
             'control_msgs/action/FollowJointTrajectory',
             '{trajectory: {joint_names: [shoulder_pan_joint, shoulder_lift_joint, elbow_joint, '
             'wrist_1_joint, wrist_2_joint, wrist_3_joint], points: [{positions: '
             '[0.0, -1.57, 1.2, -1.2, -1.57, 0.0], time_from_start: {sec: 3}}]}}'],
        output='screen')
    open_gripper = ExecuteProcess(
        cmd=['ros2', 'topic', 'pub', '--once', '/gripper_effort_controller/commands',
             'std_msgs/msg/Float64MultiArray', '{data: [5.0, 5.0]}'],
        output='screen')

    # Controllers start once the robot exists in Gazebo; blocks and the ready pose follow
    after_spawn = RegisterEventHandler(OnProcessExit(target_action=spawn_robot, on_exit=[
        spawner('joint_state_broadcaster'),
        spawner('joint_trajectory_controller'),
        spawner('gripper_effort_controller'),
        spawn_blocks,
        TimerAction(period=8.0, actions=[ready, open_gripper]),
    ]))

    return LaunchDescription([
        DeclareLaunchArgument('ur_type', default_value='ur3e', choices=['ur3', 'ur3e']),
        DeclareLaunchArgument('gazebo_gui', default_value='true'),
        # face_pick.world (ODE physics, fast) | face_pick_dart.world (DART physics, ~3x slower)
        DeclareLaunchArgument('world_file', default_value='face_pick.world'),
        DeclareLaunchArgument('launch_rviz', default_value='true'),
        AppendEnvironmentVariable('GAZEBO_MODEL_PATH', model_dirs),
        # Never try to download models from the online database (hangs without internet)
        SetEnvironmentVariable('GAZEBO_MODEL_DATABASE_URI', ''),
        gazebo,
        robot_state_publisher,
        spawn_robot,
        after_spawn,
        moveit,
    ])
