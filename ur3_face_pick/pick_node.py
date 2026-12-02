#!/usr/bin/env python3
"""
Robot task node: executes the tasks requested on /robot_task (std_msgs/String):

  "wave"           wave hello (gripper pointing up, swinging side to side, fingers opening/closing)
  "pick:<colour>"  pick the coloured block and hand it over to the person
                   (a bare "<colour>" is accepted too)

Pick sequence: home -> open gripper -> above block -> straight down -> close -> straight up -> home
-> hand-over pose -> wait -> open -> home.

Motion is collision-checked by MoveIt (move_group must be running): large moves are planned with
OMPL (MoveGroup action), the descent/ascent to the block is a straight Cartesian path
(compute_cartesian_path + ExecuteTrajectory). The floor is added to the planning scene, and the
SRDF includes the gripper, so neither the arm nor the gripper can hit itself or the table.
The gripper grasps physically. gripper_mode "effort" (Gazebo Classic parallel gripper): both fingers
are force-driven through effort_controllers/JointGroupEffortController, so the block is held only by
squeezing force and friction. gripper_mode "action": control_msgs/GripperCommand (Robotiq).  The Robotiq 2F-85 is
driven through control_msgs/GripperCommand (gripper_action); with gripper_action empty a
std_msgs/Bool is published on gripper_topic instead (True = close).

Status on /robot_task_status: "busy:<task>", "giving:<task>" (holding the block out to the
person), "done:<task>" or "failed:<task>".

grasp_assist (optional fallback, like the gazebo_grasp_fix plugin): once the grasp is detected
physically, fix the block to the gripper. Not needed by default: the arm is velocity-controlled in
Gazebo Classic (position-controlled joints are teleported, which cannot drag an object by
friction), so the squeezed block is carried by friction alone.

sim_carry (simulation, no gripper physics at all): the block "sticks" between the fingers. While holding, it is continuously
moved to the grasp point under tool0 instead of relying on contact physics: /gazebo/set_entity_state
for Gazebo Classic (sim_backend: classic) or `ign service set_pose` for Gazebo Fortress
(sim_backend: ignition). restock_blocks: in simulation, put the block back after the hand-over.
"""

import os
import subprocess
import threading
import time
from typing import Dict, List, Optional, Sequence

import yaml
import numpy as np

import rclpy
from rclpy.action import ActionClient
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.duration import Duration
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.time import Time
from ament_index_python.packages import get_package_share_directory
from builtin_interfaces.msg import Duration as DurationMsg
from control_msgs.action import FollowJointTrajectory, GripperCommand
from gazebo_msgs.srv import GetEntityState, SetEntityState
from geometry_msgs.msg import Pose, PoseStamped
from moveit_msgs.action import ExecuteTrajectory, MoveGroup
from moveit_msgs.msg import CollisionObject, Constraints, JointConstraint, PlanningScene
from moveit_msgs.srv import ApplyPlanningScene, GetCartesianPath, GetPositionIK
from shape_msgs.msg import SolidPrimitive
from sensor_msgs.msg import JointState
from std_msgs.msg import Bool, Float64MultiArray, String
from tf2_ros import Buffer, TransformListener
from trajectory_msgs.msg import JointTrajectoryPoint

UR_JOINTS = ['shoulder_pan_joint', 'shoulder_lift_joint', 'elbow_joint',
             'wrist_1_joint', 'wrist_2_joint', 'wrist_3_joint']


def load_blocks(path: str) -> dict:
    with open(path, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)


def _duration_msg(seconds: float) -> DurationMsg:
    return DurationMsg(sec=int(seconds), nanosec=int((seconds % 1.0) * 1e9))


class PickNode(Node):

    def __init__(self):
        super().__init__('pick_node')
        default_blocks = os.path.join(get_package_share_directory('ur3_face_pick'), 'config', 'blocks.yaml')
        p = self.declare_parameter
        p('blocks_file', default_blocks)
        p('group_name', 'ur_manipulator')
        p('base_frame', 'base_link')
        p('tool_frame', 'tool0')
        p('approach_height', 0.28)    # tool0 height above the block centre before descending [m]
        p('grasp_offset', 0.15)       # tool0 height above the block centre when grasping [m]
        p('home_positions', [0.0, -1.57, 1.2, -1.2, -1.57, 0.0])
        p('give_positions', [0.0, -1.0, 1.0, -3.1416, -1.5708, 0.0])
        # Wave: upper arm up, forearm tilted forward, gripper pointing up; wrist_2 swings it
        p('wave_positions', [0.0, -1.57, 0.5, 2.64, -1.5708, 0.0])
        p('wave_amplitude', 0.45)     # wrist_2 swing [rad]
        p('wave_count', 3)
        p('wave_period', 0.9)         # one side-to-side swing [s]
        p('give_wait', 2.0)           # time at the hand-over pose before opening [s]
        p('move_speed', 0.8)          # max joint speed [rad/s]
        p('min_move_time', 1.0)
        p('arrive_tolerance', 0.05)   # accept a move when every joint is this close [rad]
        p('action_name', '/joint_trajectory_controller/follow_joint_trajectory')
        p('gripper_mode', 'effort')   # effort (force-driven parallel gripper) | action (GripperCommand)
        p('gripper_effort_topic', '/gripper_effort_controller/commands')
        p('grip_force', 10.0)         # squeezing force per finger [N]
        p('open_force', 5.0)
        p('finger_joints', ['gripper_left_finger_joint', 'gripper_right_finger_joint'])
        p('gripper_action', '/robotiq_gripper_controller/gripper_cmd')
        p('gripper_closed', 0.79)     # Robotiq 2F-85 knuckle angle when fully closed [rad]
        p('gripper_open', 0.0)
        p('gripper_effort', 50.0)
        p('gripper_wait', 1.5)        # time for the fingers to close / open [s]
        p('gripper_topic', '/gripper_command')
        p('use_moveit', True)         # collision-checked planning (False: raw joint interpolation)
        p('planning_time', 5.0)
        p('velocity_scaling', 0.4)    # MoveIt speed scaling for planned moves
        p('floor_z', 0.0)             # table / floor height added to the planning scene [m]
        p('grasp_assist', False)      # fix the block to the gripper once physically grasped (fallback)
        p('sim_carry', False)
        p('restock_blocks', True)
        p('sim_backend', 'classic')   # classic (Gazebo Classic) | ignition (Gazebo Fortress)
        p('gz_world', 'empty')

        g = lambda n: self.get_parameter(n).value  # noqa: E731
        cfg = load_blocks(g('blocks_file'))
        self.blocks: Dict[str, List[float]] = {k: [float(v) for v in xyz] for k, xyz in cfg['blocks'].items()}
        self.base_frame, self.tool_frame = g('base_frame'), g('tool_frame')
        self.group = g('group_name')
        self.approach_h, self.grasp_off = float(g('approach_height')), float(g('grasp_offset'))
        self.home = [float(v) for v in g('home_positions')]
        self.give = [float(v) for v in g('give_positions')]
        self.wave_pose = [float(v) for v in g('wave_positions')]
        self.wave_amp, self.wave_count = float(g('wave_amplitude')), int(g('wave_count'))
        self.wave_period = float(g('wave_period'))
        self.give_wait = float(g('give_wait'))
        self.move_speed, self.min_move_time = float(g('move_speed')), float(g('min_move_time'))
        self.arrive_tol = float(g('arrive_tolerance'))
        self.sim_carry, self.gz_world = bool(g('sim_carry')), str(g('gz_world'))
        self.grasp_assist = bool(g('grasp_assist'))
        self._carry_offset: Optional[np.ndarray] = None   # block position in the tool0 frame
        self.sim_backend = str(g('sim_backend'))
        self.use_moveit = bool(g('use_moveit'))
        self.planning_time = float(g('planning_time'))
        self.vel_scale = float(g('velocity_scaling'))
        self.floor_z = float(g('floor_z'))
        self.restock = bool(g('restock_blocks'))
        self.grip_closed, self.grip_open = float(g('gripper_closed')), float(g('gripper_open'))
        self.grip_effort = float(g('gripper_effort'))
        self.grip_wait = float(g('gripper_wait'))
        self.gripper_mode = str(g('gripper_mode'))
        self.grip_force, self.open_force = float(g('grip_force')), float(g('open_force'))
        self.finger_joints = list(g('finger_joints'))
        self.fingers: Optional[List[float]] = None

        cb = ReentrantCallbackGroup()
        self.ik_client = self.create_client(GetPositionIK, '/compute_ik', callback_group=cb)
        self.cartesian_client = self.create_client(GetCartesianPath, '/compute_cartesian_path', callback_group=cb)
        self.scene_client = self.create_client(ApplyPlanningScene, '/apply_planning_scene', callback_group=cb)
        self.move_group = ActionClient(self, MoveGroup, '/move_action', callback_group=cb)
        self.execute = ActionClient(self, ExecuteTrajectory, '/execute_trajectory', callback_group=cb)
        self.traj_client = ActionClient(self, FollowJointTrajectory, g('action_name'), callback_group=cb)
        self.gripper_client = (ActionClient(self, GripperCommand, g('gripper_action'), callback_group=cb)
                               if g('gripper_action') and self.gripper_mode == 'action' else None)
        self.effort_pub = self.create_publisher(Float64MultiArray, g('gripper_effort_topic'), 10)
        self.gripper_pub = self.create_publisher(Bool, g('gripper_topic'), 10)
        self.state_client = (self.create_client(SetEntityState, '/gazebo/set_entity_state', callback_group=cb)
                             if self.sim_backend == 'classic' else None)
        self.get_state_client = (self.create_client(GetEntityState, '/gazebo/get_entity_state', callback_group=cb)
                                 if self.sim_backend == 'classic' else None)
        self.status_pub = self.create_publisher(String, '/robot_task_status', 10)
        self.create_subscription(JointState, '/joint_states', self._on_joints, 10, callback_group=cb)
        self.create_subscription(String, '/robot_task', self._on_request, 10, callback_group=cb)
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)

        self.q: Optional[List[float]] = None
        self.knuckle: Optional[float] = None
        self.busy = False
        self._carrying: Optional[str] = None
        self._scene_ready = False
        if self.use_moveit:
            threading.Thread(target=self._add_floor, daemon=True).start()
        self.get_logger().info(f"Robot task node ready. Tasks: wave, pick:{{{', '.join(self.blocks)}}}")

    # ------------------------------------------------------------------ ROS plumbing
    def _on_joints(self, msg: JointState) -> None:
        pos = dict(zip(msg.name, msg.position))
        if 'robotiq_85_left_knuckle_joint' in pos:
            self.knuckle = pos['robotiq_85_left_knuckle_joint']
        if all(j in pos for j in self.finger_joints):
            self.fingers = [pos[j] for j in self.finger_joints]
        if all(j in pos for j in UR_JOINTS):
            self.q = [pos[j] for j in UR_JOINTS]

    def _status(self, state: str, task: str) -> None:
        self.status_pub.publish(String(data=f'{state}:{task}'))

    def _on_request(self, msg: String) -> None:
        task = msg.data.strip()
        if self.busy:
            self.get_logger().warn(f'Busy, ignoring task {task}')
            return
        if task == 'wave':
            target = self._wave_sequence
        else:
            color = task.split(':', 1)[1] if task.startswith('pick:') else task
            if color not in self.blocks:
                self.get_logger().error(f'Unknown task {task}')
                self._status('failed', task)
                return
            task = f'pick:{color}'
            target = lambda: self._pick_sequence(color)  # noqa: E731
        self.busy = True

        def run():
            self._status('busy', task)
            ok = False
            try:
                target()
                ok = True
            except Exception as e:
                self.get_logger().error(f'Task {task} failed: {e}')
            finally:
                self._carrying = None
                try:
                    if task.startswith('pick:') and self._holding_something():
                        self._gripper(False)          # never leave with a half-held block
                    self._go(self.home)
                except Exception as e:
                    self.get_logger().error(f'Could not return home: {e}')
                if self.restock and task.startswith('pick:'):
                    time.sleep(0.5)
                    color = task.split(':', 1)[1]
                    self._gz_set_pose(f'{color}_block', self.blocks[color])   # restock for the next demo
                self._status('done' if ok else 'failed', task)
                self.busy = False
        threading.Thread(target=run, daemon=True).start()

    @staticmethod
    def _wait(future, timeout: float):
        done = threading.Event()
        future.add_done_callback(lambda _f: done.set())
        if not done.wait(timeout):
            raise TimeoutError('ROS call timed out')
        return future.result()

    # Gazebo often runs slower than real time on a laptop (real-time factor ~0.4), so durations
    # of robot motion are measured on the ROS clock (simulation time when use_sim_time is set).
    def _now(self) -> float:
        return self.get_clock().now().nanoseconds * 1e-9

    def _sleep(self, seconds: float) -> None:
        end = self._now() + seconds
        wall_end = time.time() + 20.0 * seconds + 5.0     # guard against a stopped clock
        while self._now() < end and time.time() < wall_end:
            time.sleep(0.02)

    def _wait_clock(self, future, timeout: float):
        """Like _wait, but the timeout runs on the ROS clock."""
        done = threading.Event()
        future.add_done_callback(lambda _f: done.set())
        end = self._now() + timeout
        wall_end = time.time() + 20.0 * timeout + 10.0
        while not done.wait(0.05):
            if self._now() > end or time.time() > wall_end:
                raise TimeoutError('ROS call timed out')
        return future.result()

    # ------------------------------------------------------------------ motion primitives
    def _ik(self, xyz: List[float], seed: List[float]) -> List[float]:
        """Joint solution for tool0 at xyz pointing straight down."""
        if not self.ik_client.wait_for_service(timeout_sec=5.0):
            raise RuntimeError('/compute_ik not available (is move_group running?)')
        req = GetPositionIK.Request()
        req.ik_request.group_name = self.group
        req.ik_request.ik_link_name = self.tool_frame
        req.ik_request.avoid_collisions = self.use_moveit
        req.ik_request.timeout = Duration(seconds=0.5).to_msg()
        req.ik_request.robot_state.joint_state.name = list(UR_JOINTS)
        req.ik_request.robot_state.joint_state.position = list(seed)
        pose = PoseStamped()
        pose.header.frame_id = self.base_frame
        pose.pose.position.x, pose.pose.position.y, pose.pose.position.z = xyz
        # 180 deg about X: tool0 z-axis points down
        pose.pose.orientation.x, pose.pose.orientation.w = 1.0, 0.0
        req.ik_request.pose_stamped = pose
        res = self._wait(self.ik_client.call_async(req), 5.0)
        if res.error_code.val != 1:
            raise RuntimeError(f'IK failed for {np.round(xyz, 3).tolist()} (code {res.error_code.val})')
        sol = dict(zip(res.solution.joint_state.name, res.solution.joint_state.position))
        return [sol[j] for j in UR_JOINTS]

    # ------------------------------------------------------------------ MoveIt (collision-checked)
    def _add_floor(self) -> None:
        """Put the floor / table into MoveIt's planning scene so plans never go through it."""
        if not self.scene_client.wait_for_service(timeout_sec=120.0):
            self.get_logger().error('/apply_planning_scene not available: floor not added')
            return
        box = SolidPrimitive(type=SolidPrimitive.BOX, dimensions=[2.0, 2.0, 0.02])
        pose = Pose()
        pose.position.z = self.floor_z - 0.011     # top surface 1 mm below floor_z
        pose.orientation.w = 1.0
        floor = CollisionObject(id='floor', operation=CollisionObject.ADD)
        floor.header.frame_id = self.base_frame
        floor.primitives, floor.primitive_poses = [box], [pose]
        scene = PlanningScene(is_diff=True)
        scene.world.collision_objects = [floor]
        res = self._wait(self.scene_client.call_async(ApplyPlanningScene.Request(scene=scene)), 10.0)
        self._scene_ready = bool(res.success)
        self.get_logger().info('Floor added to the MoveIt planning scene' if res.success else 'Could not add floor')

    def _plan_move(self, target: List[float], speed_scale: float = 1.0) -> None:
        """Collision-free motion to a joint target (MoveIt OMPL plan + execution)."""
        if not self.move_group.wait_for_server(timeout_sec=10.0):
            raise RuntimeError('MoveIt move_group not available')
        goal = MoveGroup.Goal()
        req = goal.request
        req.group_name = self.group
        req.num_planning_attempts = 5
        req.allowed_planning_time = self.planning_time
        req.max_velocity_scaling_factor = min(1.0, self.vel_scale * speed_scale)
        req.max_acceleration_scaling_factor = min(1.0, self.vel_scale * speed_scale)
        req.start_state.is_diff = True
        req.goal_constraints = [Constraints(joint_constraints=[
            JointConstraint(joint_name=j, position=float(q), tolerance_above=0.005, tolerance_below=0.005, weight=1.0)
            for j, q in zip(UR_JOINTS, target)])]
        goal.planning_options.plan_only = False
        goal.planning_options.planning_scene_diff.is_diff = True
        goal.planning_options.planning_scene_diff.robot_state.is_diff = True
        handle = self._wait(self.move_group.send_goal_async(goal), 10.0)
        if not handle.accepted:
            raise RuntimeError('MoveIt rejected the goal')
        result = self._wait_clock(handle.get_result_async(), self.planning_time + 60.0).result
        if result.error_code.val != 1:
            raise RuntimeError(f'MoveIt could not plan/execute a collision-free motion (code {result.error_code.val})')

    def _straight_to(self, xyz: List[float], speed_scale: float = 0.3) -> None:
        """Straight-line tool0 motion (gripper pointing down), collision-checked."""
        if not self.cartesian_client.wait_for_service(timeout_sec=10.0):
            raise RuntimeError('/compute_cartesian_path not available')
        req = GetCartesianPath.Request()
        req.header.frame_id = self.base_frame
        req.start_state.is_diff = True
        req.group_name = self.group
        req.link_name = self.tool_frame
        pose = Pose()
        pose.position.x, pose.position.y, pose.position.z = map(float, xyz)
        pose.orientation.x, pose.orientation.w = 1.0, 0.0
        req.waypoints = [pose]
        req.max_step = 0.005
        req.jump_threshold = 0.0
        req.avoid_collisions = True
        req.max_velocity_scaling_factor = min(1.0, self.vel_scale * speed_scale)
        req.max_acceleration_scaling_factor = min(1.0, self.vel_scale * speed_scale)
        res = self._wait(self.cartesian_client.call_async(req), 10.0)
        if res.fraction < 0.99:
            raise RuntimeError(f'Straight path blocked (only {res.fraction:.0%} feasible)')
        if not self.execute.wait_for_server(timeout_sec=10.0):
            raise RuntimeError('ExecuteTrajectory not available')
        handle = self._wait(self.execute.send_goal_async(ExecuteTrajectory.Goal(trajectory=res.solution)), 10.0)
        if not handle.accepted:
            raise RuntimeError('Trajectory execution rejected')
        duration = res.solution.joint_trajectory.points[-1].time_from_start
        result = self._wait_clock(handle.get_result_async(), duration.sec + duration.nanosec * 1e-9 + 10.0).result
        if result.error_code.val != 1:
            raise RuntimeError(f'Straight motion failed (code {result.error_code.val})')

    def _go(self, target: List[float], speed_scale: float = 1.0) -> None:
        """Large move: collision-checked with MoveIt, or plain joint interpolation if disabled."""
        if self.use_moveit:
            self._plan_move(target, speed_scale)
        else:
            self._move(target, speed_scale)

    def _arrived(self, target: Sequence[float]) -> bool:
        return self.q is not None and float(np.max(np.abs(np.subtract(self.q, target)))) <= self.arrive_tol

    def _follow(self, waypoints: List[List[float]], times: List[float]) -> None:
        """Execute a joint trajectory through waypoints reached at the given times [s]."""
        if not self.traj_client.wait_for_server(timeout_sec=5.0):
            raise RuntimeError('Trajectory action server not available')
        goal = FollowJointTrajectory.Goal()
        goal.trajectory.joint_names = list(UR_JOINTS)
        for i, (q, t) in enumerate(zip(waypoints, times)):
            pt = JointTrajectoryPoint()
            pt.positions = [float(v) for v in q]
            if i == len(waypoints) - 1:
                pt.velocities = [0.0] * 6
            pt.time_from_start = _duration_msg(t)
            goal.trajectory.points.append(pt)
        handle = self._wait(self.traj_client.send_goal_async(goal), 5.0)
        if not handle.accepted:
            raise RuntimeError('Trajectory goal rejected')
        try:
            result = self._wait_clock(handle.get_result_async(), times[-1] + 3.0)
        except TimeoutError:
            # The controller sometimes never reports success (e.g. something presses on the
            # gripper). If the arm is where it should be, carry on instead of hanging.
            if self._arrived(waypoints[-1]):
                handle.cancel_goal_async()
                return
            raise RuntimeError('Arm did not reach the target (blocked?)')
        if result.result.error_code != 0 and not self._arrived(waypoints[-1]):
            raise RuntimeError(f'Trajectory failed: {result.result.error_string}')

    def _move(self, target: List[float], speed_scale: float = 1.0) -> None:
        start = self.q or target
        dist = float(np.max(np.abs(np.subtract(target, start))))
        self._follow([target], [max(self.min_move_time, dist / (self.move_speed * speed_scale))])

    def _holding_something(self) -> bool:
        """Fingers not fully open (used to release before returning home after a failure)."""
        if self.gripper_mode == 'effort':
            return self.fingers is not None and min(self.fingers) < 0.04
        return self.knuckle is not None and self.knuckle > 0.05

    def _gripper(self, close: bool, position: Optional[float] = None) -> None:
        if self.gripper_mode == 'effort':
            force = -self.grip_force if close else self.open_force
            self.effort_pub.publish(Float64MultiArray(data=[force] * len(self.finger_joints)))
            self._sleep(self.grip_wait)
            if close and self.fingers is not None:
                width = sum(self.fingers)
                if width < 0.005:
                    raise RuntimeError('Gripper closed on nothing: block missed')
                self.get_logger().info(f'Holding the block (finger opening {width * 100:.1f} cm)')
            return
        if self.gripper_client is None:
            self.gripper_pub.publish(Bool(data=close))
            time.sleep(0.6)
            return
        if not self.gripper_client.wait_for_server(timeout_sec=5.0):
            raise RuntimeError('Gripper action server not available')
        goal = GripperCommand.Goal()
        goal.command.position = position if position is not None else (self.grip_closed if close else self.grip_open)
        goal.command.max_effort = self.grip_effort
        handle = self._wait(self.gripper_client.send_goal_async(goal), 5.0)
        if not handle.accepted:
            raise RuntimeError('Gripper goal rejected')
        # The controller may never report "stalled" while the fingers squeeze the block,
        # so wait a fixed time and check the finger angle instead of waiting for the result
        self._sleep(self.grip_wait)
        if close and not self.sim_carry and self.knuckle is not None and self.knuckle > self.grip_closed - 0.03:
            raise RuntimeError(f'Gripper closed on nothing (knuckle {self.knuckle:.2f} rad): block missed')

    # ------------------------------------------------------------------ simulation carry
    def _gz_set_pose(self, name: str, xyz: Sequence[float]) -> None:
        if self.state_client is not None:
            if not self.state_client.service_is_ready():
                return
            req = SetEntityState.Request()
            req.state.name = name
            req.state.reference_frame = 'world'
            req.state.pose.position.x, req.state.pose.position.y, req.state.pose.position.z = map(float, xyz)
            req.state.pose.orientation.w = 1.0
            # zero twist: the held block must not accumulate falling speed between updates
            try:
                self._wait(self.state_client.call_async(req), 1.0)
            except TimeoutError:
                pass
            return
        req = (f'name: "{name}" position: {{x: {xyz[0]:.4f} y: {xyz[1]:.4f} z: {xyz[2]:.4f}}} '
               'orientation: {w: 1}')
        try:
            subprocess.run(['ign', 'service', '-s', f'/world/{self.gz_world}/set_pose',
                            '--reqtype', 'ignition.msgs.Pose', '--reptype', 'ignition.msgs.Boolean',
                            '--timeout', '300', '--req', req],
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=2.0)
        except (OSError, subprocess.TimeoutExpired):
            pass

    def _tool_pose(self):
        """(position, 3x3 rotation) of tool0 in the base frame."""
        tf = self.tf_buffer.lookup_transform(self.base_frame, self.tool_frame, Time())
        t, r = tf.transform.translation, tf.transform.rotation
        x, y, z, w = r.x, r.y, r.z, r.w
        rot = np.array([
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])
        return np.array([t.x, t.y, t.z]), rot

    def _attach(self, color: str) -> None:
        """Fix the block to the gripper at the relative pose it was physically grasped in."""
        offset = np.array([0.0, 0.0, self.grasp_off])          # default: centred between the fingers
        if self.get_state_client is not None and self.get_state_client.wait_for_service(timeout_sec=2.0):
            try:
                res = self._wait(self.get_state_client.call_async(
                    GetEntityState.Request(name=f'{color}_block', reference_frame='world')), 2.0)
                if res.success:
                    p = res.state.pose.position
                    tool_p, tool_r = self._tool_pose()
                    offset = tool_r.T @ (np.array([p.x, p.y, p.z]) - tool_p)
            except Exception as e:
                self.get_logger().warn(f'Could not read the block pose ({e}); holding it centred')
        self._carry_offset = offset
        self._carrying = color
        threading.Thread(target=self._carry_loop, args=(color,), daemon=True).start()

    def _carry_loop(self, color: str) -> None:
        name = f'{color}_block'
        while self._carrying == color:
            try:
                tool_p, tool_r = self._tool_pose()
                offset = self._carry_offset if self._carry_offset is not None else np.array([0.0, 0.0, self.grasp_off])
                self._gz_set_pose(name, (tool_p + tool_r @ offset).tolist())
                time.sleep(0.01)
            except Exception:
                time.sleep(0.05)

    # ------------------------------------------------------------------ tasks
    def _wave_sequence(self) -> None:
        self.get_logger().info('Waving hello')
        self._go(self.wave_pose, speed_scale=1.5)
        waypoints, times, t = [], [], 0.0
        for i in range(2 * self.wave_count):
            q = list(self.wave_pose)
            q[4] += self.wave_amp if i % 2 == 0 else -self.wave_amp
            t += self.wave_period / 2 if i == 0 else self.wave_period
            waypoints.append(q)
            times.append(t)
        waypoints.append(list(self.wave_pose))
        times.append(t + self.wave_period / 2)
        # Open and close the fingers like a hand while waving (best effort)
        threading.Thread(target=self._wave_fingers, args=(times[-1],), daemon=True).start()
        self._follow(waypoints, times)     # small swing around a collision-free pose
        self._go(self.home, speed_scale=1.5)

    def _wave_fingers(self, duration: float) -> None:
        end = self._now() + duration
        closed = False
        try:
            while self._now() < end:
                closed = not closed
                if self.gripper_mode == 'effort':
                    force = -self.open_force if closed else self.open_force
                    self.effort_pub.publish(Float64MultiArray(data=[force] * len(self.finger_joints)))
                    self._sleep(self.wave_period)
                    continue
                goal = GripperCommand.Goal()
                goal.command.position = 0.5 if closed else self.grip_open
                goal.command.max_effort = self.grip_effort
                if self.gripper_client is not None:
                    self.gripper_client.send_goal_async(goal)
                self._sleep(self.wave_period)
            if self.gripper_mode == 'effort':
                self.effort_pub.publish(Float64MultiArray(data=[self.open_force] * len(self.finger_joints)))
            elif self.gripper_client is not None:
                goal = GripperCommand.Goal()
                goal.command.position = self.grip_open
                self.gripper_client.send_goal_async(goal)
        except Exception:
            pass

    def _pick_sequence(self, color: str) -> None:
        bx, by, bz = self.blocks[color]
        above = [bx, by, bz + self.approach_h]
        grasp = [bx, by, bz + self.grasp_off]
        q_above = self._ik(above, self.home)
        self.get_logger().info(f'Picking {color} block at ({bx:.2f}, {by:.2f}, {bz:.2f})')

        self._gripper(False)
        self._go(q_above)
        if self.use_moveit:
            self._straight_to(grasp, speed_scale=0.3)
        else:
            self._move(self._ik(grasp, q_above), speed_scale=0.4)
        self._gripper(True)                    # physical: raises if the fingers closed on nothing
        if self.sim_carry or self.grasp_assist:
            self._attach(color)
        if self.use_moveit:
            self._straight_to(above, speed_scale=0.3)
        else:
            self._move(q_above, speed_scale=0.4)
        self._go(self.home, speed_scale=0.8)
        self._go(self.give, speed_scale=0.8)
        self.get_logger().info('At hand-over pose')
        self._status('giving', f'pick:{color}')
        self._sleep(self.give_wait)
        self._carrying = None                  # released: the block falls under gravity
        self._gripper(False)


def main(args=None):
    rclpy.init(args=args)
    node = PickNode()
    executor = MultiThreadedExecutor()
    executor.add_node(node)
    try:
        executor.spin()
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
