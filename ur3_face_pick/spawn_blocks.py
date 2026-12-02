#!/usr/bin/env python3
"""
Spawn the coloured blocks of blocks.yaml into the running Gazebo world.

    spawn_blocks [blocks.yaml] [--classic] [--no-gravity]
      --classic     Gazebo Classic via /spawn_entity (otherwise Gazebo Fortress via ros_gz_sim create)
      --no-gravity  for pick_node sim_carry (block teleported with the gripper instead of grasped)

By default the blocks are ordinary physical objects (50 g, gravity, high-friction contact), so the
gripper really has to squeeze them to lift them.
"""

import os
import subprocess
import sys

from ament_index_python.packages import get_package_share_directory
from rclpy.utilities import remove_ros_args

from ur3_face_pick.pick_node import load_blocks

RGBA = {'red': '0.85 0.1 0.1 1', 'green': '0.1 0.7 0.2 1', 'blue': '0.1 0.3 0.9 1', 'yellow': '0.95 0.8 0.05 1'}


def block_sdf(name: str, size, rgba: str, gravity: bool = True) -> str:
    sx, sy, sz = size
    m = 0.05
    ixx, iyy, izz = m * (sy * sy + sz * sz) / 12, m * (sx * sx + sz * sz) / 12, m * (sx * sx + sy * sy) / 12
    s = f'{sx} {sy} {sz}'
    return f"""<sdf version="1.6"><model name="{name}"><link name="link"><gravity>{'true' if gravity else 'false'}</gravity>
<inertial><mass>{m}</mass><inertia><ixx>{ixx}</ixx><iyy>{iyy}</iyy><izz>{izz}</izz></inertia></inertial>
<collision name="c"><geometry><box><size>{s}</size></box></geometry>
<surface><friction><ode><mu>10.0</mu><mu2>10.0</mu2></ode></friction>
<contact><ode><kp>1000000</kp><kd>100</kd></ode></contact>
</surface></collision>
<visual name="v"><geometry><box><size>{s}</size></box></geometry>
<material><ambient>{rgba}</ambient><diffuse>{rgba}</diffuse></material></visual>
</link></model></sdf>"""


def spawn_classic(blocks: dict, size, rgba_of, gravity: bool) -> None:
    import rclpy
    from gazebo_msgs.srv import SpawnEntity
    from geometry_msgs.msg import Pose
    rclpy.init()
    node = rclpy.create_node('spawn_blocks')
    client = node.create_client(SpawnEntity, '/spawn_entity')
    if not client.wait_for_service(timeout_sec=60.0):
        raise RuntimeError('/spawn_entity not available (is Gazebo Classic running?)')
    for color, (x, y, z) in blocks.items():
        name = f'{color}_block'
        req = SpawnEntity.Request(name=name, xml=block_sdf(name, size, rgba_of(color), gravity),
                                   initial_pose=Pose())
        req.initial_pose.position.x, req.initial_pose.position.y, req.initial_pose.position.z = x, y, z
        future = client.call_async(req)
        rclpy.spin_until_future_complete(node, future, timeout_sec=10.0)
        result = future.result()
        print(f'spawned {name} at ({x}, {y}, {z})' if result and result.success else f'failed to spawn {name}')
    node.destroy_node()
    rclpy.shutdown()


def main():
    args = remove_ros_args(sys.argv)[1:]
    classic = '--classic' in args
    gravity = '--no-gravity' not in args
    args = [a for a in args if not a.startswith('--')]
    path = args[0] if args else os.path.join(
        get_package_share_directory('ur3_face_pick'), 'config', 'blocks.yaml')
    cfg = load_blocks(path)
    size = cfg.get('block_size', 0.04)
    size = [float(size)] * 3 if not isinstance(size, list) else [float(v) for v in size]
    rgba_of = lambda c: RGBA.get(c, '0.5 0.5 0.5 1')  # noqa: E731
    if classic:
        spawn_classic(cfg['blocks'], size, rgba_of, gravity)
        return
    for color, (x, y, z) in cfg['blocks'].items():
        name = f'{color}_block'
        subprocess.run(['ros2', 'run', 'ros_gz_sim', 'create', '-world', 'empty', '-name', name,
                        '-x', str(x), '-y', str(y), '-z', str(z),
                        '-string', block_sdf(name, size, rgba_of(color), gravity)], check=False)
        print(f'spawned {name} at ({x}, {y}, {z})')


if __name__ == '__main__':
    main()
