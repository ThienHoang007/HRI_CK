import os
from glob import glob
from setuptools import find_packages, setup


def tree(src, dst):
    """data_files entries for a whole directory tree (e.g. the Vosk model)."""
    return [(os.path.join(dst, os.path.relpath(root, src)), [os.path.join(root, f) for f in files])
            for root, _, files in os.walk(src) if files]


package_name = 'ur3_face_pick'

setup(
    name=package_name,
    version='0.1.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        (os.path.join('share', package_name, 'launch'), glob('launch/*.launch.py')),
        (os.path.join('share', package_name, 'config'), glob('config/*.yaml')),
        (os.path.join('share', package_name, 'config', 'ur3e'), glob('config/ur3e/*.yaml')),
        (os.path.join('share', package_name, 'config', 'ur3'), glob('config/ur3/*.yaml')),
        (os.path.join('share', package_name, 'urdf'), glob('urdf/*.xacro')),
        (os.path.join('share', package_name, 'worlds'), glob('worlds/*.world')),
        (os.path.join('share', package_name, 'srdf'), glob('srdf/*.xacro')),
        (os.path.join('share', package_name, 'rviz'), glob('rviz/*.rviz')),
        (os.path.join('share', package_name, 'models'), [f for f in glob('models/*') if os.path.isfile(f)]),
        (os.path.join('share', package_name, 'models', 'tts'), glob('models/tts/*')),
    ] + tree('models/asr', os.path.join('share', package_name, 'models', 'asr')) + [
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='thienhoang',
    maintainer_email='thienhoang7125@gmail.com',
    description='UR3 face recognition + favourite-colour block hand-over',
    license='Apache-2.0',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'interaction_node = ur3_face_pick.interaction_node:main',
            'pick_node = ur3_face_pick.pick_node:main',
            'spawn_blocks = ur3_face_pick.spawn_blocks:main',
        ],
    },
)
