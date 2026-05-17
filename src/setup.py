from setuptools import setup, find_packages
from glob import glob
import os

package_name = 'adaptive_sigma_real_test'

setup(
    name=package_name,
    version='0.0.1',
    packages=find_packages(
        include=[
            'adaptive_sigma_real_test',
            'adaptive_sigma_real_test.*',
        ]
    ),
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        (os.path.join('share', package_name, 'launch'), glob('launch/*.py')),
        (os.path.join('share', package_name, 'config'), glob('config/*.yaml') + glob('config/*.rviz')),

        # external adaptive-sigma python source files
        (
            os.path.join('share', package_name, 'external', 'adaptive_sigma'),
            glob('external/adaptive_sigma/*.py')
        ),

        # adaptive-sigma RL model files
        (
            os.path.join('share', package_name, 'external', 'adaptive_sigma', 'rl_models'),
            glob('external/adaptive_sigma/rl_models/*')
        ),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='Jainik',
    maintainer_email='jainiksmusic@gmail.com',
    description='Real-world testing package for adaptive sigma RL with OptiTrack and TurtleBots',
    license='MIT',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'state_estimator = adaptive_sigma_real_test.nodes.state_estimator:main',
            'obstacle_manager = adaptive_sigma_real_test.nodes.obstacle_manager:main',
            'goal_server = adaptive_sigma_real_test.nodes.goal_server:main',
            'episode_manager = adaptive_sigma_real_test.nodes.episode_manager:main',
            'adaptive_sigma_runner = adaptive_sigma_real_test.nodes.adaptive_sigma_runner:main',
            'test_move = adaptive_sigma_real_test.scripts.test_move:main',
            'nmpc_viz = adaptive_sigma_real_test.nodes.nmpc_viz:main',
        ],
    },
)
