from launch import LaunchDescription
from launch_ros.actions import Node
from launch.actions import DeclareLaunchArgument, SetEnvironmentVariable, ExecuteProcess, TimerAction
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from ament_index_python.packages import get_package_share_directory
import os
import time


def generate_launch_description():
    pkg_share = get_package_share_directory("adaptive_sigma_real_test")
    config_file = os.path.join(pkg_share, "config", "real_test_params.yaml")
    rviz_config = os.path.join(pkg_share, "config", "real_test.rviz")
    workspace_root = os.path.expanduser("~/Documents/adaptive_bounds")
    bag_dir = os.path.join(workspace_root, "logs", f"debug_bag_{time.strftime('%Y%m%d_%H%M%S')}")

    # Path to custom FastDDS profile that increases UDP/SHM buffer sizes.
    # This prevents "sequence size exceeds remaining buffer" errors caused by
    # large messages (URDF, diagnostics, images) from TurtleBots on the network.
    fastdds_profile = os.path.join(
        os.path.dirname(os.path.dirname(os.path.dirname(pkg_share))),
        "fastdds_profile.xml",
    )
    # Fallback: look relative to workspace root
    if not os.path.isfile(fastdds_profile):
        fastdds_profile = os.path.join(
            os.path.expanduser("~"),
            "Documents", "adaptive_bounds", "fastdds_profile.xml",
        )

    env_actions = []
    if os.path.isfile(fastdds_profile):
        env_actions.append(
            SetEnvironmentVariable("FASTRTPS_DEFAULT_PROFILES_FILE", fastdds_profile)
        )

    mocap_launch = ExecuteProcess(
        cmd=['ros2', 'launch', 'mocap4r2_optitrack_driver', 'optitrack2.launch.py'],
        output='screen'
    )

    debug_bag = ExecuteProcess(
        cmd=[
            'ros2', 'bag', 'record',
            '-o', bag_dir,
            '/runner/status',
            '/runner/debug',
            '/runner/command_diagnostics',
            '/runner/viz_data',
            '/tb25/cmd_vel',
            '/arena/robot_pose/tb25',
            '/arena/robot_twist/tb25',
            '/arena/static_obstacles',
            '/arena/dynamic_obstacles',
            '/episode/active',
            '/episode/goal',
        ],
        output='screen',
        condition=IfCondition(LaunchConfiguration('record_debug_bag')),
    )


    return LaunchDescription(
        env_actions
        + [
            DeclareLaunchArgument(
                'record_debug_bag',
                default_value='false',
                description='Record lightweight runner/debug topics to logs/debug_bag_*.',
            ),
            mocap_launch,
            debug_bag,
            Node(
                package="adaptive_sigma_real_test",
                executable="state_estimator",
                name="state_estimator",
                output="screen",
                parameters=[config_file],
            ),
            Node(
                package="adaptive_sigma_real_test",
                executable="obstacle_manager",
                name="obstacle_manager",
                output="screen",
                parameters=[config_file],
            ),
            Node(
                package="adaptive_sigma_real_test",
                executable="goal_server",
                name="goal_server",
                output="screen",
                parameters=[config_file],
            ),
            Node(
                package="adaptive_sigma_real_test",
                executable="episode_manager",
                name="episode_manager",
                output="screen",
                parameters=[config_file],
            ),
            Node(
                package="adaptive_sigma_real_test",
                executable="adaptive_sigma_runner",
                name="adaptive_sigma_runner",
                output="screen",
                parameters=[config_file],
            ),
            Node(
                package="adaptive_sigma_real_test",
                executable="nmpc_viz",
                name="nmpc_viz",
                output="screen",
            ),
            Node(
                package="rviz2",
                executable="rviz2",
                name="rviz2",
                output="screen",
                arguments=["-d", rviz_config],
            ),
        ]
    )
