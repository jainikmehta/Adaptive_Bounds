from launch import LaunchDescription
from launch_ros.actions import Node
from launch.actions import SetEnvironmentVariable, ExecuteProcess, TimerAction
from ament_index_python.packages import get_package_share_directory
import os


def generate_launch_description():
    pkg_share = get_package_share_directory("adaptive_sigma_real_test")
    config_file = os.path.join(pkg_share, "config", "real_test_params.yaml")
    rviz_config = os.path.join(pkg_share, "config", "real_test.rviz")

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



    return LaunchDescription(
        env_actions
        + [
            mocap_launch,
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
