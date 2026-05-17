from launch import LaunchDescription
from launch_ros.actions import Node
from ament_index_python.packages import get_package_share_directory
from launch.actions import ExecuteProcess, TimerAction
import os

def generate_launch_description():
    pkg_share = get_package_share_directory("adaptive_sigma_real_test")
    config_file = os.path.join(pkg_share, "config", "real_test_params.yaml")
    rviz_config = os.path.join(pkg_share, "config", "real_test.rviz")

    # Launch Mocap driver
    mocap_launch = ExecuteProcess(
        cmd=['ros2', 'launch', 'mocap4r2_optitrack_driver', 'optitrack2.launch.py'],
        output='screen'
    )

    # Activate Mocap node lifecycle
    mocap_activate = ExecuteProcess(
        cmd=['ros2', 'lifecycle', 'set', '/mocap4r2_optitrack_driver_node', 'activate'],
        output='screen'
    )

    # Delayed activation to ensure driver is up
    delayed_mocap_activate = TimerAction(
        period=3.0,
        actions=[mocap_activate]
    )

    state_estimator_node = Node(
        package="adaptive_sigma_real_test",
        executable="state_estimator",
        name="state_estimator",
        output="screen",
        parameters=[config_file],
    )

    rviz_node = Node(
        package="rviz2",
        executable="rviz2",
        name="rviz2",
        output="screen",
        arguments=["-d", rviz_config],
    )

    return LaunchDescription([
        mocap_launch,
        delayed_mocap_activate,
        state_estimator_node,
        rviz_node
    ])
