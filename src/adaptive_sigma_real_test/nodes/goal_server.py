#!/usr/bin/env python3
"""
Goal Server — relays 2D Nav Goal from RViz to /episode/goal.

If the goal is already in the 'arena' frame (e.g. RViz Fixed Frame = arena),
it passes through unchanged. If it's in 'map' frame, it transforms to arena
coordinates using the arena info published by state_estimator.
"""

import json
import math

import rclpy
from rclpy.node import Node
from geometry_msgs.msg import PoseStamped
from std_msgs.msg import String


class GoalServer(Node):
    def __init__(self) -> None:
        super().__init__('goal_server')
        self.declare_parameter('goal_input_topic', '/goal_pose')
        self.declare_parameter('goal_output_topic', '/episode/goal')
        goal_input = str(self.get_parameter('goal_input_topic').value)
        goal_output = str(self.get_parameter('goal_output_topic').value)

        self.arena_info = {}
        self.sub_arena = self.create_subscription(String, '/arena/info', self.arena_cb, 10)
        self.sub = self.create_subscription(PoseStamped, goal_input, self.goal_cb, 10)
        self.pub = self.create_publisher(PoseStamped, goal_output, 10)
        self.get_logger().info(f'Relaying {goal_input} -> {goal_output} (auto-detect frame)')

    def arena_cb(self, msg: String) -> None:
        try:
            self.arena_info = json.loads(msg.data) if msg.data else {}
        except json.JSONDecodeError:
            pass

    def goal_cb(self, msg: PoseStamped) -> None:
        if not self.arena_info or not self.arena_info.get('ready', False):
            self.get_logger().warn('Goal received but arena not ready yet — dropping')
            return

        frame = msg.header.frame_id

        if frame == 'arena':
            # Already in arena frame — pass through unchanged
            ax = msg.pose.position.x
            ay = msg.pose.position.y
            self.get_logger().info(
                f'Goal pass-through (already arena frame): ({ax:.3f},{ay:.3f})'
            )
            self.pub.publish(msg)
            return

        # Transform from map/other frame to arena coordinates
        origin_u = float(self.arena_info.get('origin_u', 0.0))
        origin_v = float(self.arena_info.get('origin_v', 0.0))
        x_axis = self.arena_info.get('x_axis', [1.0, 0.0])
        y_axis = self.arena_info.get('y_axis', [0.0, 1.0])

        mx = msg.pose.position.x
        my = msg.pose.position.y

        du = mx - origin_u
        dv = my - origin_v
        ax = du * x_axis[0] + dv * x_axis[1]
        ay = du * y_axis[0] + dv * y_axis[1]

        out = PoseStamped()
        out.header.stamp = msg.header.stamp
        out.header.frame_id = 'arena'
        out.pose.position.x = ax
        out.pose.position.y = ay
        out.pose.position.z = 0.0
        out.pose.orientation = msg.pose.orientation

        self.get_logger().info(
            f'Goal transform: {frame}({mx:.3f},{my:.3f}) -> arena({ax:.3f},{ay:.3f})'
        )
        self.pub.publish(out)


def main(args=None) -> None:
    rclpy.init(args=args)
    node = GoalServer()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
