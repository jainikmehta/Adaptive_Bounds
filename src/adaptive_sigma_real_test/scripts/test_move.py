#!/usr/bin/env python3

import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Twist, PoseStamped
import math
from rclpy.qos import QoSProfile, QoSReliabilityPolicy, QoSDurabilityPolicy

class SimpleTestMover(Node):
    def __init__(self):
        super().__init__('simple_test_mover')
        
        self.robots = ['tb24', 'tb25', 'tb26']
        
        self.pubs = {}
        self.poses = {}
        qos = QoSProfile(
            reliability=QoSReliabilityPolicy.BEST_EFFORT,
            durability=QoSDurabilityPolicy.VOLATILE,
            depth=10
        )
        for r in self.robots:
            self.pubs[r] = self.create_publisher(Twist, f'/{r}/cmd_vel', qos)
            self.create_subscription(PoseStamped, f'/arena/robot_pose/{r}', lambda msg, name=r: self.pose_cb(msg, name), 10)
            self.poses[r] = None
            
        self.timer = self.create_timer(0.1, self.on_timer)
        self.get_logger().info('Simple test mover started. Will move robots slowly while keeping them inside bounds.')

    def pose_cb(self, msg, name):
        self.poses[name] = msg.pose

    def on_timer(self):
        for r in self.robots:
            pose = self.poses[r]
            twist = Twist()
            
            # Simple movement logic
            if pose is None:
                # If we don't have a pose yet, just slowly rotate
                twist.angular.z = 0.3
            else:
                x = pose.position.x
                y = pose.position.y
                
                # Soft boundaries to avoid walls (Arena is ~2.19m x 3.36m)
                margin = 0.5
                x_min, x_max = margin, 2.19 - margin
                y_min, y_max = margin, 3.36 - margin
                
                if x < x_min or x > x_max or y < y_min or y > y_max:
                    # Near boundary, rotate to face inwards
                    q = pose.orientation
                    yaw = math.atan2(2.0 * q.w * q.z, 1.0 - 2.0 * q.z * q.z)
                    
                    # Point towards center (1.1, 1.68)
                    target_yaw = math.atan2(1.68 - y, 1.1 - x)
                    err = (target_yaw - yaw + math.pi) % (2 * math.pi) - math.pi
                    
                    twist.linear.x = 0.0
                    twist.angular.z = 0.5 if err > 0 else -0.5
                else:
                    # Safe to move forward with a slight curve
                    twist.linear.x = 0.08
                    twist.angular.z = 0.1
                    
            self.pubs[r].publish(twist)

def main(args=None):
    rclpy.init(args=args)
    node = SimpleTestMover()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        # Stop all robots before shutting down
        for pub in node.pubs.values():
            pub.publish(Twist())
        node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()
