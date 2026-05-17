#!/usr/bin/env python3

import rclpy
from rclpy.node import Node
from mocap4r2_msgs.msg import RigidBodies
from typing import Tuple
import time

class RigidBodyVisualizer(Node):
    def __init__(self):
        super().__init__('rigid_body_visualizer')
        self.subscription = self.create_subscription(
            RigidBodies,
            '/rigid_bodies',
            self.rigid_cb,
            10
        )
        self.last_print_time = 0.0
        self.get_logger().info('RigidBodyVisualizer initialized. Waiting for box1 data on /rigid_bodies...')

    @staticmethod
    def rotate_vector_by_quat(qx: float, qy: float, qz: float, qw: float, vx: float, vy: float, vz: float) -> Tuple[float, float, float]:
        tx = 2.0 * (qy * vz - qz * vy)
        ty = 2.0 * (qz * vx - qx * vz)
        tz = 2.0 * (qx * vy - qy * vx)
        rx = vx + qw * tx + (qy * tz - qz * ty)
        ry = vy + qw * ty + (qz * tx - qx * tz)
        rz = vz + qw * tz + (qx * ty - qy * tx)
        return rx, ry, rz

    def rigid_cb(self, msg: RigidBodies) -> None:
        # Throttle printing to avoid spamming the terminal (e.g., 2 times a second)
        current_time = time.time()
        if current_time - self.last_print_time < 0.5:
            return

        for rb in msg.rigidbodies:
            if rb.rigid_body_name == 'box1':
                self.last_print_time = current_time
                print("\n" + "="*60)
                print(f"Rigid Body: {rb.rigid_body_name}")
                print(f"  Position: x={rb.pose.position.x: .4f}, y={rb.pose.position.y: .4f}, z={rb.pose.position.z: .4f}")
                print(f"  Orientat: x={rb.pose.orientation.x: .4f}, y={rb.pose.orientation.y: .4f}, z={rb.pose.orientation.z: .4f}, w={rb.pose.orientation.w: .4f}")
                print("-" * 60)
                
                for mk in rb.markers:
                    lx = float(mk.translation.x)
                    ly = float(mk.translation.y)
                    lz = float(mk.translation.z)
                    
                    # 1. Rotate the local marker vector by the rigid body's quaternion
                    rx, ry, rz = self.rotate_vector_by_quat(
                        rb.pose.orientation.x, rb.pose.orientation.y, rb.pose.orientation.z, rb.pose.orientation.w,
                        lx, ly, lz
                    )
                    
                    # 2. Add the rigid body's position to get global position
                    gx = rx + float(rb.pose.position.x)
                    gy = ry + float(rb.pose.position.y)
                    gz = rz + float(rb.pose.position.z)
                    
                    print(f"  Marker: {mk.marker_name}")
                    print(f"    Local Trans:  x={lx: .4f}, y={ly: .4f}, z={lz: .4f}")
                    print(f"    Rotated:      x={rx: .4f}, y={ry: .4f}, z={rz: .4f}")
                    print(f"    Global Pos:   x={gx: .4f}, y={gy: .4f}, z={gz: .4f}")
                print("="*60 + "\n")

def main(args=None):
    rclpy.init(args=args)
    node = RigidBodyVisualizer()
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
