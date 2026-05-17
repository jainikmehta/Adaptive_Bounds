import rclpy
from rclpy.node import Node
from mocap4r2_msgs.msg import RigidBodies

class TestSub(Node):
    def __init__(self):
        super().__init__('test_sub')
        self.sub = self.create_subscription(RigidBodies, '/rigid_bodies', self.cb, 10)
    def cb(self, msg):
        for rb in msg.rigidbodies:
            self.get_logger().info(f"{rb.rigid_body_name}: y={rb.pose.position.y:.3f}, z={rb.pose.position.z:.3f}")

rclpy.init()
node = TestSub()
rclpy.spin_once(node, timeout_sec=2.0)
node.destroy_node()
rclpy.shutdown()
