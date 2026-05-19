#!/usr/bin/env python3

import json
import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSDurabilityPolicy, QoSProfile, QoSReliabilityPolicy

from geometry_msgs.msg import Point, PoseStamped, TwistStamped, TransformStamped
from std_msgs.msg import String
from visualization_msgs.msg import Marker, MarkerArray
from mocap4r2_msgs.msg import RigidBodies
from tf2_ros import TransformBroadcaster


def parse_json_map(param_value, expected='dict'):
    if isinstance(param_value, str):
        value = json.loads(param_value) if param_value else ({} if expected == 'dict' else [])
    else:
        value = param_value
    if expected == 'dict' and not isinstance(value, dict):
        raise ValueError(f'Expected dict-like JSON, got: {type(value)}')
    if expected == 'list' and not isinstance(value, list):
        raise ValueError(f'Expected list-like JSON, got: {type(value)}')
    return value


def safe_json(data: dict) -> str:
    return json.dumps(data, separators=(",", ":"), allow_nan=False)


def normalize_angle(angle: float) -> float:
    return math.atan2(math.sin(angle), math.cos(angle))


@dataclass
class MarkerPoint3D:
    name: str
    x: float
    y: float
    z: float


@dataclass
class BodySnapshot:
    name: str
    x3: float = 0.0
    y3: float = 0.0
    z3: float = 0.0
    qx: float = 0.0
    qy: float = 0.0
    qz: float = 0.0
    qw: float = 1.0
    stamp_sec: float = 0.0
    recv_sec: float = 0.0
    valid: bool = False
    markers: Dict[str, MarkerPoint3D] = field(default_factory=dict)


@dataclass
class BodyState2D:
    x: float
    y: float
    yaw: float
    stamp_sec: float


class StateEstimator(Node):
    def __init__(self) -> None:
        super().__init__('state_estimator')

        self.declare_parameter('rigid_bodies_topic', '/rigid_bodies')
        self.declare_parameter('source_frame', 'map')
        self.declare_parameter('arena_frame', 'arena')
        self.declare_parameter('planar_x_axis', 'x')
        self.declare_parameter('planar_y_axis', 'z')
        self.declare_parameter('vertical_axis', 'y')
        self.declare_parameter('invert_planar_x', False)
        self.declare_parameter('invert_planar_y', False)
        # Hardcoded arena calibration (from scripts/calibrate_arena.py)
        self.declare_parameter('arena_origin_2d', [-1.0882, -1.2432])
        self.declare_parameter('arena_origin_3d', [-1.0882, 0.1118, -1.2432])
        self.declare_parameter('arena_width_m', 2.1670)
        self.declare_parameter('arena_height_m', 3.3290)
        self.declare_parameter('arena_yaw_rad', -0.015012)
        self.declare_parameter('arena_x_axis', [0.999887, -0.015011])
        self.declare_parameter('arena_y_axis', [0.015011, 0.999887])
        self.declare_parameter('robot_names', ['tb24', 'tb25', 'tb26'])
        self.declare_parameter('agent_name', 'tb24')
        self.declare_parameter('dynamic_obstacle_names', ['tb25', 'tb26'])
        self.declare_parameter('static_obstacle_names', ['box1', 'box2'])
        self.declare_parameter('robot_visual_radius_m', 0.18)
        self.declare_parameter('static_visual_radius_m', 0.125)
        self.declare_parameter('publish_rate_hz', 20.0)
        self.declare_parameter('max_pose_age_sec', 0.5)
        self.declare_parameter('heading_front_marker_json', '{"tb24": "tb24_c1", "tb25": "tb25_c1", "tb26": "tb26_c2"}')
        self.declare_parameter('heading_rear_markers_json', '{"tb24": ["tb24_c2", "tb24_c3"], "tb25": ["tb25_c2", "tb25_c3"], "tb26": ["tb26_c1", "tb26_c3"]}')
        self.declare_parameter('debug_log_every_n', 50)

        self.rigid_topic = str(self.get_parameter('rigid_bodies_topic').value)
        self.source_frame = str(self.get_parameter('source_frame').value)
        self.arena_frame = str(self.get_parameter('arena_frame').value)
        self.planar_x_axis = str(self.get_parameter('planar_x_axis').value)
        self.planar_y_axis = str(self.get_parameter('planar_y_axis').value)
        self.vertical_axis = str(self.get_parameter('vertical_axis').value)
        self.invert_x = bool(self.get_parameter('invert_planar_x').value)
        self.invert_y = bool(self.get_parameter('invert_planar_y').value)
        self.robot_names = list(self.get_parameter('robot_names').value)
        self.agent_name = str(self.get_parameter('agent_name').value)
        self.dynamic_obstacle_names = list(self.get_parameter('dynamic_obstacle_names').value)
        self.static_obstacle_names = list(self.get_parameter('static_obstacle_names').value)
        self.robot_visual_radius = float(self.get_parameter('robot_visual_radius_m').value)
        self.static_visual_radius = float(self.get_parameter('static_visual_radius_m').value)
        self.publish_rate_hz = float(self.get_parameter('publish_rate_hz').value)
        self.max_pose_age_sec = float(self.get_parameter('max_pose_age_sec').value)
        self.heading_front_marker = parse_json_map(self.get_parameter('heading_front_marker_json').value, 'dict')
        self.heading_rear_markers = parse_json_map(self.get_parameter('heading_rear_markers_json').value, 'dict')
        self.debug_log_every_n = int(self.get_parameter('debug_log_every_n').value)

        # Build static arena transform from calibrated parameters
        origin_2d = list(self.get_parameter('arena_origin_2d').value)
        origin_3d = list(self.get_parameter('arena_origin_3d').value)
        # Apply coordinate inversion to origin_2d
        inv_origin_2d = [
            -origin_2d[0] if self.invert_x else origin_2d[0],
            -origin_2d[1] if self.invert_y else origin_2d[1],
        ]
        self._arena_tf = {
            'origin': tuple(inv_origin_2d),
            'origin_3d': MarkerPoint3D('arena_origin', *origin_3d),
            'width': float(self.get_parameter('arena_width_m').value),
            'height': float(self.get_parameter('arena_height_m').value),
            'yaw': float(self.get_parameter('arena_yaw_rad').value),
            'x_axis': tuple(self.get_parameter('arena_x_axis').value),
            'y_axis': tuple(self.get_parameter('arena_y_axis').value),
        }

        self.body_cache: Dict[str, BodySnapshot] = {}
        self.robot_prev: Dict[str, BodyState2D] = {}
        self._state_pubs: Dict[str, rclpy.publisher.Publisher] = {}
        self.debug_count = 0

        self.pose_pubs: Dict[str, rclpy.publisher.Publisher] = {}
        self.twist_pubs: Dict[str, rclpy.publisher.Publisher] = {}
        output_qos = QoSProfile(depth=1)
        for name in self.robot_names:
            self.pose_pubs[name] = self.create_publisher(PoseStamped, f'/arena/robot_pose/{name}', output_qos)
            self.twist_pubs[name] = self.create_publisher(TwistStamped, f'/arena/robot_twist/{name}', output_qos)

        self.pub_arena_info = self.create_publisher(String, '/arena/info', output_qos)
        self.pub_markers = self.create_publisher(MarkerArray, '/arena/markers', output_qos)

        self.tf_broadcaster = TransformBroadcaster(self)

        mocap_qos = QoSProfile(
            reliability=QoSReliabilityPolicy.BEST_EFFORT,
            durability=QoSDurabilityPolicy.VOLATILE,
            depth=1,
        )
        self.sub = self.create_subscription(RigidBodies, self.rigid_topic, self.rigid_cb, mocap_qos)
        self.timer = self.create_timer(1.0 / max(self.publish_rate_hz, 1.0), self.on_timer)
        self.get_logger().info(f'state_estimator listening on {self.rigid_topic}')

    def _coord(self, point: MarkerPoint3D, axis_name: str) -> float:
        val = getattr(point, axis_name)
        if axis_name == self.planar_x_axis and self.invert_x:
            return -val
        if axis_name == self.planar_y_axis and self.invert_y:
            return -val
        return val

    @staticmethod
    def _is_center_marker(marker_name: str) -> bool:
        name = marker_name.lower()
        return name.endswith('_c1') or name.endswith('_c_1') or name in ('c1', 'c_1')

    def center_marker(self, body: BodySnapshot) -> Optional[MarkerPoint3D]:
        exact_names = (f'{body.name}_c1', f'{body.name}_c_1')
        for marker_name in exact_names:
            if marker_name in body.markers:
                return body.markers[marker_name]
        return next((mk for name, mk in body.markers.items() if self._is_center_marker(name)), None)

    def marker_to_uv(self, point: MarkerPoint3D) -> Tuple[float, float]:
        return self._coord(point, self.planar_x_axis), self._coord(point, self.planar_y_axis)

    def vertical_coord(self, point: MarkerPoint3D) -> float:
        return getattr(point, self.vertical_axis)

    @staticmethod
    def _pose_to_rviz(body: 'BodySnapshot') -> Tuple[float, float, float]:
        return (body.x3, body.z3, body.y3)

    @staticmethod
    def _marker_to_rviz(mk: MarkerPoint3D) -> Tuple[float, float, float]:
        return (mk.x, mk.y, mk.z)

    @staticmethod
    def rotate_vector_by_quat(qx, qy, qz, qw, vx, vy, vz):
        tx = 2.0 * (qy * vz - qz * vy)
        ty = 2.0 * (qz * vx - qx * vz)
        tz = 2.0 * (qx * vy - qy * vx)

        rx = vx + qw * tx + (qy * tz - qz * ty)
        ry = vy + qw * ty + (qz * tx - qx * tz)
        rz = vz + qw * tz + (qx * ty - qy * tx)

        return rx, ry, rz

    def rigid_cb(self, msg: RigidBodies) -> None:
        stamp_sec = float(msg.header.stamp.sec) + float(msg.header.stamp.nanosec) * 1e-9
        recv_sec = self.get_clock().now().nanoseconds * 1e-9
        for rb in msg.rigidbodies:
            name = str(rb.rigid_body_name)
            snap = BodySnapshot(name=name)
            
            # Store raw Motive world coordinates
            snap.x3 = float(rb.pose.position.x)
            snap.y3 = float(rb.pose.position.y)
            snap.z3 = float(rb.pose.position.z)
            
            snap.qx = float(rb.pose.orientation.x)
            snap.qy = float(rb.pose.orientation.y)
            snap.qz = float(rb.pose.orientation.z)
            snap.qw = float(rb.pose.orientation.w)
            snap.stamp_sec = stamp_sec
            snap.recv_sec = recv_sec
            snap.valid = True
            for mk in rb.markers:
                mk_name = str(mk.marker_name) if mk.marker_name else f'{name}_m{mk.marker_index}'
                
                # Motive is configured as Z-up natively, so local markers are already Z-up!
                lx = float(mk.translation.x)
                ly = float(mk.translation.y)
                lz = float(mk.translation.z)
            
                # Use Motive X/Z as RViz X/Y. Do not mirror X.
                wx = lx
                wy = lz
                wz = ly
            
                snap.markers[mk_name] = MarkerPoint3D(
                    name=mk_name,
                    x=wx,
                    y=wy,
                    z=wz,
                )
            self.body_cache[name] = snap

    def get_fresh_body(self, name: str, now_sec: float) -> Optional[BodySnapshot]:
        body = self.body_cache.get(name)
        if body is None or not body.valid:
            return None
        if now_sec - body.recv_sec > self.max_pose_age_sec:
            return None
        return body

    def get_arena_transform(self) -> Dict[str, object]:
        """Return the static arena transform from calibrated parameters."""
        return self._arena_tf

    def publish_arena_tf(self, arena_tf: Dict[str, object], now_msg) -> None:
        t = TransformStamped()
        t.header.stamp = now_msg
        t.header.frame_id = self.source_frame
        t.child_frame_id = self.arena_frame

        ox, oy = arena_tf['origin']
        t.transform.translation.x = float(ox)
        t.transform.translation.y = float(oy)
        t.transform.translation.z = 0.0

        yaw = float(arena_tf['yaw'])
        t.transform.rotation.x = 0.0
        t.transform.rotation.y = 0.0
        t.transform.rotation.z = math.sin(yaw / 2.0)
        t.transform.rotation.w = math.cos(yaw / 2.0)

        self.tf_broadcaster.sendTransform(t)

    def world_to_arena(self, uv: Tuple[float, float], arena_tf: Dict[str, object]) -> Tuple[float, float]:
        ox, oy = arena_tf['origin']
        x_axis = arena_tf['x_axis']
        y_axis = arena_tf['y_axis']
        dx = uv[0] - ox
        dy = uv[1] - oy
        ax = dx * x_axis[0] + dy * x_axis[1]
        ay = dx * y_axis[0] + dy * y_axis[1]
        return ax, ay

    def heading_from_markers(self, body: BodySnapshot, arena_tf: Dict[str, object]) -> float:
        c1_name = next((m for m in body.markers if 'c1' in m), None)
        f1_name = next((m for m in body.markers if 'f1' in m), None)

        if c1_name and f1_name:
            c1 = self.world_to_arena(
                self.marker_to_uv(body.markers[c1_name]),
                arena_tf
            )
            f1 = self.world_to_arena(
                self.marker_to_uv(body.markers[f1_name]),
                arena_tf
            )
            return math.atan2(f1[1] - c1[1], f1[0] - c1[0])

        prev = self.robot_prev.get(body.name)
        if prev is not None:
            return prev.yaw
        return 0.0

    def body_center_arena(self, body: BodySnapshot, arena_tf: Dict[str, object]) -> Tuple[float, float]:
        center = self.center_marker(body)
        if center is not None:
            return self.world_to_arena(self.marker_to_uv(center), arena_tf)
        if body.markers:
            pts = [self.world_to_arena(self.marker_to_uv(mk), arena_tf) for mk in body.markers.values()]
            return sum(p[0] for p in pts) / len(pts), sum(p[1] for p in pts) / len(pts)
        px, py, pz = self._pose_to_rviz(body)
        pt = MarkerPoint3D(body.name, px, py, pz)
        uv = (
            self._coord(pt, self.planar_x_axis),
            self._coord(pt, self.planar_y_axis),
        )
        return self.world_to_arena(uv, arena_tf)

    def publish_robot_pose_and_twist(self, name: str, body: BodySnapshot, arena_tf: Dict[str, object], now_msg) -> None:
        x, y = self.body_center_arena(body, arena_tf)
        yaw = self.heading_from_markers(body, arena_tf)

        pose = PoseStamped()
        pose.header.stamp = now_msg
        pose.header.frame_id = self.arena_frame
        pose.pose.position.x = x
        pose.pose.position.y = y
        pose.pose.position.z = 0.0
        pose.pose.orientation.z = math.sin(yaw / 2.0)
        pose.pose.orientation.w = math.cos(yaw / 2.0)
        self.pose_pubs[name].publish(pose)

        prev = self.robot_prev.get(name)
        vx = 0.0
        vy = 0.0
        wz = 0.0
        if prev is not None:
            dt = max(body.recv_sec - prev.stamp_sec, 1e-6)
            vx = (x - prev.x) / dt
            vy = (y - prev.y) / dt
            wz = normalize_angle(yaw - prev.yaw) / dt
        self.robot_prev[name] = BodyState2D(x=x, y=y, yaw=yaw, stamp_sec=body.recv_sec)

        twist = TwistStamped()
        twist.header.stamp = now_msg
        twist.header.frame_id = self.arena_frame
        twist.twist.linear.x = vx
        twist.twist.linear.y = vy
        twist.twist.angular.z = wz
        self.twist_pubs[name].publish(twist)

    def publish_markers(self, arena_tf: Dict[str, object], now_msg) -> None:
        ma = MarkerArray()

        # Arena boundary using exact same _marker_to_rviz as debug script
        import os, json
        cal_path = os.path.join(
            os.path.dirname(os.path.abspath(__file__)),
            '..', '..', 'config', 'arena_calibration.json')
        try:
            with open(cal_path) as f:
                cal = json.load(f)
            corners_3d = cal['corners_3d']
        except Exception:
            corners_3d = None

        if corners_3d and len(corners_3d) >= 4:
            rect = Marker()
            rect.header.frame_id = 'map'
            rect.header.stamp = now_msg
            rect.ns = 'arena_rect'
            rect.id = 0
            rect.type = Marker.LINE_STRIP
            rect.action = Marker.ADD
            rect.scale.x = 0.03
            rect.color.a = 1.0
            rect.color.r = 0.1
            rect.color.g = 0.9
            rect.color.b = 1.0
            for idx in [0, 1, 2, 3, 0]:
                c = corners_3d[idx]
                p = Point()
                p.x = float(c[0])
                p.y = float(c[2])
                p.z = float(c[1])
                rect.points.append(p)
            ma.markers.append(rect)

        mid = 100
        for body_name in self.robot_names + self.static_obstacle_names:
            body = self.body_cache.get(body_name)
            if body is None:
                continue
            is_robot = body_name in self.robot_names
            default_radius = self.robot_visual_radius if is_robot else self.static_visual_radius

            center = self.center_marker(body)
            if center is not None:
                rx, ry, rz = self._marker_to_rviz(center)
                if is_robot and body.markers:
                    marker_positions = [self._marker_to_rviz(mk) for mk in body.markers.values()]
                    marker_radius = max(math.hypot(p[0] - rx, p[1] - ry) for p in marker_positions)
                    box_radius = max(marker_radius, default_radius)
                else:
                    box_radius = default_radius
            elif not is_robot:
                self.get_logger().warn(
                    f'Static obstacle {body_name} has no c1/c_1 marker; not drawing it.',
                    throttle_duration_sec=2.0,
                )
                continue
            elif body.markers:
                marker_positions = [self._marker_to_rviz(mk) for mk in body.markers.values()]
                rx = sum(p[0] for p in marker_positions) / len(marker_positions)
                ry = sum(p[1] for p in marker_positions) / len(marker_positions)
                rz = sum(p[2] for p in marker_positions) / len(marker_positions)
                marker_radius = max(math.hypot(p[0] - rx, p[1] - ry) for p in marker_positions)
                box_radius = max(marker_radius, default_radius)
            else:
                rx, ry, rz = self._pose_to_rviz(body)
                box_radius = default_radius

            cz = rz

            # Filled circle disk (CYLINDER) — replaces old sphere + crosshair + bounding box
            is_agent = (body_name == self.agent_name)
            is_dynamic_obs = is_robot and not is_agent  # tb24, tb25 = dynamic obstacles

            disk = Marker()
            disk.header.frame_id = 'map'
            disk.header.stamp = now_msg
            disk.ns = f'{body_name}_disk'
            disk.id = mid; mid += 1
            disk.type = Marker.CYLINDER
            disk.action = Marker.ADD
            disk.pose.position.x = float(rx)
            disk.pose.position.y = float(ry)
            disk.pose.position.z = float(cz) - 0.01  # slightly below markers
            disk.pose.orientation.w = 1.0
            disk.scale.x = box_radius * 2.0  # diameter
            disk.scale.y = box_radius * 2.0
            disk.scale.z = 0.01  # very thin to look like a filled circle

            if is_agent:
                # Red for agent
                disk.color.r = 1.0; disk.color.g = 0.2; disk.color.b = 0.2; disk.color.a = 0.85
            elif is_dynamic_obs:
                # Green for dynamic obstacles
                disk.color.r = 0.2; disk.color.g = 1.0; disk.color.b = 0.2; disk.color.a = 0.85
            else:
                # Gray for static obstacles
                disk.color.r = 0.5; disk.color.g = 0.5; disk.color.b = 0.5; disk.color.a = 0.85
            ma.markers.append(disk)

            # Heading arrow (orientation in map frame) – robots only
            if is_robot:
                c1_name = next((m for m in body.markers if 'c1' in m), None)
                f1_name = next((m for m in body.markers if 'f1' in m), None)
                if c1_name and f1_name:
                    c1_mk = body.markers[c1_name]
                    f1_mk = body.markers[f1_name]
                    
                    arrow = Marker()
                    arrow.header.frame_id = 'map'
                    arrow.header.stamp = now_msg
                    arrow.ns = f'{body_name}_heading'
                    arrow.id = mid; mid += 1
                    arrow.type = Marker.ARROW
                    arrow.action = Marker.ADD
                    
                    p_c1 = Point()
                    mx, my, mz = self._marker_to_rviz(c1_mk)
                    p_c1.x = float(mx)
                    p_c1.y = float(my)
                    p_c1.z = float(mz)
                    
                    p_f1 = Point()
                    fx, fy, fz = self._marker_to_rviz(f1_mk)
                    p_f1.x = float(fx)
                    p_f1.y = float(fy)
                    p_f1.z = float(fz)
                    
                    arrow.points = [p_c1, p_f1]
                    arrow.scale.x = 0.03
                    arrow.scale.y = 0.06
                    arrow.scale.z = 0.08
                    arrow.color.a = 1.0
                    if is_agent:
                        arrow.color.r = 0.1; arrow.color.g = 1.0; arrow.color.b = 0.1
                    else:
                        arrow.color.r = 1.0; arrow.color.g = 0.2; arrow.color.b = 0.2
                    ma.markers.append(arrow)
                else:
                    # Use marker-based heading (computed in arena frame), then
                    # rotate by the arena yaw to get the heading in map frame.
                    yaw_arena = self.heading_from_markers(body, arena_tf)
                    yaw_map = yaw_arena + float(arena_tf['yaw'])
    
                    arrow = Marker()
                    arrow.header.frame_id = 'map'
                    arrow.header.stamp = now_msg
                    arrow.ns = f'{body_name}_heading'
                    arrow.id = mid; mid += 1
                    arrow.type = Marker.ARROW
                    arrow.action = Marker.ADD
                    arrow.pose.position.x = float(rx)
                    arrow.pose.position.y = float(ry)
                    arrow.pose.position.z = float(cz) + 0.08
                    arrow.pose.orientation.z = math.sin(yaw_map / 2.0)
                    arrow.pose.orientation.w = math.cos(yaw_map / 2.0)
                    arrow.scale.x = 0.50
                    arrow.scale.y = 0.06
                    arrow.scale.z = 0.06
                    arrow.color.a = 1.0
                    if is_agent:
                        arrow.color.r = 0.1; arrow.color.g = 1.0; arrow.color.b = 0.1
                    else:
                        arrow.color.r = 1.0; arrow.color.g = 0.2; arrow.color.b = 0.2
                    ma.markers.append(arrow)

        self.pub_markers.publish(ma)

    def on_timer(self) -> None:
        now_sec = self.get_clock().now().nanoseconds * 1e-9
        arena_tf = self.get_arena_transform()
        now_msg = self.get_clock().now().to_msg()

        self.publish_arena_tf(arena_tf, now_msg)

        info = {
            'frame': self.arena_frame,
            'source_frame': self.source_frame,
            'ready': True,
            'width': float(arena_tf['width']),
            'height': float(arena_tf['height']),
            'origin_u': float(arena_tf['origin'][0]),
            'origin_v': float(arena_tf['origin'][1]),
            'x_axis': [float(arena_tf['x_axis'][0]), float(arena_tf['x_axis'][1])],
            'y_axis': [float(arena_tf['y_axis'][0]), float(arena_tf['y_axis'][1])],
            'planar_axes_source': [self.planar_x_axis, self.planar_y_axis],
            'objects_seen': {},
        }

        for name in self.robot_names + self.static_obstacle_names:
            body = self.get_fresh_body(name, now_sec)
            info['objects_seen'][name] = body is not None
            if body is None:
                continue
            if name in self.robot_names:
                self.publish_robot_pose_and_twist(name, body, arena_tf, now_msg)

        self.pub_arena_info.publish(String(data=safe_json(info)))
        self.publish_markers(arena_tf, now_msg)

        self.debug_count += 1
        if self.debug_count % max(self.debug_log_every_n, 1) == 0:
            self.get_logger().info(
                f"Arena ready: width={arena_tf['width']:.3f} height={arena_tf['height']:.3f} using plane {self.planar_x_axis}-{self.planar_y_axis}"
            )


def main(args=None) -> None:
    rclpy.init(args=args)
    node = StateEstimator()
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
