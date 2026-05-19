#!/usr/bin/env python3

import json
import math
from typing import Dict, List, Optional, Tuple

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSDurabilityPolicy, QoSProfile, QoSReliabilityPolicy
from geometry_msgs.msg import Point
from std_msgs.msg import String
from visualization_msgs.msg import Marker, MarkerArray
from mocap4r2_msgs.msg import RigidBodies


def parse_json_map(param_value):
    if isinstance(param_value, str):
        value = json.loads(param_value) if param_value else {}
    else:
        value = param_value
    if not isinstance(value, dict):
        raise ValueError(f'Expected dict-like JSON, got: {type(value)}')
    return value


def safe_json(data: dict) -> str:
    return json.dumps(data, separators=(",", ":"), allow_nan=False)


def make_circle_marker(ns: str, mid: int, frame_id: str, stamp, x: float, y: float, radius: float,
                       r: float, g: float, b: float, a: float, width: float = 0.018) -> Marker:
    marker = Marker()
    marker.header.frame_id = frame_id
    marker.header.stamp = stamp
    marker.ns = ns
    marker.id = mid
    marker.type = Marker.LINE_STRIP
    marker.action = Marker.ADD
    marker.pose.orientation.w = 1.0
    marker.scale.x = float(width)
    marker.color.r = float(r)
    marker.color.g = float(g)
    marker.color.b = float(b)
    marker.color.a = float(a)
    n_points = 72
    for i in range(n_points + 1):
        theta = 2.0 * math.pi * i / n_points
        p = Point()
        p.x = float(x + radius * math.cos(theta))
        p.y = float(y + radius * math.sin(theta))
        p.z = 0.035
        marker.points.append(p)
    return marker


def make_text_marker(ns: str, mid: int, frame_id: str, stamp, text: str, x: float, y: float,
                     r: float, g: float, b: float, a: float = 1.0) -> Marker:
    marker = Marker()
    marker.header.frame_id = frame_id
    marker.header.stamp = stamp
    marker.ns = ns
    marker.id = mid
    marker.type = Marker.TEXT_VIEW_FACING
    marker.action = Marker.ADD
    marker.pose.position.x = float(x)
    marker.pose.position.y = float(y)
    marker.pose.position.z = 0.12
    marker.pose.orientation.w = 1.0
    marker.scale.z = 0.055
    marker.color.r = float(r)
    marker.color.g = float(g)
    marker.color.b = float(b)
    marker.color.a = float(a)
    marker.text = text
    return marker


class ObstacleManager(Node):
    def __init__(self) -> None:
        super().__init__('obstacle_manager')

        self.declare_parameter('rigid_bodies_topic', '/rigid_bodies')
        self.declare_parameter('arena_frame', 'arena')
        self.declare_parameter('planar_x_axis', 'x')
        self.declare_parameter('planar_y_axis', 'z')
        self.declare_parameter('invert_planar_x', False)
        self.declare_parameter('invert_planar_y', False)
        self.declare_parameter('arena_body_name', 'arena')
        self.declare_parameter('arena_corner_names_clockwise', ['arena_c1', 'arena_c4', 'arena_c3', 'arena_c2'])
        self.declare_parameter('dynamic_obstacle_names', ['tb25', 'tb26'])
        self.declare_parameter('static_obstacle_names', ['box1', 'box2'])
        self.declare_parameter('agent_radius_m', 0.18)
        self.declare_parameter('dynamic_radius_buffer_m', 0.03)
        self.declare_parameter('static_radius_buffer_m', 0.05)
        self.declare_parameter('dynamic_buffer_m', 0.03)
        self.declare_parameter('static_buffer_m', 0.05)
        self.declare_parameter('dynamic_radius_override_m', 0.0)
        self.declare_parameter('static_radius_override_m', 0.0)
        self.declare_parameter('heading_front_marker_json', '{"tb25": "tb25_c1", "tb26": "tb26_c2"}')
        self.declare_parameter('heading_rear_markers_json', '{"tb25": ["tb25_c2", "tb25_c3"], "tb26": ["tb26_c1", "tb26_c3"]}')
        self.declare_parameter('publish_rate_hz', 10.0)
        self.declare_parameter('max_pose_age_sec', 0.5)
        self.declare_parameter('hold_last_static_obstacles', True)
        self.declare_parameter('static_hold_timeout_sec', 300.0)

        self.rigid_topic = str(self.get_parameter('rigid_bodies_topic').value)
        self.arena_frame = str(self.get_parameter('arena_frame').value)
        self.planar_x_axis = str(self.get_parameter('planar_x_axis').value)
        self.planar_y_axis = str(self.get_parameter('planar_y_axis').value)
        self.invert_x = bool(self.get_parameter('invert_planar_x').value)
        self.invert_y = bool(self.get_parameter('invert_planar_y').value)
        self.arena_body_name = str(self.get_parameter('arena_body_name').value)
        self.arena_corner_names = list(self.get_parameter('arena_corner_names_clockwise').value)
        self.dynamic_names = list(self.get_parameter('dynamic_obstacle_names').value)
        self.static_names = list(self.get_parameter('static_obstacle_names').value)
        self.agent_radius = float(self.get_parameter('agent_radius_m').value)
        self.dynamic_buffer = self._read_buffer_param('dynamic_radius_buffer_m', 'dynamic_buffer_m', 0.03)
        self.static_buffer = self._read_buffer_param('static_radius_buffer_m', 'static_buffer_m', 0.05)
        self.dynamic_radius_override = float(self.get_parameter('dynamic_radius_override_m').value)
        self.static_radius_override = float(self.get_parameter('static_radius_override_m').value)
        self.heading_front = parse_json_map(self.get_parameter('heading_front_marker_json').value)
        self.heading_rear = parse_json_map(self.get_parameter('heading_rear_markers_json').value)
        self.publish_rate_hz = float(self.get_parameter('publish_rate_hz').value)
        self.max_pose_age_sec = float(self.get_parameter('max_pose_age_sec').value)
        self.hold_last_static = bool(self.get_parameter('hold_last_static_obstacles').value)
        self.static_hold_timeout = float(self.get_parameter('static_hold_timeout_sec').value)

        self.body_cache: Dict[str, dict] = {}
        self.arena_info: Dict[str, object] = {}
        self.prev_dyn: Dict[str, Tuple[float, float, float]] = {}
        self.static_obs_memory: Dict[str, Tuple[dict, float]] = {}

        mocap_qos = QoSProfile(
            reliability=QoSReliabilityPolicy.BEST_EFFORT,
            durability=QoSDurabilityPolicy.VOLATILE,
            depth=1,
        )
        output_qos = QoSProfile(depth=1)
        self.sub_rigid = self.create_subscription(RigidBodies, self.rigid_topic, self.rigid_cb, mocap_qos)
        self.sub_info = self.create_subscription(String, '/arena/info', self.arena_cb, output_qos)

        self.pub_static = self.create_publisher(String, '/arena/static_obstacles', output_qos)
        self.pub_dynamic = self.create_publisher(String, '/arena/dynamic_obstacles', output_qos)
        self.pub_combined = self.create_publisher(String, '/arena/obstacles', output_qos)
        self.pub_markers = self.create_publisher(MarkerArray, '/arena/obstacle_markers', output_qos)

        self.timer = self.create_timer(1.0 / max(self.publish_rate_hz, 1.0), self.on_timer)
        self.get_logger().info(f'obstacle_manager listening on {self.rigid_topic}')

    def _read_buffer_param(self, canonical_name: str, alias_name: str, default: float) -> float:
        canonical = float(self.get_parameter(canonical_name).value)
        alias = float(self.get_parameter(alias_name).value)
        if abs(canonical - default) < 1e-9 and abs(alias - default) >= 1e-9:
            self.get_logger().warn(
                f'Parameter "{alias_name}" is deprecated; use "{canonical_name}" instead.'
            )
            return alias
        return canonical

    def arena_cb(self, msg: String) -> None:
        self.arena_info = json.loads(msg.data) if msg.data else {}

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
        stamp_sec = float(msg.header.stamp.sec) + float(msg.header.stamp.nanosec) * 1e-9
        recv_sec = self.get_clock().now().nanoseconds * 1e-9
        for rb in msg.rigidbodies:
            markers = {}
            for mk in rb.markers:
                # Motive is configured as Z-up natively, so local markers are already Z-up!
                lx = float(mk.translation.x)
                ly = float(mk.translation.y)
                lz = float(mk.translation.z)
                markers[str(mk.marker_name)] = {
                    'x': lx,
                    'y': lz,
                    'z': ly,
                }
            self.body_cache[str(rb.rigid_body_name)] = {
                'stamp_sec': stamp_sec,
                'recv_sec': recv_sec,
                'pose': {
                    'x': float(rb.pose.position.x),
                    'y': float(rb.pose.position.z),
                    'z': float(rb.pose.position.y),
                },
                'markers': markers,
            }

    def _coord(self, marker: dict, axis_name: str) -> float:
        val = float(marker[axis_name])
        if axis_name == self.planar_x_axis and self.invert_x:
            return -val
        if axis_name == self.planar_y_axis and self.invert_y:
            return -val
        return val

    def marker_to_uv(self, marker: dict) -> Tuple[float, float]:
        return self._coord(marker, self.planar_x_axis), self._coord(marker, self.planar_y_axis)

    @staticmethod
    def _is_center_marker(marker_name: str) -> bool:
        name = marker_name.lower()
        return name.endswith('_c1') or name.endswith('_c_1') or name in ('c1', 'c_1')

    def center_marker(self, name: str, body: dict) -> Optional[dict]:
        markers = body.get('markers', {})
        for marker_name in (f'{name}_c1', f'{name}_c_1'):
            if marker_name in markers:
                return markers[marker_name]
        for marker_name, marker in markers.items():
            if self._is_center_marker(marker_name):
                return marker
        return None

    def world_to_arena(self, uv: Tuple[float, float]) -> Tuple[float, float]:
        origin_u = float(self.arena_info['origin_u'])
        origin_v = float(self.arena_info['origin_v'])
        x_axis = self.arena_info['x_axis']
        y_axis = self.arena_info['y_axis']
        du = uv[0] - origin_u
        dv = uv[1] - origin_v
        ax = du * x_axis[0] + dv * x_axis[1]
        ay = du * y_axis[0] + dv * y_axis[1]
        return ax, ay

    def _fresh_body(self, name: str, now_sec: float) -> Optional[dict]:
        body = self.body_cache.get(name)
        if body is None:
            return None
        if now_sec - float(body.get('recv_sec', body['stamp_sec'])) > self.max_pose_age_sec:
            return None
        return body

    def body_points_arena(self, body: dict) -> List[Tuple[str, float, float]]:
        pts = []
        for mk_name, mk in body['markers'].items():
            ax, ay = self.world_to_arena(self.marker_to_uv(mk))
            pts.append((mk_name, ax, ay))
        return pts

    def obstacle_from_body(self, name: str, body: dict, is_dynamic: bool) -> Optional[dict]:
        pts = self.body_points_arena(body)
        if len(pts) < 1:
            return None

        center = self.center_marker(name, body)
        if center is not None:
            cx, cy = self.world_to_arena(self.marker_to_uv(center))
        elif is_dynamic:
            cx = sum(p[1] for p in pts) / len(pts)
            cy = sum(p[2] for p in pts) / len(pts)
        else:
            self.get_logger().warn(
                f'Static obstacle {name} has no c1/c_1 marker; not publishing it.',
                throttle_duration_sec=2.0,
            )
            return None
        base_radius = max(math.hypot(p[1] - cx, p[2] - cy) for p in pts) if pts else 0.0

        override_radius = self.dynamic_radius_override if is_dynamic else self.static_radius_override
        radius = override_radius if override_radius > 0.0 else base_radius + (self.dynamic_buffer if is_dynamic else self.static_buffer)

        yaw = 0.0
        if is_dynamic:
            front_name = self.heading_front.get(name)
            rear_names = self.heading_rear.get(name, [])
            front_pts = [(x, y) for mk_name, x, y in pts if mk_name == front_name]
            rear_pts = [(x, y) for mk_name, x, y in pts if mk_name in rear_names]
            if front_pts and rear_pts:
                fx, fy = front_pts[0]
                rx = sum(p[0] for p in rear_pts) / len(rear_pts)
                ry = sum(p[1] for p in rear_pts) / len(rear_pts)
                yaw = math.atan2(fy - ry, fx - rx)

        vx = 0.0
        vy = 0.0
        speed = 0.0
        if is_dynamic:
            prev = self.prev_dyn.get(name)
            stamp = float(body.get('recv_sec', body['stamp_sec']))
            if prev is not None:
                dt = max(stamp - prev[2], 1e-6)
                vx = (cx - prev[0]) / dt
                vy = (cy - prev[1]) / dt
                speed = math.hypot(vx, vy)
            self.prev_dyn[name] = (cx, cy, stamp)

        return {
            'name': name,
            'x': cx,
            'y': cy,
            'yaw': yaw,
            'vx': vx,
            'vy': vy,
            'speed': speed,
            'radius': radius,
            'raw_radius': base_radius,
            'width': 2.0 * base_radius,
            'height': 2.0 * base_radius,
            'points': [{'name': mk_name, 'x': x, 'y': y} for mk_name, x, y in pts],
        }

    def publish_markers(self, static_obs: List[dict], dynamic_obs: List[dict]) -> None:
        ma = MarkerArray()
        m = Marker()
        m.action = Marker.DELETEALL
        ma.markers.append(m)

        now_msg = self.get_clock().now().to_msg()
        mid = 1
        for obs in static_obs:
            x = float(obs.get('x', 0.0))
            y = float(obs.get('y', 0.0))
            radius = float(obs.get('radius', 0.0))
            hard_radius = radius + self.agent_radius + self.collision_extra_margin()
            ma.markers.append(
                make_circle_marker(
                    'static_agent_forbidden_radius',
                    mid,
                    self.arena_frame,
                    now_msg,
                    x,
                    y,
                    hard_radius,
                    1.0,
                    0.85,
                    0.05,
                    0.9,
                    0.018,
                )
            )
            mid += 1
            ma.markers.append(
                make_text_marker(
                    'static_agent_forbidden_labels',
                    mid,
                    self.arena_frame,
                    now_msg,
                    f"{obs.get('name', 'static')} no-go {hard_radius:.2f}m",
                    x,
                    y + hard_radius + 0.04,
                    1.0,
                    0.9,
                    0.1,
                    0.95,
                )
            )
            mid += 1

        for obs in dynamic_obs:
            x = float(obs.get('x', 0.0))
            y = float(obs.get('y', 0.0))
            radius = float(obs.get('radius', self.dynamic_radius_override or 0.0))
            hard_radius = radius + self.agent_radius + self.collision_extra_margin()
            ma.markers.append(
                make_circle_marker(
                    'dynamic_agent_forbidden_radius',
                    mid,
                    self.arena_frame,
                    now_msg,
                    x,
                    y,
                    hard_radius,
                    0.1,
                    0.6,
                    1.0,
                    0.75,
                    0.014,
                )
            )
            mid += 1
        self.pub_markers.publish(ma)

    def collision_extra_margin(self) -> float:
        return 0.0

    def on_timer(self) -> None:
        if not self.arena_info or not self.arena_info.get('ready', False):
            return
        now_sec = self.get_clock().now().nanoseconds * 1e-9

        static_obs = []
        for name in self.static_names:
            body = self._fresh_body(name, now_sec)
            obs = self.obstacle_from_body(name, body, is_dynamic=False) if body is not None else None
            if obs is not None:
                self.static_obs_memory[name] = (dict(obs), now_sec)
                static_obs.append(obs)
                continue
            cached = self.static_obs_memory.get(name)
            if self.hold_last_static and cached is not None:
                cached_obs, cached_time = cached
                age = now_sec - cached_time
                if age <= self.static_hold_timeout:
                    stale_obs = dict(cached_obs)
                    stale_obs['stale'] = True
                    stale_obs['stale_age_sec'] = float(age)
                    static_obs.append(stale_obs)
                    self.get_logger().warn(
                        f'Reusing last static obstacle {name}; mocap body missing/stale for {age:.2f}s',
                        throttle_duration_sec=5.0,
                    )
                    continue
            self.get_logger().warn(
                f'Static obstacle {name} unavailable and no cached pose is usable',
                throttle_duration_sec=5.0,
            )

        dynamic_obs = []
        for name in self.dynamic_names:
            body = self._fresh_body(name, now_sec)
            if body is None:
                continue
            obs = self.obstacle_from_body(name, body, is_dynamic=True)
            if obs is not None:
                dynamic_obs.append(obs)

        static_payload = {'frame': self.arena_frame, 'static': static_obs}
        dynamic_payload = {'frame': self.arena_frame, 'dynamic': dynamic_obs}
        combined_payload = {'frame': self.arena_frame, 'static': static_obs, 'dynamic': dynamic_obs}
        self.pub_static.publish(String(data=safe_json(static_payload)))
        self.pub_dynamic.publish(String(data=safe_json(dynamic_payload)))
        self.pub_combined.publish(String(data=safe_json(combined_payload)))
        self.publish_markers(static_obs, dynamic_obs)


def main(args=None) -> None:
    rclpy.init(args=args)
    node = ObstacleManager()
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
