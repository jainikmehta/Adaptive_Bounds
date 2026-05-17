import json
import math
from dataclasses import dataclass, asdict
from typing import Dict, List, Optional, Tuple

from geometry_msgs.msg import PoseStamped, TwistStamped


@dataclass
class Pose2DState:
    x: float
    y: float
    yaw: float
    vx: float = 0.0
    vy: float = 0.0
    stamp_sec: float = 0.0
    frame_id: str = 'arena'

    def as_dict(self) -> Dict[str, float]:
        return asdict(self)


@dataclass
class CircleObstacle:
    name: str
    x: float
    y: float
    radius: float
    vx: float = 0.0
    vy: float = 0.0
    width: float = 0.0
    height: float = 0.0
    obstacle_type: str = 'static'

    def as_dict(self) -> Dict[str, float]:
        return asdict(self)


def clamp(value: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, value))


def safe_json_dumps(data: Dict) -> str:
    return json.dumps(data, separators=(',', ':'), allow_nan=False)


def safe_json_loads(text: str) -> Dict:
    if not text:
        return {}
    return json.loads(text)


def yaw_from_quaternion(x: float, y: float, z: float, w: float) -> float:
    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    return math.atan2(siny_cosp, cosy_cosp)


def normalize_angle(angle: float) -> float:
    return math.atan2(math.sin(angle), math.cos(angle))


def project_point_to_axes(px: float, py: float, origin: Tuple[float, float], x_axis: Tuple[float, float], y_axis: Tuple[float, float]) -> Tuple[float, float]:
    dx = px - origin[0]
    dy = py - origin[1]
    x = dx * x_axis[0] + dy * x_axis[1]
    y = dx * y_axis[0] + dy * y_axis[1]
    return x, y


def vector_norm(vx: float, vy: float) -> float:
    return math.sqrt(vx * vx + vy * vy)


def unit_vector(p0: Tuple[float, float], p1: Tuple[float, float]) -> Tuple[float, float]:
    dx = p1[0] - p0[0]
    dy = p1[1] - p0[1]
    n = vector_norm(dx, dy)
    if n < 1e-9:
        raise ValueError('Cannot form unit vector from identical points.')
    return dx / n, dy / n


def perpendicular(vx: float, vy: float) -> Tuple[float, float]:
    return -vy, vx


def point_distance(p0: Tuple[float, float], p1: Tuple[float, float]) -> float:
    return vector_norm(p1[0] - p0[0], p1[1] - p0[1])


def pose_to_xy_yaw(msg: PoseStamped) -> Tuple[float, float, float]:
    p = msg.pose.position
    q = msg.pose.orientation
    return p.x, p.y, yaw_from_quaternion(q.x, q.y, q.z, q.w)


def pose_stamped_from_state(state: Pose2DState, stamp, frame_id: Optional[str] = None) -> PoseStamped:
    msg = PoseStamped()
    msg.header.stamp = stamp
    msg.header.frame_id = frame_id or state.frame_id
    msg.pose.position.x = float(state.x)
    msg.pose.position.y = float(state.y)
    msg.pose.position.z = 0.0
    half = state.yaw / 2.0
    msg.pose.orientation.z = math.sin(half)
    msg.pose.orientation.w = math.cos(half)
    return msg


def twist_stamped(vx: float, vy: float, wz: float, stamp, frame_id: str = 'arena') -> TwistStamped:
    msg = TwistStamped()
    msg.header.stamp = stamp
    msg.header.frame_id = frame_id
    msg.twist.linear.x = float(vx)
    msg.twist.linear.y = float(vy)
    msg.twist.angular.z = float(wz)
    return msg


def compute_box_from_corners(corners: List[Tuple[float, float]]) -> Tuple[Tuple[float, float], float, float, float]:
    if len(corners) != 4:
        raise ValueError('Expected exactly 4 corners.')
    c1, c2, _, c4 = corners
    width = point_distance(c1, c2)
    height = point_distance(c1, c4)
    cx = sum(p[0] for p in corners) / 4.0
    cy = sum(p[1] for p in corners) / 4.0
    radius = max(point_distance((cx, cy), p) for p in corners)
    return (cx, cy), width, height, radius


def point_in_bounds(x: float, y: float, width: float, height: float, margin: float = 0.0) -> bool:
    return margin <= x <= width - margin and margin <= y <= height - margin


def point_in_circle(x: float, y: float, circle: CircleObstacle, margin: float = 0.0) -> bool:
    return point_distance((x, y), (circle.x, circle.y)) <= (circle.radius + margin)


def nearest_distance_to_circles(x: float, y: float, circles: List[CircleObstacle]) -> float:
    if not circles:
        return float('inf')
    return min(point_distance((x, y), (c.x, c.y)) - c.radius for c in circles)
