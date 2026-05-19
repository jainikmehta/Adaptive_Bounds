#!/usr/bin/env python3
"""
NMPC visualization node.

Subscribes to /runner/viz_data and /arena/info, then publishes a consolidated
MarkerArray on /nmpc/markers for RViz2.
"""

import json
import math

import rclpy
from geometry_msgs.msg import Point
from rclpy.node import Node
from std_msgs.msg import String
from visualization_msgs.msg import Marker, MarkerArray


_DYN_COLORS = [
    (1.0, 0.4, 0.0, 0.9),
    (0.0, 0.6, 1.0, 0.9),
    (1.0, 1.0, 0.0, 0.9),
    (0.8, 0.2, 1.0, 0.9),
    (0.0, 1.0, 0.6, 0.9),
]


def _point(x, y, z):
    return Point(x=float(x), y=float(y), z=float(z))


def _make_dotted_circle(cx, cy, cz, radius, ns, mid, stamp, r, g, b, a=0.7, width=0.01, gap_ratio=0.35):
    marker = Marker()
    marker.header.frame_id = 'arena'
    marker.header.stamp = stamp
    marker.ns = ns
    marker.id = mid
    marker.type = Marker.LINE_LIST
    marker.action = Marker.ADD
    marker.scale.x = float(width)
    marker.color.r = float(r)
    marker.color.g = float(g)
    marker.color.b = float(b)
    marker.color.a = float(a)
    marker.pose.orientation.w = 1.0

    n_dashes = 28
    dash_angle = (2.0 * math.pi / n_dashes) * (1.0 - gap_ratio)
    for i in range(n_dashes):
        start_angle = i * (2.0 * math.pi / n_dashes)
        end_angle = start_angle + dash_angle
        marker.points.append(_point(cx + radius * math.cos(start_angle), cy + radius * math.sin(start_angle), cz))
        marker.points.append(_point(cx + radius * math.cos(end_angle), cy + radius * math.sin(end_angle), cz))
    return marker


def _make_rect(x0, y0, x1, y1, z, ns, mid, stamp, r, g, b, a=0.7, width=0.02):
    marker = Marker()
    marker.header.frame_id = 'arena'
    marker.header.stamp = stamp
    marker.ns = ns
    marker.id = mid
    marker.type = Marker.LINE_STRIP
    marker.action = Marker.ADD
    marker.scale.x = float(width)
    marker.color.r = float(r)
    marker.color.g = float(g)
    marker.color.b = float(b)
    marker.color.a = float(a)
    marker.pose.orientation.w = 1.0
    marker.points = [
        _point(x0, y0, z),
        _point(x1, y0, z),
        _point(x1, y1, z),
        _point(x0, y1, z),
        _point(x0, y0, z),
    ]
    return marker


def _make_line_strip(points, z, ns, mid, stamp, r, g, b, a=0.8, width=0.015):
    marker = Marker()
    marker.header.frame_id = 'arena'
    marker.header.stamp = stamp
    marker.ns = ns
    marker.id = mid
    marker.type = Marker.LINE_STRIP
    marker.action = Marker.ADD
    marker.scale.x = float(width)
    marker.color.r = float(r)
    marker.color.g = float(g)
    marker.color.b = float(b)
    marker.color.a = float(a)
    marker.pose.orientation.w = 1.0
    marker.points = [_point(p[0], p[1], z) for p in points]
    return marker


def _make_text(text, x, y, z, ns, mid, stamp, r, g, b, a=1.0, size=0.07):
    marker = Marker()
    marker.header.frame_id = 'arena'
    marker.header.stamp = stamp
    marker.ns = ns
    marker.id = mid
    marker.type = Marker.TEXT_VIEW_FACING
    marker.action = Marker.ADD
    marker.pose.position.x = float(x)
    marker.pose.position.y = float(y)
    marker.pose.position.z = float(z)
    marker.pose.orientation.w = 1.0
    marker.scale.z = float(size)
    marker.color.r = float(r)
    marker.color.g = float(g)
    marker.color.b = float(b)
    marker.color.a = float(a)
    marker.text = str(text)
    return marker


def _make_arrow(start, end, ns, mid, stamp, r, g, b, a=0.9):
    marker = Marker()
    marker.header.frame_id = 'arena'
    marker.header.stamp = stamp
    marker.ns = ns
    marker.id = mid
    marker.type = Marker.ARROW
    marker.action = Marker.ADD
    marker.points = [_point(start[0], start[1], start[2]), _point(end[0], end[1], end[2])]
    marker.scale.x = 0.025
    marker.scale.y = 0.055
    marker.scale.z = 0.075
    marker.color.r = float(r)
    marker.color.g = float(g)
    marker.color.b = float(b)
    marker.color.a = float(a)
    marker.pose.orientation.w = 1.0
    return marker


class NmpcViz(Node):
    def __init__(self):
        super().__init__('nmpc_viz')
        self.marker_pub = self.create_publisher(MarkerArray, '/nmpc/markers', 10)
        self.create_subscription(String, '/runner/viz_data', self.viz_cb, 10)
        self.create_subscription(String, '/arena/info', self.arena_cb, 10)
        self.arena_info = {}
        self.last_viz_data = {}
        self.timer = self.create_timer(0.1, self.on_timer)
        self.get_logger().info('nmpc_viz node started; publishing /nmpc/markers')

    def arena_cb(self, msg: String):
        try:
            self.arena_info = json.loads(msg.data) if msg.data else {}
        except json.JSONDecodeError:
            pass

    def viz_cb(self, msg: String):
        try:
            self.last_viz_data = json.loads(msg.data) if msg.data else {}
        except json.JSONDecodeError:
            pass

    def on_timer(self):
        clear_ma = MarkerArray()
        clear_m = Marker()
        clear_m.header.frame_id = 'arena'
        clear_m.action = Marker.DELETEALL
        clear_ma.markers.append(clear_m)
        self.marker_pub.publish(clear_ma)

        now = self.get_clock().now().to_msg()
        z_plane = 0.012
        mid = 0
        data = self.last_viz_data
        constraints = data.get('constraints', {}) if data else {}
        robot_radius = float(data.get('robot_radius', constraints.get('robot_radius', 0.18))) if data else 0.18
        d_safe = float(data.get('d_safe', constraints.get('safe_d', 0.10))) if data else 0.10
        hard_collision_buffer = float(constraints.get('hard_collision_buffer', 0.0))
        static_soft_clearance = float(constraints.get('nmpc_static_soft_clearance', 0.0))
        dynamic_soft_clearance = float(constraints.get('nmpc_dynamic_soft_clearance', 0.0))
        max_uncertainty_margin = float(constraints.get('max_uncertainty_margin', 0.08))
        sigma_source = str(data.get('sigma_source', constraints.get('sigma_source', 'rl')))

        arena_w = float(constraints.get('arena_width', self.arena_info.get('width', 0.0)))
        arena_h = float(constraints.get('arena_height', self.arena_info.get('height', 0.0)))

        ma = MarkerArray()

        if arena_w > 0.0 and arena_h > 0.0:
            ma.markers.append(_make_rect(0, 0, arena_w, arena_h, z_plane, 'arena_boundary', mid, now, 0.85, 0.85, 0.85, 0.8, 0.025))
            mid += 1

        if not data:
            if ma.markers:
                self.marker_pub.publish(ma)
            return

        nmpc_path = data.get('nmpc_path', [])
        if len(nmpc_path) > 1:
            ma.markers.append(_make_line_strip(nmpc_path, z_plane + 0.018, 'nmpc_trajectory', mid, now, 0.0, 1.0, 1.0, 0.95, 0.025))
            mid += 1

        ref_path = data.get('reference_path', [])
        if len(ref_path) > 1:
            ma.markers.append(_make_line_strip(ref_path, z_plane + 0.01, 'reference_path', mid, now, 0.35, 0.45, 1.0, 0.45, 0.012))
            mid += 1

        goal = data.get('goal')
        if goal:
            marker = Marker()
            marker.header.frame_id = 'arena'
            marker.header.stamp = now
            marker.ns = 'goal'
            marker.id = mid
            mid += 1
            marker.type = Marker.CYLINDER
            marker.action = Marker.ADD
            marker.pose.position.x = float(goal[0])
            marker.pose.position.y = float(goal[1])
            marker.pose.position.z = z_plane
            marker.pose.orientation.w = 1.0
            marker.scale.x = 0.40
            marker.scale.y = 0.40
            marker.scale.z = 0.01
            marker.color.r = 0.2
            marker.color.g = 0.8
            marker.color.b = 1.0
            marker.color.a = 0.45
            ma.markers.append(marker)

        robot = data.get('robot')
        cmd_v = float(data.get('cmd_v', 0.0))
        cmd_w = float(data.get('cmd_w', 0.0))
        nmpc_success = bool(data.get('nmpc_success', False))
        ipopt_status = data.get('ipopt_status', 'unknown')
        if robot and len(robot) >= 3:
            rx, ry, yaw = float(robot[0]), float(robot[1]), float(robot[2])
            arrow_len = cmd_v * 1.5
            if abs(arrow_len) < 0.04 and (abs(cmd_v) > 1e-4 or abs(cmd_w) > 1e-4):
                arrow_len = 0.04 if cmd_v >= 0.0 else -0.04
            start = (rx, ry, z_plane + 0.05)
            end = (rx + arrow_len * math.cos(yaw), ry + arrow_len * math.sin(yaw), z_plane + 0.05)
            color = (0.1, 1.0, 0.25) if nmpc_success else (1.0, 0.2, 0.2)
            ma.markers.append(_make_arrow(start, end, 'nmpc_cmd_arrow', mid, now, *color, 0.9))
            mid += 1
            ma.markers.append(
                _make_text(
                    f'v={cmd_v:.2f} w={cmd_w:.2f} {ipopt_status}',
                    rx,
                    ry,
                    z_plane + 0.24,
                    'nmpc_cmd_label',
                    mid,
                    now,
                    *color,
                    1.0,
                    0.06,
                )
            )
            mid += 1

        for i, obs in enumerate(data.get('static', [])):
            ox = float(obs.get('x', 0.0))
            oy = float(obs.get('y', 0.0))
            hard_radius = float(obs.get('radius', 0.0)) + robot_radius + hard_collision_buffer
            soft_radius = hard_radius + d_safe + static_soft_clearance
            ma.markers.append(_make_dotted_circle(ox, oy, z_plane + 0.004, hard_radius, f'static_hard_cbf_{i}', mid, now, 1.0, 0.95, 0.25, 0.85, 0.012))
            mid += 1
            if soft_radius > hard_radius + 1e-4:
                ma.markers.append(_make_dotted_circle(ox, oy, z_plane + 0.006, soft_radius, f'static_soft_buffer_{i}', mid, now, 1.0, 0.95, 0.25, 0.28, 0.006, 0.55))
            mid += 1

        sigma_bounds = data.get('sigma_bounds', data.get('rl_sigmas', {}))
        for i, dyn in enumerate(data.get('dynamic', [])):
            color = _DYN_COLORS[i % len(_DYN_COLORS)]
            ox = float(dyn.get('x', 0.0))
            oy = float(dyn.get('y', 0.0))
            dyn_radius = float(dyn.get('radius', 0.18))

            pred_path = dyn.get('pred_path', [])
            if len(pred_path) > 1:
                ma.markers.append(_make_line_strip(pred_path, z_plane + 0.02, f'predictor_path_{i}', mid, now, color[0], color[1], color[2], color[3], 0.017))
                mid += 1

            covs = dyn.get('cov_traces', [])
            sigmas = dyn.get('sigmas', [])
            ring_count = min(len(pred_path), len(covs), len(sigmas))
            for k in range(ring_count):
                if k != 0 and k != ring_count - 1 and k % 5 != 0:
                    continue
                px = float(pred_path[k][0])
                py = float(pred_path[k][1])
                cov = max(float(covs[k]), 0.0)
                sigma = float(sigmas[k])
                uncertainty_margin = min(max(sigma * math.sqrt(cov + 1e-6), 0.0), max_uncertainty_margin)
                hard_radius = dyn_radius + robot_radius + hard_collision_buffer
                soft_radius = hard_radius + d_safe + dynamic_soft_clearance + uncertainty_margin
                fade = 1.0 - (k / max(ring_count - 1, 1))
                hard_alpha = 0.28 + 0.50 * fade
                soft_alpha = 0.10 + 0.25 * fade
                hard_width = 0.014 if k == 0 else 0.009
                soft_width = 0.008 if k == 0 else 0.005
                ma.markers.append(_make_dotted_circle(px, py, z_plane + 0.006, hard_radius, f'dynamic_hard_cbf_{i}', mid, now, color[0], color[1], color[2], hard_alpha, hard_width))
                mid += 1
                if soft_radius > hard_radius + 1e-4:
                    ma.markers.append(_make_dotted_circle(px, py, z_plane + 0.008, soft_radius, f'dynamic_soft_uncertainty_{i}', mid, now, color[0], color[1], color[2], soft_alpha, soft_width, 0.55))
                    mid += 1

            name = dyn.get('name', f'dyn_{i}')
            sigma_label = float(sigma_bounds.get(name, sigmas[0] if sigmas else 0.0))
            ma.markers.append(_make_text(f'{name} sigma={sigma_label:.2f} {sigma_source}', ox, oy, z_plane + 0.18, 'sigma_labels', mid, now, 1.0, 1.0, 0.2, 1.0, 0.06))
            mid += 1

        if ma.markers:
            self.marker_pub.publish(ma)


def main(args=None):
    rclpy.init(args=args)
    node = NmpcViz()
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
