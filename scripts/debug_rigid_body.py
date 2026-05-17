#!/usr/bin/env python3
"""
Debug: single rigid-body tracker with offset calibration.

Subscribes to /rigid_bodies, tracks "box1", and publishes:
  - Green sphere + crosshair at body position
  - Bounding rectangle + circle around body
  - Arena boundary from calibration JSON
  - Computed frame offset when placed at a corner

Usage:
    source /opt/ros/humble/setup.bash
    source ~/Documents/mocap4r2_ws/install/setup.bash
    python3 scripts/debug_rigid_body.py

Interactive commands (type and press Enter):
    1 / 2 / 3 / 4  — place box1 at that corner to measure offset
    r               — reset/clear all offsets
    q               — quit
"""

import json
import math
import os
import subprocess
import sys
import threading
import time

import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Point
from visualization_msgs.msg import Marker, MarkerArray
from std_msgs.msg import ColorRGBA
from mocap4r2_msgs.msg import RigidBodies

# ── Configuration ──────────────────────────────────────────────────────────
BODY_NAME   = "box1"
TOPIC       = "/rigid_bodies"
PUBLISH_HZ  = 20.0
BOX_RADIUS  = 0.18     # metres — bounding circle/box half-size

RVIZ_CONFIG = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    '..', 'src', 'config', 'calibrate_arena.rviz')

CALIBRATION_JSON = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    '..', 'src', 'config', 'arena_calibration.json')


# ── Coordinate transforms ───────────────────────────────────────────────────

def _pose_to_rviz(pos3d: tuple) -> tuple:
    """Rigid body centroid (rb.pose.position): (Motive X, Motive Z, Motive Y)."""
    return (-pos3d[0], +pos3d[1], +pos3d[2])


def _marker_to_rviz(pos3d: tuple) -> tuple:
    """Marker translations / JSON corners: (Motive X, Motive Y, Motive Z)."""
    return (-pos3d[0], +pos3d[2], +pos3d[1])


# ── Node ────────────────────────────────────────────────────────────────────

class BodyDebugNode(Node):

    def __init__(self):
        super().__init__('body_debug')
        self._lock       = threading.Lock()
        self._pos3d      = None
        self._stamp      = 0.0

        # Global arena translation — shifts all corners
        self._arena_shift  = (0.0, 0.0)   # (dx, dy) in RViz map frame
        self._shift_source = None          # which corner was used

        self._sub   = self.create_subscription(RigidBodies, TOPIC, self._rigid_cb, 10)
        self._pub   = self.create_publisher(MarkerArray, '/debug/body_markers', 10)
        self._timer = self.create_timer(1.0 / PUBLISH_HZ, self._timer_cb)

        # Load calibrated corners from JSON
        self._arena_corners_rviz = []  # [(rx, ry, rz), ...]
        try:
            with open(os.path.abspath(CALIBRATION_JSON)) as f:
                cal = json.load(f)
            for c3d in cal['corners_3d']:
                self._arena_corners_rviz.append(_marker_to_rviz(tuple(c3d)))
            self.get_logger().info(
                f'Loaded {len(self._arena_corners_rviz)} arena corners')
        except Exception as e:
            self.get_logger().warn(f'Calibration load failed: {e}')

        self.get_logger().info(f'Tracking "{BODY_NAME}" on {TOPIC}')

    # ── ROS callbacks ────────────────────────────────────────────────────

    def _rigid_cb(self, msg: RigidBodies):
        for rb in msg.rigidbodies:
            if str(rb.rigid_body_name) == BODY_NAME:
                with self._lock:
                    self._pos3d = (
                        float(rb.pose.position.x),
                        float(rb.pose.position.y),
                        float(rb.pose.position.z),
                    )
                    self._stamp = (float(msg.header.stamp.sec)
                                   + float(msg.header.stamp.nanosec) * 1e-9)
                return

    def _timer_cb(self):
        with self._lock:
            pos3d      = self._pos3d
            age        = time.monotonic() - self._stamp if self._stamp else 999
            arena_shift = self._arena_shift
            shift_src   = self._shift_source

        ma  = MarkerArray()
        now = self.get_clock().now().to_msg()

        if pos3d is None or age > 1.0:
            m = self._sphere(0, (0.0, 0.0, 0.0),
                             ColorRGBA(r=0.4, g=0.4, b=0.4, a=0.5),
                             scale=0.08, ns='body')
            m.header.stamp = now
            txt = self._text(1, (0.0, 0.15, 0.0),
                             f'"{BODY_NAME}" — no signal',
                             ColorRGBA(r=1.0, g=0.3, b=0.3, a=1.0))
            txt.header.stamp = now
            ma.markers += [m, txt]
        else:
            rx, ry, rz = _pose_to_rviz(pos3d)

            # — Centre sphere —
            m = self._sphere(0, (rx, ry, rz),
                             ColorRGBA(r=0.0, g=1.0, b=0.3, a=0.9),
                             scale=0.06, ns='body')
            m.header.stamp = now

            # — Floating label —
            shift_str = (f'  arena shift=({arena_shift[0]:+.3f}, {arena_shift[1]:+.3f})'
                         f' from {shift_src}') \
                        if shift_src else ''
            label = (f'{BODY_NAME}\n'
                     f'raw:  ({pos3d[0]:.3f}, {pos3d[1]:.3f}, {pos3d[2]:.3f})\n'
                     f'rviz: ({rx:.3f}, {ry:.3f}){shift_str}')
            txt = self._text(1, (rx, ry + BOX_RADIUS + 0.12, rz),
                             label, ColorRGBA(r=0.2, g=1.0, b=0.4, a=1.0))
            txt.header.stamp = now

            # — Crosshair —
            H = BOX_RADIUS * 0.8
            lx = self._line(2, [(rx - H, ry, rz), (rx + H, ry, rz)],
                            ColorRGBA(r=1.0, g=0.2, b=0.2, a=0.9))
            lx.header.stamp = now
            ly = self._line(3, [(rx, ry - H, rz), (rx, ry + H, rz)],
                            ColorRGBA(r=0.2, g=1.0, b=0.2, a=0.9))
            ly.header.stamp = now

            # — Bounding rectangle —
            rect = self._rectangle(10, rx, ry, rz, BOX_RADIUS)
            rect.header.stamp = now

            # — Bounding circle —
            circ = self._circle(11, rx, ry, rz, BOX_RADIUS)
            circ.header.stamp = now

            ma.markers += [m, txt, lx, ly, rect, circ]

        # Shift indicator
        ma.markers += self._shift_marker(arena_shift, shift_src, now)

        # Arena boundary + corners
        ma.markers += self._arena_boundary(now)

        # Origin axes
        ma.markers += self._origin_axes(now)

        self._pub.publish(ma)

    # ── Offset calibration ───────────────────────────────────────────────

    def capture_at_corner(self, corner_idx: int):
        """Place box1 at a corner → shift entire arena so that corner aligns."""
        cnames = ['C1', 'C2', 'C3', 'C4']
        if corner_idx >= len(self._arena_corners_rviz):
            print(f'\n  ✗ Corner {corner_idx+1} not in calibration.')
            return
        expected = self._arena_corners_rviz[corner_idx]   # original corner pos

        with self._lock:
            pos3d = self._pos3d
            age   = time.monotonic() - self._stamp if self._stamp else 999

        if pos3d is None or age > 1.0:
            print(f'\n  ✗ No fresh data for "{BODY_NAME}".')
            return

        rx, ry, rz = _pose_to_rviz(pos3d)
        # Shift = where box1 is now  minus  where the corner should be
        dx = rx - expected[0]
        dy = ry - expected[1]

        with self._lock:
            self._arena_shift  = (dx, dy)
            self._shift_source = cnames[corner_idx]

        print(f'\n  ✓ Arena re-anchored at {cnames[corner_idx]}:')
        print(f'    box1 pos   : ({rx:.4f}, {ry:.4f})')
        print(f'    expected   : ({expected[0]:.4f}, {expected[1]:.4f})')
        print(f'    arena shift: dx={dx:+.4f}  dy={dy:+.4f}')

        # ── Save permanently to arena_calibration.json ──────────────────
        # rviz_x = -motive_x  →  motive_x offset = -dx
        # rviz_y = +motive_z  →  motive_z offset = +dy
        mx_off = -dx
        mz_off =  dy
        json_path = os.path.abspath(CALIBRATION_JSON)
        try:
            with open(json_path) as f:
                cal = json.load(f)

            # Shift all corners
            new_c2d, new_c3d = [], []
            for c in cal['corners_2d']:
                new_c2d.append([c[0] + mx_off, c[1] + mz_off])
            for c in cal['corners_3d']:
                new_c3d.append([c[0] + mx_off, c[1], c[2] + mz_off])

            # Shift origin
            o2 = cal['origin_2d']
            o3 = cal['origin_3d']
            cal['origin_2d'] = [o2[0] + mx_off, o2[1] + mz_off]
            cal['origin_3d'] = [o3[0] + mx_off, o3[1], o3[2] + mz_off]
            cal['corners_2d'] = new_c2d
            cal['corners_3d'] = new_c3d

            with open(json_path, 'w') as f:
                json.dump(cal, f, indent=2)

            # Reload in-memory corners so display updates immediately
            with self._lock:
                self._arena_corners_rviz = [
                    _marker_to_rviz(tuple(c)) for c in new_c3d
                ]
                self._arena_shift  = (0.0, 0.0)   # shift is now baked in
                self._shift_source = None

            print(f'  ✓ Saved to {json_path}')
            print(f'    All corners shifted by motive (dx={mx_off:+.4f}, dz={mz_off:+.4f})')
            print(f'    Restart the script to verify, or press "r" to see the reset state.')

        except Exception as e:
            print(f'  ✗ Failed to save JSON: {e}')

    def reset_offsets(self):
        with self._lock:
            self._arena_shift  = (0.0, 0.0)
            self._shift_source = None
        print('\n  Arena shift reset to zero.')

    # ── Marker helpers ────────────────────────────────────────────────────

    def _sphere(self, mid, pos, color, scale=0.08, ns='body'):
        m = Marker()
        m.header.frame_id = 'map'
        m.ns = ns; m.id = mid
        m.type = Marker.SPHERE; m.action = Marker.ADD
        m.pose.position.x = float(pos[0])
        m.pose.position.y = float(pos[1])
        m.pose.position.z = float(pos[2])
        m.pose.orientation.w = 1.0
        m.scale.x = m.scale.y = m.scale.z = float(scale)
        m.color = color
        return m

    def _text(self, mid, pos, text, color):
        m = Marker()
        m.header.frame_id = 'map'
        m.ns = 'labels'; m.id = mid
        m.type = Marker.TEXT_VIEW_FACING; m.action = Marker.ADD
        m.pose.position.x = float(pos[0])
        m.pose.position.y = float(pos[1])
        m.pose.position.z = float(pos[2])
        m.pose.orientation.w = 1.0
        m.scale.z = 0.07
        m.color = color; m.text = text
        return m

    def _line(self, mid, pts, color, ns='crosshair', width=0.012):
        m = Marker()
        m.header.frame_id = 'map'
        m.ns = ns; m.id = mid
        m.type = Marker.LINE_STRIP; m.action = Marker.ADD
        m.scale.x = float(width)
        m.color = color
        for p in pts:
            pt = Point()
            pt.x = float(p[0]); pt.y = float(p[1]); pt.z = float(p[2])
            m.points.append(pt)
        return m

    def _rectangle(self, mid, cx, cy, cz, half_size):
        """Axis-aligned bounding rectangle around (cx, cy)."""
        h = float(half_size)
        corners = [
            (cx - h, cy - h, cz),
            (cx + h, cy - h, cz),
            (cx + h, cy + h, cz),
            (cx - h, cy + h, cz),
            (cx - h, cy - h, cz),   # close the loop
        ]
        m = Marker()
        m.header.frame_id = 'map'
        m.ns = 'body_bounds'; m.id = mid
        m.type = Marker.LINE_STRIP; m.action = Marker.ADD
        m.scale.x = 0.015
        m.color = ColorRGBA(r=1.0, g=0.8, b=0.0, a=0.9)
        for p in corners:
            pt = Point()
            pt.x = float(p[0]); pt.y = float(p[1]); pt.z = float(p[2])
            m.points.append(pt)
        return m

    def _circle(self, mid, cx, cy, cz, radius, n_pts=36):
        """Approximate circle as LINE_STRIP."""
        m = Marker()
        m.header.frame_id = 'map'
        m.ns = 'body_bounds'; m.id = mid
        m.type = Marker.LINE_STRIP; m.action = Marker.ADD
        m.scale.x = 0.015
        m.color = ColorRGBA(r=1.0, g=0.5, b=0.0, a=0.7)
        for i in range(n_pts + 1):
            angle = 2.0 * math.pi * i / n_pts
            pt = Point()
            pt.x = float(cx + radius * math.cos(angle))
            pt.y = float(cy + radius * math.sin(angle))
            pt.z = float(cz)
            m.points.append(pt)
        return m

    def _shift_marker(self, arena_shift, shift_src, stamp):
        """Show a text label with current arena shift at map origin."""
        if not shift_src:
            return []
        dx, dy = arena_shift
        txt = self._text(300, (0.0, -0.25, 0.0),
                         f'Arena shift ({shift_src}): dx={dx:+.3f} dy={dy:+.3f}',
                         ColorRGBA(r=1.0, g=0.0, b=1.0, a=1.0))
        txt.header.stamp = stamp
        return [txt]

    def _arena_boundary(self, stamp):
        markers = []
        corners = self._arena_corners_rviz
        if len(corners) < 4:
            return markers

        with self._lock:
            dx, dy = self._arena_shift

        # Apply shift to all corners
        shifted = [(rx + dx, ry + dy, rz) for rx, ry, rz in corners]

        corner_colors = [
            ColorRGBA(r=1.0, g=0.0, b=0.0, a=1.0),
            ColorRGBA(r=0.0, g=1.0, b=0.0, a=1.0),
            ColorRGBA(r=0.0, g=0.0, b=1.0, a=1.0),
            ColorRGBA(r=1.0, g=1.0, b=0.0, a=1.0),
        ]
        corner_names = ['C1', 'C2', 'C3', 'C4']

        outline = Marker()
        outline.header.frame_id = 'map'
        outline.header.stamp = stamp
        outline.ns = 'arena_outline'; outline.id = 50
        outline.type = Marker.LINE_STRIP; outline.action = Marker.ADD
        outline.scale.x = 0.02
        outline.color = ColorRGBA(r=0.0, g=0.9, b=1.0, a=0.9)
        for idx in [0, 1, 2, 3, 0]:
            rx, ry, rz = shifted[idx]
            pt = Point()
            pt.x = float(rx); pt.y = float(ry); pt.z = float(rz)
            outline.points.append(pt)
        markers.append(outline)

        for i, (rx, ry, rz) in enumerate(shifted):
            sph = self._sphere(60 + i, (rx, ry, rz),
                               corner_colors[i], scale=0.06, ns='arena_corners')
            sph.header.stamp = stamp
            markers.append(sph)
            txt = self._text(70 + i, (rx, ry + 0.12, rz),
                             corner_names[i], corner_colors[i])
            txt.header.stamp = stamp
            markers.append(txt)

        return markers

    def _origin_axes(self, stamp):
        axes = []
        L = 0.3
        for mid, tip, col, label in [
            (10, (L, 0.0, 0.0), ColorRGBA(r=1.0, g=0.2, b=0.2, a=1.0), 'X'),
            (11, (0.0, L, 0.0), ColorRGBA(r=0.2, g=1.0, b=0.2, a=1.0), 'Y'),
        ]:
            arr = Marker()
            arr.header.frame_id = 'map'; arr.header.stamp = stamp
            arr.ns = 'axes'; arr.id = mid
            arr.type = Marker.ARROW; arr.action = Marker.ADD
            arr.scale.x = 0.01; arr.scale.y = 0.025; arr.scale.z = 0.06
            arr.color = col
            p0 = Point(); p0.x = p0.y = p0.z = 0.0
            p1 = Point()
            p1.x = float(tip[0]); p1.y = float(tip[1]); p1.z = float(tip[2])
            arr.points = [p0, p1]
            axes.append(arr)
            txt = self._text(mid + 10, (tip[0] * 1.2, tip[1] * 1.2, 0.05), label, col)
            txt.header.stamp = stamp
            axes.append(txt)
        return axes


# ── Launch helpers ──────────────────────────────────────────────────────────

def launch_rviz():
    cfg = os.path.abspath(RVIZ_CONFIG)
    if not os.path.isfile(cfg):
        print(f'  ⚠  RViz config not found: {cfg}')
        return None
    try:
        proc = subprocess.Popen(
            ['rviz2', '-d', cfg],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        print(f'  ✓ RViz launched (pid={proc.pid})')
        return proc
    except FileNotFoundError:
        print('  ⚠  rviz2 not found — start manually.')
        return None


def input_loop(node: BodyDebugNode):
    """Run in a separate thread to handle interactive commands."""
    corner_map = {'1': 0, '2': 1, '3': 2, '4': 3,
                  'c1': 0, 'c2': 1, 'c3': 2, 'c4': 3}
    while True:
        try:
            cmd = input().strip().lower()
        except EOFError:
            break
        if cmd in corner_map:
            node.capture_at_corner(corner_map[cmd])
        elif cmd == 'r':
            node.reset_offsets()
        elif cmd == 'q':
            print('\n  Quitting...')
            os._exit(0)
        else:
            print(f'\n  Unknown command "{cmd}". Use 1-4 / c1-c4 / r / q')


def main():
    rclpy.init()
    node = BodyDebugNode()

    threading.Thread(target=rclpy.spin, args=(node,), daemon=True).start()

    print('\n' + '=' * 58)
    print(f'  Single-Body Debug: "{BODY_NAME}"  (radius={BOX_RADIUS}m)')
    print('=' * 58)
    print(f'  Topic    : {TOPIC}')
    print(f'  Markers  : /debug/body_markers  (frame: map)')
    print()
    print('  ─── Offset calibration ─────────────────────────────────')
    print('  Place box1 at a corner, then type its number + Enter:')
    print('    1 / c1   →  Capture at C1 (red)')
    print('    2 / c2   →  Capture at C2 (green)')
    print('    3 / c3   →  Capture at C3 (blue)')
    print('    4 / c4   →  Capture at C4 (yellow)')
    print('    r        →  Reset all offsets')
    print('    q        →  Quit')
    print()

    rviz_proc = launch_rviz()
    time.sleep(1.5)

    input_thread = threading.Thread(target=input_loop, args=(node,), daemon=True)
    input_thread.start()

    try:
        while rclpy.ok():
            time.sleep(0.5)
            with node._lock:
                pos   = node._pos3d
                shift = node._arena_shift
                src   = node._shift_source
            if pos:
                rx, ry, _ = _pose_to_rviz(pos)
                shift_str = f'  shift:({shift[0]:+.3f},{shift[1]:+.3f}) [{src}]' \
                            if src else ''
                print(f'\r  raw:({pos[0]:+.3f},{pos[1]:+.3f},{pos[2]:+.3f})'
                      f'  rviz:({rx:+.3f},{ry:+.3f}){shift_str}   ',
                      end='', flush=True)
    except KeyboardInterrupt:
        pass
    finally:
        if rviz_proc:
            rviz_proc.terminate()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
        os._exit(0)


if __name__ == '__main__':
    main()
