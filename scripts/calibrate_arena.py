#!/usr/bin/env python3
"""
Arena Calibration — Single-Shot Capture

Place 4 reflective markers at the arena corners, create ONE rigid body in
Motive called "calibration_wand" containing all 4 markers (c1, c2, c3, c4).

Run this script, press Enter once, and the arena is calibrated.

The script auto-detects which marker is at which corner based on geometry:
  - Finds the bounding rectangle of the 4 markers
  - Assigns origin (C1) = corner closest to min-x, min-y
  - Assigns C2, C3, C4 clockwise

Usage:
    source /opt/ros/humble/setup.bash
    source ~/Documents/mocap4r2_ws/install/setup.bash
    python3 scripts/calibrate_arena.py
"""

import json
import math
import os
import signal
import subprocess
import sys
import threading
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy

from mocap4r2_msgs.msg import RigidBodies
from visualization_msgs.msg import Marker, MarkerArray
from std_msgs.msg import ColorRGBA
from geometry_msgs.msg import Point


# ── Configuration ──────────────────────────────────────────────────────
WAND_BODY_NAME = "calibration_wand"
RIGID_BODIES_TOPIC = "/rigid_bodies"
PLANAR_X_AXIS = "x"   # OptiTrack axis → 2D X
PLANAR_Y_AXIS = "z"   # OptiTrack axis → 2D Y
VERTICAL_AXIS = "y"   # OptiTrack vertical (up) axis
N_CORNERS = 4
N_SAMPLES = 20         # Average this many frames for stability

RVIZ_CONFIG = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    '..', 'src', 'config', 'calibrate_arena.rviz')

CALIBRATION_JSON = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    '..', 'src', 'config', 'arena_calibration.json')


class ArenaCalibratorNode(Node):
    def __init__(self):
        super().__init__('arena_calibrator')

        self.latest_markers: Dict[str, Tuple[float, float, float]] = {}
        self.latest_body_pos = None
        self.frame_count = 0
        self.lock = threading.Lock()

        qos = QoSProfile(depth=10, reliability=ReliabilityPolicy.BEST_EFFORT)
        self.sub = self.create_subscription(
            RigidBodies, RIGID_BODIES_TOPIC, self._rigid_cb, qos)

        self.marker_pub = self.create_publisher(
            MarkerArray, '/arena/calibration_markers', 10)

        self.timer = self.create_timer(0.5, self._publish_timer_cb)

        self.arena_result = None
        self.captured_markers_3d = {}  # name -> (x, y, z)
        self.ordered_corners_3d = []   # 4 corners in C1-C2-C3-C4 order
        self.ordered_corners_2d = []

        self.get_logger().info(
            f'Listening for rigid body "{WAND_BODY_NAME}" with {N_CORNERS} markers '
            f'on {RIGID_BODIES_TOPIC}...')

    def _rigid_cb(self, msg: RigidBodies):
        for rb in msg.rigidbodies:
            if str(rb.rigid_body_name) == WAND_BODY_NAME:
                markers = {}
                for mk in rb.markers:
                    mk_name = str(mk.marker_name) if mk.marker_name else f'm{mk.marker_index}'
                    markers[mk_name] = (
                        float(mk.translation.x),
                        float(mk.translation.y),
                        float(mk.translation.z),
                    )
                with self.lock:
                    self.latest_markers = markers
                    self.latest_body_pos = (
                        float(rb.pose.position.x),
                        float(rb.pose.position.y),
                        float(rb.pose.position.z),
                    )
                    self.frame_count += 1

    def _to_2d(self, pos3d):
        mapping = {'x': pos3d[0], 'y': pos3d[1], 'z': pos3d[2]}
        return (mapping[PLANAR_X_AXIS], mapping[PLANAR_Y_AXIS])

    def get_averaged_markers(self) -> Optional[Dict[str, Tuple]]:
        """Collect N_SAMPLES frames and average each marker position."""
        accum = {}   # name -> list of (x,y,z)
        collected = 0
        start = time.time()

        while collected < N_SAMPLES and (time.time() - start) < 5.0:
            with self.lock:
                markers = dict(self.latest_markers)
            if len(markers) >= N_CORNERS:
                for name, pos in markers.items():
                    accum.setdefault(name, []).append(pos)
                collected += 1
            time.sleep(0.05)

        if collected < 3:
            return None

        result = {}
        for name, positions in accum.items():
            result[name] = (
                float(np.mean([p[0] for p in positions])),
                float(np.mean([p[1] for p in positions])),
                float(np.mean([p[2] for p in positions])),
            )
        return result

    def order_corners(self, markers_3d: Dict[str, Tuple]) -> bool:
        """
        Auto-order 4 markers into corners C1-C2-C3-C4.

        Strategy:
          1. Project to 2D plane
          2. Find centroid
          3. Sort by angle from centroid
          4. Assign C1 = bottom-left (min x+y), then go clockwise
        """
        names = list(markers_3d.keys())
        if len(names) < N_CORNERS:
            return False

        # Take first 4 markers
        names = names[:N_CORNERS]
        pts_3d = [markers_3d[n] for n in names]
        pts_2d = [self._to_2d(p) for p in pts_3d]

        # Centroid
        cx = np.mean([p[0] for p in pts_2d])
        cy = np.mean([p[1] for p in pts_2d])

        # Sort by angle from centroid (counter-clockwise)
        angles = [math.atan2(p[1] - cy, p[0] - cx) for p in pts_2d]
        order = np.argsort(angles)

        sorted_names = [names[i] for i in order]
        sorted_3d = [pts_3d[i] for i in order]
        sorted_2d = [pts_2d[i] for i in order]

        # Find the point closest to bottom-left (smallest x+y sum)
        sums = [p[0] + p[1] for p in sorted_2d]
        origin_idx = int(np.argmin(sums))

        # Rotate so C1 is origin
        n = len(sorted_names)
        self.ordered_corners_3d = [sorted_3d[(origin_idx + i) % n] for i in range(n)]
        self.ordered_corners_2d = [sorted_2d[(origin_idx + i) % n] for i in range(n)]
        ordered_names = [sorted_names[(origin_idx + i) % n] for i in range(n)]

        # Verify C2 is along X from C1 (should have similar y, larger x)
        # If C4 has larger x than C2, we're going the wrong direction — reverse
        c1 = np.array(self.ordered_corners_2d[0])
        c2 = np.array(self.ordered_corners_2d[1])
        c4 = np.array(self.ordered_corners_2d[3])
        # C2 should define the X-axis (width), C4 should define Y-axis (height)
        # Check if C1->C2 is more "horizontal" than C1->C4
        dx2 = abs(c2[0] - c1[0])
        dy2 = abs(c2[1] - c1[1])
        dx4 = abs(c4[0] - c1[0])
        dy4 = abs(c4[1] - c1[1])

        # If C4 looks more like the X-axis direction, swap the order
        if dx4 > dx2:
            self.ordered_corners_3d = [self.ordered_corners_3d[0]] + list(reversed(self.ordered_corners_3d[1:]))
            self.ordered_corners_2d = [self.ordered_corners_2d[0]] + list(reversed(self.ordered_corners_2d[1:]))
            ordered_names = [ordered_names[0]] + list(reversed(ordered_names[1:]))

        self.captured_markers_3d = {
            f'C{i+1}': self.ordered_corners_3d[i] for i in range(n)
        }

        print(f'\n  Auto-assigned corners (Motive marker name → corner):')
        for i, name in enumerate(ordered_names):
            raw = self.ordered_corners_3d[i]
            uv = self.ordered_corners_2d[i]
            print(f'    {name:20s} → C{i+1}  3D=({raw[0]:.4f}, {raw[1]:.4f}, {raw[2]:.4f})  2D=({uv[0]:.4f}, {uv[1]:.4f})')

        return True

    def compute_arena(self):
        """Compute arena dimensions from ordered corners."""
        if len(self.ordered_corners_2d) != 4:
            return None

        p1, p2, p3, p4 = [np.array(c) for c in self.ordered_corners_2d]

        width = float(np.linalg.norm(p2 - p1))
        height = float(np.linalg.norm(p4 - p1))

        x_axis = (p2 - p1) / max(width, 1e-6)
        y_axis_candidate = np.array([-x_axis[1], x_axis[0]])
        if np.dot(y_axis_candidate, (p4 - p1)) < 0:
            y_axis_candidate = -y_axis_candidate

        c3_vec = p3 - p1
        c3_proj_x = float(np.dot(c3_vec, x_axis))
        c3_proj_y = float(np.dot(c3_vec, y_axis_candidate))
        width = max(width, c3_proj_x)
        height = max(height, c3_proj_y)

        yaw = float(math.atan2(x_axis[1], x_axis[0]))

        self.arena_result = {
            'origin_2d': [float(p1[0]), float(p1[1])],
            'origin_3d': list(self.ordered_corners_3d[0]),
            'width_m': round(width, 4),
            'height_m': round(height, 4),
            'yaw_rad': round(yaw, 6),
            'yaw_deg': round(math.degrees(yaw), 2),
            'x_axis': [float(x_axis[0]), float(x_axis[1])],
            'y_axis': [float(y_axis_candidate[0]), float(y_axis_candidate[1])],
            'corners_2d': [[float(c[0]), float(c[1])] for c in [p1, p2, p3, p4]],
            'corners_3d': [[float(v) for v in c] for c in self.ordered_corners_3d],
            'planar_x_axis': PLANAR_X_AXIS,
            'planar_y_axis': PLANAR_Y_AXIS,
        }
        return self.arena_result

    def save_calibration(self):
        if self.arena_result is None:
            return
        path = os.path.abspath(CALIBRATION_JSON)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, 'w') as f:
            json.dump(self.arena_result, f, indent=2)
        print(f'  Saved: {path}')

    def _to_rviz(self, pos3d) -> tuple:
        """Remap OptiTrack 3D coords to RViz display frame.

        OptiTrack: X=right, Y=up, Z=depth
        Arena plane: PLANAR_X_AXIS='x', PLANAR_Y_AXIS='z'

        Flip about X axis (negate Y only):
          RViz X = -OptiTrack X
          RViz Y = +OptiTrack Z
          RViz Z =  OptiTrack Y  (height, unchanged)
        """
        mapping = {'x': pos3d[0], 'y': pos3d[1], 'z': pos3d[2]}
        rx = -mapping[PLANAR_X_AXIS]
        ry =  mapping[PLANAR_Y_AXIS]
        rz =  mapping[VERTICAL_AXIS]
        return (rx, ry, rz)

    def _publish_timer_cb(self):
        """Publish visualization markers to RViz."""
        ma = MarkerArray()
        self._publish_axes()

        corner_colors = [
            ColorRGBA(r=1.0, g=0.0, b=0.0, a=1.0),  # C1 Red
            ColorRGBA(r=0.0, g=1.0, b=0.0, a=1.0),  # C2 Green
            ColorRGBA(r=0.0, g=0.0, b=1.0, a=1.0),  # C3 Blue
            ColorRGBA(r=1.0, g=1.0, b=0.0, a=1.0),  # C4 Yellow
        ]
        corner_labels = ['C1 (Origin)', 'C2 (X-axis)', 'C3 (Opposite)', 'C4 (Y-axis)']

        # Show ordered corners
        for i, raw in enumerate(self.ordered_corners_3d):
            rx, ry, rz = self._to_rviz(raw)
            m = Marker()
            m.header.frame_id = 'map'
            m.header.stamp = self.get_clock().now().to_msg()
            m.ns = 'arena_corners'
            m.id = i
            m.type = Marker.SPHERE
            m.action = Marker.ADD
            m.pose.position.x = rx
            m.pose.position.y = ry
            m.pose.position.z = rz
            m.scale.x = m.scale.y = m.scale.z = 0.06
            m.color = corner_colors[i]
            ma.markers.append(m)

            mt = Marker()
            mt.header.frame_id = 'map'
            mt.header.stamp = m.header.stamp
            mt.ns = 'arena_labels'
            mt.id = i
            mt.type = Marker.TEXT_VIEW_FACING
            mt.action = Marker.ADD
            mt.pose.position.x = rx
            mt.pose.position.y = ry + 0.15
            mt.pose.position.z = rz
            mt.scale.z = 0.08
            mt.color = corner_colors[i]
            uv = self._to_2d(raw)
            mt.text = f'{corner_labels[i]}\n({uv[0]:.3f}, {uv[1]:.3f})'
            ma.markers.append(mt)

        # Show live marker positions (orange dots)
        with self.lock:
            markers = dict(self.latest_markers)
        for idx, (name, pos) in enumerate(markers.items()):
            rx, ry, rz = self._to_rviz(pos)
            mw = Marker()
            mw.header.frame_id = 'map'
            mw.header.stamp = self.get_clock().now().to_msg()
            mw.ns = 'live_markers'
            mw.id = idx
            mw.type = Marker.SPHERE
            mw.action = Marker.ADD
            mw.pose.position.x = rx
            mw.pose.position.y = ry
            mw.pose.position.z = rz
            mw.scale.x = mw.scale.y = mw.scale.z = 0.03
            mw.color = ColorRGBA(r=1.0, g=0.5, b=0.0, a=0.8)
            mw.lifetime.sec = 1
            ma.markers.append(mw)

        # Arena outline
        if len(self.ordered_corners_3d) == 4:
            ml = Marker()
            ml.header.frame_id = 'map'
            ml.header.stamp = self.get_clock().now().to_msg()
            ml.ns = 'arena_outline'
            ml.id = 0
            ml.type = Marker.LINE_STRIP
            ml.action = Marker.ADD
            ml.scale.x = 0.02
            ml.color = ColorRGBA(r=0.0, g=1.0, b=0.5, a=1.0)
            for idx in [0, 1, 2, 3, 0]:
                raw = self.ordered_corners_3d[idx]
                rx, ry, rz = self._to_rviz(raw)
                pt = Point()
                pt.x = rx
                pt.y = ry
                pt.z = rz
                ml.points.append(pt)
            ma.markers.append(ml)

            if self.arena_result:
                md = Marker()
                md.header.frame_id = 'map'
                md.header.stamp = self.get_clock().now().to_msg()
                md.ns = 'arena_dims'
                md.id = 0
                md.type = Marker.TEXT_VIEW_FACING
                md.action = Marker.ADD
                rviz_pts = [self._to_rviz(c) for c in self.ordered_corners_3d]
                cx = float(np.mean([p[0] for p in rviz_pts]))
                cy = float(np.mean([p[1] for p in rviz_pts]))
                cz = float(np.mean([p[2] for p in rviz_pts]))
                md.pose.position.x = cx
                md.pose.position.y = cy + 0.3
                md.pose.position.z = cz
                md.scale.z = 0.1
                md.color = ColorRGBA(r=1.0, g=1.0, b=1.0, a=1.0)
                md.text = (
                    f'Arena: {self.arena_result["width_m"]:.3f} x '
                    f'{self.arena_result["height_m"]:.3f} m\n'
                    f'Yaw: {self.arena_result["yaw_deg"]:.1f} deg'
                )
                ma.markers.append(md)

        if ma.markers:
            self.marker_pub.publish(ma)

    def _publish_axes(self) -> None:
        """Publish X (red) and Y (green) axis arrows at the world origin."""
        ma = MarkerArray()
        stamp = self.get_clock().now().to_msg()
        shaft_len = 0.4
        shaft_r = 0.01
        head_len = 0.08
        head_r = 0.03

        axes = [
            ('X', 1.0, 0.0, 0.0, ColorRGBA(r=1.0, g=0.2, b=0.2, a=1.0)),  # red
            ('Y', 0.0, 1.0, 0.0, ColorRGBA(r=0.2, g=1.0, b=0.2, a=1.0)),  # green
        ]
        for i, (label, dx, dy, dz, col) in enumerate(axes):
            # Arrow
            arr = Marker()
            arr.header.frame_id = 'map'
            arr.header.stamp = stamp
            arr.ns = 'axes_arrows'
            arr.id = i
            arr.type = Marker.ARROW
            arr.action = Marker.ADD
            arr.scale.x = shaft_r
            arr.scale.y = head_r
            arr.scale.z = head_len
            arr.color = col
            p_start = Point()
            p_start.x = 0.0
            p_start.y = 0.0
            p_start.z = 0.005
            p_end = Point()
            p_end.x = dx * shaft_len
            p_end.y = dy * shaft_len
            p_end.z = 0.005
            arr.points = [p_start, p_end]
            ma.markers.append(arr)

            # Label
            txt = Marker()
            txt.header.frame_id = 'map'
            txt.header.stamp = stamp
            txt.ns = 'axes_labels'
            txt.id = i
            txt.type = Marker.TEXT_VIEW_FACING
            txt.action = Marker.ADD
            txt.pose.position.x = dx * (shaft_len + 0.08)
            txt.pose.position.y = dy * (shaft_len + 0.08)
            txt.pose.position.z = 0.05
            txt.scale.z = 0.10
            txt.color = col
            txt.text = label
            ma.markers.append(txt)

        self.marker_pub.publish(ma)


def run_interactive(node: ArenaCalibratorNode):
    """Single-shot capture: wait for markers, press Enter once."""
    print('\n' + '='*60)
    print('  Arena Calibration — Single-Shot Capture')
    print('='*60)
    print(f'\n  Rigid body: "{WAND_BODY_NAME}" (4 markers at corners)')
    print(f'  Axis mapping: X={PLANAR_X_AXIS}, Y={PLANAR_Y_AXIS}')
    print(f'\n  Expected corner layout (top-down view):')
    print(f'    C4 ──────── C3')
    print(f'     │  ARENA   │')
    print(f'    C1 ──────── C2')
    print(f'\n  RViz: Add MarkerArray on /arena/calibration_markers')
    print()

    while True:
        with node.lock:
            n_markers = len(node.latest_markers)
            markers = dict(node.latest_markers)
            frames = node.frame_count

        if n_markers >= N_CORNERS:
            print(f'  ✓ {n_markers} markers visible ({frames} frames received)')
            for name, pos in markers.items():
                uv = node._to_2d(pos)
                print(f'    {name:20s}: 3D=({pos[0]:.4f}, {pos[1]:.4f}, {pos[2]:.4f}) -> 2D=({uv[0]:.4f}, {uv[1]:.4f})')
        elif frames > 0:
            print(f'  ⚠  Only {n_markers}/{N_CORNERS} markers visible (need 4)')
        else:
            print(f'  ⚠  No data from "{WAND_BODY_NAME}" yet — check Motive')

        resp = input('\n  Press ENTER to capture, "r" to refresh, "q" to quit: ').strip().lower()

        if resp == 'q':
            print('  Cancelled.')
            return False
        if resp == 'r':
            print()
            continue

        # Capture
        if n_markers < N_CORNERS:
            print(f'  ✗ Need {N_CORNERS} markers, only {n_markers} visible.')
            continue

        print(f'\n  Averaging {N_SAMPLES} frames...')
        avg_markers = node.get_averaged_markers()
        if avg_markers is None or len(avg_markers) < N_CORNERS:
            print('  ✗ Lost markers during averaging. Try again.')
            continue

        # Auto-order corners
        if not node.order_corners(avg_markers):
            print('  ✗ Failed to order corners.')
            continue

        # Compute arena
        result = node.compute_arena()
        if result is None:
            print('  ✗ Failed to compute arena.')
            continue

        print(f'\n  ✓ Arena calibrated!')
        print(f'    Width:  {result["width_m"]:.4f} m')
        print(f'    Height: {result["height_m"]:.4f} m')
        print(f'    Yaw:    {result["yaw_deg"]:.2f}°')
        print(f'    Origin: ({result["origin_2d"][0]:.4f}, {result["origin_2d"][1]:.4f})')

        # Save
        node.save_calibration()

        # Print YAML snippet
        print(f'\n  ── Paste into real_test_params.yaml (state_estimator) ──')
        print(f'    arena_origin_2d: [{result["origin_2d"][0]:.4f}, {result["origin_2d"][1]:.4f}]')
        print(f'    arena_origin_3d: [{result["origin_3d"][0]:.4f}, {result["origin_3d"][1]:.4f}, {result["origin_3d"][2]:.4f}]')
        print(f'    arena_width_m: {result["width_m"]:.4f}')
        print(f'    arena_height_m: {result["height_m"]:.4f}')
        print(f'    arena_yaw_rad: {result["yaw_rad"]:.6f}')
        print(f'    arena_x_axis: [{result["x_axis"][0]:.6f}, {result["x_axis"][1]:.6f}]')
        print(f'    arena_y_axis: [{result["y_axis"][0]:.6f}, {result["y_axis"][1]:.6f}]')

        print(f'\n  ✓ Markers published to /arena/calibration_markers')
        print(f'  Keeping alive — press Ctrl+C to exit.')
        return True


def launch_rviz() -> Optional[subprocess.Popen]:
    """Launch RViz with the calibration config. Returns the process handle."""
    rviz_config = os.path.abspath(RVIZ_CONFIG)
    if not os.path.isfile(rviz_config):
        print(f'  ⚠  RViz config not found: {rviz_config}')
        print(f'  RViz will not be launched automatically.')
        return None
    try:
        proc = subprocess.Popen(
            ['rviz2', '-d', rviz_config],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        print(f'  ✓ RViz launched (pid={proc.pid})')
        print(f'    Config: {rviz_config}')
        return proc
    except FileNotFoundError:
        print('  ⚠  rviz2 not found — start RViz manually.')
        return None


def main():
    rclpy.init()
    node = ArenaCalibratorNode()

    # Start ROS spin in background
    spin_thread = threading.Thread(target=rclpy.spin, args=(node,), daemon=True)
    spin_thread.start()

    # Launch RViz automatically
    print('  Launching RViz...')
    rviz_proc = launch_rviz()
    time.sleep(2.0)  # Give RViz a moment to start

    try:
        success = run_interactive(node)
        if success:
            print('  (RViz staying open — press Ctrl+C to exit)')
            while rclpy.ok():
                time.sleep(1.0)
    except KeyboardInterrupt:
        pass
    finally:
        # Shut down cleanly
        if rviz_proc is not None:
            rviz_proc.terminate()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
        # Suppress the spurious "terminate called without active exception" C abort
        os._exit(0)


if __name__ == '__main__':
    main()
