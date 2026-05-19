#!/usr/bin/env python3

import csv
import math
import os
import random
import time
from typing import Dict, List, Optional

import rclpy
from geometry_msgs.msg import PoseStamped, Twist, TwistStamped
from std_msgs.msg import Bool, String
from std_srvs.srv import Trigger
from rclpy.node import Node
from rclpy.qos import QoSDurabilityPolicy, QoSProfile, QoSReliabilityPolicy

from adaptive_sigma_real_test.common import normalize_angle, point_distance, safe_json_loads, safe_json_dumps, yaw_from_quaternion


class EpisodeManager(Node):
    def __init__(self):
        super().__init__('episode_manager')
        self.declare_parameter('agent_name', 'tb24')
        self.declare_parameter('dynamic_obstacle_names', ['tb25', 'tb26'])
        self.declare_parameter('agent_radius_m', 0.18)
        self.declare_parameter('goal_radius_m', 0.20)
        self.declare_parameter('episode_timeout_sec', 120.0)
        self.declare_parameter('log_dir', 'logs')
        self.declare_parameter('collision_extra_margin_m', 0.02)
        self.declare_parameter('use_stamped_cmd_vel', True)
        self.declare_parameter('pre_episode_motion_check', True)
        self.declare_parameter('motion_check_require_cmd_subscriber', True)
        self.declare_parameter('motion_check_angular_vel_radps', 0.85)
        self.declare_parameter('motion_check_duration_sec', 2.0)
        self.declare_parameter('motion_check_settle_sec', 0.25)
        self.declare_parameter('motion_check_min_yaw_delta_rad', 0.70)
        self.declare_parameter('motion_check_min_xy_delta_m', 0.025)
        self.declare_parameter('motion_check_failure_grace_sec', 10.0)
        self.declare_parameter('motion_check_pose_timeout_sec', 3.0)
        self.declare_parameter('motion_check_retry_on_fail', True)
        self.declare_parameter('motion_check_retry_angular_vel_radps', 1.10)
        self.declare_parameter('motion_check_retry_linear_vel_mps', 0.02)
        self.declare_parameter('motion_check_retry_duration_sec', 2.5)
        self.declare_parameter('motion_check_warn_only_on_fail', False)
        self.declare_parameter('start_separation_if_unsafe', True)
        self.declare_parameter('start_separation_extra_margin_m', 0.08)
        self.declare_parameter('start_separation_static_extra_margin_m', 0.0)
        self.declare_parameter('start_separation_timeout_sec', 30.0)
        self.declare_parameter('start_separation_linear_vel_mps', 0.06)
        self.declare_parameter('start_separation_angular_vel_radps', 0.70)
        self.declare_parameter('start_separation_turn_gain', 1.8)
        self.declare_parameter('start_separation_align_tolerance_rad', 0.35)
        self.declare_parameter('start_separation_debug_period_sec', 1.0)
        self.declare_parameter('dynamic_collision_radius_m', 0.17)
        self.declare_parameter('stop_all_robots_on_episode_end', True)
        self.declare_parameter('move_dynamic_obstacles_during_episode', True)
        self.declare_parameter('dynamic_obstacle_linear_vel_mps', 0.08)
        self.declare_parameter('dynamic_obstacle_angular_vel_radps', 0.50)
        self.declare_parameter('dynamic_obstacle_wall_margin_m', 0.35)
        self.declare_parameter('dynamic_obstacle_collision_margin_m', 0.08)
        self.declare_parameter('dynamic_obstacle_retarget_interval_sec', 3.0)
        self.declare_parameter('dynamic_obstacle_turn_gain', 1.6)
        self.declare_parameter('dynamic_obstacle_align_tolerance_rad', 0.35)
        self.declare_parameter('dynamic_obstacle_debug_period_sec', 5.0)

        self.agent_name = str(self.get_parameter('agent_name').value)
        self.dynamic_names = list(self.get_parameter('dynamic_obstacle_names').value)
        self.agent_radius = float(self.get_parameter('agent_radius_m').value)
        self.goal_radius = float(self.get_parameter('goal_radius_m').value)
        self.timeout_sec = float(self.get_parameter('episode_timeout_sec').value)
        self.log_dir = str(self.get_parameter('log_dir').value)
        self.collision_margin = float(self.get_parameter('collision_extra_margin_m').value)
        self.use_stamped = bool(self.get_parameter('use_stamped_cmd_vel').value)
        self.pre_episode_motion_check = bool(self.get_parameter('pre_episode_motion_check').value)
        self.motion_check_require_cmd_subscriber = bool(self.get_parameter('motion_check_require_cmd_subscriber').value)
        self.motion_check_angular_vel = float(self.get_parameter('motion_check_angular_vel_radps').value)
        self.motion_check_duration = float(self.get_parameter('motion_check_duration_sec').value)
        self.motion_check_settle = float(self.get_parameter('motion_check_settle_sec').value)
        self.motion_check_min_delta = float(self.get_parameter('motion_check_min_yaw_delta_rad').value)
        self.motion_check_min_xy_delta = float(self.get_parameter('motion_check_min_xy_delta_m').value)
        self.motion_check_failure_grace = float(self.get_parameter('motion_check_failure_grace_sec').value)
        self.motion_check_pose_timeout = float(self.get_parameter('motion_check_pose_timeout_sec').value)
        self.motion_check_retry_on_fail = bool(self.get_parameter('motion_check_retry_on_fail').value)
        self.motion_check_retry_angular_vel = float(self.get_parameter('motion_check_retry_angular_vel_radps').value)
        self.motion_check_retry_linear_vel = float(self.get_parameter('motion_check_retry_linear_vel_mps').value)
        self.motion_check_retry_duration = float(self.get_parameter('motion_check_retry_duration_sec').value)
        self.motion_check_warn_only_on_fail = bool(self.get_parameter('motion_check_warn_only_on_fail').value)
        self.start_separation_if_unsafe = bool(self.get_parameter('start_separation_if_unsafe').value)
        self.start_separation_extra_margin = float(self.get_parameter('start_separation_extra_margin_m').value)
        self.start_separation_static_extra_margin = float(self.get_parameter('start_separation_static_extra_margin_m').value)
        self.start_separation_timeout = float(self.get_parameter('start_separation_timeout_sec').value)
        self.start_separation_linear_vel = float(self.get_parameter('start_separation_linear_vel_mps').value)
        self.start_separation_angular_vel = float(self.get_parameter('start_separation_angular_vel_radps').value)
        self.start_separation_turn_gain = float(self.get_parameter('start_separation_turn_gain').value)
        self.start_separation_align_tolerance = float(self.get_parameter('start_separation_align_tolerance_rad').value)
        self.start_separation_debug_period = float(self.get_parameter('start_separation_debug_period_sec').value)
        self.dynamic_collision_radius = float(self.get_parameter('dynamic_collision_radius_m').value)
        self.stop_all_on_episode_end = bool(self.get_parameter('stop_all_robots_on_episode_end').value)
        self.move_dynamic_obstacles = bool(self.get_parameter('move_dynamic_obstacles_during_episode').value)
        self.dynamic_obstacle_linear_vel = float(self.get_parameter('dynamic_obstacle_linear_vel_mps').value)
        self.dynamic_obstacle_angular_vel = float(self.get_parameter('dynamic_obstacle_angular_vel_radps').value)
        self.dynamic_obstacle_wall_margin = float(self.get_parameter('dynamic_obstacle_wall_margin_m').value)
        self.dynamic_obstacle_collision_margin = float(self.get_parameter('dynamic_obstacle_collision_margin_m').value)
        self.dynamic_obstacle_retarget_interval = float(self.get_parameter('dynamic_obstacle_retarget_interval_sec').value)
        self.dynamic_obstacle_turn_gain = float(self.get_parameter('dynamic_obstacle_turn_gain').value)
        self.dynamic_obstacle_align_tolerance = float(self.get_parameter('dynamic_obstacle_align_tolerance_rad').value)
        self.dynamic_obstacle_debug_period = float(self.get_parameter('dynamic_obstacle_debug_period_sec').value)
        os.makedirs(self.log_dir, exist_ok=True)

        self.motion_check_names = []
        for name in [self.agent_name] + self.dynamic_names:
            if name not in self.motion_check_names:
                self.motion_check_names.append(name)

        self.active = False
        self.start_time: Optional[float] = None
        self.goal_msg: Optional[PoseStamped] = None
        self.agent_pose: Optional[PoseStamped] = None
        self.robot_poses: Dict[str, PoseStamped] = {}
        self.arena = {}
        self.obstacles = {}
        self.current_csv = None
        self.csv_file = None
        self.episode_idx = 0
        self.pending_goal_msg: Optional[PoseStamped] = None
        self.motion_check_done = False
        self.motion_check_active = False
        self.motion_check_index = 0
        self.motion_check_phase = 'idle'
        self.motion_check_phase_start = 0.0
        self.motion_check_initial_yaw = 0.0
        self.motion_check_initial_x = 0.0
        self.motion_check_initial_y = 0.0
        self.motion_check_attempt = 0
        self.motion_check_yaw_deltas: List[float] = []
        self.motion_check_xy_deltas: List[float] = []
        self.motion_check_results: List[dict] = []
        self.start_separation_active = False
        self.start_separation_goal_msg: Optional[PoseStamped] = None
        self.start_separation_start_time = 0.0
        self.start_separation_last_debug = 0.0
        self.dynamic_target_yaws: Dict[str, float] = {}
        self.dynamic_target_until: Dict[str, float] = {}
        self.dynamic_target_reason: Dict[str, str] = {}
        self.dynamic_last_debug: Dict[str, float] = {}
        self.rng = random.Random()

        self.active_pub = self.create_publisher(Bool, '/episode/active', 10)
        self.status_pub = self.create_publisher(String, '/episode/status', 10)
        self.cmd_pubs = {}
        cmd_qos = QoSProfile(
            reliability=QoSReliabilityPolicy.BEST_EFFORT,
            durability=QoSDurabilityPolicy.VOLATILE,
            depth=10,
        )
        for name in self.motion_check_names:
            if self.use_stamped:
                self.cmd_pubs[name] = self.create_publisher(TwistStamped, f'/{name}/cmd_vel', cmd_qos)
            else:
                self.cmd_pubs[name] = self.create_publisher(Twist, f'/{name}/cmd_vel', cmd_qos)
        self.get_logger().info(
            f'episode_manager started (stamped_cmd_vel={self.use_stamped}, '
            f'agent={self.agent_name})'
        )

        self.create_subscription(String, '/arena/info', self.arena_cb, 10)
        self.create_subscription(String, '/arena/obstacles', self.obstacles_cb, 10)
        self.pose_subs = []
        for name in self.motion_check_names:
            self.pose_subs.append(
                self.create_subscription(PoseStamped, f'/arena/robot_pose/{name}', lambda msg, n=name: self.robot_pose_cb(n, msg), 20)
            )
        self.create_subscription(PoseStamped, '/episode/goal', self.goal_cb, 10)
        self.stop_srv = self.create_service(Trigger, '/episode/stop', self.stop_srv_cb)
        self.reset_srv = self.create_service(Trigger, '/episode/reset', self.reset_srv_cb)

        self._arena_received = False
        self._obstacles_received = False
        self.timer = self.create_timer(0.1, self.on_timer)

    def arena_cb(self, msg: String) -> None:
        self.arena = safe_json_loads(msg.data)
        if not self._arena_received and self.arena:
            self._arena_received = True
            self.get_logger().info(
                f"Arena received: {self.arena.get('width', '?')}x{self.arena.get('height', '?')}"
            )

    def obstacles_cb(self, msg: String) -> None:
        self.obstacles = safe_json_loads(msg.data)
        if not self._obstacles_received and self.obstacles:
            self._obstacles_received = True
            n_s = len(self.obstacles.get('static', []))
            n_d = len(self.obstacles.get('dynamic', []))
            self.get_logger().info(f'Obstacles received: {n_s} static, {n_d} dynamic')

    def robot_pose_cb(self, name: str, msg: PoseStamped) -> None:
        self.robot_poses[name] = msg
        if name == self.agent_name:
            self.agent_pose = msg

    def publish_active(self, value: bool) -> None:
        b = Bool(); b.data = value; self.active_pub.publish(b)

    def publish_status(self, **kwargs) -> None:
        self.status_pub.publish(String(data=safe_json_dumps(kwargs)))

    def send_cmd(self, name: str, linear_x: float, angular_z: float) -> None:
        pub = self.cmd_pubs.get(name)
        if pub is None:
            return
        if self.use_stamped:
            msg = TwistStamped()
            msg.header.stamp = self.get_clock().now().to_msg()
            msg.twist.linear.x = float(linear_x)
            msg.twist.angular.z = float(angular_z)
            pub.publish(msg)
        else:
            msg = Twist()
            msg.linear.x = float(linear_x)
            msg.angular.z = float(angular_z)
            pub.publish(msg)

    def send_zero(self, name: Optional[str] = None) -> None:
        if name is None:
            name = self.agent_name
        self.send_cmd(name, 0.0, 0.0)

    def send_zero_all_motion_check_robots(self) -> None:
        for name in self.motion_check_names:
            self.send_zero(name)

    def validate_goal(self, msg: PoseStamped) -> Optional[str]:
        if not self.arena:
            return 'arena_not_ready'
        x = msg.pose.position.x
        y = msg.pose.position.y
        width = float(self.arena.get('width', 0.0))
        height = float(self.arena.get('height', 0.0))
        margin = self.agent_radius + self.collision_margin
        if not (margin <= x <= width - margin and margin <= y <= height - margin):
            self.get_logger().error(
                f"Goal ({x:.3f}, {y:.3f}) is outside feasible arena bounds: "
                f"x_range=[{margin:.2f}, {width - margin:.2f}], "
                f"y_range=[{margin:.2f}, {height - margin:.2f}]"
            )
            return 'goal_outside_arena'
        for obs in self.obstacles.get('static', []) + self.obstacles.get('dynamic', []):
            d = point_distance((x, y), (obs['x'], obs['y']))
            if d <= (obs['radius'] + self.agent_radius + self.collision_margin):
                return f"goal_inside_{obs['name']}"
        return None

    def current_collision_blocker(self) -> Optional[dict]:
        if self.agent_pose is None:
            return None
        x = self.agent_pose.pose.position.x
        y = self.agent_pose.pose.position.y
        for obs in self.obstacles.get('static', []) + self.obstacles.get('dynamic', []):
            d = point_distance((x, y), (obs['x'], obs['y']))
            threshold = obs['radius'] + self.agent_radius + self.collision_margin
            if d <= threshold:
                return {
                    'name': obs.get('name', 'obstacle'),
                    'distance': float(d),
                    'threshold': float(threshold),
                }
        for name in self.dynamic_names:
            pose = self.robot_poses.get(name)
            if pose is None:
                continue
            d = point_distance((x, y), (pose.pose.position.x, pose.pose.position.y))
            threshold = self.agent_radius + self.dynamic_collision_radius + self.collision_margin
            if d <= threshold:
                return {
                    'name': name,
                    'distance': float(d),
                    'threshold': float(threshold),
                }
        return None

    def robot_radius(self, name: str) -> float:
        if name == self.agent_name:
            return self.agent_radius
        return self.dynamic_collision_radius

    def robot_pose_xy_yaw(self, name: str):
        pose = self.robot_poses.get(name)
        if pose is None:
            return None
        q = pose.pose.orientation
        return (
            float(pose.pose.position.x),
            float(pose.pose.position.y),
            yaw_from_quaternion(q.x, q.y, q.z, q.w),
        )

    def robot_pair_threshold(self, a: str, b: str, extra_margin: float = 0.0) -> float:
        base_margin = self.collision_margin if self.agent_name in (a, b) else self.dynamic_obstacle_collision_margin
        return self.robot_radius(a) + self.robot_radius(b) + base_margin + extra_margin

    def current_start_safety_blockers(self, extra_margin: float = 0.0, static_extra_margin: Optional[float] = None) -> List[dict]:
        if static_extra_margin is None:
            static_extra_margin = extra_margin
        blockers = []
        names = [name for name in self.motion_check_names if self.robot_pose_xy_yaw(name) is not None]

        for i, a in enumerate(names):
            ax, ay, _ = self.robot_pose_xy_yaw(a)
            for b in names[i + 1:]:
                bx, by, _ = self.robot_pose_xy_yaw(b)
                d = point_distance((ax, ay), (bx, by))
                threshold = self.robot_pair_threshold(a, b, extra_margin)
                if d <= threshold:
                    blockers.append({
                        'type': 'robot_pair',
                        'name': f'{a}-{b}',
                        'a': a,
                        'b': b,
                        'distance': float(d),
                        'threshold': float(threshold),
                    })

        for name in names:
            x, y, _ = self.robot_pose_xy_yaw(name)
            radius = self.robot_radius(name)
            margin = self.collision_margin if name == self.agent_name else self.dynamic_obstacle_collision_margin
            for obs in self.obstacles.get('static', []):
                d = point_distance((x, y), (obs['x'], obs['y']))
                threshold = float(obs['radius']) + radius + margin + static_extra_margin
                if d <= threshold:
                    blockers.append({
                        'type': 'static',
                        'name': f"{name}-{obs.get('name', 'static')}",
                        'a': name,
                        'b': obs.get('name', 'static'),
                        'distance': float(d),
                        'threshold': float(threshold),
                    })
        return blockers

    def begin_start_separation(self, msg: PoseStamped, blockers: List[dict]) -> None:
        self.start_separation_active = True
        self.start_separation_goal_msg = msg
        self.start_separation_start_time = time.time()
        self.start_separation_last_debug = 0.0
        self.publish_status(event='start_separation_started', blockers=blockers)
        blocker_text = ', '.join(
            f"{b['name']} d={b['distance']:.3f}<target={b['threshold']:.3f}"
            for b in blockers[:4]
        )
        self.get_logger().warn(
            'Robots are too close for a safe episode start; separating before episode start: '
            + blocker_text
        )

    def _add_wall_separation_force(self, name: str, x: float, y: float, fx: float, fy: float) -> tuple:
        if not self.arena:
            return fx, fy
        width = float(self.arena.get('width', 0.0))
        height = float(self.arena.get('height', 0.0))
        if width <= 0.0 or height <= 0.0:
            return fx, fy
        margin = self.robot_radius(name) + max(self.collision_margin, self.dynamic_obstacle_collision_margin) + 0.08
        if x < margin:
            fx += (margin - x) / max(margin, 1e-6)
        elif x > width - margin:
            fx -= (x - (width - margin)) / max(margin, 1e-6)
        if y < margin:
            fy += (margin - y) / max(margin, 1e-6)
        elif y > height - margin:
            fy -= (y - (height - margin)) / max(margin, 1e-6)
        return fx, fy

    def command_start_separation(self, blockers: List[dict]) -> None:
        poses = {
            name: self.robot_pose_xy_yaw(name)
            for name in self.motion_check_names
            if self.robot_pose_xy_yaw(name) is not None
        }
        forces = {name: [0.0, 0.0] for name in poses}

        for blocker in blockers:
            if blocker.get('type') != 'robot_pair':
                continue
            a = blocker['a']
            b = blocker['b']
            if a not in poses or b not in poses:
                continue
            ax, ay, _ = poses[a]
            bx, by, _ = poses[b]
            dx = ax - bx
            dy = ay - by
            dist = math.hypot(dx, dy)
            if dist < 1e-3:
                angle = self.rng.uniform(-math.pi, math.pi)
                dx = math.cos(angle)
                dy = math.sin(angle)
                dist = 1.0
            strength = 1.0 + (blocker['threshold'] - blocker['distance']) / max(blocker['threshold'], 1e-6)
            ux = dx / dist
            uy = dy / dist
            forces[a][0] += ux * strength
            forces[a][1] += uy * strength
            forces[b][0] -= ux * strength
            forces[b][1] -= uy * strength

        for blocker in blockers:
            if blocker.get('type') != 'static':
                continue
            name = blocker['a']
            if name not in poses:
                continue
            x, y, _ = poses[name]
            obs = next((o for o in self.obstacles.get('static', []) if o.get('name', 'static') == blocker['b']), None)
            if obs is None:
                continue
            dx = x - float(obs.get('x', 0.0))
            dy = y - float(obs.get('y', 0.0))
            dist = math.hypot(dx, dy)
            if dist < 1e-3:
                angle = self.rng.uniform(-math.pi, math.pi)
                dx = math.cos(angle)
                dy = math.sin(angle)
                dist = 1.0
            strength = 1.0 + (blocker['threshold'] - blocker['distance']) / max(blocker['threshold'], 1e-6)
            forces[name][0] += (dx / dist) * strength
            forces[name][1] += (dy / dist) * strength

        for name, pose in poses.items():
            x, y, yaw = pose
            fx, fy = forces[name]
            fx, fy = self._add_wall_separation_force(name, x, y, fx, fy)
            if math.hypot(fx, fy) < 1e-4:
                self.send_zero(name)
                continue
            target_yaw = math.atan2(fy, fx)
            err = normalize_angle(target_yaw - yaw)
            angular = self.clamp(
                self.start_separation_turn_gain * err,
                -self.start_separation_angular_vel,
                self.start_separation_angular_vel,
            )
            abs_err = abs(err)
            if abs_err > 1.65:
                linear = 0.0
            elif abs_err > self.start_separation_align_tolerance:
                linear = self.start_separation_linear_vel * 0.35
            else:
                linear = self.start_separation_linear_vel
            self.send_cmd(name, linear, angular)

    def on_start_separation_timer(self) -> None:
        if not self.start_separation_active:
            return
        blockers = self.current_start_safety_blockers(
            self.start_separation_extra_margin,
            self.start_separation_static_extra_margin,
        )
        now = time.time()
        if not blockers:
            self.send_zero_all_motion_check_robots()
            goal = self.start_separation_goal_msg
            self.start_separation_active = False
            self.start_separation_goal_msg = None
            self.publish_status(event='start_separation_passed')
            self.get_logger().info('Start separation complete — robots are at safe distance; starting episode.')
            if goal is not None:
                self.start_episode(goal)
            return

        if now - self.start_separation_start_time > self.start_separation_timeout:
            self.send_zero_all_motion_check_robots()
            self.start_separation_active = False
            self.start_separation_goal_msg = None
            self.publish_status(event='start_separation_failed', reason='timeout', blockers=blockers)
            blocker_text = ', '.join(
                f"{b['name']} d={b['distance']:.3f}<target={b['threshold']:.3f}"
                for b in blockers[:4]
            )
            self.get_logger().error(
                f'Start separation timed out; episode will not start. Remaining blockers: {blocker_text}'
            )
            return

        self.command_start_separation(blockers)
        if now - self.start_separation_last_debug >= self.start_separation_debug_period:
            self.start_separation_last_debug = now
            blocker_text = ', '.join(
                f"{b['name']} d={b['distance']:.3f}<target={b['threshold']:.3f}"
                for b in blockers[:4]
            )
            self.get_logger().info(f'Start separation active: {blocker_text}')

    def start_episode(self, msg: PoseStamped) -> None:
        blockers = self.current_start_safety_blockers(
            self.start_separation_extra_margin,
            self.start_separation_static_extra_margin,
        )
        if blockers:
            if self.start_separation_if_unsafe:
                self.begin_start_separation(msg, blockers)
                return
            blocker = blockers[0]
            self.publish_status(
                event='start_rejected',
                reason='initial_collision',
                obstacle=blocker['name'],
                distance=blocker['distance'],
                threshold=blocker['threshold'],
            )
            self.get_logger().error(
                f"Episode start rejected: robots are inside start safety threshold for {blocker['name']}: "
                f"distance={blocker['distance']:.3f}, threshold={blocker['threshold']:.3f}."
            )
            self.send_zero_all_motion_check_robots()
            return
        self.episode_idx += 1
        self.goal_msg = msg
        self.active = True
        self.start_time = time.time()
        self.dynamic_target_yaws.clear()
        self.dynamic_target_until.clear()
        self.dynamic_target_reason.clear()
        self.dynamic_last_debug.clear()
        self.publish_active(True)
        self.publish_status(event='started', episode=self.episode_idx, goal_x=msg.pose.position.x, goal_y=msg.pose.position.y)
        self.get_logger().info(
            f'Episode {self.episode_idx} STARTED — '
            f'goal=({msg.pose.position.x:.2f}, {msg.pose.position.y:.2f})'
        )
        self.open_csv()

    def end_episode(self, reason: str) -> None:
        if not self.active:
            return
        self.active = False
        self.publish_active(False)
        self.publish_status(event='ended', episode=self.episode_idx, reason=reason)
        self.get_logger().info(f'Episode {self.episode_idx} ENDED — reason={reason}')
        if self.stop_all_on_episode_end:
            self.send_zero_all_motion_check_robots()
        else:
            self.send_zero()
        if self.csv_file is not None:
            self.csv_file.close()
            self.csv_file = None
            self.current_csv = None

    def open_csv(self) -> None:
        path = os.path.join(self.log_dir, f'episode_{self.episode_idx:03d}.csv')
        self.csv_file = open(path, 'w', newline='')
        self.current_csv = csv.writer(self.csv_file)
        self.current_csv.writerow(['t', 'agent_x', 'agent_y', 'goal_x', 'goal_y', 'active'])

    def log_row(self) -> None:
        if not self.active or self.current_csv is None or self.agent_pose is None or self.goal_msg is None or self.start_time is None:
            return
        t = time.time() - self.start_time
        self.current_csv.writerow([
            f'{t:.3f}',
            f'{self.agent_pose.pose.position.x:.3f}',
            f'{self.agent_pose.pose.position.y:.3f}',
            f'{self.goal_msg.pose.position.x:.3f}',
            f'{self.goal_msg.pose.position.y:.3f}',
            '1',
        ])
        self.csv_file.flush()

    def goal_cb(self, msg: PoseStamped) -> None:
        self.get_logger().info(
            f'Goal received: ({msg.pose.position.x:.3f}, {msg.pose.position.y:.3f}), '
            f'arena_ready={bool(self.arena)}, obstacles_keys={list(self.obstacles.keys())}'
        )
        err = self.validate_goal(msg)
        if err is not None:
            self.get_logger().warn(f'Goal REJECTED: {err}')
            self.publish_status(event='goal_rejected', reason=err)
            return
        if self.pre_episode_motion_check and not self.motion_check_done:
            self.begin_motion_check(msg)
            return
        self.start_episode(msg)

    def begin_motion_check(self, msg: PoseStamped) -> None:
        if self.motion_check_active:
            self.get_logger().warn('Motion check is already running; ignoring new goal until it finishes.')
            return
        self.pending_goal_msg = msg
        self.motion_check_active = True
        self.motion_check_index = 0
        self.motion_check_attempt = 0
        self.motion_check_phase = 'prepare'
        self.motion_check_phase_start = time.time()
        self.motion_check_results = []
        self.publish_status(event='motion_check_started', robots=self.motion_check_names)
        self.get_logger().info(
            'Pre-episode motion check started. Rotating robots before starting first episode: '
            + ', '.join(self.motion_check_names)
        )

    def pose_yaw(self, msg: PoseStamped) -> float:
        q = msg.pose.orientation
        return yaw_from_quaternion(q.x, q.y, q.z, q.w)

    def finish_motion_check(self, passed: bool, reason: str = '') -> None:
        self.motion_check_active = False
        self.motion_check_phase = 'idle'
        self.send_zero_all_motion_check_robots()
        if passed:
            self.motion_check_done = True
            self.publish_status(event='motion_check_passed', results=self.motion_check_results)
            self.get_logger().info('Pre-episode motion check PASSED — starting episode.')
            if self.pending_goal_msg is not None:
                goal = self.pending_goal_msg
                self.pending_goal_msg = None
                self.start_episode(goal)
        else:
            if self.motion_check_warn_only_on_fail and self.pending_goal_msg is not None:
                self.motion_check_done = True
                self.publish_status(event='motion_check_warning', reason=reason, results=self.motion_check_results)
                self.get_logger().error(
                    f'Pre-episode motion check FAILED but warn-only mode is enabled — starting episode. '
                    f'reason={reason}'
                )
                goal = self.pending_goal_msg
                self.pending_goal_msg = None
                self.start_episode(goal)
                return
            self.pending_goal_msg = None
            self.publish_status(event='motion_check_failed', reason=reason, results=self.motion_check_results)
            self.get_logger().error(f'Pre-episode motion check FAILED — episode will not start. reason={reason}')

    def current_motion_check_command(self) -> tuple:
        if self.motion_check_attempt <= 0:
            return 0.0, self.motion_check_angular_vel, self.motion_check_duration
        return self.motion_check_retry_linear_vel, self.motion_check_retry_angular_vel, self.motion_check_retry_duration

    def on_motion_check_timer(self) -> None:
        if not self.motion_check_active:
            return
        now = time.time()
        if self.motion_check_index >= len(self.motion_check_names):
            self.finish_motion_check(True)
            return

        name = self.motion_check_names[self.motion_check_index]
        pose = self.robot_poses.get(name)

        if self.motion_check_phase == 'prepare':
            self.send_zero(name)
            if pose is None:
                if now - self.motion_check_phase_start > self.motion_check_pose_timeout:
                    self.finish_motion_check(False, f'no_mocap_pose_for_{name}')
                return
            cmd_subscribers = self.cmd_pubs[name].get_subscription_count()
            self.get_logger().info(f'Motion check {name}: /{name}/cmd_vel subscriber_count={cmd_subscribers}')
            if self.motion_check_require_cmd_subscriber and cmd_subscribers < 1:
                self.finish_motion_check(False, f'no_cmd_vel_subscriber_for_{name}')
                return
            self.motion_check_initial_yaw = self.pose_yaw(pose)
            self.motion_check_initial_x = float(pose.pose.position.x)
            self.motion_check_initial_y = float(pose.pose.position.y)
            self.motion_check_yaw_deltas = [0.0]
            self.motion_check_xy_deltas = [0.0]
            lin_cmd, ang_cmd, duration = self.current_motion_check_command()
            self.motion_check_phase = 'rotate'
            self.motion_check_phase_start = now
            self.get_logger().info(
                f'Motion check {name}: original_yaw={self.motion_check_initial_yaw:.3f} rad; '
                f'attempt={self.motion_check_attempt + 1}, '
                f'commanding v={lin_cmd:.2f} m/s, w={ang_cmd:.2f} rad/s for {duration:.1f}s '
                f'and allowing {self.motion_check_failure_grace:.1f}s grace before failure...'
            )
            return

        if self.motion_check_phase == 'rotate':
            lin_cmd, ang_cmd, duration = self.current_motion_check_command()
            self.send_cmd(name, lin_cmd, ang_cmd)
            elapsed = now - self.motion_check_phase_start
            pose = self.robot_poses.get(name)
            if pose is not None:
                self.motion_check_yaw_deltas.append(normalize_angle(self.pose_yaw(pose) - self.motion_check_initial_yaw))
                dx = float(pose.pose.position.x) - self.motion_check_initial_x
                dy = float(pose.pose.position.y) - self.motion_check_initial_y
                self.motion_check_xy_deltas.append(math.hypot(dx, dy))
            if elapsed < duration:
                return
            pose = self.robot_poses.get(name)
            if pose is None:
                self.finish_motion_check(False, f'lost_mocap_pose_for_{name}')
                return
            final_yaw = self.pose_yaw(pose)
            delta = abs(normalize_angle(final_yaw - self.motion_check_initial_yaw))
            yaw_span = max(self.motion_check_yaw_deltas) - min(self.motion_check_yaw_deltas) if self.motion_check_yaw_deltas else 0.0
            xy_delta = point_distance(
                (self.motion_check_initial_x, self.motion_check_initial_y),
                (pose.pose.position.x, pose.pose.position.y),
            )
            xy_span = max(self.motion_check_xy_deltas) if self.motion_check_xy_deltas else 0.0
            passed = (
                (delta >= self.motion_check_min_delta and yaw_span >= self.motion_check_min_delta)
                or xy_delta >= self.motion_check_min_xy_delta
                or xy_span >= self.motion_check_min_xy_delta
            )
            if not passed and elapsed < duration + self.motion_check_failure_grace:
                return
            self.send_zero(name)
            result = {
                'name': name,
                'attempt': int(self.motion_check_attempt + 1),
                'original_yaw': float(self.motion_check_initial_yaw),
                'rotated_yaw': float(final_yaw),
                'delta_yaw': float(delta),
                'yaw_span': float(yaw_span),
                'xy_delta': float(xy_delta),
                'xy_span': float(xy_span),
                'cmd_vel_subscribers': int(self.cmd_pubs[name].get_subscription_count()),
                'commanded_linear_vel': float(lin_cmd),
                'commanded_angular_vel': float(ang_cmd),
                'command_duration_sec': float(duration),
                'failure_grace_sec': float(self.motion_check_failure_grace),
                'observed_duration_sec': float(elapsed),
                'passed': bool(passed),
            }
            self.motion_check_results.append(result)
            status = 'PASS' if passed else 'FAIL'
            self.get_logger().info(
                f'Motion check {name}: original_yaw={self.motion_check_initial_yaw:.3f} rad, '
                f'rotated_yaw={final_yaw:.3f} rad, delta={delta:.3f} rad, '
                f'yaw_span={yaw_span:.3f} rad, xy_delta={xy_delta:.3f} m, '
                f'xy_span={xy_span:.3f} m -> {status}'
            )
            if not passed and self.motion_check_retry_on_fail and self.motion_check_attempt == 0:
                self.motion_check_attempt = 1
                self.motion_check_phase = 'prepare'
                self.motion_check_phase_start = now
                self.get_logger().warn(
                    f'Motion check {name}: no measurable motion on first attempt; retrying with '
                    f'v={self.motion_check_retry_linear_vel:.2f} m/s, '
                    f'w={self.motion_check_retry_angular_vel:.2f} rad/s.'
                )
                return
            self.motion_check_phase = 'settle'
            self.motion_check_phase_start = now
            return

        if self.motion_check_phase == 'settle':
            self.send_zero(name)
            if now - self.motion_check_phase_start < self.motion_check_settle:
                return
            if self.motion_check_results and not self.motion_check_results[-1]['passed']:
                self.finish_motion_check(False, f'{name}_did_not_rotate')
                return
            self.motion_check_index += 1
            self.motion_check_attempt = 0
            self.motion_check_phase = 'prepare'
            self.motion_check_phase_start = now

    def stop_srv_cb(self, request, response):
        self.end_episode('manual_stop')
        self.motion_check_active = False
        self.start_separation_active = False
        self.start_separation_goal_msg = None
        self.pending_goal_msg = None
        self.send_zero_all_motion_check_robots()
        response.success = True
        response.message = 'Episode stopped.'
        return response

    def reset_srv_cb(self, request, response):
        self.end_episode('reset')
        self.motion_check_active = False
        self.start_separation_active = False
        self.start_separation_goal_msg = None
        self.pending_goal_msg = None
        self.send_zero_all_motion_check_robots()
        response.success = True
        response.message = 'Episode reset. Reposition robots and click a new RViz goal.'
        return response

    def check_collision(self) -> bool:
        if self.agent_pose is None:
            return False
        x = self.agent_pose.pose.position.x
        y = self.agent_pose.pose.position.y
        for obs in self.obstacles.get('static', []) + self.obstacles.get('dynamic', []):
            d = point_distance((x, y), (obs['x'], obs['y']))
            if d <= (obs['radius'] + self.agent_radius + self.collision_margin):
                self.get_logger().error(
                    f"Collision detected with {obs.get('name', 'obstacle')}: "
                    f"distance={d:.3f}, threshold={obs['radius'] + self.agent_radius + self.collision_margin:.3f}"
                )
                return True
        for name in self.dynamic_names:
            pose = self.robot_poses.get(name)
            if pose is None:
                continue
            d = point_distance((x, y), (pose.pose.position.x, pose.pose.position.y))
            threshold = self.agent_radius + self.dynamic_collision_radius + self.collision_margin
            if d <= threshold:
                self.get_logger().error(
                    f"Collision detected with dynamic robot {name}: "
                    f"distance={d:.3f}, threshold={threshold:.3f}"
                )
                return True
        return False

    def clamp(self, value: float, lo: float, hi: float) -> float:
        return max(lo, min(hi, value))

    def dynamic_wall_avoidance(self, x: float, y: float, width: float, height: float) -> tuple:
        margin = max(self.dynamic_obstacle_wall_margin, self.dynamic_collision_radius + self.dynamic_obstacle_collision_margin)
        vx = 0.0
        vy = 0.0
        reasons = []
        if x < margin:
            vx += margin - x
            reasons.append('left_wall')
        elif x > width - margin:
            vx -= x - (width - margin)
            reasons.append('right_wall')
        if y < margin:
            vy += margin - y
            reasons.append('bottom_wall')
        elif y > height - margin:
            vy -= y - (height - margin)
            reasons.append('top_wall')
        return vx, vy, '+'.join(reasons)

    def dynamic_static_avoidance(self, name: str, x: float, y: float) -> tuple:
        vx = 0.0
        vy = 0.0
        reasons = []
        for obs in self.obstacles.get('static', []):
            ox = float(obs.get('x', 0.0))
            oy = float(obs.get('y', 0.0))
            radius = float(obs.get('radius', 0.0))
            threshold = radius + self.dynamic_collision_radius + self.dynamic_obstacle_collision_margin
            dx = x - ox
            dy = y - oy
            dist = math.hypot(dx, dy)
            if dist > threshold:
                continue
            if dist < 1e-3:
                angle = self.rng.uniform(-math.pi, math.pi)
                dx = math.cos(angle)
                dy = math.sin(angle)
                dist = 1.0
            strength = 1.0 + (threshold - dist) / max(threshold, 1e-6)
            vx += (dx / dist) * strength
            vy += (dy / dist) * strength
            reasons.append(str(obs.get('name', 'static')))

        for other_name, pose in self.robot_poses.items():
            if other_name == name or other_name not in self.motion_check_names:
                continue
            if other_name == self.agent_name:
                other_radius = self.agent_radius
            elif other_name in self.dynamic_names:
                other_radius = self.dynamic_collision_radius
            else:
                continue
            threshold = other_radius + self.dynamic_collision_radius + self.dynamic_obstacle_collision_margin
            ox = float(pose.pose.position.x)
            oy = float(pose.pose.position.y)
            dx = x - ox
            dy = y - oy
            dist = math.hypot(dx, dy)
            if dist > threshold:
                continue
            if dist < 1e-3:
                angle = self.rng.uniform(-math.pi, math.pi)
                dx = math.cos(angle)
                dy = math.sin(angle)
                dist = 1.0
            strength = 1.0 + (threshold - dist) / max(threshold, 1e-6)
            vx += (dx / dist) * strength
            vy += (dy / dist) * strength
            reasons.append(other_name)
        return vx, vy, '+'.join(reasons)

    def choose_dynamic_target(self, name: str, x: float, y: float, width: float, height: float, now: float) -> str:
        wall_vx, wall_vy, wall_reason = self.dynamic_wall_avoidance(x, y, width, height)
        obs_vx, obs_vy, obs_reason = self.dynamic_static_avoidance(name, x, y)
        vx = wall_vx + obs_vx
        vy = wall_vy + obs_vy
        reasons = [r for r in [wall_reason, obs_reason] if r]
        reason = 'avoid_' + '+'.join(reasons) if reasons else 'wander'

        needs_target = (
            name not in self.dynamic_target_yaws
            or now >= self.dynamic_target_until.get(name, 0.0)
            or reason.startswith('avoid_')
        )
        if not needs_target:
            return self.dynamic_target_reason.get(name, 'wander')

        if math.hypot(vx, vy) > 1e-6:
            target_yaw = math.atan2(vy, vx) + self.rng.uniform(-0.45, 0.45)
            duration = max(1.2, min(2.5, self.dynamic_obstacle_retarget_interval))
        else:
            center_yaw = math.atan2(height * 0.5 - y, width * 0.5 - x)
            target_yaw = center_yaw + self.rng.uniform(-1.4, 1.4)
            duration = self.dynamic_obstacle_retarget_interval

        self.dynamic_target_yaws[name] = normalize_angle(target_yaw)
        self.dynamic_target_until[name] = now + duration
        self.dynamic_target_reason[name] = reason
        return reason

    def command_dynamic_obstacles(self) -> None:
        if not self.move_dynamic_obstacles or not self.arena:
            return
        width = float(self.arena.get('width', 0.0))
        height = float(self.arena.get('height', 0.0))
        if width <= 0.0 or height <= 0.0:
            return
        now = time.time()
        for name in self.dynamic_names:
            pose = self.robot_poses.get(name)
            if pose is None:
                continue
            x = float(pose.pose.position.x)
            y = float(pose.pose.position.y)
            q = pose.pose.orientation
            yaw = yaw_from_quaternion(q.x, q.y, q.z, q.w)
            reason = self.choose_dynamic_target(name, x, y, width, height, now)
            target_yaw = self.dynamic_target_yaws.get(name, yaw)
            err = normalize_angle(target_yaw - yaw)
            angular = self.clamp(
                self.dynamic_obstacle_turn_gain * err,
                -self.dynamic_obstacle_angular_vel,
                self.dynamic_obstacle_angular_vel,
            )
            abs_err = abs(err)
            if abs_err > 1.65:
                linear = 0.0
            elif abs_err > self.dynamic_obstacle_align_tolerance:
                linear = self.dynamic_obstacle_linear_vel * 0.35
            else:
                linear = self.dynamic_obstacle_linear_vel
            self.send_cmd(name, linear, angular)

            last_debug = self.dynamic_last_debug.get(name, 0.0)
            if now - last_debug >= self.dynamic_obstacle_debug_period:
                self.dynamic_last_debug[name] = now
                self.get_logger().info(
                    f'Dynamic obstacle {name}: cmd_v={linear:.2f}, cmd_w={angular:.2f}, '
                    f'pose=({x:.2f},{y:.2f}), yaw={yaw:.2f}, target_yaw={target_yaw:.2f}, reason={reason}'
                )

    def check_goal(self) -> bool:
        if self.goal_msg is None or self.agent_pose is None:
            return False
        d = point_distance(
            (self.agent_pose.pose.position.x, self.agent_pose.pose.position.y),
            (self.goal_msg.pose.position.x, self.goal_msg.pose.position.y),
        )
        return d <= self.goal_radius

    def on_timer(self) -> None:
        if self.motion_check_active:
            self.on_motion_check_timer()
            return
        if self.start_separation_active:
            self.on_start_separation_timer()
            return
        if not self.active:
            return
        self.command_dynamic_obstacles()
        self.log_row()
        if self.check_collision():
            self.end_episode('collision')
            return
        if self.check_goal():
            self.end_episode('goal_reached')
            return
        if self.start_time is not None and (time.time() - self.start_time) > self.timeout_sec:
            self.end_episode('timeout')


def main(args=None):
    rclpy.init(args=args)
    node = EpisodeManager()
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
