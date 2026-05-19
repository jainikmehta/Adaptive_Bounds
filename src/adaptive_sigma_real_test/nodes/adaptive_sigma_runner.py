import csv
import inspect
import os
import time
from typing import Dict, List, Optional

import numpy as np
import rclpy
from geometry_msgs.msg import PoseStamped, Twist, TwistStamped
from std_msgs.msg import Bool, String
from rclpy.node import Node
from rclpy.qos import QoSProfile, QoSReliabilityPolicy, QoSDurabilityPolicy

from adaptive_sigma_real_test.common import clamp, safe_json_loads, safe_json_dumps, yaw_from_quaternion
from adaptive_sigma_real_test.external_stack import load_stack, resolve_external_path
from adaptive_sigma_real_test.real_world_models import RealDynamicObstacle, RealGoal, RealRobot, RealStaticObstacle


class AdaptiveSigmaRunner(Node):
    def __init__(self):
        super().__init__('adaptive_sigma_runner')

        self.declare_parameter('external_stack_path', 'src/adaptive_sigma_real_test/external/adaptive_sigma')
        self.declare_parameter('model_dir', 'src/adaptive_sigma_real_test/external/adaptive_sigma/models')
        self.declare_parameter('algo', 'sac')
        self.declare_parameter('pred_method', 'LSTM_ENSEMBLE')
        self.declare_parameter('agent_name', 'turtlebot24')
        self.declare_parameter('dynamic_obstacle_names', ['turtlebot25', 'turtlebot26'])
        self.declare_parameter('cmd_vel_topic', '/turtlebot24/cmd_vel')
        self.declare_parameter('control_rate_hz', 10.0)
        self.declare_parameter('agent_radius_m', 0.18)
        self.declare_parameter('nmpc_robot_radius_m', 0.18)
        self.declare_parameter('dynamic_radius_m', 0.18)
        self.declare_parameter('goal_radius_m', 0.20)
        self.declare_parameter('safe_d_m', 0.02)
        self.declare_parameter('nmpc_hard_collision_buffer_m', 0.005)
        self.declare_parameter('max_dynamic_obstacle_vel_mps', 0.25)
        self.declare_parameter('max_uncertainty_margin_m', 0.08)
        self.declare_parameter('predictor_output_divisor', 1.0)
        self.declare_parameter('nmpc_use_jit', True)
        self.declare_parameter('min_linear_vel_mps', 0.0)
        self.declare_parameter('max_linear_vel_mps', 0.22)
        self.declare_parameter('max_angular_vel_radps', 1.8)
        self.declare_parameter('sigma_lower', 0.1)
        self.declare_parameter('sigma_upper', 3.0)
        self.declare_parameter('sigma_source', 'lower_bound')
        self.declare_parameter('hold_zero_on_error', True)
        self.declare_parameter('use_stamped_cmd_vel', True)
        self.declare_parameter('planner_visibility_buffer_m', 0.05)
        self.declare_parameter('path_resolution_m', 0.05)
        self.declare_parameter('path_deviation_threshold_m', 0.25)
        self.declare_parameter('static_recovery_threshold_m', 0.35)
        self.declare_parameter('phantom_obstacle_threshold_m', 0.60)
        self.declare_parameter('nmpc_q_path', 15.0)
        self.declare_parameter('nmpc_q_terminal_path', 60.0)
        self.declare_parameter('nmpc_q_proximity_dynamic', 2.0)
        self.declare_parameter('nmpc_q_proximity_static', 1.0)
        self.declare_parameter('nmpc_dynamic_soft_clearance_m', 0.03)
        self.declare_parameter('nmpc_static_soft_clearance_m', 0.05)
        self.declare_parameter('nmpc_q_dynamic_soft_barrier', 800.0)
        self.declare_parameter('nmpc_q_static_soft_barrier', 2500.0)
        self.declare_parameter('nmpc_r_linear', 0.02)
        self.declare_parameter('nmpc_r_angular', 0.02)
        self.declare_parameter('nmpc_q_speed_target', 0.5)
        self.declare_parameter('nmpc_target_linear_vel_mps', 0.08)
        self.declare_parameter('command_governor_enabled', True)
        self.declare_parameter('command_governor_turn_gain', 0.9)
        self.declare_parameter('command_governor_reverse_turn_gain', 0.7)
        self.declare_parameter('command_governor_reverse_angular_limit_radps', 0.45)
        self.declare_parameter('command_governor_forward_angular_limit_radps', 0.85)
        self.declare_parameter('command_governor_large_heading_error_rad', 1.10)
        self.declare_parameter('command_governor_slow_heading_error_rad', 0.45)
        self.declare_parameter('command_governor_slow_linear_vel_mps', 0.06)
        self.declare_parameter('command_governor_progress_guard_enabled', True)
        self.declare_parameter('arena_guard_margin_m', 0.04)
        self.declare_parameter('arena_recovery_linear_vel_mps', 0.05)
        self.declare_parameter('diagnostics_log_enabled', True)
        self.declare_parameter('diagnostics_log_dir', 'logs')
        self.declare_parameter('command_debug_period_sec', 1.0)
        self.declare_parameter('max_control_pose_age_sec', 0.60)

        self.external_stack_path = resolve_external_path(str(self.get_parameter('external_stack_path').value))
        self.model_dir = resolve_external_path(str(self.get_parameter('model_dir').value))
        self.algo = str(self.get_parameter('algo').value).lower()
        self.pred_method = str(self.get_parameter('pred_method').value)
        self.agent_name = str(self.get_parameter('agent_name').value)
        self.dynamic_names = list(self.get_parameter('dynamic_obstacle_names').value)
        self.cmd_vel_topic = str(self.get_parameter('cmd_vel_topic').value)
        self.agent_radius = float(self.get_parameter('agent_radius_m').value)
        self.nmpc_robot_radius = float(self.get_parameter('nmpc_robot_radius_m').value)
        self.dynamic_radius = float(self.get_parameter('dynamic_radius_m').value)
        self.goal_radius = float(self.get_parameter('goal_radius_m').value)
        self.safe_d = float(self.get_parameter('safe_d_m').value)
        self.nmpc_hard_collision_buffer = float(self.get_parameter('nmpc_hard_collision_buffer_m').value)
        self.max_dynamic_obstacle_vel = float(self.get_parameter('max_dynamic_obstacle_vel_mps').value)
        self.max_uncertainty_margin = float(self.get_parameter('max_uncertainty_margin_m').value)
        self.predictor_output_divisor = float(self.get_parameter('predictor_output_divisor').value)
        self.nmpc_use_jit = bool(self.get_parameter('nmpc_use_jit').value)
        self.min_linear = float(self.get_parameter('min_linear_vel_mps').value)
        self.max_linear = float(self.get_parameter('max_linear_vel_mps').value)
        self.max_angular = float(self.get_parameter('max_angular_vel_radps').value)
        self.sigma_lower = float(self.get_parameter('sigma_lower').value)
        self.sigma_upper = float(self.get_parameter('sigma_upper').value)
        self.sigma_source = self._normalize_sigma_source(str(self.get_parameter('sigma_source').value))
        self.hold_zero_on_error = bool(self.get_parameter('hold_zero_on_error').value)
        self.use_stamped = bool(self.get_parameter('use_stamped_cmd_vel').value)
        self.planner_visibility_buffer = float(self.get_parameter('planner_visibility_buffer_m').value)
        self.path_resolution = float(self.get_parameter('path_resolution_m').value)
        self.path_deviation_threshold = float(self.get_parameter('path_deviation_threshold_m').value)
        self.static_recovery_threshold = float(self.get_parameter('static_recovery_threshold_m').value)
        self.phantom_obstacle_threshold = float(self.get_parameter('phantom_obstacle_threshold_m').value)
        self.nmpc_q_path = float(self.get_parameter('nmpc_q_path').value)
        self.nmpc_q_terminal_path = float(self.get_parameter('nmpc_q_terminal_path').value)
        self.nmpc_q_proximity_dynamic = float(self.get_parameter('nmpc_q_proximity_dynamic').value)
        self.nmpc_q_proximity_static = float(self.get_parameter('nmpc_q_proximity_static').value)
        self.nmpc_dynamic_soft_clearance = float(self.get_parameter('nmpc_dynamic_soft_clearance_m').value)
        self.nmpc_static_soft_clearance = float(self.get_parameter('nmpc_static_soft_clearance_m').value)
        self.nmpc_q_dynamic_soft_barrier = float(self.get_parameter('nmpc_q_dynamic_soft_barrier').value)
        self.nmpc_q_static_soft_barrier = float(self.get_parameter('nmpc_q_static_soft_barrier').value)
        self.nmpc_r_linear = float(self.get_parameter('nmpc_r_linear').value)
        self.nmpc_r_angular = float(self.get_parameter('nmpc_r_angular').value)
        self.nmpc_q_speed_target = float(self.get_parameter('nmpc_q_speed_target').value)
        self.nmpc_target_linear_vel = float(self.get_parameter('nmpc_target_linear_vel_mps').value)
        self.command_governor_enabled = bool(self.get_parameter('command_governor_enabled').value)
        self.command_governor_turn_gain = float(self.get_parameter('command_governor_turn_gain').value)
        self.command_governor_reverse_turn_gain = float(self.get_parameter('command_governor_reverse_turn_gain').value)
        self.command_governor_reverse_angular_limit = float(self.get_parameter('command_governor_reverse_angular_limit_radps').value)
        self.command_governor_forward_angular_limit = float(self.get_parameter('command_governor_forward_angular_limit_radps').value)
        self.command_governor_large_heading_error = float(self.get_parameter('command_governor_large_heading_error_rad').value)
        self.command_governor_slow_heading_error = float(self.get_parameter('command_governor_slow_heading_error_rad').value)
        self.command_governor_slow_linear = float(self.get_parameter('command_governor_slow_linear_vel_mps').value)
        self.command_governor_progress_guard_enabled = bool(self.get_parameter('command_governor_progress_guard_enabled').value)
        self.arena_guard_margin = float(self.get_parameter('arena_guard_margin_m').value)
        self.arena_recovery_linear = float(self.get_parameter('arena_recovery_linear_vel_mps').value)
        self.diagnostics_log_enabled = bool(self.get_parameter('diagnostics_log_enabled').value)
        self.diagnostics_log_dir = str(self.get_parameter('diagnostics_log_dir').value)
        self.command_debug_period = float(self.get_parameter('command_debug_period_sec').value)
        self.max_control_pose_age = float(self.get_parameter('max_control_pose_age_sec').value)

        self.stack = load_stack(self.external_stack_path)
        self.const = self.stack.constants
        self.env_utils = self.stack.utils_setup
        self.utils_nmpc = self.stack.utils_nmpc
        self.utils_predictors = self.stack.utils_predictors
        self.utils_rl = self.stack.utils_RL_agent
        self._real_constant_signature = None

        self.predictor = self._build_predictor()
        self.agent = None
        self.agent_loaded = False
        self._load_agent_lazy = True

        self.arena = {}
        self.agent_pose: Optional[PoseStamped] = None
        self.agent_twist: Optional[TwistStamped] = None
        self.dynamic_poses: Dict[str, PoseStamped] = {}
        self.dynamic_twists: Dict[str, TwistStamped] = {}
        self.goal_msg: Optional[PoseStamped] = None
        self.active = False
        self.static_obs_json = {}
        self.dynamic_obs_json = {}
        self.obs_memory: Dict[str, RealDynamicObstacle] = {}
        self.prev_all_sigmas = np.array([], dtype=np.float32)
        self.prev_h_dyn_values: List[float] = []
        self.last_successful_solve = None
        self._nmpc_warm_signature = None
        self.diag_file = None
        self.diag_writer = None
        self.diag_path = None
        self.last_diag_time = None
        self.last_diag_robot_state = None
        self.last_diag_goal_distance = None
        self.last_static_signature = None
        self.path = None
        self.planner = None
        self.status = {'ready': False, 'reason': 'waiting_for_data'}
        self.prev_stop_sent = False

        qos = QoSProfile(
            reliability=QoSReliabilityPolicy.BEST_EFFORT,
            durability=QoSDurabilityPolicy.VOLATILE,
            depth=10
        )
        sensor_qos = QoSProfile(
            reliability=QoSReliabilityPolicy.BEST_EFFORT,
            durability=QoSDurabilityPolicy.VOLATILE,
            depth=1
        )
        if self.use_stamped:
            self.cmd_pub = self.create_publisher(TwistStamped, self.cmd_vel_topic, qos)
        else:
            self.cmd_pub = self.create_publisher(Twist, self.cmd_vel_topic, qos)
        self.status_pub = self.create_publisher(String, '/runner/status', 10)
        self.debug_pub = self.create_publisher(String, '/runner/debug', 10)
        self.command_diag_pub = self.create_publisher(String, '/runner/command_diagnostics', 10)
        self.viz_pub = self.create_publisher(String, '/runner/viz_data', 10)

        self.create_subscription(String, '/arena/info', self.arena_cb, sensor_qos)
        self.create_subscription(PoseStamped, f'/arena/robot_pose/{self.agent_name}', self.agent_pose_cb, sensor_qos)
        self.create_subscription(TwistStamped, f'/arena/robot_twist/{self.agent_name}', self.agent_twist_cb, sensor_qos)
        self.dynamic_pose_subs = []
        self.dynamic_twist_subs = []
        for name in self.dynamic_names:
            self.dynamic_pose_subs.append(
                self.create_subscription(PoseStamped, f'/arena/robot_pose/{name}', lambda msg, n=name: self.dynamic_pose_cb(n, msg), sensor_qos)
            )
            self.dynamic_twist_subs.append(
                self.create_subscription(TwistStamped, f'/arena/robot_twist/{name}', lambda msg, n=name: self.dynamic_twist_cb(n, msg), sensor_qos)
            )
        self.create_subscription(String, '/arena/static_obstacles', self.static_obs_cb, sensor_qos)
        self.create_subscription(String, '/arena/dynamic_obstacles', self.dynamic_obs_cb, sensor_qos)
        self.create_subscription(PoseStamped, '/episode/goal', self.goal_cb, 10)
        self.create_subscription(Bool, '/episode/active', self.active_cb, 10)

        rate = float(self.get_parameter('control_rate_hz').value)
        self.timer = self.create_timer(1.0 / max(rate, 1.0), self.on_timer)
        self.get_logger().info(
            f'adaptive_sigma_runner started (stamped_cmd_vel={self.use_stamped}).'
        )
        self._first_active_logged = False

    def _build_predictor(self):
        try:
            sig = inspect.signature(self.utils_predictors.get_predictor_module)
            if len(sig.parameters) == 0:
                self.const.PREDICTION_METHOD = self.pred_method
                return self.utils_predictors.get_predictor_module()
            return self.utils_predictors.get_predictor_module(self.pred_method)
        except Exception as exc:
            raise RuntimeError(f'Failed to build predictor: {exc}')

    def _configure_constants_from_real_world(self) -> None:
        if not self.arena:
            return
        signature = (
            float(self.arena.get('width', self.const.X_LIM)),
            float(self.arena.get('height', self.const.Y_LIM)),
            float(self.agent_radius),
            float(self.nmpc_robot_radius),
            float(self.dynamic_radius),
            float(self.goal_radius),
            float(self.safe_d),
            float(self.nmpc_hard_collision_buffer),
            float(self.max_dynamic_obstacle_vel),
            float(self.max_uncertainty_margin),
            float(self.predictor_output_divisor),
            bool(self.nmpc_use_jit),
            float(self.min_linear),
            float(self.max_linear),
            float(self.max_angular),
            float(self.sigma_lower),
            float(self.sigma_upper),
            str(self.sigma_source),
            float(self.planner_visibility_buffer),
            float(self.path_resolution),
            float(self.path_deviation_threshold),
            float(self.static_recovery_threshold),
            float(self.phantom_obstacle_threshold),
            float(self.nmpc_q_path),
            float(self.nmpc_q_terminal_path),
            float(self.nmpc_q_proximity_dynamic),
            float(self.nmpc_q_proximity_static),
            float(self.nmpc_dynamic_soft_clearance),
            float(self.nmpc_static_soft_clearance),
            float(self.nmpc_q_dynamic_soft_barrier),
            float(self.nmpc_q_static_soft_barrier),
            float(self.nmpc_r_linear),
            float(self.nmpc_r_angular),
            float(self.nmpc_q_speed_target),
            float(self.nmpc_target_linear_vel),
            bool(self.command_governor_enabled),
            float(self.command_governor_turn_gain),
            float(self.command_governor_reverse_turn_gain),
            float(self.command_governor_reverse_angular_limit),
            float(self.command_governor_forward_angular_limit),
            float(self.command_governor_large_heading_error),
            float(self.command_governor_slow_heading_error),
            float(self.command_governor_slow_linear),
            bool(self.command_governor_progress_guard_enabled),
            float(self.arena_guard_margin),
            float(self.arena_recovery_linear),
            len(self.dynamic_names),
        )
        self.const.X_LIM = float(self.arena.get('width', self.const.X_LIM))
        self.const.Y_LIM = float(self.arena.get('height', self.const.Y_LIM))
        self.const.ROBOT_RADIUS = self.nmpc_robot_radius
        self.const.D_OBS_R = self.dynamic_radius
        self.const.GOAL_RADIUS = self.goal_radius
        self.const.D_SAFE = self.safe_d
        self.const.HARD_COLLISION_BUFFER = self.nmpc_hard_collision_buffer
        self.const.MAX_D_OBS_VEL = self.max_dynamic_obstacle_vel
        self.const.MIN_D_OBS_VEL = 0.0
        self.const.MAX_UNCERTAINTY_MARGIN = self.max_uncertainty_margin
        self.const.PREDICTOR_OUTPUT_DIVISOR = self.predictor_output_divisor
        self.const.NMPC_USE_JIT = self.nmpc_use_jit
        self.const.MAX_LINEAR_VEL = self.max_linear
        self.const.MIN_LINEAR_VEL = self.min_linear
        self.const.MAX_ANGULAR_VEL = self.max_angular
        self.const.SIGMA_BOUND_LOWER = self.sigma_lower
        self.const.SIGMA_BOUND_UPPER = self.sigma_upper
        self.const.VISIBILITY_BUF = self.planner_visibility_buffer
        self.const.PATH_RESOLUTION = self.path_resolution
        self.const.PATH_DEVIATION_THRESHOLD = self.path_deviation_threshold
        self.const.STATIC_RECOVERY_THRESHOLD = self.static_recovery_threshold
        self.const.PHANTOM_OBSTACLE_THRESHOLD = self.phantom_obstacle_threshold
        self.const.Q_path = np.diag([self.nmpc_q_path, self.nmpc_q_path])
        self.const.Q_TERMINAL_PATH = self.nmpc_q_terminal_path
        self.const.Q_PROXIMITY = self.nmpc_q_proximity_dynamic
        self.const.Q_PROXIMITY_STATIC = self.nmpc_q_proximity_static
        self.const.DYNAMIC_SOFT_CLEARANCE = self.nmpc_dynamic_soft_clearance
        self.const.STATIC_SOFT_CLEARANCE = self.nmpc_static_soft_clearance
        self.const.Q_DYNAMIC_SOFT_BARRIER = self.nmpc_q_dynamic_soft_barrier
        self.const.Q_STATIC_SOFT_BARRIER = self.nmpc_q_static_soft_barrier
        self.const.R = np.diag([self.nmpc_r_linear, self.nmpc_r_angular])
        self.const.Q_SPEED_TARGET = self.nmpc_q_speed_target
        self.const.V_TARGET = self.nmpc_target_linear_vel
        self.const.K = len(self.dynamic_names)
        self.const.K_CLOSEST = min(int(getattr(self.const, 'K_CLOSEST', len(self.dynamic_names))), len(self.dynamic_names))
        if signature != self._real_constant_signature:
            self._reset_nmpc_solver_cache()
            self._real_constant_signature = signature

    def _reset_nmpc_solver_cache(self) -> None:
        solver = getattr(self.utils_nmpc, '_solver_instance', None)
        if solver is None:
            return
        solver._solver = None
        solver._n_static = -1
        solver._n_dynamic = -1
        solver._prev_lam_g = None
        solver._prev_lam_x = None

    def _normalize_sigma_source(self, value: str) -> str:
        value = str(value).strip().lower()
        if value in ('lower', 'lower_bound', 'min', 'minimum'):
            return 'lower_bound'
        if value == 'rl':
            return 'rl'
        self.get_logger().warn(f"Unknown sigma_source='{value}', falling back to lower_bound")
        return 'lower_bound'

    def _using_rl_sigma(self) -> bool:
        return self.sigma_source == 'rl'

    def _build_agent(self):
        dyn_feat_dim = self.const.DYN_OBS_BASE_FEAT_DIM + 3 * len(self.const.PRED_WAYPOINT_INDICES) + 1
        state_dim = 8 + (self.const.L * 4) + dyn_feat_dim + 2
        action_dim = 1
        if self.algo == 'sac':
            agent = self.utils_rl.SACAgent(state_dim, action_dim, max_action=1.0)
        elif self.algo == 'ppo':
            agent = self.utils_rl.PPOAgent(action_dim=action_dim, state_dim=state_dim, lr_actor=self.const.PPO_LR, gamma=self.const.PPO_GAMMA, K_epochs=self.const.PPO_K_EPOCHS, eps_clip=self.const.PPO_EPS_CLIP)
        elif self.algo == 'ddpg':
            agent = self.utils_rl.DDPGAgent(state_dim, action_dim, max_action=1.0)
        else:
            raise RuntimeError(f'Unsupported algo: {self.algo}')
        agent.load(self.model_dir)
        return agent

    def _ensure_agent_loaded(self):
        if not self._using_rl_sigma():
            self._configure_constants_from_real_world()
            return
        if self.agent_loaded:
            return
        self._configure_constants_from_real_world()
        self.agent = self._build_agent()
        self.agent_loaded = True
        self.status = {'ready': True, 'reason': 'agent_loaded'}
        self.get_logger().info(f'Loaded {self.algo.upper()} agent from {os.path.abspath(self.model_dir)}')

    def arena_cb(self, msg: String) -> None:
        self.arena = safe_json_loads(msg.data)
        self._configure_constants_from_real_world()

    def agent_pose_cb(self, msg: PoseStamped) -> None:
        self.agent_pose = msg

    def agent_twist_cb(self, msg: TwistStamped) -> None:
        self.agent_twist = msg

    def dynamic_pose_cb(self, name: str, msg: PoseStamped) -> None:
        self.dynamic_poses[name] = msg

    def dynamic_twist_cb(self, name: str, msg: TwistStamped) -> None:
        self.dynamic_twists[name] = msg

    def static_obs_cb(self, msg: String) -> None:
        self.static_obs_json = safe_json_loads(msg.data)

    def dynamic_obs_cb(self, msg: String) -> None:
        self.dynamic_obs_json = safe_json_loads(msg.data)

    def goal_cb(self, msg: PoseStamped) -> None:
        self.goal_msg = msg
        self.path = None
        self.planner = None
        self.last_successful_solve = None
        self._nmpc_warm_signature = None
        self.prev_h_dyn_values = []
        solver = getattr(self.utils_nmpc, '_solver_instance', None)
        if solver is not None:
            solver._prev_lam_g = None
            solver._prev_lam_x = None

    def active_cb(self, msg: Bool) -> None:
        was_active = self.active
        self.active = bool(msg.data)
        if self.active and not was_active:
            self.get_logger().info('Episode activated — control loop will start.')
            self._first_active_logged = False
            self._open_diagnostics_log()
        if not self.active:
            if was_active:
                self.get_logger().info('Episode deactivated.')
                self._close_diagnostics_log()
            self.path = None
            self.planner = None
            self.last_successful_solve = None
            self._nmpc_warm_signature = None

    def _publish_zero(self):
        if self.use_stamped:
            msg = TwistStamped()
            msg.header.stamp = self.get_clock().now().to_msg()
            self.cmd_pub.publish(msg)
        else:
            twist = Twist()
            self.cmd_pub.publish(twist)

    def _open_diagnostics_log(self) -> None:
        self.last_diag_time = None
        self.last_diag_robot_state = None
        self.last_diag_goal_distance = None
        self.last_static_signature = None
        if not self.diagnostics_log_enabled:
            return
        os.makedirs(self.diagnostics_log_dir, exist_ok=True)
        stamp = time.strftime('%Y%m%d_%H%M%S')
        self.diag_path = os.path.join(self.diagnostics_log_dir, f'runner_command_diag_{stamp}.csv')
        self.diag_file = open(self.diag_path, 'w', newline='')
        fieldnames = [
            'wall_time', 'ros_time', 'dt_control_s', 'pose_age_s',
            'x', 'y', 'yaw', 'goal_x', 'goal_y', 'goal_distance_m', 'goal_progress_m',
            'raw_v', 'raw_w', 'cmd_v', 'cmd_w', 'governor',
            'measured_step_m', 'expected_step_m', 'tracking_ratio',
            'success', 'ipopt_status', 'predict_ms', 'solve_ms', 'loop_ms',
            'n_static_total', 'n_static_interior', 'n_dynamic',
            'static_signature_changed', 'solver_signature', 'solver_build_count',
            'solver_last_build_ms', 'solver_last_build_used_jit',
            'min_dyn_clearance_m', 'min_dyn_soft_clearance_m', 'min_stat_clearance_m',
            'ref_end_x', 'ref_end_y',
        ]
        self.diag_writer = csv.DictWriter(self.diag_file, fieldnames=fieldnames)
        self.diag_writer.writeheader()
        self.diag_file.flush()
        self.get_logger().info(f'Runner command diagnostics CSV: {self.diag_path}')

    def _close_diagnostics_log(self) -> None:
        if self.diag_file is not None:
            self.diag_file.flush()
            self.diag_file.close()
        self.diag_file = None
        self.diag_writer = None

    def _pose_age_sec(self) -> float:
        if self.agent_pose is None:
            return float('nan')
        stamp = self.agent_pose.header.stamp
        stamp_sec = float(stamp.sec) + float(stamp.nanosec) * 1e-9
        now_sec = self.get_clock().now().nanoseconds * 1e-9
        if stamp_sec <= 0.0:
            return float('nan')
        return max(0.0, now_sec - stamp_sec)

    def _publish_command_diagnostics(
        self,
        robot,
        goal,
        raw_v: float,
        raw_w: float,
        cmd_v: float,
        cmd_w: float,
        governor_mode: str,
        success: bool,
        ipopt_status: str,
        predict_time_ms: float,
        nmpc_solve_time_ms: float,
        loop_time_ms: float,
        static_obstacles,
        dynamic_obstacles,
        clearance_diag: dict,
        x_ref,
    ) -> None:
        now_wall = time.time()
        now_ros = self.get_clock().now().nanoseconds * 1e-9
        dt_control = None if self.last_diag_time is None else max(now_wall - self.last_diag_time, 1e-6)
        measured_step = None
        expected_step = None
        tracking_ratio = None
        if self.last_diag_robot_state is not None:
            measured_step = float(np.hypot(robot.state[0] - self.last_diag_robot_state[0], robot.state[1] - self.last_diag_robot_state[1]))
        if dt_control is not None:
            expected_step = abs(float(cmd_v)) * dt_control
            if expected_step > 1e-4 and measured_step is not None:
                tracking_ratio = measured_step / expected_step
        goal_distance = float(np.linalg.norm(goal.state - robot.state[:2]))
        goal_progress = None if self.last_diag_goal_distance is None else self.last_diag_goal_distance - goal_distance

        interior_static = [obs for obs in static_obstacles if not getattr(obs, 'is_wall', False)]
        static_signature = tuple((round(float(obs.center[0]), 3), round(float(obs.center[1]), 3), round(float(obs.radius), 3)) for obs in interior_static)
        static_signature_changed = self.last_static_signature is not None and static_signature != self.last_static_signature
        solver = getattr(self.utils_nmpc, '_solver_instance', None)
        solver_signature = getattr(solver, '_last_build_signature', None)
        solver_signature_str = str(tuple(solver_signature)) if solver_signature is not None else ''
        diag = {
            'wall_time': float(now_wall),
            'ros_time': float(now_ros),
            'dt_control_s': None if dt_control is None else float(dt_control),
            'pose_age_s': float(self._pose_age_sec()),
            'x': float(robot.state[0]),
            'y': float(robot.state[1]),
            'yaw': float(robot.state[2]),
            'goal_x': float(goal.state[0]),
            'goal_y': float(goal.state[1]),
            'goal_distance_m': goal_distance,
            'goal_progress_m': None if goal_progress is None else float(goal_progress),
            'raw_v': float(raw_v),
            'raw_w': float(raw_w),
            'cmd_v': float(cmd_v),
            'cmd_w': float(cmd_w),
            'governor': str(governor_mode),
            'measured_step_m': None if measured_step is None else float(measured_step),
            'expected_step_m': None if expected_step is None else float(expected_step),
            'tracking_ratio': None if tracking_ratio is None else float(tracking_ratio),
            'success': bool(success),
            'ipopt_status': str(ipopt_status),
            'predict_ms': float(predict_time_ms),
            'solve_ms': float(nmpc_solve_time_ms),
            'loop_ms': float(loop_time_ms),
            'n_static_total': int(len(static_obstacles)),
            'n_static_interior': int(len(interior_static)),
            'n_dynamic': int(len(dynamic_obstacles)),
            'static_signature_changed': bool(static_signature_changed),
            'solver_signature': solver_signature_str,
            'solver_build_count': int(getattr(solver, '_build_count', 0)) if solver is not None else 0,
            'solver_last_build_ms': float(getattr(solver, '_last_build_ms', 0.0)) if solver is not None else 0.0,
            'solver_last_build_used_jit': bool(getattr(solver, '_last_build_used_jit', False)) if solver is not None else False,
            'min_dyn_clearance_m': clearance_diag.get('min_dyn_clearance_m'),
            'min_dyn_soft_clearance_m': clearance_diag.get('min_dyn_soft_clearance_m'),
            'min_stat_clearance_m': clearance_diag.get('min_stat_clearance_m'),
            'ref_end_x': float(x_ref[0, -1]) if x_ref is not None else None,
            'ref_end_y': float(x_ref[1, -1]) if x_ref is not None else None,
        }
        self.command_diag_pub.publish(String(data=safe_json_dumps(diag)))
        if self.diag_writer is not None:
            self.diag_writer.writerow(diag)
            if self.diag_file is not None:
                self.diag_file.flush()

        self.get_logger().info(
            "CTRL diag: "
            f"dt={diag['dt_control_s']}, pose_age={diag['pose_age_s']:.3f}s, "
            f"cmd=({cmd_v:.2f},{cmd_w:.2f}), raw=({raw_v:.2f},{raw_w:.2f}), "
            f"step={diag['measured_step_m']} exp={diag['expected_step_m']}, "
            f"goal_dist={goal_distance:.2f}, progress={diag['goal_progress_m']}, "
            f"stat={diag['n_static_interior']}, dyn={diag['n_dynamic']}, "
            f"solver_sig={solver_signature_str}, build_count={diag['solver_build_count']}, "
            f"build_ms={diag['solver_last_build_ms']:.1f}, solve_ms={nmpc_solve_time_ms:.1f}",
            throttle_duration_sec=max(self.command_debug_period, 0.1),
        )
        if static_signature_changed:
            self.get_logger().warn(
                f'Static obstacle signature changed during episode: count={len(interior_static)}',
                throttle_duration_sec=1.0,
            )

        self.last_diag_time = now_wall
        self.last_diag_robot_state = robot.state.copy()
        self.last_diag_goal_distance = goal_distance
        self.last_static_signature = static_signature

    def _build_real_static_obstacles(self) -> List[RealStaticObstacle]:
        obstacles = []
        for item in self.static_obs_json.get('static', []):
            obstacles.append(
                RealStaticObstacle(
                    item['x'], item['y'], item.get('width', 2.0 * item['radius']), item.get('height', 2.0 * item['radius']), item['radius'], False
                )
            )
        if self.arena:
            walls = self.env_utils.create_wall_obstacles(self.const.X_LIM, self.const.Y_LIM)
            obstacles.extend(walls)
        return obstacles

    def _build_real_dynamic_obstacles(self, static_obstacles: List[RealStaticObstacle]) -> List[RealDynamicObstacle]:
        dyn_list = []
        dyn_payload = self.dynamic_obs_json.get('dynamic', [])
        dyn_by_name = {d['name']: d for d in dyn_payload}
        for name in self.dynamic_names:
            item = dyn_by_name.get(name)
            if item is not None:
                x = float(item['x']); y = float(item['y'])
                vx = float(item.get('vx', 0.0)); vy = float(item.get('vy', 0.0))
                yaw = float(item.get('yaw', np.arctan2(vy, vx) if abs(vx) + abs(vy) > 1e-6 else 0.0))
                radius = float(item.get('radius', self.dynamic_radius))
                source = 'obstacle_manager'
            else:
                pose = self.dynamic_poses.get(name)
                if pose is None:
                    continue
                x = float(pose.pose.position.x)
                y = float(pose.pose.position.y)
                yaw = yaw_from_quaternion(
                    pose.pose.orientation.x,
                    pose.pose.orientation.y,
                    pose.pose.orientation.z,
                    pose.pose.orientation.w,
                )
                twist = self.dynamic_twists.get(name)
                vx = float(twist.twist.linear.x) if twist is not None else 0.0
                vy = float(twist.twist.linear.y) if twist is not None else 0.0
                radius = float(self.dynamic_radius)
                source = 'robot_pose_fallback'
            obs = self.obs_memory.get(name)
            if obs is None:
                obs = RealDynamicObstacle(x, y, yaw, np.hypot(vx, vy), radius, self.predictor, self.const)
                self.obs_memory[name] = obs
            obs.radius = radius
            obs.update_from_measurement(x, y, yaw, vx, vy)
            obs.source = source
            dyn_list.append(obs)
        for obs in dyn_list:
            obs.refresh_history(self.env_utils, static_obstacles, self.const.X_LIM, self.const.Y_LIM, dyn_list)
        return dyn_list

    def _build_robot_and_goal(self):
        if self.agent_pose is None or self.goal_msg is None:
            return None, None
        if self.agent_twist is not None:
            vx = self.agent_twist.twist.linear.x
            vy = self.agent_twist.twist.linear.y
            speed = float(np.hypot(vx, vy))
        else:
            speed = 0.0
        q = self.agent_pose.pose.orientation
        yaw = float(np.arctan2(2.0 * q.w * q.z, 1.0 - 2.0 * q.z * q.z))
        robot = RealRobot(self.agent_pose.pose.position.x, self.agent_pose.pose.position.y, yaw, self.nmpc_robot_radius, speed)
        goal = RealGoal(self.goal_msg.pose.position.x, self.goal_msg.pose.position.y, self.goal_radius)
        return robot, goal

    def _plan_if_needed(self, robot, goal, static_obstacles, dynamic_obstacles):
        if self.planner is None:
            self.planner = self.env_utils.get_planner(robot, goal, static_obstacles, dynamic_obstacles)
            self.path = self.planner.plan()
            if self.path is None:
                dist_to_goal = np.linalg.norm(goal.state - robot.state[:2])
                num_points = max(2, int(dist_to_goal / self.const.PATH_RESOLUTION))
                x_pts = np.linspace(robot.state[0], goal.state[0], num_points)
                y_pts = np.linspace(robot.state[1], goal.state[1], num_points)
                self.path = np.column_stack((x_pts, y_pts))
            return
        if self.path is not None:
            dist_p = np.min(np.linalg.norm(self.path - robot.state[:2], axis=1))
            if dist_p > self.const.PATH_DEVIATION_THRESHOLD:
                self.planner.start = robot.state[:2]
                new_path = self.planner.plan()
                if new_path is not None:
                    self.path = new_path

    def _call_nmpc(self, robot, dynamic_obstacles, static_obstacles):
        x_ref = self.env_utils.generate_reference_path(robot.state, self.path)
        result = self.utils_nmpc.nmpc_solver(robot.state, x_ref, dynamic_obstacles, static_obstacles, initial_guess=self.last_successful_solve)
        if len(result) == 8:
            u_opt, x_pred, hd, hs, warm, cost, success, ipopt_status = result
        elif len(result) == 7:
            u_opt, x_pred, hd, hs, warm, cost, success = result
            ipopt_status = 'unknown'
        else:
            raise RuntimeError(f'Unexpected nmpc_solver return length: {len(result)}')
        return u_opt, x_pred, hd, hs, warm, cost, success, ipopt_status, x_ref

    def _warm_nmpc_solver_if_ready(self, debug: dict) -> bool:
        if not self.arena or self.agent_pose is None or self.goal_msg is None:
            return False
        if not self.static_obs_json.get('static') and not self.dynamic_obs_json.get('dynamic'):
            return False
        self._ensure_agent_loaded()
        static_obstacles = self._build_real_static_obstacles()
        dynamic_obstacles = self._build_real_dynamic_obstacles(static_obstacles)
        interior_static = [obs for obs in static_obstacles if not getattr(obs, 'is_wall', False)]
        signature = (len(interior_static), len(dynamic_obstacles))
        if self._nmpc_warm_signature == signature:
            return False
        solver = getattr(self.utils_nmpc, '_solver_instance', None)
        if solver is None:
            return False
        warm_start = time.perf_counter()
        solver._build(signature[0], signature[1])
        solver._prev_lam_g = None
        solver._prev_lam_x = None
        self._nmpc_warm_signature = signature
        warm_ms = (time.perf_counter() - warm_start) * 1000.0
        debug['nmpc_warmed'] = True
        debug['nmpc_warm_signature'] = list(signature)
        debug['nmpc_warm_ms'] = float(warm_ms)
        self.get_logger().info(
            f'NMPC solver warmed before episode: static={signature[0]}, dynamic={signature[1]}, build_ms={warm_ms:.1f}'
        )
        return True

    def _compute_nmpc_clearances(self, x_pred, dynamic_obstacles, static_obstacles) -> dict:
        result = {
            'min_dyn_clearance_m': None,
            'min_dyn_soft_clearance_m': None,
            'min_stat_clearance_m': None,
            'dynamic_hard_distances_m': [],
            'static_hard_distances_m': [],
        }
        if x_pred is None:
            return result

        n_steps = min(int(getattr(self.const, 'N', 0)), max(0, x_pred.shape[1] - 1))
        min_dyn = float('inf')
        min_dyn_soft = float('inf')
        for obs in dynamic_obstacles:
            hard_dist = float(self.const.ROBOT_RADIUS + obs.radius + getattr(self.const, 'HARD_COLLISION_BUFFER', 0.0))
            result['dynamic_hard_distances_m'].append(hard_dist)
            for k in range(1, n_steps + 1):
                if k >= obs.predicted_path.shape[1]:
                    continue
                rx, ry = float(x_pred[0, k]), float(x_pred[1, k])
                ox, oy = float(obs.predicted_path[0, k]), float(obs.predicted_path[1, k])
                dist = float(np.hypot(rx - ox, ry - oy))
                min_dyn = min(min_dyn, dist - hard_dist)
                if k < len(obs.predicted_cov) and k < len(obs.sigma_bounds):
                    cov_trace = max(float(np.trace(obs.predicted_cov[k])), 0.0)
                    sigma = float(obs.sigma_bounds[k])
                    uncertainty_margin = min(
                        max(sigma * np.sqrt(cov_trace + 1e-6), 0.0),
                        float(getattr(self.const, 'MAX_UNCERTAINTY_MARGIN', 0.08)),
                    )
                else:
                    uncertainty_margin = 0.0
                min_dyn_soft = min(
                    min_dyn_soft,
                    dist
                    - hard_dist
                    - float(getattr(self.const, 'D_SAFE', 0.0))
                    - float(getattr(self.const, 'DYNAMIC_SOFT_CLEARANCE', 0.0))
                    - uncertainty_margin,
                )

        min_stat = float('inf')
        for obs in static_obstacles:
            if getattr(obs, 'is_wall', False):
                continue
            hard_dist = float(self.const.ROBOT_RADIUS + obs.radius + getattr(self.const, 'HARD_COLLISION_BUFFER', 0.0))
            result['static_hard_distances_m'].append(hard_dist)
            for k in range(1, n_steps + 1):
                rx, ry = float(x_pred[0, k]), float(x_pred[1, k])
                dist = float(np.hypot(rx - obs.center[0], ry - obs.center[1]))
                min_stat = min(min_stat, dist - hard_dist)

        if min_dyn < float('inf'):
            result['min_dyn_clearance_m'] = float(min_dyn)
        if min_dyn_soft < float('inf'):
            result['min_dyn_soft_clearance_m'] = float(min_dyn_soft)
        if min_stat < float('inf'):
            result['min_stat_clearance_m'] = float(min_stat)
        return result

    def _apply_progress_guard(self, v_cmd: float, w_cmd: float, mode: str, heading_error: float) -> tuple:
        if not self.command_governor_progress_guard_enabled or abs(v_cmd) < 1e-4:
            return float(v_cmd), float(w_cmd), mode
        progress_velocity = float(v_cmd * np.cos(heading_error))
        if progress_velocity >= -0.01:
            return float(v_cmd), float(w_cmd), mode
        guarded_w = float(clamp(
            self.command_governor_turn_gain * heading_error,
            -self.max_angular,
            self.max_angular,
        ))
        return 0.0, guarded_w, 'progress_guard_turn'

    def _arena_recovery_cmd(self, robot, force: bool = False, mode_prefix: str = 'arena_recovery') -> Optional[tuple]:
        if not self.arena:
            return None
        x_lim = float(self.const.X_LIM)
        y_lim = float(self.const.Y_LIM)
        if x_lim <= 0.0 or y_lim <= 0.0:
            return None

        margin = max(0.0, float(self.const.ROBOT_RADIUS + self.const.D_SAFE + self.arena_guard_margin))
        x, y, yaw = float(robot.state[0]), float(robot.state[1]), float(robot.state[2])
        inside_x0 = margin
        inside_y0 = margin
        inside_x1 = max(inside_x0, x_lim - margin)
        inside_y1 = max(inside_y0, y_lim - margin)
        outside_band = x < inside_x0 or x > inside_x1 or y < inside_y0 or y > inside_y1
        if not outside_band and not force:
            return None

        target_x = float(np.clip(x, inside_x0, inside_x1))
        target_y = float(np.clip(y, inside_y0, inside_y1))
        if np.hypot(target_x - x, target_y - y) < 0.05:
            target_x = x_lim * 0.5
            target_y = y_lim * 0.5

        target_bearing = float(np.arctan2(target_y - y, target_x - x))
        heading_error = float(np.arctan2(np.sin(target_bearing - yaw), np.cos(target_bearing - yaw)))
        w_cmd = float(clamp(
            self.command_governor_turn_gain * heading_error,
            -self.max_angular,
            self.max_angular,
        ))
        max_forward = max(0.0, float(self.max_linear))
        recovery_v = min(max_forward, max(0.0, float(self.arena_recovery_linear)))
        if abs(heading_error) > self.command_governor_slow_heading_error:
            return 0.0, w_cmd, f'{mode_prefix}_turn'
        return recovery_v, w_cmd, f'{mode_prefix}_forward'

    def _apply_arena_guard(self, v_cmd: float, w_cmd: float, mode: str, robot) -> tuple:
        if not self.arena:
            return float(v_cmd), float(w_cmd), mode
        margin = max(0.0, float(self.const.ROBOT_RADIUS + self.const.D_SAFE + self.arena_guard_margin))
        x, y, yaw = float(robot.state[0]), float(robot.state[1]), float(robot.state[2])
        x_lim = float(self.const.X_LIM)
        y_lim = float(self.const.Y_LIM)
        inside_x1 = x_lim - margin
        inside_y1 = y_lim - margin
        outside_band = x < margin or x > inside_x1 or y < margin or y > inside_y1
        dt = float(getattr(self.const, 'DT', 0.2))
        dt = max(0.05, min(dt, 0.5))
        next_x = x + float(v_cmd) * dt * np.cos(yaw)
        next_y = y + float(v_cmd) * dt * np.sin(yaw)
        projected_outside = next_x < margin or next_x > inside_x1 or next_y < margin or next_y > inside_y1
        if not outside_band and not projected_outside:
            return float(v_cmd), float(w_cmd), mode
        guard = self._arena_recovery_cmd(robot, force=True, mode_prefix='arena_guard')
        if guard is None:
            return float(v_cmd), float(w_cmd), mode
        return guard

    def _reference_heading_target(self, robot, goal, x_ref):
        if x_ref is None or getattr(x_ref, 'shape', (0, 0))[1] <= 1:
            return goal.state
        lookahead = max(0.18, float(self.const.ROBOT_RADIUS) + 0.08)
        for k in range(1, x_ref.shape[1]):
            target = np.asarray(x_ref[:2, k], dtype=float)
            if np.linalg.norm(target - robot.state[:2]) >= lookahead:
                return target
        return np.asarray(x_ref[:2, -1], dtype=float)

    def _govern_cmd(self, raw_v: float, raw_w: float, robot, goal, heading_target=None) -> tuple:
        v_cmd = float(clamp(raw_v, self.min_linear, self.max_linear))
        w_cmd = float(clamp(raw_w, -self.max_angular, self.max_angular))
        if not self.command_governor_enabled:
            return v_cmd, w_cmd, 'off'

        target = goal.state if heading_target is None else np.asarray(heading_target, dtype=float)
        goal_bearing = float(np.arctan2(target[1] - robot.state[1], target[0] - robot.state[0]))
        heading_error = float(np.arctan2(np.sin(goal_bearing - robot.state[2]), np.cos(goal_bearing - robot.state[2])))
        reverse_heading = robot.state[2] + np.pi
        reverse_error = float(np.arctan2(np.sin(goal_bearing - reverse_heading), np.cos(goal_bearing - reverse_heading)))
        abs_heading_error = abs(heading_error)
        abs_reverse_error = abs(reverse_error)

        if v_cmd < -1e-3:
            if abs_reverse_error < abs_heading_error:
                w_cmd = float(clamp(
                    self.command_governor_reverse_turn_gain * reverse_error,
                    -self.command_governor_reverse_angular_limit,
                    self.command_governor_reverse_angular_limit,
                ))
                return self._apply_progress_guard(v_cmd, w_cmd, 'reverse_track', heading_error)
            v_cmd = 0.0
            w_cmd = float(clamp(
                self.command_governor_turn_gain * heading_error,
                -self.max_angular,
                self.max_angular,
            ))
            return self._apply_progress_guard(v_cmd, w_cmd, 'block_bad_reverse', heading_error)

        if abs_heading_error > self.command_governor_large_heading_error:
            v_cmd = 0.0
            w_cmd = float(clamp(
                self.command_governor_turn_gain * heading_error,
                -self.max_angular,
                self.max_angular,
            ))
            return self._apply_progress_guard(v_cmd, w_cmd, 'turn_in_place', heading_error)

        if abs_heading_error > self.command_governor_slow_heading_error:
            v_cmd = float(min(max(v_cmd, 0.0), self.command_governor_slow_linear))
            w_cmd = float(clamp(
                self.command_governor_turn_gain * heading_error,
                -self.command_governor_forward_angular_limit,
                self.command_governor_forward_angular_limit,
            ))
            return self._apply_progress_guard(v_cmd, w_cmd, 'slow_align', heading_error)

        w_cmd = float(clamp(
            w_cmd,
            -self.command_governor_forward_angular_limit,
            self.command_governor_forward_angular_limit,
        ))
        return self._apply_progress_guard(v_cmd, w_cmd, 'track', heading_error)

    def on_timer(self):
        debug = {'active': self.active, 'ready': False}
        try:
            if not self.active:
                self._warm_nmpc_solver_if_ready(debug)
                if not self.prev_stop_sent:
                    self._publish_zero()
                    self.prev_stop_sent = True
                debug['reason'] = 'episode_inactive'
                self.debug_pub.publish(String(data=safe_json_dumps(debug)))
                return
            self.prev_stop_sent = False
            if not self.arena or self.agent_pose is None or self.goal_msg is None:
                debug['reason'] = 'waiting_for_arena_or_pose_or_goal'
                self.debug_pub.publish(String(data=safe_json_dumps(debug)))
                return

            pose_age = self._pose_age_sec()
            if np.isfinite(pose_age) and pose_age > self.max_control_pose_age:
                self._publish_zero()
                debug.update({
                    'reason': 'stale_agent_pose',
                    'pose_age_s': float(pose_age),
                    'max_control_pose_age_s': float(self.max_control_pose_age),
                })
                self.status_pub.publish(String(data=safe_json_dumps(debug)))
                self.debug_pub.publish(String(data=safe_json_dumps(debug)))
                self.get_logger().warn(
                    f'Agent pose is stale ({pose_age:.3f}s > {self.max_control_pose_age:.3f}s); holding zero command.',
                    throttle_duration_sec=1.0
                )
                return

            self._ensure_agent_loaded()

            robot, goal = self._build_robot_and_goal()
            static_obstacles = self._build_real_static_obstacles()
            dynamic_obstacles = self._build_real_dynamic_obstacles(static_obstacles)
            
            if robot is None or goal is None:
                debug['reason'] = 'waiting_for_robot_or_goal'
                self.debug_pub.publish(String(data=safe_json_dumps(debug)))
                return
            
            if not dynamic_obstacles:
                self.get_logger().info('No dynamic obstacles detected — proceeding with static constraints only', throttle_duration_sec=10.0)
            
            # Detailed state log for debugging
            self.get_logger().info(
                f"Agent at ({robot.state[0]:.2f}, {robot.state[1]:.2f}), Goal at ({goal.state[0]:.2f}, {goal.state[1]:.2f}), "
                f"Static: {len(static_obstacles)}, Dynamic: {len(dynamic_obstacles)}",
                throttle_duration_sec=2.0
            )

            self._plan_if_needed(robot, goal, static_obstacles, dynamic_obstacles)

            if self.prev_all_sigmas.size != len(dynamic_obstacles):
                self.prev_all_sigmas = np.full(len(dynamic_obstacles), self.const.SIGMA_BOUND_LOWER, dtype=np.float32)

            sigma_actions_grid = np.full((len(dynamic_obstacles), self.const.N), self.const.SIGMA_BOUND_LOWER, dtype=np.float32)
            closest_indices = self.env_utils.get_closest_dynamic_obstacle_indices(robot, dynamic_obstacles, self.const.K_CLOSEST)

            if self._using_rl_sigma():
                for obs_idx in closest_indices:
                    obs = dynamic_obstacles[obs_idx]
                    prev_sig = float(self.prev_all_sigmas[obs_idx])
                    if len(self.prev_h_dyn_values) == len(dynamic_obstacles) * self.const.N:
                        seg = self.prev_h_dyn_values[obs_idx * self.const.N:(obs_idx + 1) * self.const.N]
                        h_val = min(seg) if len(seg) > 0 else 0.0
                    else:
                        h_val = 0.0
                    state_i = self.env_utils.get_single_obs_rl_state(robot, goal, obs, static_obstacles, self.path, prev_sig, h_val)
                    action_i = self.agent.select_action(state_i, evaluate=True)
                    sig_val = (float(action_i[0]) + 1.0) / 2.0 * (self.const.SIGMA_BOUND_UPPER - self.const.SIGMA_BOUND_LOWER) + self.const.SIGMA_BOUND_LOWER
                    sigma_actions_grid[obs_idx] = sig_val

            predict_start = time.perf_counter()
            for i, obs in enumerate(dynamic_obstacles):
                obs.predict_future_path(sigma_actions_grid[i], static_obstacles, dynamic_obstacles)
            predict_time_ms = (time.perf_counter() - predict_start) * 1000.0

            solve_start = time.perf_counter()
            u_opt, x_pred, hd, hs, warm, cost, success, ipopt_status, x_ref = self._call_nmpc(robot, dynamic_obstacles, static_obstacles)
            nmpc_solve_time_ms = (time.perf_counter() - solve_start) * 1000.0
            clearance_diag = self._compute_nmpc_clearances(x_pred, dynamic_obstacles, static_obstacles)
            cmd = Twist() if not self.use_stamped else TwistStamped()
            raw_v = float(u_opt[0]) if u_opt is not None else 0.0
            raw_w = float(u_opt[1]) if u_opt is not None else 0.0
            governor_mode = 'inactive'
            command_heading_target = goal.state
            if success and u_opt is not None:
                self.last_successful_solve = warm
                command_heading_target = self._reference_heading_target(robot, goal, x_ref)
                v_cmd, w_cmd, governor_mode = self._govern_cmd(raw_v, raw_w, robot, goal, command_heading_target)
                v_cmd, w_cmd, governor_mode = self._apply_arena_guard(v_cmd, w_cmd, governor_mode, robot)
            else:
                recovery_cmd = self._arena_recovery_cmd(robot)
                if recovery_cmd is not None:
                    v_cmd, w_cmd, governor_mode = recovery_cmd
                else:
                    v_cmd = 0.0
                    w_cmd = 0.0
            if self.use_stamped:
                cmd.header.stamp = self.get_clock().now().to_msg()
                cmd.twist.linear.x = v_cmd
                cmd.twist.angular.z = w_cmd
            else:
                cmd.linear.x = v_cmd
                cmd.angular.z = w_cmd
            self.cmd_pub.publish(cmd)
            loop_time_ms = predict_time_ms + nmpc_solve_time_ms
            self._publish_command_diagnostics(
                robot,
                goal,
                raw_v,
                raw_w,
                v_cmd,
                w_cmd,
                governor_mode,
                success,
                ipopt_status,
                predict_time_ms,
                nmpc_solve_time_ms,
                loop_time_ms,
                static_obstacles,
                dynamic_obstacles,
                clearance_diag,
                x_ref,
            )

            if not self._first_active_logged:
                self._first_active_logged = True
                self.get_logger().info(
                    f'First control step: success={success}, '
                    f'v={v_cmd:.3f}, w={w_cmd:.3f}, '
                    f'n_dyn={len(dynamic_obstacles)}, n_stat={len(static_obstacles)}'
                )

            goal_bearing = float(np.arctan2(goal.state[1] - robot.state[1], goal.state[0] - robot.state[0]))
            command_bearing = float(np.arctan2(command_heading_target[1] - robot.state[1], command_heading_target[0] - robot.state[0]))
            heading_error = float(np.arctan2(np.sin(command_bearing - robot.state[2]), np.cos(command_bearing - robot.state[2])))
            self.get_logger().info(
                f"NMPC cmd: success={success}, status={ipopt_status}, "
                f"raw=({raw_v:.4f},{raw_w:.4f}), v={v_cmd:.3f}, w={w_cmd:.3f}, "
                f"governor={governor_mode}, "
                f"yaw={robot.state[2]:.2f}, goal_bearing={goal_bearing:.2f}, cmd_bearing={command_bearing:.2f}, heading_error={heading_error:.2f}, "
                f"ref_end=({x_ref[0, -1]:.2f},{x_ref[1, -1]:.2f}), "
                f"min_dyn_clearance={clearance_diag['min_dyn_clearance_m']}, "
                f"min_dyn_soft_clearance={clearance_diag['min_dyn_soft_clearance_m']}, "
                f"min_stat_clearance={clearance_diag['min_stat_clearance_m']}, "
                f"sigma_source={self.sigma_source}, solve_ms={nmpc_solve_time_ms:.1f}, cost={float(cost) if cost is not None else 0.0:.2f}",
                throttle_duration_sec=2.0
            )

            self.prev_h_dyn_values = list(hd) if hd is not None else []
            self.prev_all_sigmas = sigma_actions_grid[:, 0].copy()

            cmd_v = v_cmd if 'v_cmd' in dir() else 0.0
            cmd_w = w_cmd if 'w_cmd' in dir() else 0.0

            # --- Publish visualization data ---
            viz_data = {
                'robot': [float(robot.state[0]), float(robot.state[1]), float(robot.state[2])],
                'robot_radius': float(self.nmpc_robot_radius),
                'physical_robot_radius': float(self.agent_radius),
                'd_safe': float(self.safe_d),
                'cmd_v': float(cmd_v),
                'cmd_w': float(cmd_w),
                'nmpc_success': bool(success),
                'ipopt_status': str(ipopt_status),
                'sigma_source': str(self.sigma_source),
                'predict_time_ms': float(predict_time_ms),
                'nmpc_solve_time_ms': float(nmpc_solve_time_ms),
                'loop_time_ms': float(loop_time_ms),
                'min_dyn_clearance_m': clearance_diag['min_dyn_clearance_m'],
                'min_dyn_soft_clearance_m': clearance_diag['min_dyn_soft_clearance_m'],
                'min_stat_clearance_m': clearance_diag['min_stat_clearance_m'],
                'constraints': {
                    'arena_width': float(self.const.X_LIM),
                    'arena_height': float(self.const.Y_LIM),
                    'robot_radius': float(self.const.ROBOT_RADIUS),
                    'dynamic_radius': float(self.const.D_OBS_R),
                    'goal_radius': float(self.const.GOAL_RADIUS),
                    'safe_d': float(self.const.D_SAFE),
                    'hard_collision_buffer': float(getattr(self.const, 'HARD_COLLISION_BUFFER', 0.0)),
                    'max_dynamic_obstacle_vel': float(self.const.MAX_D_OBS_VEL),
                    'max_uncertainty_margin': float(getattr(self.const, 'MAX_UNCERTAINTY_MARGIN', 0.08)),
                    'predictor_output_divisor': float(getattr(self.const, 'PREDICTOR_OUTPUT_DIVISOR', 1.0)),
                    'nmpc_use_jit': bool(getattr(self.const, 'NMPC_USE_JIT', True)),
                    'min_linear_vel': float(self.const.MIN_LINEAR_VEL),
                    'max_linear_vel': float(self.const.MAX_LINEAR_VEL),
                    'max_angular_vel': float(self.const.MAX_ANGULAR_VEL),
                    'visibility_buffer': float(self.const.VISIBILITY_BUF),
                    'path_resolution': float(self.const.PATH_RESOLUTION),
                    'path_deviation_threshold': float(self.const.PATH_DEVIATION_THRESHOLD),
                    'static_recovery_threshold': float(self.const.STATIC_RECOVERY_THRESHOLD),
                    'phantom_obstacle_threshold': float(self.const.PHANTOM_OBSTACLE_THRESHOLD),
                    'sigma_lower': float(self.const.SIGMA_BOUND_LOWER),
                    'sigma_upper': float(self.const.SIGMA_BOUND_UPPER),
                    'sigma_source': str(self.sigma_source),
                    'dynamic_hard_distances_m': [float(v) for v in clearance_diag['dynamic_hard_distances_m']],
                    'static_hard_distances_m': [float(v) for v in clearance_diag['static_hard_distances_m']],
                    'nmpc_q_path': float(self.nmpc_q_path),
                    'nmpc_q_terminal_path': float(self.nmpc_q_terminal_path),
                    'nmpc_q_proximity_dynamic': float(self.nmpc_q_proximity_dynamic),
                    'nmpc_q_proximity_static': float(self.nmpc_q_proximity_static),
                    'nmpc_dynamic_soft_clearance': float(self.nmpc_dynamic_soft_clearance),
                    'nmpc_static_soft_clearance': float(self.nmpc_static_soft_clearance),
                    'nmpc_q_dynamic_soft_barrier': float(self.nmpc_q_dynamic_soft_barrier),
                    'nmpc_q_static_soft_barrier': float(self.nmpc_q_static_soft_barrier),
                    'nmpc_q_speed_target': float(self.nmpc_q_speed_target),
                    'nmpc_target_linear_vel': float(self.nmpc_target_linear_vel),
                    'command_governor_enabled': bool(self.command_governor_enabled),
                    'command_governor_progress_guard_enabled': bool(self.command_governor_progress_guard_enabled),
                    'command_governor_mode': str(governor_mode),
                    'arena_guard_margin': float(self.arena_guard_margin),
                    'arena_recovery_linear_vel': float(self.arena_recovery_linear),
                },
            }
            # NMPC predicted trajectory (3 x N+1)
            if x_pred is not None:
                viz_data['nmpc_path'] = [[float(x_pred[0, k]), float(x_pred[1, k])] for k in range(x_pred.shape[1])]
            # Dynamic obstacle data
            dyn_viz = []
            for i, obs in enumerate(dynamic_obstacles):
                d = {
                    'name': self.dynamic_names[i] if i < len(self.dynamic_names) else f'dyn_{i}',
                    'x': float(obs.measured_state[0]),
                    'y': float(obs.measured_state[1]),
                    'radius': float(obs.radius),
                    'source': str(getattr(obs, 'source', 'unknown')),
                    'pred_path': [[float(obs.predicted_path[0, k]), float(obs.predicted_path[1, k])] for k in range(obs.predicted_path.shape[1])],
                    'cov_traces': [float(np.trace(obs.predicted_cov[k])) for k in range(len(obs.predicted_cov))],
                    'sigmas': [float(obs.sigma_bounds[k]) for k in range(len(obs.sigma_bounds))],
                }
                dyn_viz.append(d)
            viz_data['dynamic'] = dyn_viz
            # Static obstacle data (interior only)
            stat_viz = []
            for obs in static_obstacles:
                if not getattr(obs, 'is_wall', False):
                    stat_viz.append({
                        'x': float(obs.center[0]),
                        'y': float(obs.center[1]),
                        'radius': float(obs.radius),
                    })
            viz_data['static'] = stat_viz
            # Sigma output used for each obstacle (RL or deterministic lower-bound mode).
            viz_data['rl_sigmas'] = {
                self.dynamic_names[i] if i < len(self.dynamic_names) else f'dyn_{i}': float(sigma_actions_grid[i, 0])
                for i in range(len(dynamic_obstacles))
            }
            viz_data['sigma_bounds'] = viz_data['rl_sigmas']
            # Reference path for NMPC
            if self.path is not None and len(self.path) > 0:
                viz_data['reference_path'] = [[float(p[0]), float(p[1])] for p in self.path]
            # Goal position
            if goal is not None:
                viz_data['goal'] = [float(goal.state[0]), float(goal.state[1])]
            self.viz_pub.publish(String(data=safe_json_dumps(viz_data)))

            status_msg = {
                'ready': True,
                'success': bool(success),
                'ipopt_status': ipopt_status,
                'closest_indices': list(map(int, closest_indices)),
                'sigmas_first_step': [float(v) for v in self.prev_all_sigmas.tolist()],
                'sigma_source': str(self.sigma_source),
                'predictor_output_divisor': float(getattr(self.const, 'PREDICTOR_OUTPUT_DIVISOR', 1.0)),
                'predict_time_ms': float(predict_time_ms),
                'nmpc_solve_time_ms': float(nmpc_solve_time_ms),
                'loop_time_ms': float(loop_time_ms),
                'min_dyn_clearance_m': clearance_diag['min_dyn_clearance_m'],
                'min_dyn_soft_clearance_m': clearance_diag['min_dyn_soft_clearance_m'],
                'min_stat_clearance_m': clearance_diag['min_stat_clearance_m'],
                'dynamic_hard_distances_m': [float(v) for v in clearance_diag['dynamic_hard_distances_m']],
                'static_hard_distances_m': [float(v) for v in clearance_diag['static_hard_distances_m']],
                'cmd_v': float(cmd_v),
                'cmd_w': float(cmd_w),
                'path_points': int(len(self.path)) if self.path is not None else 0,
                'cost': float(cost) if cost is not None else 0.0,
            }
            self.status_pub.publish(String(data=safe_json_dumps(status_msg)))
            self.debug_pub.publish(String(data=safe_json_dumps(status_msg)))
        except Exception as exc:
            err = {'ready': False, 'error': str(exc)}
            self.status_pub.publish(String(data=safe_json_dumps(err)))
            self.debug_pub.publish(String(data=safe_json_dumps(err)))
            self.get_logger().error(str(exc))
            if self.hold_zero_on_error:
                self._publish_zero()


def main(args=None):
    rclpy.init(args=args)
    node = AdaptiveSigmaRunner()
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
