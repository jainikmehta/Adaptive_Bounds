import casadi as ca
import numpy as np
import constants as const

class NMPCSolverCached:
    """
    Parametric NMPC solver that builds the CasADi NLP once and reuses it.
    
    All timestep-varying data (robot state, reference path, obstacle positions,
    covariances, sigma bounds) are CasADi parameters, so the solver structure
    is fixed and only numeric values change between calls.
    
    The solver is only rebuilt when the number of static/dynamic obstacles changes.
    
    All CBF constraints are HARD. NMPC failure is a terminal condition — the episode
    ends immediately with a high negative penalty (no open-loop replay fallback).
    
    Performance optimizations for real-time use:
      - JIT compilation of NLP functions via GCC (10-20× faster evaluation)
      - Relaxed IPOPT tolerances (1e-4 vs default 1e-8)
      - Full warm-starting (primal + dual variables)
      - Adaptive barrier strategy (fewer iterations to converge)
    """
    def __init__(self):
        self._solver = None
        self._n_static = -1
        self._n_dynamic = -1
        self._lbx = None
        self._ubx = None
        self._lbg = None
        self._ubg = None
        self._h_dyn_fun = None
        self._h_stat_fun = None
        self._n_states = 3
        self._n_controls = 2
        self._n_params = 0
        # Warm-start caches for dual variables (Lagrange multipliers)
        self._prev_lam_g = None
        self._prev_lam_x = None
        self._jit_available = self._check_jit()
        self._last_build_signature = None
        self._last_build_ms = 0.0
        self._last_build_used_jit = False
        self._build_count = 0

    def _build(self, n_static, n_dynamic):
        """Build the parametric NLP once for a given obstacle configuration."""
        import time
        build_start = time.perf_counter()
        n_states = self._n_states
        n_controls = self._n_controls
        N = const.N

        # === Decision Variables ===
        X = ca.MX.sym('X', n_states, N + 1)    # [x, y, theta]
        U = ca.MX.sym('U', n_controls, N)       # [v, w]

        opt_variables = ca.vertcat(ca.reshape(X, -1, 1), ca.reshape(U, -1, 1))

        # === Parameters ===
        # Layout: [robot_state(3), x_ref(2*(N+1)), static(n_static*3), dyn_radii(n_dynamic), dyn_steps(n_dynamic*N*4)]
        # Per dynamic step: [ox, oy, cov_trace, sigma]
        n_p_robot = 3
        n_p_ref = 2 * (N + 1)
        n_p_static = n_static * 3   # [cx, cy, radius] per static obstacle (circular)
        n_p_dyn_radii = n_dynamic
        n_p_dyn_steps = n_dynamic * N * 4
        n_p = n_p_robot + n_p_ref + n_p_static + n_p_dyn_radii + n_p_dyn_steps
        self._n_params = n_p

        P = ca.MX.sym('P', n_p)

        # Unpack parameters
        idx = 0
        p_robot = P[idx:idx+3]; idx += 3
        p_ref = ca.reshape(P[idx:idx+n_p_ref], 2, N+1); idx += n_p_ref

        p_stat = []
        for s in range(n_static):
            p_stat.append(P[idx:idx+3]); idx += 3  # [cx, cy, radius]

        p_dyn_radii = []
        for d in range(n_dynamic):
            p_dyn_radii.append(P[idx]); idx += 1

        # Dynamic per-step: indexed as (d_idx * N + k) * 4
        p_dyn_base = idx

        # === Cost Function ===
        cost = 0
        for k in range(N):
            # Path tracking error
            error = X[:2, k] - p_ref[:, k]
            cost += ca.mtimes([error.T, const.Q_path, error])

            # Light control regularisation — prevents bang-bang / chattering near CBF boundaries
            cost += const.R[0, 0] * U[0, k]**2   # linear velocity
            cost += const.R[1, 1] * U[1, k]**2   # angular velocity
            q_speed_target = float(getattr(const, 'Q_SPEED_TARGET', 0.0))
            if q_speed_target > 0.0:
                cost += q_speed_target * (U[0, k] - float(getattr(const, 'V_TARGET', 0.0)))**2

            # Proximity cost: repulsive potential for dynamic obstacles
            # Complements CBF constraints — CBF enforces hard safety, this steers away smoothly.
            # Uses 1/(dist² + ε) which naturally decays with distance.
            for d_idx in range(n_dynamic):
                param_offset = p_dyn_base + (d_idx * N + k) * 4
                ox = P[param_offset]
                oy = P[param_offset + 1]
                dist_sq = (X[0, k] - ox)**2 + (X[1, k] - oy)**2
                cost += const.Q_PROXIMITY / (dist_sq + 1.0)  # ε=1.0 prevents singularity

            # Static obstacle proximity cost: repulsive potential to keep robot away from statics
            for s_idx in range(n_static):
                cx, cy = p_stat[s_idx][0], p_stat[s_idx][1]
                dist_sq_s = (X[0, k] - cx)**2 + (X[1, k] - cy)**2
                cost += const.Q_PROXIMITY_STATIC / (dist_sq_s + 1.0)

        q_terminal = float(getattr(const, 'Q_TERMINAL_PATH', 0.0))
        if q_terminal > 0.0:
            terminal_error = X[:2, N] - p_ref[:, N]
            cost += q_terminal * ca.sumsqr(terminal_error)

        # === Constraints ===
        g = []
        lbg = []
        ubg = []

        # 1. Initial state
        g.append(X[:, 0] - p_robot)
        lbg.extend([0]*n_states)
        ubg.extend([0]*n_states)

        # 2. Dynamics (first-order unicycle)
        for k in range(N):
            x, y, theta = X[0, k], X[1, k], X[2, k]
            v, w = U[0, k], U[1, k]
            x_next = ca.vertcat(
                x + const.DT * v * ca.cos(theta),
                y + const.DT * v * ca.sin(theta),
                theta + const.DT * w
            )
            g.append(X[:, k+1] - x_next)
            lbg.extend([0]*n_states)
            ubg.extend([0]*n_states)

        # === Static CBF (HARD constraints — circular obstacles) ===
        # Simple distance-based CBF: h = dist² - min_dist² >= 0.
        # Keep this in the same geometry as the real episode collision checks.
        h_values_stat_expr = []
        hard_collision_buffer = float(getattr(const, 'HARD_COLLISION_BUFFER', 0.0))
        static_soft_clearance = float(getattr(const, 'STATIC_SOFT_CLEARANCE', 0.0))
        q_static_soft_barrier = float(getattr(const, 'Q_STATIC_SOFT_BARRIER', 0.0))
        for s_idx in range(n_static):
            obs_p = p_stat[s_idx]  # [cx, cy, radius]
            cx, cy, r_stat = obs_p[0], obs_p[1], obs_p[2]
            for k in range(N):
                rx, ry = X[0, k+1], X[1, k+1]
                min_dist_stat = const.ROBOT_RADIUS + r_stat + hard_collision_buffer
                dist_sq_stat = (rx - cx)**2 + (ry - cy)**2
                h_s = dist_sq_stat - min_dist_stat**2
                g.append(h_s)
                lbg.append(0.0)
                ubg.append(float('inf'))
                h_values_stat_expr.append(h_s)
                # Penalize static safety violation to guide IPOPT away from the boundary.
                cost += 1000.0 * ca.if_else(h_s < 0, h_s**2, 0)
                if static_soft_clearance > 0.0 and q_static_soft_barrier > 0.0:
                    soft_min_dist_stat = min_dist_stat + const.D_SAFE + static_soft_clearance
                    h_s_soft = dist_sq_stat - soft_min_dist_stat**2
                    cost += q_static_soft_barrier * ca.if_else(h_s_soft < 0, h_s_soft**2, 0)

        # === Dynamic CBF ===
        # Hard layer: physical robot + obstacle only, with a tiny configurable
        # buffer. D_SAFE and predictor uncertainty are soft costs so a small
        # buffer violation cannot make the whole problem unrecoverable.
        h_values_dyn_expr = []
        dynamic_soft_clearance = float(getattr(const, 'DYNAMIC_SOFT_CLEARANCE', 0.0))
        q_dynamic_soft_barrier = float(getattr(const, 'Q_DYNAMIC_SOFT_BARRIER', 0.0))
        for d_idx in range(n_dynamic):
            for k in range(N):
                rx, ry = X[0, k+1], X[1, k+1]

                # Unpack per-step parameters: [ox, oy, cov_trace, sigma]
                param_offset = p_dyn_base + (d_idx * N + k) * 4
                ox = P[param_offset]
                oy = P[param_offset + 1]
                cov_trace = P[param_offset + 2]
                sigma_val = P[param_offset + 3]
                radius = p_dyn_radii[d_idx]

                # Hard physical CBF.
                hard_min_dist = const.ROBOT_RADIUS + radius + hard_collision_buffer
                dist_sq = (rx - ox)**2 + (ry - oy)**2
                h = dist_sq - hard_min_dist**2

                g.append(h)
                lbg.append(0.0)
                ubg.append(float('inf'))
                h_values_dyn_expr.append(h)

                # Soft uncertainty margin for avoidance shaping only.
                margin = sigma_val * ca.sqrt(cov_trace + 1e-6)
                max_uncertainty_margin = float(getattr(const, 'MAX_UNCERTAINTY_MARGIN', 0.5))
                margin = ca.if_else(margin > max_uncertainty_margin, max_uncertainty_margin, margin)
                soft_min_dist = hard_min_dist + const.D_SAFE + margin + dynamic_soft_clearance
                h_soft = dist_sq - soft_min_dist**2

                # Penalize physical violations strongly and uncertainty-ring entries softly.
                cost += 1000.0 * ca.if_else(h < 0, h**2, 0)
                soft_weight = 50.0 + q_dynamic_soft_barrier
                cost += soft_weight * ca.if_else(h_soft < 0, h_soft**2, 0)

        # === Bounds ===
        # Wall avoidance: tighten state bounds to keep the robot body + safety margin
        # inside the arena. This matches the collision model in check_collision().
        wall_margin = const.ROBOT_RADIUS + hard_collision_buffer
        lbx = []
        ubx = []
        for k in range(N + 1):
            if k == 0:
                # Let the measured initial pose be slightly outside the feasible
                # center band so the optimizer can recover instead of failing
                # before it gets a chance to move.
                lbx.extend([-0.05, -0.05, -float('inf')])
                ubx.extend([const.X_LIM + 0.05, const.Y_LIM + 0.05, float('inf')])
            else:
                lbx.extend([wall_margin, wall_margin, -float('inf')])
                ubx.extend([const.X_LIM - wall_margin, const.Y_LIM - wall_margin, float('inf')])
        for k in range(N):
            lbx.extend([const.MIN_LINEAR_VEL, -const.MAX_ANGULAR_VEL])
            ubx.extend([const.MAX_LINEAR_VEL, const.MAX_ANGULAR_VEL])

        # === Build Solver ===
        nlp = {'x': opt_variables, 'f': cost, 'g': ca.vertcat(*g), 'p': P}
        opts = {
            'ipopt.print_level': 0,
            'print_time': 0,
            'ipopt.sb': 'yes',
            'ipopt.max_iter': 200,
            # --- Real-time tolerances (default tol=1e-8 is overkill) ---
            'ipopt.tol': 1e-4,
            'ipopt.acceptable_tol': 1e-3,
            'ipopt.acceptable_iter': 3,
            'ipopt.constr_viol_tol': 1e-4,
            # --- Warm-start support (reuse dual variables between solves) ---
            'ipopt.warm_start_init_point': 'yes',
            'ipopt.warm_start_bound_push': 1e-6,
            'ipopt.warm_start_bound_frac': 1e-6,
            'ipopt.warm_start_slack_bound_push': 1e-6,
            'ipopt.warm_start_slack_bound_frac': 1e-6,
            'ipopt.warm_start_mult_bound_push': 1e-6,
            # --- Faster barrier strategy ---
            'ipopt.mu_strategy': 'adaptive',
            'ipopt.mu_init': 1e-3,
            'ipopt.nlp_scaling_method': 'gradient-based',
            # --- CasADi options ---
            'expand': True,
            'calc_lam_p': False,
            'calc_lam_x': False,
        }

        # JIT compilation: compiles NLP functions to native code via GCC
        use_jit = bool(self._jit_available and getattr(const, 'NMPC_USE_JIT', True))
        if use_jit:
            opts['jit'] = True
            opts['compiler'] = 'shell'
            opts['jit_options'] = {'flags': ['-O2'], 'verbose': False}

        self._solver = ca.nlpsol('solver', 'ipopt', nlp, opts)

        # Cache bounds (convert to numpy for faster passing)
        self._lbx = np.array(lbx, dtype=np.float64)
        self._ubx = np.array(ubx, dtype=np.float64)
        self._lbg = np.array(lbg, dtype=np.float64)
        self._ubg = np.array(ubg, dtype=np.float64)
        self._n_static = n_static
        self._n_dynamic = n_dynamic
        # Reset warm-start caches on rebuild
        self._prev_lam_g = None
        self._prev_lam_x = None

        # CBF evaluation functions (for diagnostics — evaluated lazily)
        if h_values_dyn_expr:
            self._h_dyn_fun = ca.Function('h_dyn_eval', [opt_variables, P],
                                           [ca.vertcat(*h_values_dyn_expr)])
        else:
            self._h_dyn_fun = None
        if h_values_stat_expr:
            self._h_stat_fun = ca.Function('h_stat_eval', [opt_variables, P],
                                            [ca.vertcat(*h_values_stat_expr)])
        else:
            self._h_stat_fun = None

        self._last_build_signature = (int(n_static), int(n_dynamic))
        self._last_build_ms = (time.perf_counter() - build_start) * 1000.0
        self._last_build_used_jit = use_jit
        self._build_count += 1
        jit_label = 'JIT' if use_jit else 'interpreted'
        print(f"NMPC solver built ({jit_label}): {n_static} static, {n_dynamic} dynamic, "
              f"{n_p} params, {len(lbg)} constraints, build_ms={self._last_build_ms:.1f}")

    def _pack_params(self, robot_state, x_ref, dynamic_obstacles, static_obstacles):
        """Pack all time-varying data into a flat parameter vector."""
        params = []

        # Robot state (3)
        params.extend(robot_state.tolist())

        # Reference path (2*(N+1)), column-major to match ca.reshape(P, 2, N+1)
        params.extend(x_ref.flatten('F').tolist())

        # Static obstacles: [cx, cy, radius] per obstacle (circular CBF)
        for obs in static_obstacles:
            params.extend([obs.center[0], obs.center[1], obs.radius])

        # Dynamic obstacle radii (n_dynamic)
        for obs in dynamic_obstacles:
            params.append(obs.radius)

        # Dynamic per-step data (n_dynamic * N * 4): [ox, oy, cov_trace, sigma]
        for obs in dynamic_obstacles:
            # Check N predicted future steps (indices 1 to N represent t+1 to t+N)
            for k in range(1, const.N + 1):
                if k < obs.predicted_path.shape[1]:
                    ox = float(obs.predicted_path[0, k])
                    oy = float(obs.predicted_path[1, k])
                    cov_trace = float(np.trace(obs.predicted_cov[k]))
                    sigma = float(obs.sigma_bounds[k])
                else:
                    # Fallback for missing predictions
                    ox, oy = 0.0, 0.0
                    cov_trace = 0.01
                    sigma = float(const.SIGMA_BOUND_UPPER)
                params.extend([ox, oy, cov_trace, sigma])

        return params

    def solve(self, robot_state, x_ref, dynamic_obstacles, static_obstacles, initial_guess=None):
        """
        Solve NMPC with cached parametric solver.

        Walls (is_wall=True) are excluded from static CBF constraints; wall avoidance
        is already enforced by state bounds lbx/ubx (0 ≤ x ≤ X_LIM, 0 ≤ y ≤ Y_LIM).
        Only interior circular obstacles enter the CBF constraint set.
        """
        # Filter out boundary walls — their avoidance is covered by lbx/ubx state bounds
        interior_static = [obs for obs in static_obstacles if not getattr(obs, 'is_wall', False)]

        n_s = len(interior_static)
        n_d = len(dynamic_obstacles)

        # Rebuild solver only if obstacle counts changed
        if self._solver is None or n_s != self._n_static or n_d != self._n_dynamic:
            self._build(n_s, n_d)

        # Pack numeric parameter values
        p_val = self._pack_params(robot_state, x_ref, dynamic_obstacles, interior_static)

        n_states = self._n_states
        n_controls = self._n_controls
        n_base = n_states * (const.N + 1) + n_controls * const.N

        # Construct initial guess (states + controls only, no slack)
        if initial_guess is None:
            initial_guess = np.zeros(n_base)
            for k in range(const.N + 1):
                initial_guess[k*n_states : (k+1)*n_states] = robot_state
        else:
            # Trim to n_base in case old guess had slack appended
            initial_guess = initial_guess[:n_base]

        # Recovery trajectory seeding: when close to static obstacles,
        # try a stop/reverse initial guess to help IPOPT find feasible solutions.
        # In real TurtleBot mode MIN_LINEAR_VEL may be 0, so the helper below
        # automatically falls back to a zero-forward recovery seed.
        min_static_dist = self._min_static_clearance(robot_state, interior_static)
        use_recovery = min_static_dist < const.STATIC_RECOVERY_THRESHOLD

        # Build solver call kwargs with warm-start dual variables
        solver_kwargs = dict(
            x0=initial_guess, p=p_val,
            lbx=self._lbx, ubx=self._ubx,
            lbg=self._lbg, ubg=self._ubg,
        )
        if self._prev_lam_g is not None:
            solver_kwargs['lam_g0'] = self._prev_lam_g
        if self._prev_lam_x is not None:
            solver_kwargs['lam_x0'] = self._prev_lam_x

        try:
            sol = self._solver(**solver_kwargs)

            # Check solver status
            stats = self._solver.stats()
            status = stats.get('return_status', 'unknown')
            success_flag = status in ('Solve_Succeeded', 'Solved_To_Acceptable_Level')

            # If failed and recovery guess is available, retry with recovery trajectory
            if not success_flag and use_recovery:
                recovery_guess = self._make_recovery_guess(robot_state, n_base)
                solver_kwargs['x0'] = recovery_guess
                # Clear dual warm-start for recovery (stale multipliers hurt here)
                solver_kwargs.pop('lam_g0', None)
                solver_kwargs.pop('lam_x0', None)
                sol = self._solver(**solver_kwargs)
                stats = self._solver.stats()
                status = stats.get('return_status', 'unknown')
                success_flag = status in ('Solve_Succeeded', 'Solved_To_Acceptable_Level')

            res_x = sol['x'].full().flatten()
            cost_val = sol['f'].full()[0, 0]

            # Cache dual variables for next warm-start
            self._prev_lam_g = sol['lam_g'].full().flatten()
            self._prev_lam_x = sol['lam_x'].full().flatten()

            idx_split = n_states * (const.N + 1)
            idx_ctrl = idx_split + n_controls * const.N

            X_sol = res_x[:idx_split].reshape((n_states, const.N+1), order='F')
            U_sol = res_x[idx_split:idx_ctrl].reshape((n_controls, const.N), order='F')

            # Evaluate CBF values for diagnostics (only on failure — skip in fast path)
            h_dyn = []
            h_stat = []
            if not success_flag:
                if self._h_dyn_fun is not None:
                    h_dyn = self._h_dyn_fun(res_x, p_val).full().flatten().tolist()
                if self._h_stat_fun is not None:
                    h_stat = self._h_stat_fun(res_x, p_val).full().flatten().tolist()
                min_h_dyn  = min(h_dyn)  if h_dyn  else float('nan')
                min_h_stat = min(h_stat) if h_stat else float('nan')
                print(f"[NMPC FAIL] IPOPT status: '{status}' | "
                      f"robot=({robot_state[0]:.2f},{robot_state[1]:.2f}) | "
                      f"min_h_dyn={min_h_dyn:.4f}  min_h_stat={min_h_stat:.4f}")
            else:
                # On success, still compute h_dyn/h_stat for RL state (needed downstream)
                if self._h_dyn_fun is not None:
                    h_dyn = self._h_dyn_fun(res_x, p_val).full().flatten().tolist()
                if self._h_stat_fun is not None:
                    h_stat = self._h_stat_fun(res_x, p_val).full().flatten().tolist()

            return U_sol[:, 0], X_sol, h_dyn, h_stat, res_x, cost_val, success_flag, status

        except Exception as e:
            print(f"[NMPC EXCEPTION] {type(e).__name__}: {e} | "
                  f"robot=({robot_state[0]:.2f},{robot_state[1]:.2f})")
            self._prev_lam_g = None  # Reset warm-start on exception
            self._prev_lam_x = None
            return np.array([0.0, 0.0]), np.zeros((3, const.N+1)), [], [], None, 0.0, False, 'exception'

    @staticmethod
    def _min_static_clearance(robot_state, static_obstacles):
        """Compute minimum distance from robot to any static obstacle surface."""
        min_dist = float('inf')
        rx, ry = robot_state[0], robot_state[1]
        for obs in static_obstacles:
            dist = np.sqrt((rx - obs.center[0])**2 + (ry - obs.center[1])**2)
            clearance = dist - const.ROBOT_RADIUS - obs.radius
            if clearance < min_dist:
                min_dist = clearance
        return min_dist

    @staticmethod
    def _make_recovery_guess(robot_state, n_base):
        """Create a gentle reverse/stop trajectory as initial guess for IPOPT."""
        n_states = 3
        n_controls = 2
        N = const.N
        guess = np.zeros(n_base)
        theta = robot_state[2]
        recovery_v = min(-0.5, const.MIN_LINEAR_VEL) if const.MIN_LINEAR_VEL < 0.0 else 0.0
        # Seed states: robot gently reverses along its heading when reverse
        # motion is allowed; otherwise hold position and let angular control recover.
        for k in range(N + 1):
            t_frac = k * const.DT
            guess[k*n_states + 0] = robot_state[0] + recovery_v * t_frac * np.cos(theta)
            guess[k*n_states + 1] = robot_state[1] + recovery_v * t_frac * np.sin(theta)
            guess[k*n_states + 2] = theta
        # Seed controls: small negative velocity if allowed, otherwise zero.
        ctrl_offset = n_states * (N + 1)
        for k in range(N):
            guess[ctrl_offset + k*n_controls + 0] = recovery_v
            guess[ctrl_offset + k*n_controls + 1] = 0.0
        return guess


    @staticmethod
    def _check_jit():
        """Check if GCC is available for JIT compilation."""
        import subprocess
        try:
            result = subprocess.run(
                ['gcc', '--version'], capture_output=True, timeout=5)
            return result.returncode == 0
        except (FileNotFoundError, subprocess.TimeoutExpired):
            return False


# Module-level cached instance
_solver_instance = NMPCSolverCached()


def nmpc_solver(robot_state, x_ref, dynamic_obstacles, static_obstacles, initial_guess=None):
    """
    NMPC solver for First-Order Unicycle Dynamics.
    State: [x, y, theta]
    Control: [v, w]
    
    All CBF constraints (static and dynamic) are HARD.
    NMPC failure is a terminal condition — episode ends immediately.
    
    Returns 8-tuple: (u_opt, X_sol, h_dyn, h_stat, raw_x, cost, success_flag, ipopt_status)
    ipopt_status: IPOPT return_status string (e.g. 'Solve_Succeeded', 'Infeasible_Problem_Detected',
                  'Maximum_Iterations_Exceeded', 'Restoration_Failed', 'exception')
    """
    return _solver_instance.solve(robot_state, x_ref, dynamic_obstacles, static_obstacles, initial_guess)
