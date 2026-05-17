import numpy as np
import os
import random
import argparse
import shutil
import torch
import glob
from datetime import datetime

import constants as const
from utils_setup import Grid
from utils_nmpc import nmpc_solver
from utils_RL_agent import SACAgent, PPOAgent, DDPGAgent
from utils_predictors import get_predictor_module
import utils_setup as env_utils
from utils_setup import (setup_cluttered_environment, setup_zigzag_environment,
                         setup_dense_dynamic_environment, setup_narrow_corridor_environment,
                         setup_mixed_predict_environment)

# Visualization imports
try:
    from utils_plotting import plot_environment, parse_and_plot_statistics
    import imageio.v2 as imageio
    PLOTTING_AVAILABLE = True
except ImportError:
    try:
        import imageio
        from utils_plotting import plot_environment, parse_and_plot_statistics
        PLOTTING_AVAILABLE = True
    except:
        PLOTTING_AVAILABLE = False
        imageio = None

# Comparison Config
SPEED_MULT_MIN = 0.75 
SPEED_MULT_MAX = 1.0

ENV_CHOICES = ['nominal', 'speed_change', 'cluttered', 'zig_zag', 'high_turn', 'high_noise',
               'dense_dynamic', 'narrow_corridor', 'mixed_predict']

def modify_obstacle_speeds(dynamic_obstacles):
    for obs in dynamic_obstacles:
        multiplier = np.random.uniform(SPEED_MULT_MIN, SPEED_MULT_MAX)
        obs.velocity = const.MAX_D_OBS_VEL * multiplier

def setup_test_environment(grid, predictor_module, env_type):
    """Dispatch to the correct environment setup based on env_type."""
    if env_type in ('nominal', 'speed_change', 'high_turn', 'high_noise'):
        robot, goal, static_obstacles, dynamic_obstacles = env_utils.setup_environment(grid, predictor_module)
    elif env_type == 'cluttered':
        robot, goal, static_obstacles, dynamic_obstacles = setup_cluttered_environment(grid, predictor_module)
    elif env_type == 'zig_zag':
        robot, goal, static_obstacles, dynamic_obstacles = setup_zigzag_environment(grid, predictor_module)
    elif env_type == 'dense_dynamic':
        robot, goal, static_obstacles, dynamic_obstacles = setup_dense_dynamic_environment(grid, predictor_module)
    elif env_type == 'narrow_corridor':
        robot, goal, static_obstacles, dynamic_obstacles = setup_narrow_corridor_environment(grid, predictor_module)
    elif env_type == 'mixed_predict':
        robot, goal, static_obstacles, dynamic_obstacles = setup_mixed_predict_environment(grid, predictor_module)
    else:
        robot, goal, static_obstacles, dynamic_obstacles = env_utils.setup_environment(grid, predictor_module)
    
    # Apply env-specific modifications to dynamic obstacles
    if env_type == 'high_turn':
        for obs in dynamic_obstacles:
            obs.turn_rate_noise_scale = 4.0
    
    return robot, goal, static_obstacles, dynamic_obstacles

def run_episode(agent, mode, predictor_module, save_frames=False, episode_idx=0, results_dir=None, env_type='speed_change'):
    """
    Runs a single test episode.
    Modes: 'SAC', 'PPO', 'CONST_LOW', 'CONST_HIGH'
    env_type: one of ENV_CHOICES
    """
    # For high_noise, temporarily scale measurement noise
    original_noise_std = const.OBSTACLE_POS_NOISE_STD
    if env_type == 'high_noise':
        const.OBSTACLE_POS_NOISE_STD = original_noise_std * 4.0
    
    grid = Grid(const.X_LIM, const.Y_LIM, const.GRID_RESOLUTION, border_width=const.BORDER_WIDTH)
    try: robot, goal, static_obstacles, dynamic_obstacles = setup_test_environment(grid, predictor_module, env_type)
    except:
        const.OBSTACLE_POS_NOISE_STD = original_noise_std
        return {'success': False, 'steps': 0, 'result': 'Setup Fail', 'reward': 0, 'frame_dir': None, 'time': 0.0, 'path_len': 0.0, 'min_dist_approach': float('inf')}
    
    # Randomize obstacle speeds for difficulty (skip in nominal mode)
    if env_type != 'nominal':
        modify_obstacle_speeds(dynamic_obstacles)

    planner = env_utils.get_planner(robot, goal, static_obstacles, dynamic_obstacles)
    path = planner.plan()
    
    # If planner can't find a path, mark as Planner Fail (don't use a straight line through static obstacles)
    if path is None:
        const.OBSTACLE_POS_NOISE_STD = original_noise_std
        return {'success': False, 'steps': 0, 'result': 'Planner Fail', 'reward': 0, 'frame_dir': None, 'time': 0.0, 'path_len': 0.0,
                'had_solver_failure': False, 'nmpc_fail_count': 0, 'min_dist_approach': float('inf')}

    frame_dir = None
    if save_frames and PLOTTING_AVAILABLE and results_dir:
        frame_dir = os.path.join(results_dir, f"frames_ep{episode_idx}_{mode}")
        if os.path.exists(frame_dir): shutil.rmtree(frame_dir)
        os.makedirs(frame_dir, exist_ok=True)

    prev_all_sigmas = np.full(const.K, const.SIGMA_INIT)
    prev_closest_indices = set()
    prev_h_dyn_values = []  # Full K*N array from NMPC
    prev_h_stat_values = []  # Static CBF values from NMPC

    # Warm-up: run one prediction pass so the initial RL state sees real predictor output
    # (not all-zero paths from uninitialized obstacle objects)
    for i, obs in enumerate(dynamic_obstacles):
        obs.predict_future_path(sigma_vals=np.full(const.N, const.SIGMA_BOUND_LOWER),
                                static_obstacles=static_obstacles, dynamic_obstacles=dynamic_obstacles)
    
    ep_reward = 0
    prev_dist = np.linalg.norm(robot.state[:2] - goal.state)
    done = False
    control_hist, h_dyn_hist, h_stat_hist, cost_hist, nmpc_fail_hist = [], [], [], [], []
    last_successful_solve = None
    final_result = "Timeout"
    steps = const.MAX_SIM_STEPS
    min_dist_approach = float('inf')  # Track closest approach to any dynamic obstacle

    for t in range(const.MAX_SIM_STEPS):
        # 1. Action & Prediction
        if mode in ['SAC', 'PPO', 'DDPG']:
            sigma_grid = np.full((const.K, const.N), const.SIGMA_BOUND_LOWER)
            closest_indices = env_utils.get_closest_dynamic_obstacle_indices(robot, dynamic_obstacles, const.K_CLOSEST)
            sigma_closest_raw = np.zeros(const.K_CLOSEST)
            
            for action_idx, obs_idx in enumerate(closest_indices):
                obs = dynamic_obstacles[obs_idx]
                prev_sig_i = prev_all_sigmas[obs_idx]
                h_val_i = min(prev_h_dyn_values[obs_idx * const.N : (obs_idx + 1) * const.N]) if len(prev_h_dyn_values) == const.K * const.N else 0.0
                h_stat_val_i = min(prev_h_stat_values) if prev_h_stat_values else 0.0
                
                state_i = env_utils.get_single_obs_rl_state(robot, goal, obs, static_obstacles, path, prev_sig_i, h_val_i, h_stat_val_i)
                action_i = agent.select_action(state_i, evaluate=True)
                
                sig_val = (action_i[0] + 1.0) / 2.0 * (const.SIGMA_BOUND_UPPER - const.SIGMA_BOUND_LOWER) + const.SIGMA_BOUND_LOWER
                sig_val = np.clip(sig_val, const.SIGMA_BOUND_LOWER, const.SIGMA_BOUND_UPPER)  # Safety clamp
                sigma_closest_raw[action_idx] = sig_val
                sigma_grid[obs_idx] = sig_val

            for i, obs in enumerate(dynamic_obstacles):
                obs.update_state(const.DT, static_obstacles, const.X_LIM, const.Y_LIM, dynamic_obstacles)
                obs.predict_future_path(sigma_vals=sigma_grid[i], static_obstacles=static_obstacles, dynamic_obstacles=dynamic_obstacles)
                
        elif mode == 'CONST_LOW':
            for obs in dynamic_obstacles:
                obs.update_state(const.DT, static_obstacles, const.X_LIM, const.Y_LIM, dynamic_obstacles)
                obs.predict_future_path(sigma_vals=np.full(const.N, const.SIGMA_BOUND_LOWER), static_obstacles=static_obstacles, dynamic_obstacles=dynamic_obstacles)
                
        elif mode == 'CONST_HIGH':
            for obs in dynamic_obstacles:
                obs.update_state(const.DT, static_obstacles, const.X_LIM, const.Y_LIM, dynamic_obstacles)
                obs.predict_future_path(sigma_vals=np.full(const.N, const.SIGMA_BOUND_UPPER), static_obstacles=static_obstacles, dynamic_obstacles=dynamic_obstacles)

        # 2. Replan
        should_replan = False
        if path is not None:
            dist_p = np.min(np.linalg.norm(path - robot.state[:2], axis=1))
            if dist_p > const.PATH_DEVIATION_THRESHOLD:
                should_replan = True
        else:
             should_replan = True
             
        if should_replan:
            planner.start = robot.state[:2]
            new_path = planner.plan()
            if new_path is not None:
                path = new_path
            elif path is None:
                # If we don't have a previous path and planner fails, use straight line
                dist_to_goal = np.linalg.norm(goal.state - robot.state[:2])
                num_points = max(2, int(dist_to_goal / const.PATH_RESOLUTION))
                x_pts = np.linspace(robot.state[0], goal.state[0], num_points)
                y_pts = np.linspace(robot.state[1], goal.state[1], num_points)
                path = np.column_stack((x_pts, y_pts))
            # If new_path is None but we have path, we keep using old path (persistence)

        # 3. NMPC
        u_opt = np.array([0.0, 0.0])
        x_pred, hd, hs, c, nmpc_success, ipopt_status = None, [], [], 0.0, False, 'no_path'
        if path is not None:
            x_ref = env_utils.generate_reference_path(robot.state, path)
            u_opt, x_pred, hd, hs, w_opt, c, nmpc_success, ipopt_status = nmpc_solver(robot.state, x_ref, dynamic_obstacles, static_obstacles, initial_guess=last_successful_solve)
            if nmpc_success and u_opt is not None:
                last_successful_solve = w_opt
            else:
                u_opt = np.array([0.0, 0.0])  # Stop — episode will terminate

        # Distinguish infeasible (terminal) from non-convergence (non-fatal)
        nmpc_infeasible = (not nmpc_success) and ipopt_status in ('Infeasible_Problem_Detected', 'Restoration_Failed', 'exception')

        prev_h_dyn_values = hd  # Update for next step's state feature
        prev_h_stat_values = hs
        robot.update_state(u_opt, const.DT)
        
        # 4. Status
        collided, _, _ = env_utils.check_collision(robot, dynamic_obstacles, static_obstacles)
        goal_reached = np.linalg.norm(robot.state[:2] - goal.state) < const.GOAL_RADIUS
        
        # Track minimum distance of approach to any dynamic obstacle
        for dobs in dynamic_obstacles:
            d = np.linalg.norm(robot.state[:2] - dobs.true_state[:2]) - robot.radius - dobs.radius
            if d < min_dist_approach:
                min_dist_approach = d
        
        reward = env_utils.calculate_reward(robot, goal, collided, goal_reached, t, prev_dist, h_dyn_values=hd, h_stat_values=hs, nmpc_failure=nmpc_infeasible)
        
        # Consistent Sigma Penalty across agent and baseline evaluations
        sigma_penalty = 0.0
        if mode in ['SAC', 'PPO', 'DDPG']:
            tracked_indices = set(closest_indices)
            overlapping_indices = tracked_indices.intersection(prev_closest_indices)
            
            if len(overlapping_indices) > 0:
                diff_sum = 0.0
                for idx_in_action, idx_in_list in enumerate(closest_indices):
                    if idx_in_list in overlapping_indices:
                        diff_sum += abs(sigma_closest_raw[idx_in_action] - prev_all_sigmas[idx_in_list])
                
                sigma_penalty = const.SIGMA_CHANGE_PENALTY_WEIGHT * (diff_sum / len(overlapping_indices))
            
            # Update prev_all_sigmas from the FULL applied grid, not just the tracked subset.
            # Stale bookkeeping left obstacles that left top-K with their old sigma in the state features.
            prev_all_sigmas = sigma_grid[:, 0].copy()
            prev_closest_indices = tracked_indices
        # Baselines don't change their sigmas dynamically during evaluation, so their penalty is naturally 0.
        
        reward -= sigma_penalty
        ep_reward += reward
        
        if mode in ['SAC', 'PPO', 'DDPG']:
            pass # State is generated sequentially at start of next step
        
        prev_dist = np.linalg.norm(robot.state[:2] - goal.state)

        # Always record NMPC failure status (not just when saving frames)
        nmpc_fail_hist.append(not nmpc_success)

        # 5. Plotting
        if frame_dir:
            control_hist.append(u_opt); h_dyn_hist.append(min(hd) if hd else 0); h_stat_hist.append(min(hs) if hs else 0); cost_hist.append(c)
            try:
                plot_environment(robot, goal, static_obstacles, dynamic_obstacles, x_pred, path, control_hist, h_dyn_hist, h_stat_hist, cost_hist, 
                                 nmpc_fail_history=nmpc_fail_hist, save_path=os.path.join(frame_dir, f"frame_{t:03d}.png"))
            except: pass

        if collided: final_result = "Collision"; steps = t; break
        if goal_reached: final_result = "Success"; steps = t; break
        if nmpc_infeasible: final_result = "NMPC Fail"; steps = t; break

    # Calculate metrics
    path_len = 0.0
    if len(robot.trajectory) > 1:
        traj_arr = np.array(robot.trajectory)[:, :2]
        dists = np.linalg.norm(traj_arr[1:] - traj_arr[:-1], axis=1)
        path_len = np.sum(dists)
    
    time_taken = steps * const.DT
    
    # Restore noise std if it was modified
    const.OBSTACLE_POS_NOISE_STD = original_noise_std

    return {'success': final_result == "Success", 'steps': steps, 'result': final_result, 'reward': ep_reward, 'frame_dir': frame_dir, 'time': time_taken, 'path_len': path_len,
            'had_solver_failure': any(nmpc_fail_hist),
            'nmpc_fail_count': sum(nmpc_fail_hist),
            'min_dist_approach': min_dist_approach}

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode', type=str, required=True, choices=['test', 'compare', 'upper', 'lower'], help="Mode: test single agent OR compare vs baselines")
    parser.add_argument('--algo', type=str, default='sac', choices=['sac', 'ppo', 'ddpg'])
    parser.add_argument('--episodes', type=int, default=1)
    parser.add_argument('--env', type=str, default='speed_change', choices=ENV_CHOICES, help="Testing environment type")
    parser.add_argument('--pred_method', type=str, default='LSTM_ENSEMBLE')
    parser.add_argument('--log_dir', type=str, default=const.TESTING_LOG_DIR)
    parser.add_argument('--model_path', type=str, default=const.RL_MODEL_DIR)
    parser.add_argument('--seed', type=int, default=None, help="Random seed for reproducibility")
    
    parser.add_argument('--headless', action='store_true', help="Run in headless mode (no GIFs)")
    
    args = parser.parse_args()
    
    if args.seed is not None:
        random.seed(args.seed)
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(args.seed)
    const.PREDICTION_METHOD = args.pred_method
    # Set headless mode based on argument
    const.HEADLESS_MODE = args.headless
    
    predictor_module = get_predictor_module()
    
    # Initialize Agent
    agent_algo = args.algo.upper()
    dyn_feat_dim = const.DYN_OBS_BASE_FEAT_DIM + 3 * len(const.PRED_WAYPOINT_INDICES) + 1 # +1 for prev_sigma
    # UPDATED: Homogeneous Multi-Agent. 8 (robot) + L*4 (path) + 1 Obstacle Features + 2 (min_h_dyn + min_h_stat)
    state_dim = 8 + (const.L * 4) + dyn_feat_dim + 2
    action_dim = 1  # 1 scalar sigma per obstacle!
    
    if agent_algo == 'SAC':
        agent = SACAgent(state_dim, action_dim, max_action=1.0)
        filename = const.SAC_ACTOR_FILENAME
    elif agent_algo == 'PPO':
        agent = PPOAgent(state_dim, action_dim, const.PPO_LR, const.PPO_GAMMA, const.PPO_K_EPOCHS, const.PPO_EPS_CLIP)
        filename = const.PPO_POLICY_FILENAME
    elif agent_algo == 'DDPG':
        agent = DDPGAgent(state_dim, action_dim, max_action=1.0)
        filename = const.DDPG_ACTOR_FILENAME

    # Load Weights
    path = os.path.join(args.model_path, filename)
    try:
        agent.load(args.model_path)
        print(f"Loaded {agent_algo} from {path}")
    except:
        print(f"Error loading model from {path}. Testing random agent.")

    # --- Determine Mode & Output Directory ---
    mode = args.mode
    sub_folder = ""
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    env_label = args.env.capitalize().replace('_', '') if args.env != 'speed_change' else 'Speed_change'
    run_name = f"{env_label}_{agent_algo}_{args.pred_method}_{timestamp}"
    
    if mode == 'test':
        sub_folder = agent_algo.lower() # 'sac' or 'ppo' or 'ddpg'
    elif mode == 'upper':
        sub_folder = 'upper'
    elif mode == 'lower':
        sub_folder = 'lower'
    elif mode == 'compare':
        sub_folder = f"compare_{args.seed if args.seed is not None else 'random'}"
        
    final_log_dir = os.path.join(args.log_dir, run_name, sub_folder)
    os.makedirs(final_log_dir, exist_ok=True)
    print(f"Results will be saved to: {final_log_dir}")
    if args.headless:
        print("Running in headless mode - No GIFs will be generated.")

    # --- Helper: write statistics file (called after each episode for real-time updates) ---
    def write_statistics(filepath, stats_dict, log_lines, methods, total_eps, stats_dict_15=None):
        with open(filepath, 'w') as f:
            f.write("--- Experiment Summary ---\n")
            header = f"{'Method':<10} | {'Success':<8} | {'Col':<8} | {'NMPC Fail':<10} | {'Timeout':<8} | {'Avg Path':<10} | {'Avg Time':<10} | {'MDA Mean':<10} | {'MDA Std':<10} | {'SF(Succ)':<9} | {'SF(Col)':<9}\n"
            f.write(header)
            f.write("-" * len(header) + "\n")
            
            for key in methods:
                s = stats_dict[key]
                n = total_eps if total_eps > 0 else 1
                succ_rate = (s['success'] / n) * 100
                col_rate = (s['col'] / n) * 100
                nmpc_fail_rate = (s['nmpc_fail'] / n) * 100
                to_rate = (s['to'] / n) * 100
                avg_path = np.mean(s['path_lens']) if s['path_lens'] else 0.0
                avg_time = np.mean(s['times']) if s['times'] else 0.0
                mda_mean = np.mean(s['mda_vals']) if s['mda_vals'] else 0.0
                mda_std = np.std(s['mda_vals']) if s['mda_vals'] else 0.0
                
                line = f"{key:<10} | {succ_rate:>7.1f}% | {col_rate:>7.1f}% | {nmpc_fail_rate:>9.1f}% | {to_rate:>7.1f}% | {avg_path:>9.2f}m | {avg_time:>9.2f}s | {mda_mean:>9.3f}m | {mda_std:>9.3f}m | {s['sf_succ']:>9} | {s['sf_col']:>9}\n"
                f.write(line)
            f.write("--------------------------\n\n")
            
            if stats_dict_15 is not None:
                f.write("--- Experiment Summary (Episodes > 15 steps) ---\n")
                f.write(header)
                f.write("-" * len(header) + "\n")
                
                for key in methods:
                    s = stats_dict_15[key]
                    n = s['success'] + s['col'] + s['nmpc_fail'] + s['to']
                    n_display = n if n > 0 else 1
                    succ_rate = (s['success'] / n_display) * 100
                    col_rate = (s['col'] / n_display) * 100
                    nmpc_fail_rate = (s['nmpc_fail'] / n_display) * 100
                    to_rate = (s['to'] / n_display) * 100
                    avg_path = np.mean(s['path_lens']) if s['path_lens'] else 0.0
                    avg_time = np.mean(s['times']) if s['times'] else 0.0
                    mda_mean = np.mean(s['mda_vals']) if s['mda_vals'] else 0.0
                    mda_std = np.std(s['mda_vals']) if s['mda_vals'] else 0.0
                    
                    line = f"{key:<10} | {succ_rate:>7.1f}% | {col_rate:>7.1f}% | {nmpc_fail_rate:>9.1f}% | {to_rate:>7.1f}% | {avg_path:>9.2f}m | {avg_time:>9.2f}s | {mda_mean:>9.3f}m | {mda_std:>9.3f}m | {s['sf_succ']:>9} | {s['sf_col']:>9}\n"
                    f.write(line)
                f.write("--------------------------\n\n")
            
            for line in log_lines: f.write(line + "\n")

    stats_file = os.path.join(final_log_dir, "statistics.txt")

    # --- Mode: Single Execution (Test/Upper/Lower) ---
    if mode in ['test', 'upper', 'lower']:
        target_mode = agent_algo if mode == 'test' else ('CONST_HIGH' if mode == 'upper' else 'CONST_LOW')
        print(f"--- Running {target_mode} ({args.episodes} episodes, env={args.env}) ---")
        
        log_lines = []
        if args.seed is not None:
            log_lines.append(f"Seed: {args.seed}")
            
        stats = {target_mode: {'success': 0, 'col': 0, 'nmpc_fail': 0, 'to': 0, 'steps': 0, 'path_lens': [], 'times': [], 'sf_succ': 0, 'sf_col': 0, 'mda_vals': []}}
        stats_15 = {target_mode: {'success': 0, 'col': 0, 'nmpc_fail': 0, 'to': 0, 'steps': 0, 'path_lens': [], 'times': [], 'sf_succ': 0, 'sf_col': 0, 'mda_vals': []}}

        valid_eps = 0
        attempts = 0
        while valid_eps < args.episodes:
            # Re-seed for consistency with compare mode
            if args.seed is not None:
                seed = args.seed + attempts
                random.seed(seed)
                np.random.seed(seed)
                torch.manual_seed(seed)
                if torch.cuda.is_available():
                    torch.cuda.manual_seed_all(seed)
            else:
                seed = np.random.randint(0, 100000)

            # For Upper/Lower, we don't need the agent
            episode_agent = agent if mode == 'test' else None
            res = run_episode(episode_agent, target_mode, predictor_module, save_frames=not args.headless, episode_idx=valid_eps, results_dir=final_log_dir, env_type=args.env)
            
            if res['result'] in ('Setup Fail', 'Planner Fail'):
                attempts += 1
                continue
                
            current_seed = seed
            mda_val = res.get('min_dist_approach', float('inf'))
            mda_str = f"{mda_val:.3f}m" if mda_val < float('inf') else "N/A"
            
            log_str = f"Ep {valid_eps} (Seed: {current_seed}): {target_mode}={res['result']}(R:{res['reward']:.1f}, S:{res['steps']}, T:{res['time']:.1f}s, P:{res['path_len']:.1f}m, MDA:{mda_str})"
            print(log_str)
            log_lines.append(log_str)

            s = stats[target_mode]
            if res['success']: 
                s['success'] += 1
                s['path_lens'].append(res['path_len'])
                s['times'].append(res['time'])
                if res.get('had_solver_failure'): s['sf_succ'] += 1
            elif res['result'] == 'Collision':
                s['col'] += 1
                if res.get('had_solver_failure'): s['sf_col'] += 1
            elif res['result'] == 'NMPC Fail':
                s['nmpc_fail'] += 1
            else:
                s['to'] += 1
            s['steps'] += res['steps']
            if mda_val < float('inf'):
                s['mda_vals'].append(mda_val)

            if res['steps'] > 15:
                s15 = stats_15[target_mode]
                if res['success']: 
                    s15['success'] += 1
                    s15['path_lens'].append(res['path_len'])
                    s15['times'].append(res['time'])
                    if res.get('had_solver_failure'): s15['sf_succ'] += 1
                elif res['result'] == 'Collision':
                    s15['col'] += 1
                    if res.get('had_solver_failure'): s15['sf_col'] += 1
                elif res['result'] == 'NMPC Fail':
                    s15['nmpc_fail'] += 1
                else:
                    s15['to'] += 1
                s15['steps'] += res['steps']
                if mda_val < float('inf'):
                    s15['mda_vals'].append(mda_val)
            
            if res['frame_dir'] and imageio:
                gif_path = os.path.join(final_log_dir, f"ep_{valid_eps}.gif")
                files = sorted(glob.glob(os.path.join(res['frame_dir'], "*.png")))
                if files: imageio.mimsave(gif_path, [imageio.imread(f) for f in files], fps=10)
                shutil.rmtree(res['frame_dir'])
                
            valid_eps += 1
            attempts += 1
            
            # Real-time stats write
            write_statistics(stats_file, stats, log_lines, [target_mode], valid_eps, stats_dict_15=stats_15)


    # --- Mode: Compare (Vs Baselines) ---
    elif mode == 'compare':
        print(f"--- Comparing {agent_algo} vs Baselines ({args.episodes} eps, env={args.env}) ---")
        stats = {k: {'success': 0, 'col': 0, 'nmpc_fail': 0, 'to': 0, 'steps': 0, 'path_lens': [], 'times': [], 'sf_succ': 0, 'sf_col': 0, 'mda_vals': []} for k in [agent_algo, 'LOW', 'HIGH']}
        stats_15 = {k: {'success': 0, 'col': 0, 'nmpc_fail': 0, 'to': 0, 'steps': 0, 'path_lens': [], 'times': [], 'sf_succ': 0, 'sf_col': 0, 'mda_vals': []} for k in [agent_algo, 'LOW', 'HIGH']}
        log_lines = []
        if args.seed is not None:
            log_lines.append(f"Seed: {args.seed}")

        valid_eps = 0
        attempts = 0
        while valid_eps < args.episodes:
            if args.seed is not None:
                seed = args.seed + attempts
            else:
                seed = np.random.randint(0, 100000)
            print(f"Episode {valid_eps} (Seed {seed})...", end='', flush=True)
            
            # Run 3 variations with same seed
            random.seed(seed); np.random.seed(seed)
            torch.manual_seed(seed); 
            if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
            res_agent = run_episode(agent, agent_algo, predictor_module, save_frames=not args.headless, episode_idx=valid_eps, results_dir=final_log_dir, env_type=args.env)
            
            random.seed(seed); np.random.seed(seed)
            torch.manual_seed(seed); 
            if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
            res_low = run_episode(None, 'CONST_LOW', predictor_module, save_frames=not args.headless, episode_idx=valid_eps, results_dir=final_log_dir, env_type=args.env)
            
            random.seed(seed); np.random.seed(seed)
            torch.manual_seed(seed); 
            if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
            res_high = run_episode(None, 'CONST_HIGH', predictor_module, save_frames=not args.headless, episode_idx=valid_eps, results_dir=final_log_dir, env_type=args.env)

            skip_results = ('Setup Fail', 'Planner Fail')
            if res_agent['result'] in skip_results or res_low['result'] in skip_results or res_high['result'] in skip_results:
                print(f"\rSkipping Seed {seed} due to {res_agent['result']}/{res_low['result']}/{res_high['result']}.             ")
                attempts += 1
                continue

            # Log with MDA
            def _mda_str(res):
                v = res.get('min_dist_approach', float('inf'))
                return f"{v:.3f}m" if v < float('inf') else "N/A"
            
            log_str = (f"Ep {valid_eps} (Seed: {seed}): "
                       f"{agent_algo}={res_agent['result']}(R:{res_agent['reward']:.1f}, S:{res_agent['steps']}, T:{res_agent['time']:.1f}s, P:{res_agent['path_len']:.1f}m, MDA:{_mda_str(res_agent)}), "
                       f"Low={res_low['result']}(R:{res_low['reward']:.1f}, S:{res_low['steps']}, T:{res_low['time']:.1f}s, P:{res_low['path_len']:.1f}m, MDA:{_mda_str(res_low)}), "
                       f"High={res_high['result']}(R:{res_high['reward']:.1f}, S:{res_high['steps']}, T:{res_high['time']:.1f}s, P:{res_high['path_len']:.1f}m, MDA:{_mda_str(res_high)})")
            print(f"\r{log_str}")
            log_lines.append(log_str)
            
            # Update Stats
            for key, res in zip([agent_algo, 'LOW', 'HIGH'], [res_agent, res_low, res_high]):
                if res['success']: 
                    stats[key]['success'] += 1
                    stats[key]['path_lens'].append(res['path_len'])
                    stats[key]['times'].append(res['time'])
                    if res.get('had_solver_failure'): stats[key]['sf_succ'] += 1
                elif res['result'] == 'Collision':
                    stats[key]['col'] += 1
                    if res.get('had_solver_failure'): stats[key]['sf_col'] += 1
                elif res['result'] == 'NMPC Fail':
                    stats[key]['nmpc_fail'] += 1
                else:
                    stats[key]['to'] += 1
                stats[key]['steps'] += res['steps']
                mda_val = res.get('min_dist_approach', float('inf'))
                if mda_val < float('inf'):
                    stats[key]['mda_vals'].append(mda_val)

                if res['steps'] > 15:
                    s15 = stats_15[key]
                    if res['success']: 
                        s15['success'] += 1
                        s15['path_lens'].append(res['path_len'])
                        s15['times'].append(res['time'])
                        if res.get('had_solver_failure'): s15['sf_succ'] += 1
                    elif res['result'] == 'Collision':
                        s15['col'] += 1
                        if res.get('had_solver_failure'): s15['sf_col'] += 1
                    elif res['result'] == 'NMPC Fail':
                        s15['nmpc_fail'] += 1
                    else:
                        s15['to'] += 1
                    s15['steps'] += res['steps']
                    if mda_val < float('inf'):
                        s15['mda_vals'].append(mda_val)

            # Make GIFs
            if imageio:
                for key, res in zip(['agent', 'low', 'high'], [res_agent, res_low, res_high]):
                    if res['frame_dir']:
                        gif_path = os.path.join(final_log_dir, f"ep_{valid_eps}_{key}.gif")
                        files = sorted(glob.glob(os.path.join(res['frame_dir'], "*.png")))
                        if files: imageio.mimsave(gif_path, [imageio.imread(f) for f in files], fps=15)
                        shutil.rmtree(res['frame_dir'])
                        
            valid_eps += 1
            attempts += 1
            
            # Real-time stats write
            write_statistics(stats_file, stats, log_lines, [agent_algo, 'LOW', 'HIGH'], valid_eps, stats_dict_15=stats_15)
        
        
    if PLOTTING_AVAILABLE:
        parse_and_plot_statistics(os.path.join(final_log_dir, "statistics.txt"), final_log_dir)
        print("Plots generated.")

if __name__ == "__main__":
    main()