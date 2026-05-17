import numpy as np
import random
import matplotlib.pyplot as plt
import constants as const
from utils_visibility_planner import VisibilityPlanner

class StaticObstacle:
    def __init__(self, x, y, w, h, is_wall=False, radius=None):
        self.center = np.array([x, y]); self.width = w; self.height = h
        self.is_wall = is_wall
        self._radius = radius if radius is not None else np.sqrt((w/2)**2 + (h/2)**2)

    @property
    def radius(self):
        """Conservative bounding-circle radius for circular CBF (interior obstacles only)."""
        return self._radius

def create_wall_obstacles(x_lim, y_lim, thickness=1.0):
    """
    Creates 4 static obstacles representing walls (tagged is_wall=True).
    These are NOT passed to the NMPC — wall avoidance is handled by state bounds lbx/ubx.
    """
    walls = []
    walls.append(StaticObstacle(x_lim/2.0, -thickness/2.0, x_lim + 2*thickness, thickness, is_wall=True))
    walls.append(StaticObstacle(x_lim/2.0, y_lim + thickness/2.0, x_lim + 2*thickness, thickness, is_wall=True))
    walls.append(StaticObstacle(-thickness/2.0, y_lim/2.0, thickness, y_lim + 2*thickness, is_wall=True))
    walls.append(StaticObstacle(x_lim + thickness/2.0, y_lim/2.0, thickness, y_lim + 2*thickness, is_wall=True))
    return walls

class Grid:
    def __init__(self, x_lim, y_lim, resolution, border_width=1):
        self.resolution = resolution
        self.x_lim = x_lim
        self.y_lim = y_lim
        self.grid_width = int(x_lim / resolution)
        self.grid_height = int(y_lim / resolution)
        self.cells = np.zeros((self.grid_width, self.grid_height), dtype=int)
        
        # Initialize a grid of resolution 1m by 1m (cell size is defined in constants.py) with a border buffer to prevent spawning near walls
        if border_width > 0:
            self.cells[0:border_width, :] = 1  # Left
            self.cells[-border_width:, :] = 1 # Right
            self.cells[:, 0:border_width] = 1  # Bottom
            self.cells[:, -border_width:] = 1 # Top

    def mark_rect_as_occupied(self, x_start, y_start, w_cells, h_cells, spawn_margin):
        # spawn_margin = const.ROBOT_RADIUS + const.D_SAFE + 0.5
        """Marks a rectangle plus a safety buffer as occupied."""
        buffer_cells = int(np.ceil(spawn_margin / self.resolution))
        
        x_start_buf = max(0, x_start - buffer_cells)
        y_start_buf = max(0, y_start - buffer_cells)
        x_end_buf = min(self.grid_width, x_start + w_cells + buffer_cells)
        y_end_buf = min(self.grid_height, y_start + h_cells + buffer_cells)
        
        self.cells[x_start_buf:x_end_buf, y_start_buf:y_end_buf] = 1

    def mark_circle_as_occupied(self, x, y, radius, spawn_margin):
        """Marks a circular area plus a safety buffer as occupied."""
        total_radius = radius + spawn_margin
        x_min_cell = int((x - total_radius) / self.resolution)
        x_max_cell = int((x + total_radius) / self.resolution)
        y_min_cell = int((y - total_radius) / self.resolution)
        y_max_cell = int((y + total_radius) / self.resolution)

        for i in range(max(0, x_min_cell), min(self.grid_width, x_max_cell + 1)):
            for j in range(max(0, y_min_cell), min(self.grid_height, y_max_cell + 1)):
                if 0 <= i < self.grid_width and 0 <= j < self.grid_height:
                    self.cells[i, j] = 1
    
    def find_free_rect_space(self, w_cells, h_cells):
        """Finds a top-left cell index for a free rectangular area."""
        candidates = []
        # grid_width and grid_height are number of cells in x and y directions
        # w_cells and h_cells are width and height of rectangular obstacles in cells
        for r in range(self.grid_width - w_cells + 1):
            for c in range(self.grid_height - h_cells + 1):
                if not np.any(self.cells[r:r+w_cells, c:c+h_cells]):
                    candidates.append((r, c))
        # Each candidate is a (x_start_pos, y_start_pos) tuple
        return random.choice(candidates) if candidates else None

    def find_random_free_cell(self):
        """Finds the indices of a random free cell."""
        free_cells = np.argwhere(self.cells == 0)
        return random.choice(free_cells) if len(free_cells) > 0 else None

    def plot(self):
        """Utility to visualize the grid occupancy."""
        plt.imshow(self.cells.T, origin='lower', cmap='Greys',
                   extent=(0, self.x_lim, 0, self.y_lim))
        plt.title('Grid Occupancy')
        plt.show()

# --- Helper for Static Feature Extraction ---
def get_nearest_static_vector(x, y, static_obstacles, x_lim, y_lim):
    """
    Calculates the vector (dx, dy) to the nearest static obstacle or wall.
    Used by the LSTM predictor and potentially for state features.
    """
    min_dist_sq = float('inf')
    best_dx = 0.0
    best_dy = 0.0
    
    # 1. Check Walls
    # Left (x=0)
    d = x
    if d*d < min_dist_sq: min_dist_sq = d*d; best_dx = -d; best_dy = 0
    # Right (x=x_lim)
    d = x_lim - x
    if d*d < min_dist_sq: min_dist_sq = d*d; best_dx = d; best_dy = 0
    # Bottom (y=0)
    d = y
    if d*d < min_dist_sq: min_dist_sq = d*d; best_dx = 0; best_dy = -d
    # Top (y=y_lim)
    d = y_lim - y
    if d*d < min_dist_sq: min_dist_sq = d*d; best_dx = 0; best_dy = d
        
    # 2. Check Static Obstacles (interior only — walls are handled above via coordinate checks)
    for obs in static_obstacles:
        if getattr(obs, 'is_wall', False):
            # Walls: point-to-axis-aligned-segment distance (correct for long thin wall)
            half_w = obs.width / 2.0
            half_h = obs.height / 2.0
            cx, cy = obs.center
            closest_x = max(cx - half_w, min(x, cx + half_w))
            closest_y = max(cy - half_h, min(y, cy + half_h))
            dx = closest_x - x
            dy = closest_y - y
        else:
            # Interior circular obstacles: vector from point to circle center
            dx = obs.center[0] - x
            dy = obs.center[1] - y
            dist = np.sqrt(dx*dx + dy*dy)
            # Clamp to surface: the nearest point on the circle is at distance (dist - radius)
            if dist > 0:
                # Vector points FROM (x,y) TOWARD center, magnitude = dist-to-surface
                surface_dist = dist - obs.radius
                dx = (dx / dist) * surface_dist
                dy = (dy / dist) * surface_dist
            else:
                dx, dy = 0.0, 0.0
        
        dist_sq = dx*dx + dy*dy
        if dist_sq < min_dist_sq:
            min_dist_sq = dist_sq
            best_dx = dx
            best_dy = dy

    return np.array([best_dx, best_dy])

def calculate_ttc_and_risk(robot, obs):
    """
    Calculates Time-to-Collision (TTC) based on relative position and velocity.
    Returns: ttc (float), is_approaching (bool), rel_x, rel_y, ovx, ovy
    """
    rx, ry, rtheta = robot.state
    rvx = robot.v * np.cos(rtheta)
    rvy = robot.v * np.sin(rtheta)
    
    ox, oy = obs.measured_state[:2]
    ov = obs.velocity
    otheta = obs.measured_state[2]
    ovx = ov * np.cos(otheta)
    ovy = ov * np.sin(otheta)
    
    # Relative Position (Obstacle - Robot)
    px_rel = ox - rx
    py_rel = oy - ry
    
    # Relative Velocity (Obstacle - Robot)
    # Using v_obs - v_robot means we are looking at obstacle in robot's frame (if robot was origin)
    vx_rel = ovx - rvx
    vy_rel = ovy - rvy
    
    dist = np.sqrt(px_rel**2 + py_rel**2)
    
    # Projection of relative velocity onto relative position vector
    # d(dist^2)/dt = 2 * p_rel . v_rel
    proj = px_rel * vx_rel + py_rel * vy_rel
    
    ttc = float('inf')
    is_approaching = 0.0
    
    if proj < 0:
        # Distance is decreasing
        # Closing speed is component of v_rel opposed to p_rel
        # closing_speed = - (v_rel . p_rel) / |p_rel|
        closing_speed = -proj / (dist + 1e-6)
        ttc = dist / (closing_speed + 1e-6)
        is_approaching = 1.0
        
    return ttc, is_approaching, px_rel, py_rel, ovx, ovy

def get_closest_dynamic_obstacle_indices(robot, dynamic_obstacles, k=const.K_CLOSEST):
    """
    Returns the indices of the k most dangerous (lowest TTC) dynamic obstacles.
    """
    risks = []
    for i, obs in enumerate(dynamic_obstacles):
        ttc, _, _, _, _, _ = calculate_ttc_and_risk(robot, obs)
        # Use TTC as the sort key. Lower TTC = Higher Risk.
        # If TTC is infinite (moving away), fall back to distance
        dist = np.linalg.norm(robot.state[:2] - obs.measured_state[:2])
        risks.append({'index': i, 'ttc': ttc, 'dist': dist})
    
    # Sort: Primary = TTC (Ascending), Secondary = Distance (Ascending)
    risks.sort(key=lambda x: (x['ttc'], x['dist']))
    
    # Return top k indices
    indices = [item['index'] for item in risks[:k]]
    return indices

# --- First-Order Robot Class ---
class Robot:
    def __init__(self, x, y, theta):
        self.state = np.array([x, y, theta], dtype=np.float32)
        self.radius = const.ROBOT_RADIUS
        self.trajectory = [self.state.copy()]
        self.measured_state = self.state.copy()
        self.measured_trajectory = [self.measured_state.copy()]
        self.v = 0.0 # Track current linear velocity

    def measure(self):
        noise = np.random.normal(0, const.ROBOT_POS_NOISE_STD, 2)
        self.measured_state[0] = self.state[0] + noise[0]
        self.measured_state[1] = self.state[1] + noise[1]
        self.measured_state[2] = self.state[2]
        self.measured_trajectory.append(self.measured_state.copy())

    def update_state(self, u, dt):
        v = np.clip(u[0], -const.MAX_LINEAR_VEL, const.MAX_LINEAR_VEL)
        self.v = v # Update stored velocity
        w = np.clip(u[1], -const.MAX_ANGULAR_VEL, const.MAX_ANGULAR_VEL)
        self.state[0] += dt * v * np.cos(self.state[2])
        self.state[1] += dt * v * np.sin(self.state[2])
        self.state[2] += dt * w
        self.state[2] = (self.state[2] + np.pi) % (2 * np.pi) - np.pi
        self.trajectory.append(self.state.copy())
        self.measure()

class Goal:
    def __init__(self, x, y):
        self.state = np.array([x, y])
        self.radius = const.GOAL_RADIUS

# --- Dynamic Obstacle with Stochastic Bounce ---
class DynamicObstacle:
    def __init__(self, x, y, predictor_module):
        self.true_state = np.array([x, y, np.random.uniform(-np.pi, np.pi)])
        self.velocity = np.random.uniform(const.MIN_D_OBS_VEL, const.MAX_D_OBS_VEL)
        self.radius = const.D_OBS_R
        self.turn_rate = np.random.normal(0.0, 0.05)  # Slowly varying turn-rate
        self.turn_rate_noise_scale = 1.0  # Multiplier for AR(1) noise (4.0 for high_turn env)
        self.measured_state = self.true_state.copy()
        self.cov = np.diag([const.OBSTACLE_POS_NOISE_STD**2, const.OBSTACLE_POS_NOISE_STD**2])
        self.predicted_path = np.zeros((2, const.N + 1))
        self.predicted_cov = [np.zeros((2,2)) for _ in range(const.N + 1)]
        self.sigma_bounds = np.zeros(const.N + 1)
        self.true_trajectory = [self.true_state.copy()]
        self.measure()
        self.measured_trajectory = [self.measured_state.copy()]
        self.predictor = predictor_module
        self.history_buffer = [] 

    def measure(self):
        noise = np.random.normal(0, const.OBSTACLE_POS_NOISE_STD, 2)
        self.measured_state[:2] = self.true_state[:2] + noise
        self.measured_state[2] = self.true_state[2]
        self.cov = np.diag([const.OBSTACLE_POS_NOISE_STD**2, const.OBSTACLE_POS_NOISE_STD**2])

    def update_state(self, dt, static_obstacles, x_lim, y_lim, other_dynamic_obstacles=None):
        curr_x, curr_y, curr_theta = self.true_state
        vx = self.velocity * np.cos(curr_theta)
        vy = self.velocity * np.sin(curr_theta)
        next_x = curr_x + dt * vx
        next_y = curr_y + dt * vy
        collision = False
        new_theta = curr_theta

        if next_x < self.radius: 
            next_x = self.radius
            base_angle = np.pi - curr_theta
            new_theta = base_angle + np.random.normal(0, const.BOUNCE_ANGLE_STD)
            collision = True
        elif next_x > x_lim - self.radius: 
            next_x = x_lim - self.radius
            base_angle = np.pi - curr_theta
            new_theta = base_angle + np.random.normal(0, const.BOUNCE_ANGLE_STD)
            collision = True
            
        if next_y < self.radius: 
            next_y = self.radius
            base_angle = -curr_theta
            new_theta = base_angle + np.random.normal(0, const.BOUNCE_ANGLE_STD)
            collision = True
        elif next_y > y_lim - self.radius: 
            next_y = y_lim - self.radius
            base_angle = -curr_theta
            new_theta = base_angle + np.random.normal(0, const.BOUNCE_ANGLE_STD)
            collision = True

        if not collision:
            for obs in static_obstacles:
                if getattr(obs, 'is_wall', False):
                    closest_x = np.clip(next_x, obs.center[0] - obs.width/2, obs.center[0] + obs.width/2)
                    closest_y = np.clip(next_y, obs.center[1] - obs.height/2, obs.center[1] + obs.height/2)
                    if np.sqrt((next_x - closest_x)**2 + (next_y - closest_y)**2) < self.radius:
                        dx = next_x - obs.center[0]; dy = next_y - obs.center[1]
                        if abs(dx)/obs.width > abs(dy)/obs.height: 
                             new_theta = (np.pi - curr_theta) + np.random.normal(0, const.BOUNCE_ANGLE_STD)
                        else: 
                             new_theta = (-curr_theta) + np.random.normal(0, const.BOUNCE_ANGLE_STD)
                        collision = True; break
                else:
                    dist = np.linalg.norm([next_x - obs.center[0], next_y - obs.center[1]])
                    if dist < self.radius + obs.radius:
                        # Circle reflection mechanics based on normal vector
                        nx = (next_x - obs.center[0]) / dist
                        ny = (next_y - obs.center[1]) / dist
                        vx, vy = self.velocity * np.cos(curr_theta), self.velocity * np.sin(curr_theta)
                        dot = vx * nx + vy * ny
                        vx_new = vx - 2 * dot * nx
                        vy_new = vy - 2 * dot * ny
                        new_theta = np.arctan2(vy_new, vx_new) + np.random.normal(0, const.BOUNCE_ANGLE_STD)
                        collision = True; break
        
        if not collision and other_dynamic_obstacles:
            for other in other_dynamic_obstacles:
                if other is self: continue
                dist = np.linalg.norm([next_x - other.true_state[0], next_y - other.true_state[1]])
                if dist < (self.radius + other.radius):
                    new_theta = curr_theta + np.pi + np.random.normal(0, 0.1) 
                    collision = True; break

        if collision:
            next_x, next_y = curr_x, curr_y
            self.turn_rate = 0.0  # Reset turn-rate on bounce to avoid re-entering obstacle
        else:
            # Smooth turn-rate update: AR(1) process ω_{t+1} = ρ·ω_t + ε_t
            # Only apply when no collision — bounce sets its own heading
            self.turn_rate = 0.95 * self.turn_rate + np.random.normal(0.0, 0.02 * self.turn_rate_noise_scale)
            new_theta = curr_theta + self.turn_rate * dt

        self.true_state[0] = next_x
        self.true_state[1] = next_y
        self.true_state[2] = new_theta 
        self.measure()
        self.true_trajectory.append(self.true_state.copy())
        self.measured_trajectory.append(self.measured_state.copy())
        
        static_vec = get_nearest_static_vector(self.true_state[0], self.true_state[1], static_obstacles, x_lim, y_lim)
        if other_dynamic_obstacles:
            # Find nearest neighbor (other than self)
            min_dist = float('inf')
            nearest_feat = np.array([0.0, 0.0, 0.0, 0.0])
            
            for o_temp in other_dynamic_obstacles:
                if o_temp is self: continue
                
                # Use measured state for realistic assumption
                dx = o_temp.measured_state[0] - self.measured_state[0]
                dy = o_temp.measured_state[1] - self.measured_state[1]
                dist = np.sqrt(dx**2 + dy**2)
                
                if dist < min_dist:
                    min_dist = dist
                    # Use True/Measured Velocity Directly
                    nvx = o_temp.velocity * np.cos(o_temp.measured_state[2])
                    nvy = o_temp.velocity * np.sin(o_temp.measured_state[2])
                    nearest_feat = np.array([dx, dy, nvx, nvy])
            
            all_pos = nearest_feat.tolist()
        else:
            all_pos = [0.0, 0.0, 0.0, 0.0]
        
        # Ego Velocity from Internal State
        eff_vx = self.velocity * np.cos(self.true_state[2])
        eff_vy = self.velocity * np.sin(self.true_state[2])

        current_feat = [self.true_state[0], self.true_state[1], eff_vx, eff_vy, static_vec[0], static_vec[1]]
        current_feat.extend(all_pos)
        self.history_buffer.append(current_feat)
        if len(self.history_buffer) > const.LSTM_SEQ_LEN + 1: self.history_buffer.pop(0)

    def predict_future_path(self, sigma_vals=None, static_obstacles=None, dynamic_obstacles=None):
        current_state_aug = [self.measured_state[0], self.measured_state[1], self.measured_state[2], self.velocity]
        means, covs = self.predictor.predict(self.history_buffer, current_state_aug, static_obstacles, dynamic_obstacles, self_obs=self)
        self.predicted_path = means
        self.predicted_cov = covs
        if sigma_vals is not None:
             s = np.clip(sigma_vals, const.SIGMA_BOUND_LOWER, const.SIGMA_BOUND_UPPER)
             self.sigma_bounds[1:] = s; self.sigma_bounds[0] = s[0] 
        else:
             self.sigma_bounds = np.ones(const.N + 1)

def setup_environment(grid, predictor_mod):
    spawn_margin = const.ROBOT_RADIUS + const.D_SAFE + const.STATIC_OBS_SPACING_ADDITION
    static_obstacles = []
    
    # Add boundary walls
    static_obstacles.extend(create_wall_obstacles(const.X_LIM, const.Y_LIM))
    
    for _ in range(const.L):
        r = np.random.uniform(2.5, 5.0)
        w, h = 2*r, 2*r
        w_cells, h_cells = int(np.ceil(w/grid.resolution)), int(np.ceil(h/grid.resolution))
        pos = grid.find_free_rect_space(w_cells, h_cells)
        if pos:
            x_start, y_start = pos 
            center_x = (x_start+w_cells/2)*grid.resolution
            center_y = (y_start+h_cells/2)*grid.resolution
            obstacle = StaticObstacle(center_x, center_y, w, h, is_wall=False, radius=r) 
            static_obstacles.append(obstacle)
            grid.mark_rect_as_occupied(x_start, y_start, w_cells, h_cells, spawn_margin)
            
    dynamic_obstacles = []
    for _ in range(const.K):
        obs_pos = grid.find_random_free_cell()
        if obs_pos is not None:
            ox, oy = (obs_pos+0.5)*grid.resolution
            dynamic_obstacles.append(DynamicObstacle(ox, oy, predictor_module=predictor_mod))
            grid.mark_circle_as_occupied(ox, oy, const.D_OBS_R, spawn_margin)
            
    goal_pos = grid.find_random_free_cell()
    if goal_pos is None: raise Exception("No space for goal.")
    gx, gy = (goal_pos+0.5)*grid.resolution
    goal=Goal(gx,gy)
    grid.mark_circle_as_occupied(gx, gy, goal.radius, spawn_margin)
    
    robot=None
    for _ in range(100):
        robot_pos = grid.find_random_free_cell()
        if robot_pos is not None:
            rx,ry=(robot_pos+0.5)*grid.resolution
            if (np.linalg.norm([rx-gx,ry-gy]) >= const.MIN_START_GOAL_DIST):
                robot=Robot(rx,ry,np.random.uniform(-np.pi, np.pi))
                grid.mark_circle_as_occupied(rx,ry,robot.radius, spawn_margin)
                break
    if robot is None: raise Exception("Could not place robot.")
    return robot, goal, static_obstacles, dynamic_obstacles

def setup_cluttered_environment(grid, predictor_mod, num_extra=12):
    """
    Standard environment + extra small circular static obstacles.
    Dynamic obstacles bounce off these frequently → more stochasticity.
    """
    robot, goal, static_obstacles, dynamic_obstacles = setup_environment(grid, predictor_mod)
    spawn_margin = const.ROBOT_RADIUS + const.D_SAFE + const.STATIC_OBS_SPACING_ADDITION
    
    added = 0
    attempts = 0
    max_attempts = 200
    while added < num_extra and attempts < max_attempts:
        r = np.random.uniform(0.5, 1.5)
        w_cells = int(np.ceil(2*r / grid.resolution))
        h_cells = w_cells
        pos = grid.find_free_rect_space(w_cells, h_cells)
        if pos is not None:
            x_start, y_start = pos
            cx = (x_start + w_cells/2) * grid.resolution
            cy = (y_start + h_cells/2) * grid.resolution
            # Don't place too close to robot or goal
            if (np.linalg.norm([cx - robot.state[0], cy - robot.state[1]]) > 2*r + const.ROBOT_RADIUS + const.D_SAFE and
                np.linalg.norm([cx - goal.state[0], cy - goal.state[1]]) > 2*r + const.GOAL_RADIUS + const.D_SAFE):
                obs = StaticObstacle(cx, cy, 2*r, 2*r, is_wall=False, radius=r)
                static_obstacles.append(obs)
                grid.mark_rect_as_occupied(x_start, y_start, w_cells, h_cells, spawn_margin)
                added += 1
        attempts += 1
    
    print(f"Cluttered env: added {added} small static obstacles (total static: {len(static_obstacles)})")
    return robot, goal, static_obstacles, dynamic_obstacles

def setup_zigzag_environment(grid, predictor_mod):
    """
    Zig-zag corridor environment: staggered barrier walls made of circular obstacles
    plus small obstacles scattered in the corridor.
    """
    spawn_margin_full = const.ROBOT_RADIUS + const.D_SAFE + const.STATIC_OBS_SPACING_ADDITION
    # Smaller spawn margin for barriers — they ARE the walls, so we only need
    # enough clearance to prevent spawning inside them, not generous spacing.
    barrier_spawn_margin = const.ROBOT_RADIUS + const.D_SAFE  # 1.25m
    static_obstacles = []
    
    # Add boundary walls
    static_obstacles.extend(create_wall_obstacles(const.X_LIM, const.Y_LIM))
    
    # Create zig-zag barriers using circular obstacles arranged in lines
    # Map is 45x45.  3 barriers to leave enough free space.
    barrier_r = 1.5  # Radius of each obstacle forming the barrier
    barrier_spacing = 3.5  # Spacing between obstacle centers along barrier
    
    # Barriers alternate left-anchored and right-anchored
    # Each barrier extends ~55% across the map, leaving a ~45% gap for passage
    barrier_configs = [
        # (y_center, x_start, x_end) 
        (11.0,  4.0,  28.0),   # Left-anchored, gap on right
        (22.0, 17.0, 41.0),   # Right-anchored, gap on left
        (33.0,  4.0,  28.0),   # Left-anchored, gap on right
    ]
    
    for y_center, x_start, x_end in barrier_configs:
        x = x_start + barrier_r
        while x < x_end - barrier_r:
            obs = StaticObstacle(x, y_center, 2*barrier_r, 2*barrier_r, is_wall=False, radius=barrier_r)
            static_obstacles.append(obs)
            # Mark on grid with small spawn margin (barrier walls)
            grid.mark_circle_as_occupied(x, y_center, barrier_r, barrier_spawn_margin)
            x += barrier_spacing
    
    # Add ~6 small obstacles scattered in the corridors for extra challenge
    small_added = 0
    small_max = 6
    attempts = 0
    while small_added < small_max and attempts < 150:
        r = np.random.uniform(0.5, 1.2)
        w_cells = int(np.ceil(2*r / grid.resolution))
        h_cells = w_cells
        pos = grid.find_free_rect_space(w_cells, h_cells)
        if pos is not None:
            x_start, y_start = pos
            cx = (x_start + w_cells/2) * grid.resolution
            cy = (y_start + h_cells/2) * grid.resolution
            obs = StaticObstacle(cx, cy, 2*r, 2*r, is_wall=False, radius=r)
            static_obstacles.append(obs)
            grid.mark_circle_as_occupied(cx, cy, r, barrier_spawn_margin)
            small_added += 1
        attempts += 1
    
    # Place dynamic obstacles (use smaller margin to fit more in corridor)
    dynamic_obstacles = []
    for _ in range(const.K):
        obs_pos = grid.find_random_free_cell()
        if obs_pos is not None:
            ox, oy = (obs_pos+0.5)*grid.resolution
            dynamic_obstacles.append(DynamicObstacle(ox, oy, predictor_module=predictor_mod))
            grid.mark_circle_as_occupied(ox, oy, const.D_OBS_R, barrier_spawn_margin)
    
    # Place goal
    goal_pos = grid.find_random_free_cell()
    if goal_pos is None: raise Exception("No space for goal in zigzag env.")
    gx, gy = (goal_pos+0.5)*grid.resolution
    goal = Goal(gx, gy)
    grid.mark_circle_as_occupied(gx, gy, goal.radius, barrier_spawn_margin)
    
    # Place robot (ensure minimum distance from goal)
    robot = None
    for _ in range(200):
        robot_pos = grid.find_random_free_cell()
        if robot_pos is not None:
            rx, ry = (robot_pos+0.5)*grid.resolution
            if np.linalg.norm([rx-gx, ry-gy]) >= const.MIN_START_GOAL_DIST:
                robot = Robot(rx, ry, np.random.uniform(-np.pi, np.pi))
                grid.mark_circle_as_occupied(rx, ry, robot.radius, barrier_spawn_margin)
                break
    if robot is None: raise Exception("Could not place robot in zigzag env.")
    
    print(f"Zigzag env: {len(static_obstacles)} static obstacles, {len(dynamic_obstacles)} dynamic, {small_added} small extras")
    return robot, goal, static_obstacles, dynamic_obstacles

def setup_dense_dynamic_environment(grid, predictor_mod):
    """
    Dense dynamic obstacles: 20 dynamic obstacles in the same 45x45m arena.
    Forces frequent close encounters where adaptive sigma should matter.
    Uses standard L=3 static obstacles.
    """
    spawn_margin = const.ROBOT_RADIUS + const.D_SAFE + const.STATIC_OBS_SPACING_ADDITION
    static_obstacles = []
    
    # Add boundaries + standard static obstacles
    static_obstacles.extend(create_wall_obstacles(const.X_LIM, const.Y_LIM))
    
    for _ in range(const.L):
        r = np.random.uniform(const.STATIC_OBS_R_MIN, const.STATIC_OBS_R_MAX)
        w_cells = int(np.ceil(2*r / grid.resolution))
        h_cells = w_cells
        pos = grid.find_free_rect_space(w_cells, h_cells)
        if pos is not None:
            x_start, y_start = pos
            cx = (x_start + w_cells/2) * grid.resolution
            cy = (y_start + h_cells/2) * grid.resolution
            obs = StaticObstacle(cx, cy, 2*r, 2*r, is_wall=False, radius=r)
            static_obstacles.append(obs)
            grid.mark_rect_as_occupied(x_start, y_start, w_cells, h_cells, spawn_margin)
    
    # 20 dynamic obstacles (2x the standard K=10)
    num_dynamic = 20
    dynamic_obstacles = []
    for _ in range(num_dynamic):
        obs_pos = grid.find_random_free_cell()
        if obs_pos is not None:
            ox, oy = (obs_pos+0.5)*grid.resolution
            dynamic_obstacles.append(DynamicObstacle(ox, oy, predictor_module=predictor_mod))
            grid.mark_circle_as_occupied(ox, oy, const.D_OBS_R, spawn_margin)
    
    # Place goal
    goal_pos = grid.find_random_free_cell()
    if goal_pos is None: raise Exception("No space for goal in dense_dynamic env.")
    gx, gy = (goal_pos+0.5)*grid.resolution
    goal = Goal(gx, gy)
    grid.mark_circle_as_occupied(gx, gy, goal.radius, spawn_margin)
    
    # Place robot
    robot = None
    for _ in range(200):
        robot_pos = grid.find_random_free_cell()
        if robot_pos is not None:
            rx, ry = (robot_pos+0.5)*grid.resolution
            if np.linalg.norm([rx-gx, ry-gy]) >= const.MIN_START_GOAL_DIST:
                robot = Robot(rx, ry, np.random.uniform(-np.pi, np.pi))
                grid.mark_circle_as_occupied(rx, ry, robot.radius, spawn_margin)
                break
    if robot is None: raise Exception("Could not place robot in dense_dynamic env.")
    
    print(f"Dense dynamic env: {len(static_obstacles)} static, {len(dynamic_obstacles)} dynamic obstacles")
    return robot, goal, static_obstacles, dynamic_obstacles

def setup_narrow_corridor_environment(grid, predictor_mod):
    """
    Narrow corridor: two long walls create a ~12m wide corridor down the middle.
    6 dynamic obstacles placed inside the corridor.
    Robot MUST navigate close to dynamic obstacles — constant sigma is insufficient.
    """
    spawn_margin = const.ROBOT_RADIUS + const.D_SAFE + const.STATIC_OBS_SPACING_ADDITION
    barrier_spawn_margin = const.ROBOT_RADIUS + const.D_SAFE
    static_obstacles = []
    
    # Add boundary walls
    static_obstacles.extend(create_wall_obstacles(const.X_LIM, const.Y_LIM))
    
    # Create two long walls forming a corridor through the center of the map
    # Map is 45x45. Corridor runs vertically (along Y) in the center.
    # Corridor: x from ~16.5 to ~28.5 (12m wide)
    barrier_r = 1.5
    barrier_spacing = 3.0
    
    # Left wall: x ≈ 16.5, running from y=4 to y=41
    left_wall_x = 16.5
    y = 4.0 + barrier_r
    while y < 41.0 - barrier_r:
        obs = StaticObstacle(left_wall_x, y, 2*barrier_r, 2*barrier_r, is_wall=False, radius=barrier_r)
        static_obstacles.append(obs)
        grid.mark_circle_as_occupied(left_wall_x, y, barrier_r, barrier_spawn_margin)
        y += barrier_spacing
    
    # Right wall: x ≈ 28.5, running from y=4 to y=41
    right_wall_x = 28.5
    y = 4.0 + barrier_r
    while y < 41.0 - barrier_r:
        obs = StaticObstacle(right_wall_x, y, 2*barrier_r, 2*barrier_r, is_wall=False, radius=barrier_r)
        static_obstacles.append(obs)
        grid.mark_circle_as_occupied(right_wall_x, y, barrier_r, barrier_spawn_margin)
        y += barrier_spacing
    
    # Add a few small obstacles inside the corridor for extra challenge
    for _ in range(3):
        r = np.random.uniform(0.5, 1.0)
        cx = np.random.uniform(left_wall_x + barrier_r + r + 1.0, right_wall_x - barrier_r - r - 1.0)
        cy = np.random.uniform(8.0, 37.0)
        obs = StaticObstacle(cx, cy, 2*r, 2*r, is_wall=False, radius=r)
        static_obstacles.append(obs)
        grid.mark_circle_as_occupied(cx, cy, r, barrier_spawn_margin)
    
    # Place 6 dynamic obstacles INSIDE the corridor
    num_dynamic = 6
    dynamic_obstacles = []
    corridor_margin = barrier_r + const.D_OBS_R + 0.5
    for _ in range(num_dynamic):
        placed = False
        for _ in range(100):
            ox = np.random.uniform(left_wall_x + corridor_margin, right_wall_x - corridor_margin)
            oy = np.random.uniform(6.0, 39.0)
            # Check grid is free
            gx_cell = int(ox / grid.resolution)
            gy_cell = int(oy / grid.resolution)
            if 0 <= gx_cell < grid.grid.shape[0] and 0 <= gy_cell < grid.grid.shape[1]:
                if grid.grid[gx_cell, gy_cell] == 0:
                    dynamic_obstacles.append(DynamicObstacle(ox, oy, predictor_module=predictor_mod))
                    grid.mark_circle_as_occupied(ox, oy, const.D_OBS_R, barrier_spawn_margin)
                    placed = True
                    break
    
    # Place robot at bottom of corridor, goal at top
    robot = Robot(22.5, 6.0, np.pi/2)  # Center of corridor, facing up
    goal = Goal(22.5, 39.0)            # Top of corridor
    
    print(f"Narrow corridor env: {len(static_obstacles)} static, {len(dynamic_obstacles)} dynamic obstacles")
    return robot, goal, static_obstacles, dynamic_obstacles

def setup_mixed_predict_environment(grid, predictor_mod):
    """
    Mixed predictability: half the dynamic obstacles are highly predictable (straight lines,
    low turn rate), half are erratic (high turn rate noise). SAC should learn different
    sigmas for each type.
    """
    spawn_margin = const.ROBOT_RADIUS + const.D_SAFE + const.STATIC_OBS_SPACING_ADDITION
    
    # Standard setup first
    robot, goal, static_obstacles, dynamic_obstacles = setup_environment(grid, predictor_mod)
    
    # Make half the obstacles highly predictable (near-zero turn rate noise)
    # and half very erratic (4x turn rate noise)
    n = len(dynamic_obstacles)
    for i, obs in enumerate(dynamic_obstacles):
        if i < n // 2:
            # Predictable: very low turn rate noise, straight-line motion
            obs.turn_rate_noise_scale = 0.1  # Nearly zero noise
            obs.turn_rate = 0.0  # Start with zero turn rate
        else:
            # Erratic: high turn rate noise
            obs.turn_rate_noise_scale = 4.0  # 4x standard noise
    
    print(f"Mixed predict env: {n//2} predictable + {n - n//2} erratic dynamic obstacles")
    return robot, goal, static_obstacles, dynamic_obstacles

def generate_reference_path(robot_state, full_path):
    ref_path = np.zeros((2, const.N + 1))
    current_pos = robot_state[:2]
    distances = np.linalg.norm(full_path - current_pos, axis=1)
    closest_idx = np.argmin(distances)
    for i in range(const.N + 1):
        lookahead_idx = min(closest_idx + i, len(full_path) - 1)
        ref_path[:, i] = full_path[lookahead_idx]
    return ref_path

def check_collision(robot, dynamic_obstacles, static_obstacles):
    """
    Checks if robot has collided.
    Returns: (collided_bool, collision_type_string, collided_dynamic_obs_idx_int)
    """
    for idx, obs in enumerate(dynamic_obstacles):
        if np.linalg.norm(robot.state[:2] - obs.true_state[:2]) < robot.radius + obs.radius:
            return True, "dynamic", idx
    for obs in static_obstacles:
        if getattr(obs, 'is_wall', False):
            # Walls: rectangle closest-point test
            closest_x = np.clip(robot.state[0], obs.center[0] - obs.width/2, obs.center[0] + obs.width/2)
            closest_y = np.clip(robot.state[1], obs.center[1] - obs.height/2, obs.center[1] + obs.height/2)
            if np.linalg.norm(robot.state[:2] - np.array([closest_x, closest_y])) < robot.radius:
                return True, "static", -1
        else:
            # Interior circular obstacles: simple circle-circle test
            if np.linalg.norm(robot.state[:2] - obs.center) < robot.radius + obs.radius:
                return True, "static", -1
    return False, None, -1

def get_planner(robot, goal, static_obstacles, dynamic_obstacles):
    return VisibilityPlanner(start=robot.state[:2], goal=goal.state,
                             obstacles_static=static_obstacles,
                             obstacles_dynamic=dynamic_obstacles,
                             bounds=[0, const.X_LIM, 0, const.Y_LIM])

def get_single_obs_rl_state(robot, goal, target_obs, static_obstacles, reference_path=None, prev_sigma_for_obs=const.SIGMA_INIT, h_dyn_val=0.0, h_stat_val=0.0):
    """
    Returns the RL state tracking exactly ONE dynamic obstacle.
    Size: 8 (robot) + L*4 (path) + DYN_FEAT_DIM (obs base) + 3*W (obs path) + 1 (prev_sigma) + 1 (h_dyn_val) + 1 (h_stat_val)
    """
    state = []
    
    # 1. Robot Internal Features (Local to Goal)
    dx = goal.state[0] - robot.state[0]
    dy = goal.state[1] - robot.state[1]
    dist_to_goal = np.linalg.norm([dx, dy])
    c, s = np.cos(robot.state[2]), np.sin(robot.state[2])
    local_gx = dx * c + dy * s
    local_gy = -dx * s + dy * c
    
    # Static vector 
    static_vec = get_nearest_static_vector(robot.state[0], robot.state[1], static_obstacles, const.X_LIM, const.Y_LIM)
    local_sx = static_vec[0] * c + static_vec[1] * s
    local_sy = -static_vec[0] * s + static_vec[1] * c
    
    if reference_path is not None and len(reference_path) > 0:
        p_dx = reference_path[0, 0] - robot.state[0]
        p_dy = reference_path[0, 1] - robot.state[1]
        local_px = p_dx * c + p_dy * s
        local_py = -p_dx * s + p_dy * c
    else:
        local_px, local_py = 0.0, 0.0
        
    map_diag = np.sqrt(const.X_LIM**2 + const.Y_LIM**2)
    robot_feats = [
        robot.v / const.MAX_LINEAR_VEL,
        local_gx / map_diag, local_gy / map_diag,
        dist_to_goal / map_diag,
        local_px / map_diag, local_py / map_diag,
        local_sx / map_diag, local_sy / map_diag
    ]
    state.extend(robot_feats)
    
    # 2. Reference Path Features (Size: L * 4)
    if reference_path is not None and len(reference_path) > 1:
        sampled_pts = []
        path_len = len(reference_path)
        indices = np.linspace(0, path_len-1, const.L, dtype=int)
        for i in range(len(indices)-1):
            idx1, idx2 = indices[i], indices[i+1]
            p1, p2 = reference_path[idx1], reference_path[idx2]
            seg_dx = p2[0] - p1[0]
            seg_dy = p2[1] - p1[1]
            theta = np.arctan2(seg_dy, seg_dx)
            
            p1_dx = p1[0] - robot.state[0]
            p1_dy = p1[1] - robot.state[1]
            l_px = p1_dx * c + p1_dy * s
            l_py = -p1_dx * s + p1_dy * c
            
            dist_p1 = np.sqrt(p1_dx**2 + p1_dy**2)
            rel_theta = (theta - robot.state[2] + np.pi) % (2 * np.pi) - np.pi
            
            sampled_pts.extend([l_px / map_diag, l_py / map_diag, dist_p1 / map_diag, rel_theta / np.pi])
        
        while len(sampled_pts) < const.L * 4:
            sampled_pts.extend([0.0, 0.0, 0.0, 0.0])
        state.extend(sampled_pts[:const.L * 4])
    else:
        state.extend([0.0] * (const.L * 4))
        
    # 3. Dynamic Obstacle Features (Normalized)
    max_ttc = 5.0
    max_vel = const.MAX_D_OBS_VEL * 2
    
    ttc, is_approaching, rel_x, rel_y, ovx, ovy = calculate_ttc_and_risk(robot, target_obs)
    dist = np.sqrt(rel_x**2 + rel_y**2)
    ttc_clipped = min(ttc, max_ttc)
    ttc_norm = ttc_clipped / max_ttc
    cos_bearing = (rel_x * c + rel_y * s) / dist if dist > 1e-6 else 1.0
    
    static_vec_dy = get_nearest_static_vector(target_obs.true_state[0], target_obs.true_state[1], static_obstacles, const.X_LIM, const.Y_LIM)
    closest_static_dist = np.linalg.norm(static_vec_dy)

    feats = [
        rel_x / map_diag, rel_y / map_diag,
        ovx / max_vel, ovy / max_vel,
        ttc_norm,
        cos_bearing,
        is_approaching,
        closest_static_dist / map_diag,
        (prev_sigma_for_obs - const.SIGMA_BOUND_LOWER) / (const.SIGMA_BOUND_UPPER - const.SIGMA_BOUND_LOWER)
    ]
    state.extend(feats)
    
    # Append Predicted Waypoints
    pred_path = target_obs.predicted_path
    if pred_path is not None and pred_path.shape[1] > max(const.PRED_WAYPOINT_INDICES):
        for w_idx in const.PRED_WAYPOINT_INDICES:
            px, py = pred_path[0, w_idx], pred_path[1, w_idx]
            p_dx = px - robot.state[0]
            p_dy = py - robot.state[1]
            l_px = p_dx * c + p_dy * s
            l_py = -p_dx * s + p_dy * c
            cov_tr = np.trace(target_obs.predicted_cov[w_idx]) / 2.0
            state.extend([l_px / map_diag, l_py / map_diag, min(cov_tr, 1.0)])
    else:
        state.extend([0.0] * (3 * len(const.PRED_WAYPOINT_INDICES)))
        
    # 4. Agent-Specific NMPC Safety Margin (The Min-H Penalty Tracker)
    h_dyn_clipped = max(-const.H_DYN_NORM_SCALE, min(h_dyn_val, const.H_DYN_NORM_SCALE))
    state.append(h_dyn_clipped / const.H_DYN_NORM_SCALE)
    
    # 5. Static NMPC Safety Margin
    h_stat_clipped = max(-const.H_STAT_NORM_SCALE, min(h_stat_val, const.H_STAT_NORM_SCALE))
    state.append(h_stat_clipped / const.H_STAT_NORM_SCALE)
    
    return np.array(state, dtype=np.float32)

def get_rl_state(robot, goal, dynamic_obstacles, static_obstacles, planner_path=None, prev_all_sigmas=None, h_dyn_values=None, h_stat_values=None):
    # --- Normalization constants ---
    map_diag = np.sqrt(const.X_LIM**2 + const.Y_LIM**2)  # ~70.7 for 50x50
    max_vel = const.MAX_LINEAR_VEL  # 5.0
    max_ttc = 10.0  # TTC clip value
    max_unc = const.SIGMA_BOUND_UPPER * 3.0  # Reasonable max uncertainty
    
    # --- 1. Robot Feature (Target in Body Frame) ---
    dx_g = goal.state[0] - robot.state[0]
    dy_g = goal.state[1] - robot.state[1]
    dist_to_goal = np.sqrt(dx_g**2 + dy_g**2)
    
    # Rotation Matrix (Global -> Body)
    c, s = np.cos(robot.state[2]), np.sin(robot.state[2])
    local_goal_x = c * dx_g + s * dy_g
    local_goal_y = -s * dx_g + c * dy_g
    
    # --- 2. Planner Insight ---
    local_path_x, local_path_y = local_goal_x, local_goal_y # Default
    
    if planner_path is not None and len(planner_path) > 0:
        dists = np.linalg.norm(planner_path - robot.state[:2], axis=1)
        closest_idx = np.argmin(dists)
        lookahead_idx = min(closest_idx + 1, len(planner_path) - 1)
        target_pt = planner_path[lookahead_idx]
        dx_p = target_pt[0] - robot.state[0]
        dy_p = target_pt[1] - robot.state[1]
        local_path_x = c * dx_p + s * dy_p
        local_path_y = -s * dx_p + c * dy_p

    # Robot State (NORMALIZED):
    # [v/max_vel, local_goal_x/diag, local_goal_y/diag, dist/diag, local_path_x/diag, local_path_y/diag, static_vec_x/diag, static_vec_y/diag]
    static_vec = get_nearest_static_vector(robot.state[0], robot.state[1], static_obstacles, const.X_LIM, const.Y_LIM)
    state = [
        robot.v / max_vel,
        local_goal_x / map_diag,
        local_goal_y / map_diag,
        dist_to_goal / map_diag,
        local_path_x / map_diag,
        local_path_y / map_diag,
        static_vec[0] / map_diag,
        static_vec[1] / map_diag
    ]
    
    # --- Static Obstacles (Filter out boundary walls, NORMALIZED) ---
    s_obs_list = []
    for obs in static_obstacles:
        # Skip wall obstacles (centers outside environment bounds)
        cx, cy = obs.center
        if cx < 0 or cx > const.X_LIM or cy < 0 or cy > const.Y_LIM:
            continue
        rel_x = cx - robot.state[0]; rel_y = cy - robot.state[1]
        dist = np.sqrt(rel_x**2 + rel_y**2)
        s_obs_list.append({'dist': dist, 'vals': [
            rel_x / map_diag, rel_y / map_diag,
            obs.width / const.X_LIM, obs.height / const.Y_LIM
        ]})
    s_obs_list.sort(key=lambda x: x['dist'])
    for i in range(const.L):
        if i < len(s_obs_list): state.extend(s_obs_list[i]['vals'])
        else: state.extend([0, 0, 0, 0])
        
    # --- Dynamic Obstacles (Risk-Aware, NORMALIZED) ---
    d_obs_list = []
    
    # Handle the case where prev_all_sigmas is not provided (e.g., test modes)
    if prev_all_sigmas is None:
        prev_all_sigmas = np.full(len(dynamic_obstacles), const.SIGMA_BOUND_LOWER)
        
    for idx_obs, obs in enumerate(dynamic_obstacles):
        ttc, is_approaching, rel_x, rel_y, ovx, ovy = calculate_ttc_and_risk(robot, obs)
        dist = np.sqrt(rel_x**2 + rel_y**2)
        
        # Clip TTC and normalize to [0, 1]
        ttc_clipped = min(ttc, max_ttc)
        ttc_norm = ttc_clipped / max_ttc
        
        # Cosine Bearing (already in [-1, 1])
        if dist > 1e-6:
            cos_bearing = (rel_x * c + rel_y * s) / dist
        else:
            cos_bearing = 1.0
            
        # Get dynamic-to-static squeeze gap
        static_vec_dy = get_nearest_static_vector(obs.true_state[0], obs.true_state[1], static_obstacles, const.X_LIM, const.Y_LIM)
        closest_static_dist = np.linalg.norm(static_vec_dy)
        
        # Normalized Feature Vector
        feats = [
            rel_x / map_diag, rel_y / map_diag,     # relative position
            ovx / max_vel, ovy / max_vel,             # obstacle velocity
            ttc_norm,                                  # TTC [0, 1]
            cos_bearing,                               # bearing [-1, 1]
            is_approaching,                            # binary {0, 1}
            closest_static_dist / map_diag,            # closest static obj dist [0,1]
            (prev_all_sigmas[idx_obs] - const.SIGMA_BOUND_LOWER) / (const.SIGMA_BOUND_UPPER - const.SIGMA_BOUND_LOWER)  # Previous bound [0, 1]
        ]
        
        # Predicted Waypoints (normalized)
        for idx in const.PRED_WAYPOINT_INDICES:
            if idx < len(obs.predicted_path[0]):
                pred_x = obs.predicted_path[0, idx]; pred_y = obs.predicted_path[1, idx]
                raw_unc = np.sqrt(np.trace(obs.predicted_cov[idx]))
                feats.extend([
                    (pred_x - robot.state[0]) / map_diag,
                    (pred_y - robot.state[1]) / map_diag,
                    raw_unc / max_unc
                ])
            else: feats.extend([0, 0, 0])
            
        d_obs_list.append({'ttc': ttc, 'dist': dist, 'vals': feats})
        
    # Sort by TTC (Risk)
    d_obs_list.sort(key=lambda x: (x['ttc'], x['dist']))
    
    # Feature size per obs
    feature_size_per_obs = const.DYN_OBS_BASE_FEAT_DIM + 3 * len(const.PRED_WAYPOINT_INDICES) + 1
    
    for i in range(const.K_CLOSEST):
        if i < len(d_obs_list):
            state.extend(d_obs_list[i]['vals'])
        else:
            state.extend([0] * feature_size_per_obs)

    # --- min_h_dyn: minimum CBF margin from last NMPC solve (normalized) ---
    # Positive = safe clearance, negative = constraint violation.
    # Normalized by H_DYN_NORM_SCALE and clipped to [-1, 1].
    # Default 1.0 (fully safe) when no prior NMPC data available.
    if h_dyn_values and len(h_dyn_values) > 0:
        min_h_dyn_norm = float(np.clip(min(h_dyn_values) / const.H_DYN_NORM_SCALE, -1.0, 1.0))
    else:
        min_h_dyn_norm = 1.0  # No NMPC data yet — assume safe
    state.append(min_h_dyn_norm)

    # --- min_h_stat: minimum static CBF margin from last NMPC solve (normalized) ---
    if h_stat_values and len(h_stat_values) > 0:
        min_h_stat_norm = float(np.clip(min(h_stat_values) / const.H_STAT_NORM_SCALE, -1.0, 1.0))
    else:
        min_h_stat_norm = 1.0  # No NMPC data yet — assume safe
    state.append(min_h_stat_norm)

    return np.array(state, dtype=np.float32)

def calculate_reward(robot, goal, collision, goal_reached, step_cnt, prev_dist_to_goal, failure=False, h_dyn_values=None, h_stat_values=None, nmpc_failure=False):
    if failure: return const.FAILURE_PENALTY
    if collision: return const.COLLISION_PENALTY
    if goal_reached: return const.REACHED_GOAL_REWARD
    current_dist = np.linalg.norm(robot.state[:2] - goal.state)
    progress = prev_dist_to_goal - current_dist
    reward = const.REWARD_STEP_PENALTY
    reward += const.PROGRESS_REWARD * progress
    
    if nmpc_failure:
        reward += const.NMPC_FAIL_PENALTY
    
    # Dynamic margin: quadratic penalty when margin is below target
    if h_dyn_values and len(h_dyn_values) > 0:
        min_h_dyn = min(h_dyn_values)
        if min_h_dyn < const.H_DYN_TARGET:
            reward -= const.NEAR_MISS_PENALTY_WEIGHT * (const.H_DYN_TARGET - min_h_dyn)**2
    
    # Static margin: quadratic penalty when margin is below target
    if h_stat_values and len(h_stat_values) > 0:
        min_h_stat = min(h_stat_values)
        if min_h_stat < const.H_STAT_TARGET:
            reward -= const.NEAR_MISS_PENALTY_WEIGHT * (const.H_STAT_TARGET - min_h_stat)**2
    
    return reward