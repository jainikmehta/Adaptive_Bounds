import numpy as np
import heapq
import constants as const

class VisibilityPlanner:
    def __init__(self, start, goal, obstacles_static, obstacles_dynamic, bounds):
        self.start = np.array(start)
        self.goal = np.array(goal)
        self.static_obs = obstacles_static
        # Dynamic obstacles are ignored for the global static path (NMPC handles them locally)
        self.dynamic_obs = obstacles_dynamic 
        self.bounds = bounds
        self.nodes = []
        self.graph = {}

    # --- Consistent avoidance radii (single source of truth) ---

    def _circ_avoidance_radius(self, obs):
        """Full avoidance radius for circular interior obstacles, including buffer."""
        return obs.radius + const.ROBOT_RADIUS + const.D_SAFE + const.VISIBILITY_BUF

    def _wall_margin(self):
        """Inflation margin for rectangular wall obstacles, including buffer."""
        return const.ROBOT_RADIUS + const.D_SAFE + const.VISIBILITY_BUF

    def plan(self):
        """Constructs a complete visibility graph and returns a dense path."""
        # 1. Collect all Nodes (Start, Goal, Obstacle boundary waypoints)
        self.nodes = [tuple(self.start), tuple(self.goal)]

        for obs in self.static_obs:
            if getattr(obs, 'is_wall', False):
                # Walls: place 4 corners around inflated rectangle
                cx, cy = obs.center
                w, h = obs.width, obs.height
                margin = self._wall_margin()
                corners = [
                    (cx + w/2 + margin, cy + h/2 + margin),
                    (cx - w/2 - margin, cy + h/2 + margin),
                    (cx - w/2 - margin, cy - h/2 - margin),
                    (cx + w/2 + margin, cy - h/2 - margin)
                ]
                for p in corners:
                    if self.is_valid_point(p):
                        self.nodes.append(p)
            else:
                # Interior circular obstacles: place 8 waypoints around avoidance circle
                # Inflate radius so the octagon chords are perfectly tangent to base_r
                base_r = self._circ_avoidance_radius(obs)
                waypoint_r = base_r / np.cos(np.pi / 8)
                for angle in np.linspace(0, 2*np.pi, 8, endpoint=False):
                    px = obs.center[0] + waypoint_r * np.cos(angle)
                    py = obs.center[1] + waypoint_r * np.sin(angle)
                    p = (px, py)
                    if self.is_valid_point(p):
                        self.nodes.append(p)

        # 2. Build Edges (All-to-All Connection)
        num_nodes = len(self.nodes)
        for i in range(num_nodes):
            self.graph[i] = []
        
        for i in range(num_nodes):
            for j in range(i + 1, num_nodes):
                p1 = self.nodes[i]
                p2 = self.nodes[j]
                
                if self.is_line_safe(p1, p2):
                    dist = np.linalg.norm(np.array(p1) - np.array(p2))
                    self.graph[i].append((j, dist))
                    self.graph[j].append((i, dist))

        # 3. Dijkstra Search
        path_indices = self.dijkstra(0, 1)
        
        if not path_indices:
            print("Planner: No visibility path found!")
            return None

        # 4. Convert to Waypoints
        waypoints = [np.array(self.nodes[i]) for i in path_indices]
        
        # 5. Densify (Interpolate) for NMPC Reference
        return self.densify_path(waypoints)

    def is_valid_point(self, p):
        # Must be within map bounds
        if not (0 <= p[0] <= const.X_LIM and 0 <= p[1] <= const.Y_LIM):
            return False
        # Must not be inside any obstacle's avoidance zone
        for obs in self.static_obs:
            if getattr(obs, 'is_wall', False):
                if self.point_in_rect(p, obs, margin=self._wall_margin()):
                    return False
            else:
                dist = np.sqrt((p[0] - obs.center[0])**2 + (p[1] - obs.center[1])**2)
                if dist < self._circ_avoidance_radius(obs):
                    return False
        return True

    def is_line_safe(self, p1, p2):
        """Check that the line segment does not pass through any obstacle's avoidance zone."""
        for obs in self.static_obs:
            if getattr(obs, 'is_wall', False):
                if self.line_intersects_rect(p1, p2, obs, margin=self._wall_margin()):
                    return False
            else:
                # The chords are exactly tangent to the base avoidance radius.
                # Subtract a tiny epsilon to account for floating-point inaccuracies.
                valid_r = self._circ_avoidance_radius(obs) - 1e-4
                if self.line_intersects_circle(p1, p2, obs.center, valid_r):
                    return False
        return True
    
    def point_in_rect(self, p, obs, margin):
        return (abs(p[0] - obs.center[0]) < (obs.width/2 + margin) and 
                abs(p[1] - obs.center[1]) < (obs.height/2 + margin))

    def line_intersects_rect(self, p1, p2, obs, margin):
        """Liang-Barsky algorithm for line-rectangle intersection."""
        min_x = obs.center[0] - obs.width/2 - margin
        max_x = obs.center[0] + obs.width/2 + margin
        min_y = obs.center[1] - obs.height/2 - margin
        max_y = obs.center[1] + obs.height/2 + margin

        dx = p2[0] - p1[0]
        dy = p2[1] - p1[1]
        
        p = [-dx, dx, -dy, dy]
        q = [p1[0] - min_x, max_x - p1[0], p1[1] - min_y, max_y - p1[1]]
        
        u1, u2 = 0.0, 1.0
        
        for k in range(4):
            if p[k] == 0:
                if q[k] < 0: return False
            else:
                u = q[k] / p[k]
                if p[k] < 0:
                    u1 = max(u1, u)
                else:
                    u2 = min(u2, u)
        
        return u1 < u2

    def line_intersects_circle(self, p1, p2, center, radius):
        """Check if line segment (p1, p2) intersects a circle (center, radius)."""
        ax, ay = p1[0] - center[0], p1[1] - center[1]
        bx, by = p2[0] - p1[0], p2[1] - p1[1]
        
        seg_len_sq = bx*bx + by*by
        if seg_len_sq < 1e-12:
            return (ax*ax + ay*ay) < radius*radius
        
        t = -(ax*bx + ay*by) / seg_len_sq
        t = max(0.0, min(1.0, t))
        
        cx = p1[0] + t * bx - center[0]
        cy = p1[1] + t * by - center[1]
        
        return (cx*cx + cy*cy) < radius*radius

    def dijkstra(self, start_idx, goal_idx):
        pq = [(0, start_idx)]
        visited = set()
        parents = {start_idx: None}
        costs = {start_idx: 0}

        while pq:
            cost, u = heapq.heappop(pq)
            if u == goal_idx:
                path = []
                while u is not None:
                    path.append(u)
                    u = parents[u]
                return path[::-1]

            if u in visited: continue
            visited.add(u)

            if u in self.graph:
                for v, dist in self.graph[u]:
                    if v not in visited:
                        new_cost = costs[u] + dist
                        if v not in costs or new_cost < costs[v]:
                            costs[v] = new_cost
                            parents[v] = u
                            heapq.heappush(pq, (new_cost, v))
        return None

    def densify_path(self, waypoints):
        """Interpolates points between waypoints to create a dense reference path."""
        dense_path = []
        for i in range(len(waypoints) - 1):
            p1 = waypoints[i]
            p2 = waypoints[i+1]
            dist = np.linalg.norm(p2 - p1)
            num_steps = max(2, int(dist / const.PATH_RESOLUTION)) 
            for t in np.linspace(0, 1, num_steps, endpoint=False):
                dense_path.append(p1 + t * (p2 - p1))
        dense_path.append(waypoints[-1])
        return np.array(dense_path)
    
    def check_dynamic_collision(self, path):
        for p in path:
            for obs in self.dynamic_obs:
                dist = np.linalg.norm(p - obs.measured_state[:2])
                if dist < (obs.radius + const.ROBOT_RADIUS + const.D_SAFE):
                    return True
        return False