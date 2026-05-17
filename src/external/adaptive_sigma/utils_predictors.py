import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import os
import glob
import constants as const
import torch.optim as optim
import pickle
import importlib
import sys

def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    elif torch.backends.mps.is_available():
        return torch.device("mps")
    else:
        return torch.device("cpu")

DEVICE = get_device()

from utils_setup import get_nearest_static_vector


def _install_numpy_pickle_aliases():
    """Allow scalers pickled with NumPy 2.x to load on NumPy 1.x runtimes."""
    try:
        np_core = importlib.import_module('numpy.core')
        sys.modules.setdefault('numpy._core', np_core)
        for name in ('multiarray', 'numeric', 'umath', '_multiarray_umath'):
            try:
                sys.modules.setdefault(f'numpy._core.{name}', importlib.import_module(f'numpy.core.{name}'))
            except Exception:
                pass
    except Exception:
        pass


def _load_scaler_stats(scaler_path):
    _install_numpy_pickle_aliases()
    with open(scaler_path, 'rb') as f:
        return pickle.load(f)

class ObstaclePredictorLSTM(nn.Module):
    def __init__(self, input_dim, hidden_dim, num_layers, output_dim, seq_len):
        super(ObstaclePredictorLSTM, self).__init__()
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.seq_len = seq_len
        
        self.lstm = nn.LSTM(input_dim, hidden_dim, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_dim, output_dim)
        
    def forward(self, x):
        # x shape: (batch_size, seq_len, input_dim)
        h0 = torch.zeros(self.num_layers, x.size(0), self.hidden_dim).to(x.device)
        c0 = torch.zeros(self.num_layers, x.size(0), self.hidden_dim).to(x.device)
        
        # out shape: (batch_size, seq_len, hidden_dim)
        out, _ = self.lstm(x, (h0, c0))
        
        # Decode the hidden state of the last time step
        out = self.fc(out[:, -1, :])
        return out

class PredictorAgent:
    def __init__(self):
        self.model = ObstaclePredictorLSTM(
            input_dim=const.LSTM_INPUT_DIM, 
            hidden_dim=const.LSTM_HIDDEN_DIM, 
            num_layers=const.LSTM_NUM_LAYERS, 
            output_dim=const.LSTM_OUTPUT_DIM,
            seq_len=const.LSTM_SEQ_LEN
        ).to(DEVICE)
        
        self.optimizer = optim.Adam(self.model.parameters(), lr=const.LSTM_LR)
        self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(self.optimizer, mode='min', factor=0.5, patience=5)
        self.criterion = nn.MSELoss()

    def train(self, loader, epochs, save_path=None):
        self.model.train()
        for epoch in range(epochs):
            total_loss = 0
            for X_batch, y_batch in loader:
                X_batch, y_batch = X_batch.to(DEVICE), y_batch.to(DEVICE)
                
                self.optimizer.zero_grad()
                output = self.model(X_batch)
                loss = self.criterion(output, y_batch)
                loss.backward()
                self.optimizer.step()
                total_loss += loss.item()
            
            avg_loss = total_loss/len(loader)
            print(f"Epoch {epoch+1}/{epochs}, Loss: {avg_loss:.6f}")
            self.scheduler.step(avg_loss)
            
            # Save checkpoint every 10 epochs
            if save_path and (epoch + 1) % 10 == 0:
                 self.save(save_path)

    def predict(self, history):
        """
        Predicts the NEXT velocity vector [vx, vy] given a history sequence.
        history: numpy array of shape (seq_len, input_dim)
        """
        self.model.eval()
        with torch.no_grad():
            x = torch.FloatTensor(history).unsqueeze(0).to(DEVICE) # Add batch dim
            pred = self.model(x)
            return pred.cpu().numpy().flatten()

    def save(self, directory):
        path = os.path.join(directory, const.LSTM_FILENAME)
        torch.save(self.model.state_dict(), path)
        print(f"Saved LSTM model to {path}")

    def load(self, directory):
        path = os.path.join(directory, const.LSTM_FILENAME)
        if os.path.exists(path):
            self.model.load_state_dict(torch.load(path, map_location=DEVICE))
            print(f"Loaded LSTM model from {path}")
        else:
            print(f"Warning: LSTM model not found at {path}. Using random weights.")

class BasePredictor:
    def predict(self, history, current_state, static_obstacles, dynamic_obstacles=None):
        """
        Args:
            history: List of past states
            current_state: [x, y, theta, v]
            static_obstacles: List of static obstacle objects
            dynamic_obstacles: List of dynamic obstacle objects (optional but recommended)
        Returns:
            means: (2, N+1) array of predicted x, y
            covariances: List of (2, 2) covariance matrices
        """
        raise NotImplementedError

class LSTMPredictorWrapper(BasePredictor):
    def __init__(self, model_path, device=DEVICE):
        self.device = device
        self.model = self._load_model(model_path)
        
        # Load Scaler (Assumes it is in the same dir as model_path)
        model_dir = os.path.dirname(model_path)
        scaler_path = os.path.join(model_dir, const.SCALER_FILENAME)
        if os.path.exists(scaler_path):
            stats = _load_scaler_stats(scaler_path)
            self.mean_x = stats['mean_x']
            self.std_x = stats['std_x']
            self.mean_y = stats['mean_y']
            self.std_y = stats['std_y']
        else:
             print("Warning: Scaler not found! Running without normalization.")
             self.mean_x = np.zeros(const.LSTM_INPUT_DIM)
             self.std_x = np.ones(const.LSTM_INPUT_DIM)
             self.mean_y = np.zeros(const.LSTM_OUTPUT_DIM)
             self.std_y = np.ones(const.LSTM_OUTPUT_DIM)

    def _load_model(self, model_path):
        model = ObstaclePredictorLSTM(
            const.LSTM_INPUT_DIM, const.LSTM_HIDDEN_DIM, 
            const.LSTM_NUM_LAYERS, const.LSTM_OUTPUT_DIM, const.LSTM_SEQ_LEN
        ).to(self.device)
        try:
            model.load_state_dict(torch.load(model_path, map_location=self.device))
            model.eval()
            print(f"LSTM Model loaded from {model_path} on {self.device}")
        except FileNotFoundError:
            print(f"Warning: LSTM model not found at {model_path}. Predictions will be random/untrained.")
        except Exception as e:
            print(f"Error loading model: {e}")
        return model

    def predict_trajectory(self, model, history, current_state, static_obstacles, dynamic_obstacles=None, self_obs=None):
        """
        Autoregressive prediction: one LSTM step at a time, feeding predictions back.
        Includes phantom reversal check and constant-speed normalization.
        Returns: (N+1, 2) trajectory
        """
        if len(history) < const.LSTM_SEQ_LEN:
            # Linear Extrapolation Fallback
            x, y, theta, v = current_state
            vx = v * np.cos(theta)
            vy = v * np.sin(theta)
            
            preds = np.zeros((const.N + 1, 2))
            preds[0] = [x, y]
            for t in range(1, const.N + 1):
                preds[t, 0] = preds[t-1, 0] + vx * const.DT
                preds[t, 1] = preds[t-1, 1] + vy * const.DT
            return preds
        
        preds = np.zeros((const.N + 1, 2))
        preds[0] = current_state[:2]
        
        # Use full feature vector
        curr_hist = np.array(history[-const.LSTM_SEQ_LEN:]) 
        curr_pos = current_state[:2]
        
        curr_hist_norm = (curr_hist - self.mean_x) / self.std_x
        
        # Initialize neighbor states for bounce-aware rollout
        neighbor_states = {}
        if dynamic_obstacles:
            for other in dynamic_obstacles:
                if self_obs is not None and other is self_obs: continue
                elif self_obs is None and np.linalg.norm(other.true_state[:2] - current_state[:2]) < 0.5: continue
                
                neighbor_states[id(other)] = {
                    'x': other.true_state[0],
                    'y': other.true_state[1],
                    'theta': other.true_state[2],
                    'v': other.velocity,
                    'radius': other.radius
                }
        
        # Init last velocity for phantom check
        v, theta = current_state[3], current_state[2]
        last_vx, last_vy = v * np.cos(theta), v * np.sin(theta)

        with torch.no_grad():
            for i in range(1, const.N + 1):
                inp = torch.FloatTensor(curr_hist_norm).unsqueeze(0).to(self.device)
                
                # Model output is normalized velocity
                vel_pred_norm = model(inp).cpu().numpy().flatten()
                
                # Denormalize
                vel_pred = vel_pred_norm * self.std_y + self.mean_y
                pred_speed = np.linalg.norm(vel_pred)
                max_pred_speed = max(float(current_state[3]) + 0.05, float(getattr(const, 'MAX_D_OBS_VEL', 0.25)))
                if pred_speed > max_pred_speed > 1e-6:
                    vel_pred = (vel_pred / pred_speed) * max_pred_speed
                
                # --- Phantom Reversal Check ---
                # Compute preliminary next_pos for distance checks only
                prelim_next_pos = curr_pos + vel_pred * const.DT
                stat_vec = get_nearest_static_vector(prelim_next_pos[0], prelim_next_pos[1], static_obstacles, const.X_LIM, const.Y_LIM)
                dist_static = np.linalg.norm(stat_vec)
                
                # Distance to nearest dynamic obstacle
                dist_dynamic = float('inf')
                if dynamic_obstacles:
                    for other in dynamic_obstacles:
                        if id(other) not in neighbor_states: continue
                        ns = neighbor_states[id(other)]
                        other_pos = np.array([ns['x'], ns['y']])
                        d = np.linalg.norm(other_pos - curr_pos)
                        if d < dist_dynamic: dist_dynamic = d
                        
                    # Now update neighbors for the next step (to t_i)
                    for key, ns in neighbor_states.items():
                        curr_x, curr_y, curr_theta = ns['x'], ns['y'], ns['theta']
                        velocity = ns['v']
                        radius = ns['radius']
                        
                        next_x = curr_x + const.DT * velocity * np.cos(curr_theta)
                        next_y = curr_y + const.DT * velocity * np.sin(curr_theta)
                        new_theta = curr_theta
                        collision = False
                        
                        if next_x < radius: next_x = radius; new_theta = np.pi - curr_theta; collision = True
                        elif next_x > const.X_LIM - radius: next_x = const.X_LIM - radius; new_theta = np.pi - curr_theta; collision = True
                        
                        if next_y < radius: next_y = radius; new_theta = -curr_theta; collision = True
                        elif next_y > const.Y_LIM - radius: next_y = const.Y_LIM - radius; new_theta = -curr_theta; collision = True
                        
                        if not collision:
                            for obs in static_obstacles:
                                if getattr(obs, 'is_wall', False):
                                    closest_x = np.clip(next_x, obs.center[0] - obs.width/2, obs.center[0] + obs.width/2)
                                    closest_y = np.clip(next_y, obs.center[1] - obs.height/2, obs.center[1] + obs.height/2)
                                    if np.sqrt((next_x - closest_x)**2 + (next_y - closest_y)**2) < radius:
                                        dx = next_x - obs.center[0]; dy = next_y - obs.center[1]
                                        if obs.width > 0 and obs.height > 0:
                                            if abs(dx)/obs.width > abs(dy)/obs.height: 
                                                new_theta = np.pi - curr_theta
                                            else: 
                                                new_theta = -curr_theta
                                        collision = True; break
                                else:
                                    dist = np.linalg.norm([next_x - obs.center[0], next_y - obs.center[1]])
                                    if dist < radius + obs.radius:
                                        nx = (next_x - obs.center[0]) / dist
                                        ny = (next_y - obs.center[1]) / dist
                                        vx, vy = velocity * np.cos(curr_theta), velocity * np.sin(curr_theta)
                                        dot = vx * nx + vy * ny
                                        vx_new = vx - 2 * dot * nx
                                        vy_new = vy - 2 * dot * ny
                                        new_theta = np.arctan2(vy_new, vx_new)
                                        collision = True; break
                                    
                        ns['x'] = next_x
                        ns['y'] = next_y
                        ns['theta'] = new_theta
                
                min_obstacle_dist = min(dist_static, dist_dynamic)
                
                # Reversal check: if far from obstacles and velocity reverses, replace with last velocity
                dot_prod = vel_pred[0] * last_vx + vel_pred[1] * last_vy
                if min_obstacle_dist > const.PHANTOM_OBSTACLE_THRESHOLD:
                    if dot_prod < 0:
                        vel_pred = np.array([last_vx, last_vy])

                # --- Constant Velocity Magnitude Check ---
                # Only enforce constant speed when far from obstacles.
                # Near obstacles, allow speed changes to model collision/bounce physics.
                target_speed = current_state[3]
                if target_speed > 1e-6 and min_obstacle_dist > const.PHANTOM_OBSTACLE_THRESHOLD:
                    curr_pred_speed = np.linalg.norm(vel_pred)
                    if curr_pred_speed > 1e-6:
                        vel_pred = (vel_pred / curr_pred_speed) * target_speed
                    else:
                        vel_pred = np.array([last_vx, last_vy])
                        if np.linalg.norm(vel_pred) > 1e-6:
                             vel_pred = (vel_pred / np.linalg.norm(vel_pred)) * target_speed
                
                # --- Final Position Update ---
                next_pos = curr_pos + vel_pred * const.DT
                preds[i] = next_pos
                
                last_vx = vel_pred[0]
                last_vy = vel_pred[1]
                
                # --- Feature Construction for Next Step ---
                stat_vec = get_nearest_static_vector(next_pos[0], next_pos[1], static_obstacles, const.X_LIM, const.Y_LIM)
                base_feat = np.array([next_pos[0], next_pos[1], vel_pred[0], vel_pred[1], stat_vec[0], stat_vec[1]])
                
                # Neighbor Features
                nearest_feat = np.array([0.0, 0.0, 0.0, 0.0])
                if dynamic_obstacles:
                    min_dist = float('inf')
                    my_pos = next_pos
                    for other in dynamic_obstacles:
                        if id(other) not in neighbor_states: continue
                        ns = neighbor_states[id(other)]
                        
                        other_pos = np.array([ns['x'], ns['y']])
                        v_x = ns['v'] * np.cos(ns['theta'])
                        v_y = ns['v'] * np.sin(ns['theta'])
                        
                        dist = np.linalg.norm(other_pos - my_pos)
                        if dist < min_dist:
                            min_dist = dist
                            rel_pos = other_pos - my_pos
                            nearest_feat = np.array([rel_pos[0], rel_pos[1], v_x, v_y])
                else:
                    nearest_feat = curr_hist[-1, 6:]

                new_feat = np.concatenate([base_feat, nearest_feat])
                
                # Normalize new feat before stacking
                new_feat_norm = (new_feat - self.mean_x) / self.std_x
                
                curr_hist = np.vstack([curr_hist[1:], new_feat]) 
                curr_hist_norm = np.vstack([curr_hist_norm[1:], new_feat_norm])
                curr_pos = next_pos
                
        return preds

    def predict(self, history, current_state, static_obstacles, dynamic_obstacles=None, self_obs=None):
        traj = self.predict_trajectory(self.model, history, current_state, static_obstacles, dynamic_obstacles, self_obs)
        
        means = traj.T # (2, N+1)
        
        # Fixed covariance for single model (no epistemic uncertainty available)
        covs = []
        curr_cov = np.diag([0.01, 0.01])
        for i in range(const.N + 1):
            covs.append(curr_cov + np.eye(2) * (const.UNCERTAINTY_GROWTH_RATE * i))
            
        return means, covs

class LSTMDeepEnsemblePredictor(LSTMPredictorWrapper):
    def __init__(self, model_dir, device=DEVICE):
        self.device = device
        self.models = []
        
        # Load all models with pattern "lstm_ensemble_*.pth"
        files = glob.glob(os.path.join(model_dir, "lstm_ensemble_*.pth"))
        if not files:
             print(f"Warning: No ensemble models found in {model_dir}. Using random initialization.")
             random_model = ObstaclePredictorLSTM(
                 input_dim=const.LSTM_INPUT_DIM,
                 hidden_dim=const.LSTM_HIDDEN_DIM,
                 num_layers=const.LSTM_NUM_LAYERS,
                 output_dim=const.LSTM_OUTPUT_DIM,
                 seq_len=const.LSTM_SEQ_LEN
             ).to(self.device)
             random_model.eval()
             self.models.append(random_model)
        else:
            print(f"Loading {len(files)} ensemble models on {self.device}...")
            for f in files:
                self.models.append(self._load_model(f))
                
        # Load Scaler
        scaler_path = os.path.join(model_dir, const.SCALER_FILENAME)
        if os.path.exists(scaler_path):
            try:
                stats = _load_scaler_stats(scaler_path)
                self.mean_x = stats['mean_x']
                self.std_x = stats['std_x']
                self.mean_y = stats['mean_y']
                self.std_y = stats['std_y']
            except Exception as e:
                print(f"Warning: failed to load scaler ({e}). Running without normalization.")
                self.mean_x = np.zeros(const.LSTM_INPUT_DIM)
                self.std_x = np.ones(const.LSTM_INPUT_DIM)
                self.mean_y = np.zeros(const.LSTM_OUTPUT_DIM)
                self.std_y = np.ones(const.LSTM_OUTPUT_DIM)
        else:
            print("Warning: Scaler not found! Running without normalization.")
            self.mean_x = np.zeros(const.LSTM_INPUT_DIM)
            self.std_x = np.ones(const.LSTM_INPUT_DIM)
            self.mean_y = np.zeros(const.LSTM_OUTPUT_DIM)
            self.std_y = np.ones(const.LSTM_OUTPUT_DIM)

    def predict(self, history, current_state, static_obstacles, dynamic_obstacles=None, self_obs=None):
        # Run prediction for each model
        # trajectories shape: (K, N+1, 2)
        trajectories = []
        for model in self.models:
            traj = self.predict_trajectory(model, history, current_state, static_obstacles, dynamic_obstacles, self_obs)
            trajectories.append(traj)
            
        trajectories = np.array(trajectories)
        
        # Calculate Mean and Covariance
        # Mean: (N+1, 2) -> (2, N+1) for return
        means = np.mean(trajectories, axis=0).T 
        
        covs = []
        last_sigma_x = 0.0
        last_sigma_y = 0.0
        
        for t in range(const.N + 1):
            if len(self.models) == 1:
                c = np.diag([0.01, 0.01]) # Fallback
            else:
                c = np.cov(trajectories[:, t, :], rowvar=False)
                c = c + np.eye(2) * 1e-6 # Stability
            
            # --- Uncertainty Limiting (Cone Shape) ---
            # Extract current sigmas
            sigma_x = np.sqrt(c[0, 0])
            sigma_y = np.sqrt(c[1, 1])
            
            # Clamp Growth
            if t > 0:
                sigma_x_clamped = min(sigma_x, last_sigma_x + const.MAX_SIGMA_GROWTH)
                sigma_y_clamped = min(sigma_y, last_sigma_y + const.MAX_SIGMA_GROWTH)
            else:
                # t=0 is current state, usually low uncertainty
                sigma_x_clamped = sigma_x
                sigma_y_clamped = sigma_y
                
            # If we clamped, we need to adjust the covariance matrix to preserve correlation
            if sigma_x > 1e-6 and sigma_y > 1e-6:
                rho = c[0, 1] / (sigma_x * sigma_y)
                
                # Reconstruct C with clamped sigmas
                c[0, 0] = sigma_x_clamped ** 2
                c[1, 1] = sigma_y_clamped ** 2
                c[0, 1] = rho * sigma_x_clamped * sigma_y_clamped
                c[1, 0] = c[0, 1]
            
            last_sigma_x = sigma_x_clamped
            last_sigma_y = sigma_y_clamped
            # ----------------------------------------
                 
            covs.append(c)
            
        return means, covs

def get_predictor_module(method=None):
    if method is None:
        method = const.PREDICTION_METHOD
        
    if method == 'LSTM':
        path = os.path.join(const.PRED_MODEL_DIR, "lstm_single.pth")
        return LSTMPredictorWrapper(path, device=DEVICE)
    elif method == 'LSTM_ENSEMBLE':
        return LSTMDeepEnsemblePredictor(const.PRED_MODEL_DIR, device=DEVICE)
    else:
        raise ValueError(f"Unknown prediction method: {method}")
