"""Constants for the unicycle robot simulation."""

import numpy as np
import os

# --- System Settings ---
LOGGING_ENABLED = False
HEADLESS_MODE = False
NMPC_USE_JIT = True
# Options: 'LSTM', 'LSTM_ENSEMBLE'
PREDICTION_METHOD = 'LSTM_ENSEMBLE' 

# --- Simulation Parameters ---
MAX_SIM_STEPS = 500
DT = 0.1
N = 20  # Prediction horizon

# --- Obstacle Parameters ---
K = 10 
L = 3 
K_CLOSEST = 4 # Number of closest dynamic obstacles to consider for RL state/action
D_OBS_R = 1.0 
MAX_D_OBS_VEL = 4.0 
MIN_D_OBS_VEL = 2.0 

# --- Bounce Physics ---
# Standard deviation for the bounce angle noise (radians)
BOUNCE_ANGLE_STD = np.pi / 12  # ~15 degrees

# --- Uncertainty Parameters ---
OBSTACLE_POS_NOISE_STD = 0.15 # Measurement noise
UNCERTAINTY_GROWTH_RATE = 0.1 
HEADING_NOISE_RANGE = np.pi / 18 
SIGMA_BOUND_LOWER = 0.1
SIGMA_BOUND_UPPER = 3.0
SIGMA_INIT = (SIGMA_BOUND_LOWER + SIGMA_BOUND_UPPER) / 2.0  # Neutral starting sigma for RL (1.55)
MAX_UNCERTAINTY_MARGIN = 0.5

# --- Robot Parameters (First Order) ---
# State: [x, y, theta]
# Control: [v, w]
GOAL_RADIUS = 1.5 
ROBOT_RADIUS = 1.0 
MIN_START_GOAL_DIST = 20.0 

MAX_LINEAR_VEL = 5.0 # m/s
MIN_LINEAR_VEL = -5.0 # m/s
MAX_ANGULAR_VEL = np.pi / 2 # rad/s
V_TARGET = 2.0 # Target cruising speed

# Robot Measurement Noise
ROBOT_POS_NOISE_STD = 0.1 # meters

# --- NMPC Parameters ---
Q_path = np.diag([2.0, 2.0]) # Weight for path tracking error
R = np.diag([0.1, 0.1]) # Weight for control inputs [v, w]
D_SAFE = 0.25
HARD_COLLISION_BUFFER = 0.0
Q_PROXIMITY = 500.0 # Weight for repulsive proximity cost to dynamic obstacles
Q_PROXIMITY_STATIC = 200.0 # Weight for repulsive proximity cost to static obstacles
STATIC_SOFT_CLEARANCE = 0.0 # Extra soft buffer outside hard static CBF
DYNAMIC_SOFT_CLEARANCE = 0.0 # Extra soft buffer outside hard dynamic CBF
Q_STATIC_SOFT_BARRIER = 0.0 # Soft penalty weight for entering preferred static buffer
Q_DYNAMIC_SOFT_BARRIER = 0.0 # Soft penalty weight for entering preferred dynamic buffer
STATIC_RECOVERY_THRESHOLD = 2.0 # Distance threshold to trigger recovery trajectory seeding

# --- Environment Parameters ---
X_LIM = 45.0 
Y_LIM = 45.0 
GRID_RESOLUTION = 1.0 
BORDER_WIDTH = 3 
MIN_SPAWN_H_VALUE = 2.0

# --- Planner Parameters ---
PATH_DEVIATION_THRESHOLD = 3.0 
VISIBILITY_BUF = 0.8 
PATH_RESOLUTION = 0.5 
STATIC_OBS_SPACING_ADDITION = 3.0 

# --- Reward Parameters ---
REACHED_GOAL_REWARD = 5000.0
COLLISION_PENALTY = -5000.0
FAILURE_PENALTY = -5.0 # New penalty for planner failure
NMPC_FAIL_PENALTY = -5000.0 # Terminal penalty when IPOPT fails to solve (episode ends immediately)
REWARD_STEP_PENALTY = -1.0 
PROGRESS_REWARD = 10.0  # Reduced from 50.0 so terminal rewards (goal/collision) dominate learning signal
SIGMA_CHANGE_PENALTY_WEIGHT = 0.5  # Drastically reduced so safety shaping dominates sigma smoothness
NEAR_MISS_PENALTY_WEIGHT = 10.0  # Strong quadratic penalty when margin < target (safety-first)
H_DYN_TARGET = 2.0  # Target h_dyn value — penalty applies when margin is below this
H_STAT_TARGET = 2.0  # Target h_stat value — penalty applies when static margin is below this
SAFETY_MARGIN_IMPROVEMENT_WEIGHT = 2.0  # Per-obstacle reward for improving safety margin
EASY_SCENE_TTC_THRESHOLD = 3.0  # TTC above which sigma penalty is applied (gate sigma smoothness on danger)

# --- RL Common Hyperparameters ---
RL_TRAIN_EPISODES = 5000
RL_TEST_EPISODES = 1000
TEST_INTERVAL_EPISODES = 100

# --- Feature Extraction ---
PRED_WAYPOINT_INDICES = [5, 10, 15] 
DYN_OBS_BASE_FEAT_DIM = 8 # [rel_x, rel_y, v_x, v_y, ttc, cos_bearing, is_approaching, closest_static_dist] (prev_sigma +1)
H_DYN_NORM_SCALE = 25.0  # Normalization scale for min_h_dyn feature (in m²); clips to [-1, 1]
H_STAT_NORM_SCALE = 25.0  # Normalization scale for min_h_stat feature (in m²); clips to [-1, 1]

# --- SAC / PPO Hyperparameters (Unchanged) ---
SAC_HIDDEN_DIM = 512
SAC_REPLAY_BUFFER_SIZE = 100000
SAC_BATCH_SIZE = 256
SAC_GAMMA = 0.99
SAC_TAU = 0.005
SAC_ALPHA = 0.2  # Initial alpha (will be auto-tuned during training)
SAC_ALPHA_LR = 3e-4  # Learning rate for automatic entropy tuning
SAC_LR_ACTOR = 3e-4
SAC_LR_CRITIC = 3e-4
SAC_START_STEPS = 1000
SAC_UPDATES_PER_STEP = 1

PPO_HIDDEN_DIM = 512
PPO_LR = 3e-4
PPO_GAMMA = 0.99
PPO_K_EPOCHS = 10       
PPO_EPS_CLIP = 0.2      
PPO_UPDATE_TIMESTEP = 2000 
PPO_ACTION_STD = 0.6    
PPO_ACTION_STD_DECAY_RATE = 0.05
PPO_MIN_ACTION_STD = 0.1
PPO_ACTION_STD_DECAY_FREQ = 50000

# --- LSTM Prediction Parameters ---
LSTM_INPUT_DIM = 6 + 4 # [x, y, vx, vy, static_vec_x, static_vec_y] + [min_dyn_dx, min_dyn_dy, min_dyn_vx, min_dyn_vy]
LSTM_HIDDEN_DIM = 256
LSTM_NUM_LAYERS = 3
LSTM_OUTPUT_DIM = 2 
LSTM_SEQ_LEN = 10
MAX_SIGMA_GROWTH = 0.05 # Max increase in variance (sigma) per time step during inference 
PHANTOM_OBSTACLE_THRESHOLD = 3.0 # Distance (m) to nearest obstacle to consider "Free Space" 
LSTM_PRED_HORIZON = N 
LSTM_BATCH_SIZE = 128
LSTM_LR = 1e-4
LSTM_EPOCHS = 100

# --- File Paths ---
RL_MODEL_DIR = "/home/jainik/Documents/adaptive_bounds/src/external/adaptive_sigma/rl_models"
RL_PLOT_DIR = "/home/jainik/Documents/adaptive_bounds/src/external/adaptive_sigma/rl_plots"
TRAINING_LOG_DIR = "./training_logs"
TESTING_LOG_DIR = "/home/jainik/Documents/adaptive_bounds/src/external/adaptive_sigma/testing_logs"
SAC_ACTOR_FILENAME = "sac_actor.pth"
SAC_CRITIC_FILENAME = "sac_critic.pth"
PPO_POLICY_FILENAME = "ppo_policy.pth"


# --- DDPG Hyperparameters ---
DDPG_HIDDEN_DIM = 512
DDPG_LR_ACTOR = 1e-4
DDPG_LR_CRITIC = 1e-3
DDPG_GAMMA = 0.99
DDPG_TAU = 0.005
DDPG_BATCH_SIZE = 64
DDPG_START_STEPS = 1000
DDPG_ACTOR_FILENAME = "ddpg_actor.pth"
DDPG_CRITIC_FILENAME = "ddpg_critic.pth"

PRED_MODEL_DIR = "/home/jainik/Documents/adaptive_bounds/pred_models"
PRED_DATA_DIR = "/home/jainik/Documents/adaptive_bounds/pred_data"
LSTM_FILENAME = "lstm_predictor.pth"
DATA_COLLECTION_FILE = "obstacle_data.npz"
SCALER_FILENAME = "scaler_params.pkl"

os.makedirs(RL_MODEL_DIR, exist_ok=True)
os.makedirs(RL_PLOT_DIR, exist_ok=True)
os.makedirs(TRAINING_LOG_DIR, exist_ok=True)
os.makedirs(TESTING_LOG_DIR, exist_ok=True)
os.makedirs(PRED_MODEL_DIR, exist_ok=True)
os.makedirs(PRED_DATA_DIR, exist_ok=True)
