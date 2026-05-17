import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.distributions import MultivariateNormal
import numpy as np
import os
import constants as const

def get_device():
    if torch.cuda.is_available():
        print("RL Agent: Using CUDA backend.")
        return torch.device("cuda")
    elif torch.backends.mps.is_available():
        print("RL Agent: Using MPS backend.")
        return torch.device("mps")
    else:
        print("RL Agent: Using CPU backend.")
        return torch.device("cpu")

DEVICE = get_device()

# =================================================================================
#                                  SHARED UTILS
# =================================================================================

class ReplayBuffer:
    def __init__(self, state_dim, action_dim, max_size=const.SAC_REPLAY_BUFFER_SIZE):
        self.max_size = max_size
        self.ptr = 0
        self.size = 0

        self.state = np.zeros((max_size, state_dim))
        self.action = np.zeros((max_size, action_dim))
        self.reward = np.zeros((max_size, 1))
        self.next_state = np.zeros((max_size, state_dim))
        self.not_done = np.zeros((max_size, 1))

    def add(self, state, action, reward, next_state, done):
        self.state[self.ptr] = state
        self.action[self.ptr] = action
        self.reward[self.ptr] = reward
        self.next_state[self.ptr] = next_state
        self.not_done[self.ptr] = 1. - int(done)

        self.ptr = (self.ptr + 1) % self.max_size
        self.size = min(self.size + 1, self.max_size)

    def sample(self, batch_size):
        ind = np.random.randint(0, self.size, size=batch_size)
        return (
            torch.FloatTensor(self.state[ind]).to(DEVICE),
            torch.FloatTensor(self.action[ind]).to(DEVICE),
            torch.FloatTensor(self.reward[ind]).to(DEVICE),
            torch.FloatTensor(self.next_state[ind]).to(DEVICE),
            torch.FloatTensor(self.not_done[ind]).to(DEVICE)
        )

# =================================================================================
#                                  SAC AGENT
# =================================================================================

class SACActor(nn.Module):
    def __init__(self, state_dim, action_dim, max_action):
        super(SACActor, self).__init__()
        self.l1 = nn.Linear(state_dim, const.SAC_HIDDEN_DIM)
        self.l2 = nn.Linear(const.SAC_HIDDEN_DIM, const.SAC_HIDDEN_DIM)
        self.mean = nn.Linear(const.SAC_HIDDEN_DIM, action_dim)
        torch.nn.init.constant_(self.mean.bias, 0.0)  # Neutral init: tanh(0)=0 → mid-range sigma ≈ 1.55
        self.log_std = nn.Linear(const.SAC_HIDDEN_DIM, action_dim)
        self.max_action = max_action

    def forward(self, state):
        a = F.relu(self.l1(state))
        a = F.relu(self.l2(a))
        mean = self.mean(a)
        log_std = self.log_std(a)
        log_std = torch.clamp(log_std, -20, 2)
        return mean, log_std

    def sample(self, state):
        mean, log_std = self.forward(state)
        std = log_std.exp()
        normal = torch.distributions.Normal(mean, std)
        x_t = normal.rsample()  # Reparameterization trick
        action = torch.tanh(x_t) * self.max_action
        
        # Enforcing Action Bound
        log_prob = normal.log_prob(x_t)
        log_prob -= torch.log(self.max_action * (1 - action.pow(2)) + 1e-6)
        log_prob = log_prob.sum(1, keepdim=True)
        return action, log_prob

class SACCritic(nn.Module):
    def __init__(self, state_dim, action_dim):
        super(SACCritic, self).__init__()
        # Q1 architecture
        self.l1 = nn.Linear(state_dim + action_dim, const.SAC_HIDDEN_DIM)
        self.l2 = nn.Linear(const.SAC_HIDDEN_DIM, const.SAC_HIDDEN_DIM)
        self.l3 = nn.Linear(const.SAC_HIDDEN_DIM, 1)

        # Q2 architecture
        self.l4 = nn.Linear(state_dim + action_dim, const.SAC_HIDDEN_DIM)
        self.l5 = nn.Linear(const.SAC_HIDDEN_DIM, const.SAC_HIDDEN_DIM)
        self.l6 = nn.Linear(const.SAC_HIDDEN_DIM, 1)

    def forward(self, state, action):
        sa = torch.cat([state, action], 1)

        q1 = F.relu(self.l1(sa))
        q1 = F.relu(self.l2(q1))
        q1 = self.l3(q1)

        q2 = F.relu(self.l4(sa))
        q2 = F.relu(self.l5(q2))
        q2 = self.l6(q2)
        return q1, q2

class SACAgent:
    def __init__(self, state_dim, action_dim, max_action):
        self.actor = SACActor(state_dim, action_dim, max_action).to(DEVICE)
        self.actor_optimizer = optim.Adam(self.actor.parameters(), lr=const.SAC_LR_ACTOR)

        self.critic = SACCritic(state_dim, action_dim).to(DEVICE)
        self.critic_optimizer = optim.Adam(self.critic.parameters(), lr=const.SAC_LR_CRITIC)
        
        # Target Critic
        self.critic_target = SACCritic(state_dim, action_dim).to(DEVICE)
        self.critic_target.load_state_dict(self.critic.state_dict())

        self.replay_buffer = ReplayBuffer(state_dim, action_dim)
        self.max_action = max_action
        self.discount = const.SAC_GAMMA
        self.tau = const.SAC_TAU
        
        # Automatic entropy tuning
        self.target_entropy = -action_dim  # Standard SAC heuristic: -|A|
        self.log_alpha = torch.tensor(np.log(const.SAC_ALPHA), dtype=torch.float32, requires_grad=True, device=DEVICE)
        self.alpha_optimizer = optim.Adam([self.log_alpha], lr=const.SAC_ALPHA_LR)
        self.alpha = self.log_alpha.exp().item()

    def select_action(self, state, evaluate=False):
        with torch.no_grad():
            state = torch.FloatTensor(state.reshape(1, -1)).to(DEVICE)
            if evaluate:
                mean, _ = self.actor(state)
                action = torch.tanh(mean) * self.max_action
            else:
                action, _ = self.actor.sample(state)
        return action.cpu().data.numpy().flatten()

    def train(self, iterations):
        if self.replay_buffer.size < const.SAC_BATCH_SIZE:
            return

        for _ in range(iterations):
            state, action, reward, next_state, not_done = self.replay_buffer.sample(const.SAC_BATCH_SIZE)

            with torch.no_grad():
                next_action, log_prob_next = self.actor.sample(next_state)
                target_Q1, target_Q2 = self.critic_target(next_state, next_action)
                target_Q = torch.min(target_Q1, target_Q2) - self.alpha * log_prob_next
                target_Q = reward + (self.discount * not_done * target_Q)

            current_Q1, current_Q2 = self.critic(state, action)
            critic_loss = F.mse_loss(current_Q1, target_Q) + F.mse_loss(current_Q2, target_Q)

            self.critic_optimizer.zero_grad()
            critic_loss.backward()
            torch.nn.utils.clip_grad_norm_(self.critic.parameters(), max_norm=1.0)
            self.critic_optimizer.step()

            action_new, log_prob_new = self.actor.sample(state)
            Q1_new, Q2_new = self.critic(state, action_new)
            Q_new = torch.min(Q1_new, Q2_new)
            actor_loss = (self.alpha * log_prob_new - Q_new).mean()

            self.actor_optimizer.zero_grad()
            actor_loss.backward()
            torch.nn.utils.clip_grad_norm_(self.actor.parameters(), max_norm=1.0)
            self.actor_optimizer.step()

            # Automatic entropy tuning: update alpha
            alpha_loss = -(self.log_alpha * (log_prob_new + self.target_entropy).detach()).mean()
            self.alpha_optimizer.zero_grad()
            alpha_loss.backward()
            self.alpha_optimizer.step()
            self.alpha = self.log_alpha.exp().item()

            # Soft Update Target
            for param, target_param in zip(self.critic.parameters(), self.critic_target.parameters()):
                target_param.data.copy_(self.tau * param.data + (1 - self.tau) * target_param.data)

    def save(self, directory):
        torch.save(self.actor.state_dict(), os.path.join(directory, const.SAC_ACTOR_FILENAME))
        torch.save(self.critic.state_dict(), os.path.join(directory, const.SAC_CRITIC_FILENAME))
        torch.save(self.log_alpha, os.path.join(directory, 'sac_log_alpha.pth'))
        print(f"Saved SAC models to {directory}")

    def load(self, directory):
        actor_path = os.path.join(directory, const.SAC_ACTOR_FILENAME)
        critic_path = os.path.join(directory, const.SAC_CRITIC_FILENAME)
        alpha_path = os.path.join(directory, 'sac_log_alpha.pth')
        
        if os.path.exists(actor_path):
            self.actor.load_state_dict(torch.load(actor_path, map_location=DEVICE))
            print(f"Loaded Actor from {actor_path}")
        if os.path.exists(critic_path):
            self.critic.load_state_dict(torch.load(critic_path, map_location=DEVICE))
            self.critic_target.load_state_dict(self.critic.state_dict())
            print(f"Loaded Critic from {critic_path}")
        if os.path.exists(alpha_path):
            self.log_alpha = torch.load(alpha_path, map_location=DEVICE)
            self.log_alpha.requires_grad = True
            self.alpha_optimizer = optim.Adam([self.log_alpha], lr=const.SAC_ALPHA_LR)
            self.alpha = self.log_alpha.exp().item()
            print(f"Loaded alpha={self.alpha:.4f} from {alpha_path}")

# =================================================================================
#                                  PPO AGENT
# =================================================================================

class RolloutBuffer:
    def __init__(self):
        self.actions = []
        self.states = []
        self.logprobs = []
        self.rewards = []
        self.state_values = []
        self.is_terminals = []

    def clear(self):
        del self.actions[:]
        del self.states[:]
        del self.logprobs[:]
        del self.rewards[:]
        del self.state_values[:]
        del self.is_terminals[:]

class PPOActorCritic(nn.Module):
    def __init__(self, state_dim, action_dim, action_std_init):
        super(PPOActorCritic, self).__init__()
        self.action_dim = action_dim
        self.action_var = torch.full((action_dim,), action_std_init * action_std_init).to(DEVICE)

        # Actor
        self.actor = nn.Sequential(
            nn.Linear(state_dim, const.PPO_HIDDEN_DIM),
            nn.Tanh(),
            nn.Linear(const.PPO_HIDDEN_DIM, const.PPO_HIDDEN_DIM),
            nn.Tanh(),
            nn.Linear(const.PPO_HIDDEN_DIM, action_dim),
            nn.Tanh() # Output -1 to 1
        )
        torch.nn.init.constant_(self.actor[4].bias, -2.0)

        # Critic
        self.critic = nn.Sequential(
            nn.Linear(state_dim, const.PPO_HIDDEN_DIM),
            nn.Tanh(),
            nn.Linear(const.PPO_HIDDEN_DIM, const.PPO_HIDDEN_DIM),
            nn.Tanh(),
            nn.Linear(const.PPO_HIDDEN_DIM, 1)
        )

    def set_action_std(self, new_action_std):
        self.action_var = torch.full((self.action_dim,), new_action_std * new_action_std).to(DEVICE)

    def forward(self):
        raise NotImplementedError

    def act(self, state):
        action_mean = self.actor(state)
        cov_mat = torch.diag(self.action_var).unsqueeze(dim=0)
        dist = MultivariateNormal(action_mean, cov_mat)

        action = dist.sample()
        action_logprob = dist.log_prob(action)
        state_val = self.critic(state)

        return action.detach(), action_logprob.detach(), state_val.detach()

    def evaluate(self, state, action):
        action_mean = self.actor(state)
        
        action_var = self.action_var.expand_as(action_mean)
        cov_mat = torch.diag_embed(action_var).to(DEVICE)
        dist = MultivariateNormal(action_mean, cov_mat)
        
        # For Single Action Environments.
        if self.action_dim == 1:
            action = action.reshape(-1, self.action_dim)

        action_logprobs = dist.log_prob(action)
        dist_entropy = dist.entropy()
        state_values = self.critic(state)
        
        return action_logprobs, state_values, dist_entropy

class PPOAgent:
    def __init__(self, state_dim, action_dim, lr, gamma, K_epochs, eps_clip):
        self.gamma = gamma
        self.eps_clip = eps_clip
        self.K_epochs = K_epochs
        
        self.action_std = const.PPO_ACTION_STD
        self.buffer = RolloutBuffer()

        self.policy = PPOActorCritic(state_dim, action_dim, self.action_std).to(DEVICE)
        self.optimizer = torch.optim.Adam([
                        {'params': self.policy.actor.parameters(), 'lr': lr},
                        {'params': self.policy.critic.parameters(), 'lr': lr}
                    ])

        self.policy_old = PPOActorCritic(state_dim, action_dim, self.action_std).to(DEVICE)
        self.policy_old.load_state_dict(self.policy.state_dict())
        
        self.MseLoss = nn.MSELoss()

    def set_action_std(self, new_action_std):
        self.action_std = new_action_std
        self.policy.set_action_std(new_action_std)
        self.policy_old.set_action_std(new_action_std)

    def decay_action_std(self, action_std_decay_rate, min_action_std):
        self.action_std = self.action_std - action_std_decay_rate
        self.action_std = round(self.action_std, 4)
        if (self.action_std <= min_action_std):
            self.action_std = min_action_std
            print("setting actor output action_std to min_action_std: ", self.action_std)
        else:
            print("setting actor output action_std to: ", self.action_std)
        self.set_action_std(self.action_std)

    def select_action(self, state, evaluate=False):
        if evaluate:
            with torch.no_grad():
                state = torch.FloatTensor(state).to(DEVICE)
                action_mean = self.policy.actor(state)
                # If deterministic, just return mean
                return action_mean.cpu().data.numpy().flatten()
        
        with torch.no_grad():
            state = torch.FloatTensor(state).to(DEVICE)
            action, action_logprob, state_val = self.policy_old.act(state)
            
        self.buffer.states.append(state)
        self.buffer.actions.append(action)
        self.buffer.logprobs.append(action_logprob)
        self.buffer.state_values.append(state_val)

        return action.cpu().data.numpy().flatten()

    def update(self):
        # Monte Carlo estimate of returns
        rewards = []
        discounted_reward = 0
        for reward, is_terminal in zip(reversed(self.buffer.rewards), reversed(self.buffer.is_terminals)):
            if is_terminal:
                discounted_reward = 0
            discounted_reward = reward + (self.gamma * discounted_reward)
            rewards.insert(0, discounted_reward)
            
        # Keep returns unnormalized for value function fitting
        returns = torch.tensor(rewards, dtype=torch.float32).to(DEVICE)

        # Convert list to tensor
        old_states = torch.squeeze(torch.stack(self.buffer.states, dim=0)).detach().to(DEVICE)
        old_actions = torch.squeeze(torch.stack(self.buffer.actions, dim=0)).detach().to(DEVICE)
        old_logprobs = torch.squeeze(torch.stack(self.buffer.logprobs, dim=0)).detach().to(DEVICE)
        old_state_values = torch.squeeze(torch.stack(self.buffer.state_values, dim=0)).detach().to(DEVICE)

        # Calculating advantages from unnormalized returns
        advantages = returns.detach() - old_state_values.detach()
        # Normalize ADVANTAGES (not returns) for stable gradient updates
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        # Optimize policy for K epochs
        for _ in range(self.K_epochs):
            # Evaluating old actions and values
            logprobs, state_values, dist_entropy = self.policy.evaluate(old_states, old_actions)

            # match state_values tensor dimensions with returns tensor
            state_values = torch.squeeze(state_values)
            
            # Finding the ratio (pi_theta / pi_theta__old)
            ratios = torch.exp(logprobs - old_logprobs.detach())

            # Finding Surrogate Loss
            surr1 = ratios * advantages
            surr2 = torch.clamp(ratios, 1-self.eps_clip, 1+self.eps_clip) * advantages

            # final loss of clipped objective PPO
            # Value loss uses unnormalized returns so critic learns the right scale
            loss = -torch.min(surr1, surr2) + 0.5 * self.MseLoss(state_values, returns) - 0.01 * dist_entropy
            
            # take gradient step
            self.optimizer.zero_grad()
            loss.mean().backward()
            torch.nn.utils.clip_grad_norm_(self.policy.parameters(), max_norm=0.5)
            self.optimizer.step()
            
        # Copy new weights into old policy
        self.policy_old.load_state_dict(self.policy.state_dict())

        # clear buffer
        self.buffer.clear()

    def save(self, directory):
        path = os.path.join(directory, const.PPO_POLICY_FILENAME)
        torch.save(self.policy.state_dict(), path)
        print(f"Saved PPO model to {path}")

    def load(self, directory):
        path = os.path.join(directory, const.PPO_POLICY_FILENAME)
        if os.path.exists(path):
            self.policy.load_state_dict(torch.load(path, map_location=DEVICE))
            self.policy_old.load_state_dict(self.policy.state_dict())
            print(f"Loaded PPO model from {path}")
        else:
            print(f"Error: Model file not found at {path}")

# =================================================================================
#                                  DDPG AGENT
# =================================================================================

class DDPGActor(nn.Module):
    def __init__(self, state_dim, action_dim, max_action):
        super(DDPGActor, self).__init__()
        self.l1 = nn.Linear(state_dim, const.DDPG_HIDDEN_DIM)
        self.l2 = nn.Linear(const.DDPG_HIDDEN_DIM, const.DDPG_HIDDEN_DIM)
        self.l3 = nn.Linear(const.DDPG_HIDDEN_DIM, action_dim)
        torch.nn.init.constant_(self.l3.bias, -2.0)
        self.max_action = max_action

    def forward(self, state):
        a = F.relu(self.l1(state))
        a = F.relu(self.l2(a))
        return self.max_action * torch.tanh(self.l3(a))

class DDPGCritic(nn.Module):
    def __init__(self, state_dim, action_dim):
        super(DDPGCritic, self).__init__()
        self.l1 = nn.Linear(state_dim + action_dim, const.DDPG_HIDDEN_DIM)
        self.l2 = nn.Linear(const.DDPG_HIDDEN_DIM, const.DDPG_HIDDEN_DIM)
        self.l3 = nn.Linear(const.DDPG_HIDDEN_DIM, 1)

    def forward(self, state, action):
        q = F.relu(self.l1(torch.cat([state, action], 1)))
        q = F.relu(self.l2(q))
        return self.l3(q)

class DDPGAgent:
    def __init__(self, state_dim, action_dim, max_action):
        self.actor = DDPGActor(state_dim, action_dim, max_action).to(DEVICE)
        self.actor_target = DDPGActor(state_dim, action_dim, max_action).to(DEVICE)
        self.actor_target.load_state_dict(self.actor.state_dict())
        self.actor_optimizer = optim.Adam(self.actor.parameters(), lr=const.DDPG_LR_ACTOR)

        self.critic = DDPGCritic(state_dim, action_dim).to(DEVICE)
        self.critic_target = DDPGCritic(state_dim, action_dim).to(DEVICE)
        self.critic_target.load_state_dict(self.critic.state_dict())
        self.critic_optimizer = optim.Adam(self.critic.parameters(), lr=const.DDPG_LR_CRITIC)

        self.replay_buffer = ReplayBuffer(state_dim, action_dim)
        self.max_action = max_action
        self.state_dim = state_dim
        self.action_dim = action_dim

    def select_action(self, state, evaluate=False):
        state = torch.FloatTensor(state.reshape(1, -1)).to(DEVICE)
        return self.actor(state).cpu().data.numpy().flatten()

    def train(self, iterations=1):
        if self.replay_buffer.size < const.DDPG_BATCH_SIZE:
            return

        for _ in range(iterations):
            # Sample replay buffer
            state, action, reward, next_state, not_done = self.replay_buffer.sample(const.DDPG_BATCH_SIZE)

            # Compute the target Q value
            with torch.no_grad():
                target_Q = self.critic_target(next_state, self.actor_target(next_state))
                target_Q = reward + const.DDPG_GAMMA * not_done * target_Q

            # Get current Q estimate
            current_Q = self.critic(state, action)

            # Compute critic loss
            critic_loss = F.mse_loss(current_Q, target_Q)

            # Optimize the critic
            self.critic_optimizer.zero_grad()
            critic_loss.backward()
            torch.nn.utils.clip_grad_norm_(self.critic.parameters(), max_norm=1.0)
            self.critic_optimizer.step()

            # Compute actor loss
            actor_loss = -self.critic(state, self.actor(state)).mean()

            # Optimize the actor
            self.actor_optimizer.zero_grad()
            actor_loss.backward()
            torch.nn.utils.clip_grad_norm_(self.actor.parameters(), max_norm=1.0)
            self.actor_optimizer.step()

            # Update the frozen target models
            for param, target_param in zip(self.critic.parameters(), self.critic_target.parameters()):
                target_param.data.copy_(const.DDPG_TAU * param.data + (1 - const.DDPG_TAU) * target_param.data)

            for param, target_param in zip(self.actor.parameters(), self.actor_target.parameters()):
                target_param.data.copy_(const.DDPG_TAU * param.data + (1 - const.DDPG_TAU) * target_param.data)

    def save(self, directory):
        torch.save(self.actor.state_dict(), os.path.join(directory, const.DDPG_ACTOR_FILENAME))
        torch.save(self.critic.state_dict(), os.path.join(directory, const.DDPG_CRITIC_FILENAME))
        print(f"Saved DDPG models to {directory}")

    def load(self, directory):
        actor_path = os.path.join(directory, const.DDPG_ACTOR_FILENAME)
        critic_path = os.path.join(directory, const.DDPG_CRITIC_FILENAME)
        
        if os.path.exists(actor_path):
            self.actor.load_state_dict(torch.load(actor_path, map_location=DEVICE))
            self.actor_target.load_state_dict(self.actor.state_dict())
            print(f"Loaded Actor from {actor_path}")
        if os.path.exists(critic_path):
            self.critic.load_state_dict(torch.load(critic_path, map_location=DEVICE))
            self.critic_target.load_state_dict(self.critic.state_dict())
            print(f"Loaded Critic from {critic_path}")
