import sys
import os
import random
import argparse
import numpy as np
import pyspiel
from open_spiel.python import rl_environment

# Import our env to trigger registration
import w8_rl.env.griddly_env

# Simple Q-Learning implementation to avoid complex dependencies
class SimpleQLearningAgent:
    def __init__(self, num_actions, alpha=0.1, gamma=0.99, epsilon=0.1):
        self.q_table = {}
        self.num_actions = num_actions
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon
    
    def get_state_key(self, observation):
        # Hash the observation tensor to use as a dictionary key
        return str(observation)

    def step(self, time_step, is_evaluation=False):
        obs_key = self.get_state_key(time_step.observations["info_state"][0])
        
        # Initialize if new state
        if obs_key not in self.q_table:
            self.q_table[obs_key] = np.zeros(self.num_actions)

        # Epsilon-greedy action selection
        if not is_evaluation and random.random() < self.epsilon:
            action = random.randint(0, self.num_actions - 1)
        else:
            action = np.argmax(self.q_table[obs_key])
            
        return action

    def learn(self, time_step, action, next_time_step):
        # Q-learning update
        obs_key = self.get_state_key(time_step.observations["info_state"][0])
        next_obs_key = self.get_state_key(next_time_step.observations["info_state"][0])
        reward = next_time_step.rewards[0]
        
        if next_obs_key not in self.q_table:
            self.q_table[next_obs_key] = np.zeros(self.num_actions)
            
        best_next_action = np.max(self.q_table[next_obs_key])
        
        current_q = self.q_table[obs_key][action]
        new_q = current_q + self.alpha * (reward + self.gamma * best_next_action - current_q)
        self.q_table[obs_key][action] = new_q

def play_random(game):
    print("\n--- Playing with Random Agent ---")
    state = game.new_initial_state()
    print("Initial state ready.")
    print(state.observation_string(0))
    
    total_reward = 0
    while not state.is_terminal():
        obs = state.observation_tensor(0)
        legal_actions = state.legal_actions()
        action = random.choice(legal_actions)
        action_char = ['w', 'a', 's', 'd'][action]
        
        print(f"Action: {action} ({action_char})")
        state.apply_action(action)
        
        rewards = state.rewards()
        print(f"Reward: {rewards[0]:.4f}")
        total_reward += rewards[0]
        
    print(f"\nGame Over! Total Return: {total_reward}")

def train_dqn(game):
    print("\n--- Training with DQN Agent ---")
    
    # 1. Wrap the game in an RL Environment
    # CRITICAL: Pass the EXISTING game instance to avoid re-initializing connection
    env = rl_environment.Environment(game)
    info_state_size = env.observation_spec()["info_state"][0]
    num_actions = env.action_spec()["num_actions"]

    # 2. Create DQN Agent
    agent = dqn.DQN(
        player_id=0,
        state_representation_size=info_state_size,
        num_actions=num_actions,
        hidden_layers_sizes=[64, 64],
        replay_buffer_capacity=10000,
        batch_size=32,
        epsilon_start=1.0,
        epsilon_end=0.1,
        epsilon_decay_duration=1000  # Decay over 1000 steps
    )

    # 3. Training Loop
    num_episodes = 5  # Keep it small for testing
    
    for episode in range(num_episodes):
        time_step = env.reset()
        episode_reward = 0
        
        while not time_step.last():
            # Agent picks action
            action = agent.step(time_step)
            
            # Environment steps
            time_step = env.step([action])
            
            # Agent learns
            if not time_step.last():
                pass 
            else:
                agent.step(time_step)

            episode_reward += time_step.rewards[0]
            print(f"Ep {episode} | Reward: {time_step.rewards[0]:.4f}")

        print(f"Episode {episode} finished. Total Reward: {episode_reward}")

    print("Training complete.")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--algo", type=str, default="random", choices=["random", "dqn"], help="Algorithm to use")
    args = parser.parse_args()

    print(f"Loading Griddly OpenSpiel Game with {args.algo}...")
    
    # Load game ONCE. This triggers the CDP connection.
    game = pyspiel.load_game("griddly_cdp")
    
    if args.algo == "random":
        play_random(game)
    elif args.algo == "dqn":
        train_dqn(game)

if __name__ == "__main__":
    main()