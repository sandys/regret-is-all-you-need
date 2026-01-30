import sys
import os
import random
import argparse
import numpy as np
import pyspiel
from open_spiel.python import rl_environment
# DQN is located in the tensorflow submodule
from open_spiel.python.algorithms.tf import dqn

# Import our custom game definition
import griddly_cdp_game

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