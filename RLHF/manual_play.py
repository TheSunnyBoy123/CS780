"""
Manual Play for RLHF - Collect human demonstrations.
=============================================================================
Run this to play the game and record your actions.
Controls: 1=L45, 2=L22, 3=FW, 4=R22, 5=R45, q=quit

Data is saved to human_demos.npz after each episode.
"""

import argparse
import os
import cv2
import numpy as np
import sys
from datetime import datetime

# Add parent dir to path to import obelix
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)) + "/..")
import obelix


def save_demo(observations, actions, rewards, returns, episode_return):
    """Append demo data to human_demos.npz"""
    demo_path = "RLHF/human_demos.npz"
    
    # Load existing data if available
    existing_obs, existing_act, existing_rew, existing_ret, existing_epi_ret = None, None, None, None, None
    if os.path.exists(demo_path):
        data = np.load(demo_path)
        existing_obs = data['observations']
        existing_act = data['actions']
        existing_rew = data['rewards']
        existing_ret = data['returns']
        existing_epi_ret = data['episode_returns']
    
    # Append new episode
    observations = np.array(observations, dtype=np.float32)
    actions = np.array(actions, dtype=np.int32)
    rewards = np.array(rewards, dtype=np.float32)
    returns = np.array(returns, dtype=np.float32)
    episode_return = np.array([episode_return], dtype=np.float32)
    
    if existing_obs is not None:
        observations = np.concatenate([existing_obs, observations], axis=0)
        actions = np.concatenate([existing_act, actions], axis=0)
        rewards = np.concatenate([existing_rew, rewards], axis=0)
        returns = np.concatenate([existing_ret, returns], axis=0)
        episode_return = np.concatenate([existing_epi_ret, episode_return], axis=0)
    
    np.savez_compressed(demo_path, 
                        observations=observations,
                        actions=actions,
                        rewards=rewards,
                        returns=returns,
                        episode_returns=episode_return)
    
    return len(observations)


def compute_returns(rewards, gamma=0.99):
    """Compute return-to-go (discounted cumulative rewards from each timestep)"""
    returns = []
    running_sum = 0.0
    for r in reversed(rewards):
        running_sum = r + gamma * running_sum
        returns.insert(0, running_sum)
    return returns


def main():
    parser = argparse.ArgumentParser(description="Manual play to collect demonstrations")
    parser.add_argument("-sf", "--scaling_factor", type=int, default=5)
    parser.add_argument("--arena_size", type=int, default=500)
    parser.add_argument("--max_steps", type=int, default=1000)
    parser.add_argument("--wall_obstacles", action="store_true")
    parser.add_argument("--difficulty", type=int, default=0)
    parser.add_argument("--box_speed", type=int, default=2)
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args()

    # Key mappings
    KEY_TO_ACTION = {
        ord('1'): "L45",
        ord('2'): "L22",
        ord('3'): "FW",
        ord('4'): "R22",
        ord('5'): "R45",
    }
    ACTION_KEYS = {v: k for k, v in KEY_TO_ACTION.items()}
    
    print("\n" + "="*60)
    print("  RLHF MANUAL PLAY - Collect Human Demonstrations")
    print("="*60)
    print("\nControls:")
    for action, key in ACTION_KEYS.items():
        key_char = chr(key)
        print(f"  {key_char} = {action}")
    print("  q = quit")
    print("\n" + "-"*60)
    
    total_demos = 0
    if os.path.exists("RLHF/human_demos.npz"):
        existing = np.load("RLHF/human_demos.npz")
        total_demos = len(existing['observations'])
        print(f"Existing demos: {total_demos} state-action pairs")
    
    episode_count = 0
    
    while True:
        # Create fresh environment
        seed = args.seed if args.seed is not None else int(np.random.randint(0, 10000))
        env = obelix.OBELIX(
            scaling_factor=args.scaling_factor,
            arena_size=args.arena_size,
            max_steps=args.max_steps,
            wall_obstacles=args.wall_obstacles,
            difficulty=args.difficulty,
            box_speed=args.box_speed,
            seed=seed
        )
        
        print(f"\n[Episode {episode_count + 1}] Starting... (seed={seed})")
        
        observations = []
        actions = []
        rewards = []
        
        obs = env.reset(seed=seed)
        done = False
        step = 0
        episode_reward = 0
        
        while not done:
            env.render_frame()
            
            # Show info on frame
            info_text = f"Step: {step} | Reward: {episode_reward:.1f}"
            cv2.putText(env.frame, info_text, (10, 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            
            # Show controls
            controls = "1:L45 2:L22 3:FW 4:R22 5:R45  q:quit"
            cv2.putText(env.frame, controls, (10, env.frame.shape[0] - 20),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
            
            cv2.imshow("OBELIX", env.frame)
            key = cv2.waitKey(0)
            
            if key == ord('q'):
                print(f"\nQuitting. Total demos collected: {total_demos}")
                cv2.destroyAllWindows()
                return
            
            if key not in KEY_TO_ACTION:
                continue
            
            action_str = KEY_TO_ACTION[key]
            action_idx = ["L45", "L22", "FW", "R22", "R45"].index(action_str)
            
            next_obs, reward, done = env.step(action_str, render=False)
            
            observations.append(obs)
            actions.append(action_idx)
            rewards.append(float(reward))
            episode_reward += float(reward)
            
            obs = next_obs
            step += 1
            
            if done:
                break
        
        # Save episode
        returns = compute_returns(rewards)
        total_samples = save_demo(observations, actions, rewards, returns, episode_reward)
        
        print(f"  Episode {episode_count + 1} done | Steps: {step} | Return: {episode_reward:.1f} | Total samples: {total_samples}")
        
        episode_count += 1
        total_demos = total_samples
        
        # Ask to continue or quit
        print("\nPress any key to play next episode, or 'q' to quit")
        key = cv2.waitKey(0)
        if key == ord('q'):
            break


if __name__ == "__main__":
    main()