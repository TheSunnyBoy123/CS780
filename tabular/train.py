"""
Tabular Q-Learning for OBELIX.
Lightning fast, 100% stable, no neural networks.
"""

import os
import sys
import time
import random
import pickle
import logging
import numpy as np
from collections import defaultdict, deque
from datetime import datetime

# Add parent directory to path so we can import obelix from root
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from obelix import OBELIX

# ── Logging Setup ────────────────────────────────────────────────────
LOG_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "logs")
os.makedirs(LOG_DIR, exist_ok=True)

timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
log_file = os.path.join(LOG_DIR, f"train_{timestamp}.log")

# Configure root logger
logging.basicConfig(
    level=logging.DEBUG,
    format="%(asctime)s | %(levelname)-8s | %(message)s",
    datefmt="%H:%M:%S",
    handlers=[
        logging.FileHandler(log_file),
        logging.StreamHandler(sys.stdout),
    ],
)
logger = logging.getLogger("TabularQL")
logger.setLevel(logging.DEBUG)

ACTIONS = ["L45", "L22", "FW", "R22", "R45"]
NUM_ACTIONS = len(ACTIONS)

# Hyperparameters
ALPHA = 0.1         # Learning rate
GAMMA = 0.99        # Discount factor
EPS_START = 1.0
EPS_END = 0.01
NUM_EPISODES = 10000  # We can run WAY more episodes because it's so fast
MAX_STEPS = 500
SCALING_FACTOR = 1   # Required by OBELIX

SAVE_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "q_table.pkl")


# ── Environment Wrapper (Prevents infinite wall hugging) ─────────────
class ShapedObelixWrapper:
    def __init__(self, env):
        self.env = env
        self.stuck_consecutive = 0

    def reset(self, seed=None):
        self.stuck_consecutive = 0
        return self.env.reset(seed=seed)

    def step(self, action_str):
        next_obs, reward, done = self.env.step(action_str, render=False)

        # Early termination
        if reward <= -200:
            self.stuck_consecutive += 1
        else:
            self.stuck_consecutive = 0

        if self.stuck_consecutive >= 10:
            done = True

        # Reward Shaping
        if action_str == "FW":
            reward += 2.0
        if next_obs[16] > 0:
            reward += 50.0  # IR sensor active

        return next_obs, reward, done


def log_hyperparameters():
    """Log all hyperparameters at the start of training."""
    logger.info("=" * 70)
    logger.info("   TABULAR Q-LEARNING — TRAINING CONFIGURATION")
    logger.info("=" * 70)
    logger.info(f"  Learning Rate (α)     : {ALPHA}")
    logger.info(f"  Discount Factor (γ)   : {GAMMA}")
    logger.info(f"  Epsilon Start         : {EPS_START}")
    logger.info(f"  Epsilon End           : {EPS_END}")
    logger.info(f"  Num Episodes          : {NUM_EPISODES}")
    logger.info(f"  Max Steps / Episode   : {MAX_STEPS}")
    logger.info(f"  Scaling Factor        : {SCALING_FACTOR}")
    logger.info(f"  Save Path             : {SAVE_PATH}")
    logger.info(f"  Log File              : {log_file}")
    logger.info(f"  Actions               : {ACTIONS}")
    logger.info(f"  Reward Shaping        : FW bonus=+2.0, IR bonus=+50.0")
    logger.info(f"  Stuck termination     : 10 consecutive steps with reward <= -200")
    logger.info("=" * 70)


def log_episode_detail(ep, steps, ep_return, eps, state_visits, action_counts,
                        ir_activations, stuck_steps, push_rewards, done_reason):
    """Log detailed per-episode statistics (every episode at DEBUG, summary at INFO)."""
    action_dist = {a: action_counts.get(a, 0) for a in ACTIONS}
    total_actions = sum(action_dist.values()) or 1
    action_pcts = {a: f"{100 * c / total_actions:.0f}%" for a, c in action_dist.items()}

    logger.debug(
        f"  EP {ep:5d} DETAIL | Steps: {steps:3d} | Return: {ep_return:+9.1f} | "
        f"ε: {eps:.4f} | IR hits: {ir_activations} | Stuck steps: {stuck_steps} | "
        f"Push rewards: {push_rewards:.1f} | Done: {done_reason}"
    )
    logger.debug(f"    Action counts : {action_dist}")
    logger.debug(f"    Action pcts   : {action_pcts}")
    logger.debug(f"    Unique states visited this episode: {state_visits}")


def train():
    log_hyperparameters()

    logger.info("Initializing OBELIX environment...")
    try:
        base_env = OBELIX(
            scaling_factor=SCALING_FACTOR,
            max_steps=MAX_STEPS,
            wall_obstacles=True,
            difficulty=0,
            seed=42,
        )
        logger.info("  Environment created successfully.")
        logger.info(f"  Arena size  : {base_env.arena_size}x{base_env.arena_size}")
        logger.info(f"  Bot radius  : {base_env.bot_radius}")
        logger.info(f"  Box size    : {base_env.box_size}")
        logger.info(f"  Obstacles   : {len(base_env.obstacles)} wall segments")
    except Exception as e:
        logger.exception(f"Failed to create environment: {e}")
        return

    env = ShapedObelixWrapper(base_env)

    # The Q-Table: Maps a tuple of 18 bits to an array of 5 action values
    Q = defaultdict(lambda: np.zeros(NUM_ACTIONS))

    recent_returns = deque(maxlen=50)
    all_returns = []
    best_mean = -float('inf')
    start_time = time.time()
    total_steps = 0
    saves_count = 0

    # Tracking across training
    global_action_counts = {a: 0 for a in ACTIONS}
    episodes_with_ir = 0
    episodes_with_push = 0
    max_return = -float('inf')
    min_return = float('inf')

    logger.info("")
    logger.info("🚀 TRAINING STARTED")
    logger.info("-" * 70)

    for ep in range(1, NUM_EPISODES + 1):
        ep_start = time.time()

        # Convert NumPy array to tuple so it can be a dictionary key
        try:
            state = tuple(env.reset(seed=42 + ep).astype(int))
        except Exception as e:
            logger.error(f"Episode {ep}: Failed to reset environment: {e}")
            continue

        ep_return = 0.0
        done = False
        steps = 0
        ep_action_counts = {a: 0 for a in ACTIONS}
        ep_ir_activations = 0
        ep_stuck_steps = 0
        ep_push_reward = 0.0
        ep_states_visited = set()
        ep_states_visited.add(state)
        done_reason = "max_steps"

        # Epsilon decay
        eps = max(EPS_END, EPS_START - (ep / (NUM_EPISODES * 0.8)))

        while not done:
            steps += 1

            # Epsilon-Greedy Action Selection
            if random.random() < eps:
                action_idx = random.randint(0, NUM_ACTIONS - 1)
                was_exploration = True
            else:
                # Break ties randomly to encourage exploration early on
                q_values = Q[state]
                max_q = np.max(q_values)
                best_actions = np.where(q_values == max_q)[0]
                action_idx = random.choice(best_actions)
                was_exploration = False

            action_str = ACTIONS[action_idx]
            ep_action_counts[action_str] += 1
            global_action_counts[action_str] += 1

            next_state_arr, reward, done = env.step(action_str)
            next_state = tuple(next_state_arr.astype(int))
            ep_return += reward
            ep_states_visited.add(next_state)

            # Track specific events
            if next_state_arr[16] > 0:
                ep_ir_activations += 1
            if reward <= -200:
                ep_stuck_steps += 1
            if reward >= 100:
                ep_push_reward += reward

            # Q-Learning Update Rule
            best_next_action = np.argmax(Q[next_state])
            td_target = reward + GAMMA * Q[next_state][best_next_action] * (not done)
            td_error = td_target - Q[state][action_idx]

            Q[state][action_idx] += ALPHA * td_error

            # Log very significant TD errors
            if abs(td_error) > 500 and ep % 100 == 0:
                logger.debug(
                    f"  EP {ep} Step {steps}: Large TD error={td_error:.1f} | "
                    f"Action={action_str} | Reward={reward:.1f} | "
                    f"Explore={was_exploration}"
                )

            state = next_state

        # Determine done reason
        if env.stuck_consecutive >= 10:
            done_reason = "stuck_terminated"
        elif hasattr(base_env, 'enable_push') and base_env.enable_push and base_env.done:
            if base_env.reward >= base_env.success_bonus:
                done_reason = "SUCCESS_box_at_boundary"
            else:
                done_reason = "push_phase"
        elif steps >= MAX_STEPS:
            done_reason = "max_steps"

        ep_elapsed = time.time() - ep_start
        total_steps += steps

        recent_returns.append(ep_return)
        all_returns.append(ep_return)

        max_return = max(max_return, ep_return)
        min_return = min(min_return, ep_return)
        if ep_ir_activations > 0:
            episodes_with_ir += 1
        if ep_push_reward > 0:
            episodes_with_push += 1

        # Detailed per-episode log (every episode at DEBUG level)
        if ep <= 10 or ep % 100 == 0:
            log_episode_detail(
                ep, steps, ep_return, eps, len(ep_states_visited),
                ep_action_counts, ep_ir_activations, ep_stuck_steps,
                ep_push_reward, done_reason,
            )

        # Summary log every 500 episodes
        if ep % 500 == 0:
            mean_ret = np.mean(recent_returns)
            std_ret = np.std(recent_returns)
            median_ret = np.median(recent_returns)
            elapsed_min = (time.time() - start_time) / 60
            eps_per_sec = ep / (time.time() - start_time)
            steps_per_sec = total_steps / (time.time() - start_time)

            logger.info("")
            logger.info(f"{'─' * 70}")
            logger.info(f"  MILESTONE — Episode {ep:,}/{NUM_EPISODES:,}")
            logger.info(f"{'─' * 70}")
            logger.info(f"  Return (last 50) │ Mean: {mean_ret:+8.1f} | Std: {std_ret:6.1f} | Median: {median_ret:+8.1f}")
            logger.info(f"  Return (all)     │ Max: {max_return:+8.1f} | Min: {min_return:+8.1f}")
            logger.info(f"  Exploration      │ ε: {eps:.4f}")
            logger.info(f"  Q-Table          │ Unique states: {len(Q):,}")
            logger.info(f"  Performance      │ {eps_per_sec:.1f} ep/s | {steps_per_sec:.0f} steps/s | Elapsed: {elapsed_min:.1f}m")
            logger.info(f"  Total steps      │ {total_steps:,}")

            # Action distribution across all episodes
            total_a = sum(global_action_counts.values()) or 1
            action_dist_str = " | ".join(
                f"{a}: {global_action_counts[a]:,} ({100*global_action_counts[a]/total_a:.1f}%)"
                for a in ACTIONS
            )
            logger.info(f"  Action dist      │ {action_dist_str}")
            logger.info(f"  IR episodes      │ {episodes_with_ir}/{ep} ({100*episodes_with_ir/ep:.1f}%)")
            logger.info(f"  Push episodes    │ {episodes_with_push}/{ep} ({100*episodes_with_push/ep:.1f}%)")
            logger.info(f"  Best mean (50)   │ {best_mean:+.1f}")
            logger.info(f"  Saves so far     │ {saves_count}")

            # Q-value statistics
            if len(Q) > 0:
                all_q = np.array(list(Q.values()))
                logger.info(f"  Q-value stats    │ Mean: {all_q.mean():.2f} | Std: {all_q.std():.2f} | "
                            f"Min: {all_q.min():.2f} | Max: {all_q.max():.2f}")
                # How many states have a clear best action?
                q_maxes = all_q.max(axis=1)
                q_mins = all_q.min(axis=1)
                q_spread = q_maxes - q_mins
                logger.info(f"  Q-spread stats   │ Mean: {q_spread.mean():.2f} | Max: {q_spread.max():.2f} | "
                            f"States with spread>1: {(q_spread > 1).sum():,}")
            logger.info(f"{'─' * 70}")

            # Save if improved
            if mean_ret > best_mean and ep > 1000:
                best_mean = mean_ret
                saves_count += 1
                try:
                    with open(SAVE_PATH, 'wb') as f:
                        pickle.dump(dict(Q), f)
                    file_size_kb = os.path.getsize(SAVE_PATH) / 1024
                    logger.info(f"  💾 NEW BEST! Mean={best_mean:+.1f} | Saved q_table.pkl ({file_size_kb:.1f} KB) | Save #{saves_count}")
                except Exception as e:
                    logger.error(f"  ❌ Failed to save Q-table: {e}")

    # ── Training Complete ─────────────────────────────────────────
    total_time = time.time() - start_time
    logger.info("")
    logger.info("=" * 70)
    logger.info("   TRAINING COMPLETE — FINAL SUMMARY")
    logger.info("=" * 70)
    logger.info(f"  Total episodes      : {NUM_EPISODES:,}")
    logger.info(f"  Total steps         : {total_steps:,}")
    logger.info(f"  Total time          : {total_time/60:.1f} minutes ({total_time:.0f}s)")
    logger.info(f"  Throughput          : {NUM_EPISODES/total_time:.1f} ep/s | {total_steps/total_time:.0f} steps/s")
    logger.info(f"  Unique Q-states     : {len(Q):,}")
    logger.info(f"  Best mean return    : {best_mean:+.1f}")
    logger.info(f"  Max single return   : {max_return:+.1f}")
    logger.info(f"  Min single return   : {min_return:+.1f}")
    logger.info(f"  Final mean (50)     : {np.mean(recent_returns):+.1f}")
    logger.info(f"  IR activation rate  : {episodes_with_ir}/{NUM_EPISODES} ({100*episodes_with_ir/NUM_EPISODES:.1f}%)")
    logger.info(f"  Push success rate   : {episodes_with_push}/{NUM_EPISODES} ({100*episodes_with_push/NUM_EPISODES:.1f}%)")
    logger.info(f"  Total saves         : {saves_count}")
    logger.info(f"  Log file            : {log_file}")

    if len(Q) > 0:
        all_q = np.array(list(Q.values()))
        logger.info(f"  Final Q mean        : {all_q.mean():.3f}")
        logger.info(f"  Final Q std         : {all_q.std():.3f}")
        logger.info(f"  Final Q range       : [{all_q.min():.3f}, {all_q.max():.3f}]")

    # Final save regardless of best
    try:
        final_save_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "q_table_final.pkl")
        with open(final_save_path, 'wb') as f:
            pickle.dump(dict(Q), f)
        logger.info(f"  Final Q-table saved : {final_save_path} ({os.path.getsize(final_save_path)/1024:.1f} KB)")
    except Exception as e:
        logger.error(f"  Failed to save final Q-table: {e}")

    logger.info("=" * 70)


if __name__ == "__main__":
    train()