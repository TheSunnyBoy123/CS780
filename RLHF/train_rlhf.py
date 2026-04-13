"""
RLHF Training: Behavioral Cloning + PPO Fine-tuning
=====================================================

Phase 1: Behavioral Cloning - Learn from human demonstrations
Phase 2: PPO Fine-tuning - Improve beyond human demonstrations
"""

from __future__ import annotations
import argparse, os, sys, time
from collections import deque

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.distributions import Categorical
from datetime import datetime

# Add parent dir to path to import obelix
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)) + "/..")
import obelix


ACTIONS = ["L45", "L22", "FW", "R22", "R45"]
N_ACT = 5
OBS_DIM = 18  # Raw observation dimension - use for both BC and PPO

MAX_STEPS = 1000
BOT_MIN, BOT_MAX = 40, 460
WALL_X_LO, WALL_X_HI = 155, 345

RIGHT_ALL = [0, 1, 2, 3]
FWD_NEAR = [4, 6, 8, 10]
FWD_FAR = [5, 7, 9, 11]
FWD_ALL = list(range(4, 12))
LEFT_ALL = [12, 13, 14, 15]
IR_BIT = 16
STUCK_BIT = 17
EVAL_SEEDS = list(range(5))
EVAL_DIFFS = [0]

GRID_N = 8
GRID_CELL = (BOT_MAX - BOT_MIN) / GRID_N
GRID_BONUS = 10.0

MAX_STEPS = 200  # Reduced for faster training


def log(msg: str):
    print(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}")


def grid_cell(x, y):
    cx = int((x - BOT_MIN) / GRID_CELL)
    cy = int((y - BOT_MIN) / GRID_CELL)
    return (max(0, min(GRID_N - 1, cx)), max(0, min(GRID_N - 1, cy)))


class DR:
    """Dead reckoning for state augmentation"""
    def __init__(self, x=250.0, y=250.0, angle=0.0):
        import math
        self.x = float(x)
        self.y = float(y)
        self.angle = float(angle) % 360.0
        self.math = math

    def update(self, a):
        angle_delta = {"L45": 45.0, "L22": 22.5, "FW": 0.0, "R22": -22.5, "R45": -45.0}
        self.angle = (self.angle + angle_delta[a]) % 360.0
        if a == "FW":
            step_px = 5
            r = self.math.radians(self.angle)
            self.x += int(step_px * self.math.cos(r))
            self.y += int(step_px * self.math.sin(r))

    def turn_only(self, a):
        angle_delta = {"L45": 45.0, "L22": 22.5, "FW": 0.0, "R22": -22.5, "R45": -45.0}
        self.angle = (self.angle + angle_delta[a]) % 360.0

    def snap_boundary(self):
        step_px = 5
        r = self.math.radians(self.angle)
        nx = self.x + int(step_px * self.math.cos(r))
        ny = self.y + int(step_px * self.math.sin(r))
        if nx < BOT_MIN:
            self.x = float(BOT_MIN)
        elif nx > BOT_MAX:
            self.x = float(BOT_MAX)
        if ny < BOT_MIN:
            self.y = float(BOT_MIN)
        elif ny > BOT_MAX:
            self.y = float(BOT_MAX)

    def fw_safe(self, margin=0):
        step_px = 5
        r = self.math.radians(self.angle)
        nx = self.x + int(step_px * self.math.cos(r))
        ny = self.y + int(step_px * self.math.sin(r))
        lo, hi = 80 - margin, 420 + margin
        return lo <= nx <= hi and lo <= ny <= hi

    def dist_to_boundary(self):
        return min(self.x - BOT_MIN, BOT_MAX - self.x, self.y - BOT_MIN, BOT_MAX - self.y)

    def augment(self, obs, step_n):
        import math
        extra = np.array([
            self.x / 500.0,
            self.y / 500.0,
            math.cos(math.radians(self.angle)),
            math.sin(math.radians(self.angle)),
            step_n / float(MAX_STEPS)
        ], dtype=np.float32)
        return np.concatenate([obs.astype(np.float32), extra])


class ActorCritic(nn.Module):
    def __init__(self, input_dim=OBS_DIM):
        super().__init__()
        self.input_dim = input_dim
        self.trunk = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU()
        )
        self.actor = nn.Linear(64, N_ACT)
        self.critic = nn.Linear(64, 1)

    def forward(self, x):
        h = self.trunk(x)
        return self.actor(h), self.critic(h).squeeze(-1)

    def dist_value(self, x, mask=None):
        logits, value = self(x)
        if mask is not None:
            logits = logits.masked_fill(~mask, -1e9)
        return Categorical(logits=logits), value


def shape_reward(raw, action, obs_before, obs_after, dr, just_attached, visited_cells):
    """Reward shaping from ppo/train_rl.py"""
    import math
    r = float(raw)
    stuck_after = obs_after[STUCK_BIT] > 0

    fwd_s = sum(obs_before[i] for i in FWD_ALL)
    far_s = sum(obs_before[i] for i in FWD_FAR)
    near_s = sum(obs_before[i] for i in FWD_NEAR)
    ir_before = obs_before[IR_BIT] > 0
    side_s = sum(obs_before[i] for i in LEFT_ALL) + sum(obs_before[i] for i in RIGHT_ALL)
    any_s = fwd_s + side_s + obs_before[IR_BIT] > 0
    dist = dr.dist_to_boundary()

    # Boundary proximity penalty
    if dist < 80:
        r -= 3.0
    elif dist < 130:
        r -= 1.0

    # Grid coverage bonus
    cell = grid_cell(dr.x, dr.y)
    if cell not in visited_cells:
        visited_cells.add(cell)
        r += GRID_BONUS

    if action == "FW":
        if not stuck_after:
            if ir_before:
                r += 20.0
            elif near_s >= 2:
                r += 12.0
            elif fwd_s >= 1:
                r += 6.0
            elif far_s >= 1:
                r += 3.0
            elif not any_s:
                r += 2.0
        else:
            r = -25.0
    elif action in ("L45", "R45", "L22", "R22"):
        if not any_s and dist > 130:
            r -= 0.3

    if just_attached:
        r += 50.0

    return r


def run_bc(net, opt, demos_path, epochs=20, batch_size=512):
    """Phase 1: Behavioral Cloning"""
    log("\n" + "=" * 60)
    log("  PHASE 1: BEHAVIORAL CLONING")
    log("=" * 60)

    if not os.path.exists(demos_path):
        log(f"ERROR: Demo file not found: {demos_path}")
        log("Run manual_play.py first to collect demonstrations")
        return None

    data = np.load(demos_path)
    observations = data['observations']  # [N, 18]
    actions = data['actions']  # [N]

    log(f"Loaded {len(observations)} demonstrations")

    # Create DR for augmentation (we'll use raw observations for BC first)
    # For BC, use raw 18-dim observations
    n_samples = len(observations)
    indices = np.arange(n_samples)

    for epoch in range(epochs):
        np.random.shuffle(indices)

        total_loss = 0.0
        n_batches = 0

        for start in range(0, n_samples, batch_size):
            batch_idx = indices[start:start + batch_size]
            obs_t = torch.tensor(observations[batch_idx], dtype=torch.float32)
            act_t = torch.tensor(actions[batch_idx], dtype=torch.long)

            logits, _ = net(obs_t)
            loss = F.cross_entropy(logits, act_t)

            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()

            total_loss += loss.item()
            n_batches += 1

        # Compute accuracy
        with torch.no_grad():
            logits, _ = net(torch.tensor(observations, dtype=torch.float32))
            preds = torch.argmax(logits, dim=-1)
            acc = (preds == torch.tensor(actions, dtype=torch.long)).float().mean().item()

        avg_loss = total_loss / max(1, n_batches)
        log(f"  BC Epoch {epoch + 1}/{epochs} | Loss: {avg_loss:.4f} | Acc: {acc:.3f}")

        if acc > 0.95:
            log("  Reached 95% accuracy, stopping BC early")
            break

    log("  BC training complete")
    return net


def gae(rewards, values, dones, gamma=0.99, lam=0.95):
    """Generalized Advantage Estimation"""
    adv, g, nv = [], 0.0, 0.0
    for r, d, v in zip(reversed(rewards), reversed(dones), reversed(values)):
        delta = r + gamma * nv * (1 - d) - v
        g = delta + gamma * lam * (1 - d) * g
        adv.insert(0, g)
        nv = v
    return adv, [a + v for a, v in zip(adv, values)]


def run_ppo(net, opt, hours, out_path, wall_obstacles=False):
    """Phase 2: PPO Fine-tuning"""
    log("\n" + "=" * 60)
    log("  PHASE 2: PPO FINE-TUNING")
    log("=" * 60)
    
    # Use raw observations for consistency with BC and evaluation
    input_dim = OBS_DIM
    log(f"Using {input_dim}-dim observations (raw sensor state)")
    log(f"Wall obstacles: {wall_obstacles}")

    deadline = time.time() + hours * 3600
    t0 = time.time()

    ROLLOUT_EPS = 10
    PPO_EPOCHS = 4
    CLIP = 0.2
    VF_COEF = 0.5
    ENT_COEF = 0.02
    GRAD_CLIP = 0.5

    recent = deque(maxlen=100)
    best = -float("inf")
    total_ep = total_suc = total_att = 0

    buf = {k: [] for k in ["obs", "act", "rew", "val", "lp", "done", "mask"]}
    eps_buf = 0

    seed_cycle = [(s, d) for d in EVAL_DIFFS for s in EVAL_SEEDS]
    sidx = 0

    while time.time() < deadline:
        seed, diff = seed_cycle[sidx % len(seed_cycle)]
        sidx += 1

        env = obelix.OBELIX(
            scaling_factor=5, arena_size=500, max_steps=MAX_STEPS,
            wall_obstacles=wall_obstacles, difficulty=diff, box_speed=2, seed=seed
        )

        obs = env.reset(seed=seed).astype(np.float32)
        dr = DR(env.bot_center_x, env.bot_center_y, env.facing_angle)

        in_esc = False
        esc_n = 0
        esc_dir = "R45"
        post_esc = False
        last_fw = True

        ep_raw = 0.0
        done = False
        step_n = 0
        success = False
        attached = False
        visited_cells = set()

        # Simple escape heuristic
        def open_side(obs):
            left_s = sum(obs[i] for i in LEFT_ALL)
            right_s = sum(obs[i] for i in RIGHT_ALL)
            return "R45" if left_s >= right_s else "L45"

        ESCAPE_TURNS = 4

        while not done:
            step_n += 1
            stuck = bool(obs[STUCK_BIT])

            # Escape logic
            if stuck and not in_esc and last_fw:
                in_esc = True
                esc_n = 0
                dr.snap_boundary()
                esc_dir = open_side(obs)

            if stuck and not in_esc and post_esc:
                in_esc = True
                esc_n = 0
                esc_dir = "L45" if esc_dir == "R45" else "R45"

            post_esc = False

            if in_esc:
                if esc_n < ESCAPE_TURNS:
                    esc_n += 1
                    dr.turn_only(esc_dir)
                    last_fw = False
                    next_obs, raw, done = env.step(esc_dir, render=False)
                else:
                    in_esc = False
                    esc_n = 0
                    post_esc = True
                    dr.update("FW")
                    last_fw = True
                    next_obs, raw, done = env.step("FW", render=False)

                ep_raw += float(raw)
                obs = next_obs.astype(np.float32)
                continue

            # Use raw observation
            obs_input = obs.astype(np.float32)
            obs_t = torch.tensor(obs_input, dtype=torch.float32).unsqueeze(0)

            mask = torch.ones(N_ACT, dtype=torch.bool)
            if stuck:
                mask[2] = False  # Disable FW when stuck

            with torch.no_grad():
                dist, val = net.dist_value(obs_t, mask.unsqueeze(0))
                act = dist.sample()
                lp = dist.log_prob(act)

            action_idx = act.item()
            action_str = ACTIONS[action_idx]

            next_obs, raw, done = env.step(action_str, render=False)
            next_obs = next_obs.astype(np.float32)

            ep_raw += float(raw)
            last_fw = (action_str == "FW")

            if not bool(obs[STUCK_BIT]):
                dr.update(action_str)

            # Check for attachment
            just_attached = False
            if env.enable_push and not attached:
                attached = True
                total_att += 1
                just_attached = True

            if done and raw > 1000:
                success = True
                total_suc += 1

            # Shaped reward
            r = shape_reward(float(raw), action_str, obs, next_obs, dr,
                           just_attached, visited_cells)

            buf["obs"].append(obs_input)
            buf["act"].append(action_idx)
            buf["rew"].append(r)
            buf["val"].append(val.squeeze(0).item())
            buf["lp"].append(lp.item())
            buf["done"].append(float(done))
            buf["mask"].append(mask)

            obs = next_obs

        total_ep += 1
        eps_buf += 1
        recent.append(ep_raw)

        # PPO update
        if eps_buf >= ROLLOUT_EPS and len(buf["obs"]) > 1:
            obs_t = torch.tensor(np.array(buf["obs"]), dtype=torch.float32)
            act_t = torch.tensor(buf["act"], dtype=torch.long)
            olp_t = torch.tensor(buf["lp"], dtype=torch.float32)
            mask_t = torch.stack(buf["mask"])

            adv, ret = gae(buf["rew"], buf["val"], buf["done"])
            adv_t = torch.tensor(adv, dtype=torch.float32)
            ret_t = torch.tensor(ret, dtype=torch.float32)

            # Normalize advantages
            if len(adv_t) > 1:
                adv_t = (adv_t - adv_t.mean()) / (adv_t.std() + 1e-8)

            # Multiple PPO epochs
            for _ in range(PPO_EPOCHS):
                dist, vals = net.dist_value(obs_t, mask_t)
                lp_new = dist.log_prob(act_t)
                entropy = dist.entropy().mean()

                ratio = torch.exp(lp_new - olp_t)
                surr = torch.min(ratio * adv_t, ratio.clamp(1 - CLIP, 1 + CLIP) * adv_t)

                loss = (-surr.mean() + VF_COEF * F.smooth_l1_loss(vals, ret_t)
                       - ENT_COEF * entropy)

                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), GRAD_CLIP)
                opt.step()

            # Clear buffer
            for k in buf:
                buf[k].clear()
            eps_buf = 0

        # Logging
        if total_ep % 20 == 0:
            mean = np.mean(recent)
            rem = deadline - time.time()
            ep_s = total_ep / max(1, time.time() - t0)
            log(f"Ep {total_ep:6d} | Mean: {mean:+8.1f} | "
               f"Suc: {total_suc}/{total_ep} ({100 * total_suc / max(1, total_ep):.1f}%) | "
               f"Att: {total_att}/{total_ep} ({100 * total_att / max(1, total_ep):.1f}%) | "
               f"{ep_s:.1f}ep/s | Rem: {rem / 3600:.2f}h")

        # Save checkpoint every 10 episodes
        if total_ep % 10 == 0 and total_ep > 0:
            torch.save(net.state_dict(), out_path)
            log(f"  Saved checkpoint at {total_ep} episodes")

        # Save best
        if total_ep > 100 and np.mean(recent) > best:
            best = np.mean(recent)
            torch.save(net.state_dict(), out_path)
            log(f"  NEW BEST: {best:+.1f}")
        
        # Also save after each 50 episodes
        if total_ep % 50 == 0 and total_ep > 0:
            torch.save(net.state_dict(), out_path)
            log(f"  Saved checkpoint at {total_ep} episodes")

    log(f"PPO done. Best={best:+.1f}")
    torch.save(net.state_dict(), out_path)
    log(f"Final model saved to {out_path}")
    return net


def main():
    ap = argparse.ArgumentParser(description="RLHF Training: BC + PPO")
    ap.add_argument("--demos", type=str, default="RLHF/human_demos.npz",
                   help="Path to human demonstrations")
    ap.add_argument("--out", type=str, default="RLHF/submission/weights.pth",
                   help="Output path for weights")
    ap.add_argument("--bc_epochs", type=int, default=20,
                   help="Number of BC epochs")
    ap.add_argument("--bc_hours", type=float, default=0.5,
                   help="BC training time (hours)")
    ap.add_argument("--ppo_hours", type=float, default=2.0,
                   help="PPO training time (hours)")
    ap.add_argument("--bc_only", action="store_true",
                   help="Run BC only, skip PPO")
    ap.add_argument("--resume", type=str, default=None,
                   help="Resume from checkpoint")
    args = ap.parse_args()

    # Initialize network
    net = ActorCritic()
    opt = optim.Adam(net.parameters(), lr=3e-4)

    log(f"Network parameters: {sum(p.numel() for p in net.parameters()):,}")

    # Resume from checkpoint if specified
    if args.resume and os.path.exists(args.resume):
        ckpt = torch.load(args.resume, map_location="cpu")
        net.load_state_dict(ckpt.get("net", ckpt), strict=False)
        log(f"Resumed from {args.resume}")

    # Phase 1: Behavioral Cloning
    if os.path.exists(args.demos):
        bc_path = args.out.replace(".pth", "_bc.pth")
        # Train BC (time-limited)
        bc_deadline = time.time() + args.bc_hours * 3600
        bc_samples_trained = 0
        
        data = np.load(args.demos)
        observations = data['observations']
        actions = data['actions']
        n_samples = len(observations)
        
        log(f"Starting BC with {n_samples} demos (max {args.bc_hours}h)")
        
        epoch = 0
        while time.time() < bc_deadline and epoch < args.bc_epochs:
            epoch += 1
            indices = np.random.permutation(n_samples)
            
            total_loss = 0.0
            n_batches = 0
            
            for start in range(0, n_samples, 512):
                batch_idx = indices[start:start + 512]
                obs_t = torch.tensor(observations[batch_idx], dtype=torch.float32)
                act_t = torch.tensor(actions[batch_idx], dtype=torch.long)
                
                logits, _ = net(obs_t)
                loss = F.cross_entropy(logits, act_t)
                
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                opt.step()
                
                total_loss += loss.item()
                n_batches += 1
                bc_samples_trained += len(batch_idx)
            
            # Accuracy
            with torch.no_grad():
                logits, _ = net(torch.tensor(observations, dtype=torch.float32))
                preds = torch.argmax(logits, dim=-1)
                acc = (preds == torch.tensor(actions, dtype=torch.long)).float().mean().item()
            
            elapsed = time.time() - bc_deadline + args.bc_hours * 3600
            remaining = max(0, bc_deadline - time.time()) / 60
            
            log(f"BC Epoch {epoch}/{args.bc_epochs} | Loss: {total_loss/max(1, n_batches):.4f} | "
               f"Acc: {acc:.3f} | Rem: {remaining:.1f}min")
        
        torch.save(net.state_dict(), bc_path)
        log(f"BC complete. Saved to {bc_path}")
        
        if args.bc_only:
            log("BC-only mode, skipping PPO")
            return
    else:
        log(f"WARNING: No demos found at {args.demos}")
        log("Skipping BC, starting PPO from random policy")

    # Phase 2: PPO
    log(f"Starting PPO ({args.ppo_hours}h)")
    net = run_ppo(net, opt, hours=args.ppo_hours, out_path=args.out, wall_obstacles=False)
    
    log(f"Training complete. Saved to {args.out}")


if __name__ == "__main__":
    main()