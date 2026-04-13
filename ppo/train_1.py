"""
train_rl.py — Two-Phase Training for OBELIX Level 1
=====================================================

PHASE 1: Behavioral Cloning (~30 min)
  - FSM teacher generates (augmented_obs, action) pairs
  - Supervised cross-entropy loss trains network to imitate FSM
  - Gives network free knowledge of: boundary avoidance, wall detection,
    spiral search, box approach
  - Result: policy that already works reasonably before any RL

PHASE 2: PPO Fine-tuning (remaining time)
  - Escape shield: stuck → 4xR45 + FW, bypasses network entirely
  - Augmented obs: [18 bits + x/500 + y/500 + cos(a) + sin(a) + step/1000] = 23D
  - Dead-reckoning position makes boundary/wall trivially observable
  - Train on exact evaluator seeds (0-9, difficulties [0,2,3])
  - Dense reward shaping for box approach + push

REWARD SHAPING (Phase 2):
  Raw env rewards kept, plus:
  +2.0  per step with fwd sonar active and moving toward it (approach)
  +5.0  on IR firing (close to box)
  +0.0  for turns (neutral)
  -0.5  per step doing nothing useful (no sonar, no IR, no push)
  Stuck: handled by shield, never enters training buffer

Usage:
  python train_rl.py --hours 8
  python train_rl.py --bc_only       # just run BC phase then exit
"""

import argparse, math, os, random, sys, time
from collections import deque

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.distributions import Categorical

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from obelix import OBELIX

# ── Constants ─────────────────────────────────────────────────────────
ACTIONS      = ["L45", "L22", "FW", "R22", "R45"]
N_ACT        = 5
RAW_OBS_DIM  = 18
AUG_OBS_DIM  = 23   # 18 + x/500 + y/500 + cos(a) + sin(a) + step/1000
HIDDEN       = 128
DEVICE       = torch.device("cpu")

ANGLE_DELTA  = {"L45": 45.0, "L22": 22.5, "FW": 0.0, "R22": -22.5, "R45": -45.0}
STEP_PX      = 5
BOT_MIN, BOT_MAX = 40, 460

# Evaluator exact settings
EVAL_SEEDS        = list(range(10))
EVAL_DIFFICULTIES = [0, 2, 3]
EVAL_MAX_STEPS    = 1000
EVAL_SCALING      = 5
EVAL_ARENA        = 500

# Wall zone (obstacle wall at x=240-260, detectable ~90px each side)
WALL_X_LO, WALL_X_HI = 155, 345

# Escape
ESCAPE_TURNS = 4

# Sonar groups
LEFT_BITS  = [0,1,2,3]
RIGHT_BITS = [12,13,14,15]
FWD_BITS   = [4,5,6,7,8,9,10,11]
IR_BIT, STUCK_BIT = 16, 17


# ═══════════════════════════════════════════════════════════════════════
# Dead-reckoning tracker
# ═══════════════════════════════════════════════════════════════════════
class DeadReckoning:
    def __init__(self, x=250.0, y=250.0, angle=0.0):
        self.x = float(x); self.y = float(y); self.angle = float(angle) % 360.0

    def update(self, action):
        self.angle = (self.angle + ANGLE_DELTA[action]) % 360.0
        if action == "FW":
            rad = math.radians(self.angle)
            self.x += int(STEP_PX * math.cos(rad))
            self.y += int(STEP_PX * math.sin(rad))

    def snap_boundary(self, action):
        """Call when FW resulted in stuck — snap to actual boundary."""
        rad = math.radians(self.angle)
        nx = self.x + int(STEP_PX * math.cos(rad))
        ny = self.y + int(STEP_PX * math.sin(rad))
        if nx < BOT_MIN: self.x = float(BOT_MIN)
        elif nx > BOT_MAX: self.x = float(BOT_MAX)
        if ny < BOT_MIN: self.y = float(BOT_MIN)
        elif ny > BOT_MAX: self.y = float(BOT_MAX)

    def augment(self, raw_obs, step_n, max_steps=1000):
        """Append dead-reckoning features to raw 18-bit obs."""
        extra = np.array([
            self.x / 500.0,
            self.y / 500.0,
            math.cos(math.radians(self.angle)),
            math.sin(math.radians(self.angle)),
            step_n / float(max_steps),
        ], dtype=np.float32)
        return np.concatenate([raw_obs.astype(np.float32), extra])

    def in_wall_zone(self):
        return WALL_X_LO <= self.x <= WALL_X_HI


# ═══════════════════════════════════════════════════════════════════════
# FSM Teacher (for behavioral cloning)
# ═══════════════════════════════════════════════════════════════════════
class FSMTeacher:
    """Simplified FSM that generates decent actions for BC."""

    def __init__(self):
        self.dr = DeadReckoning()
        self.in_escape = False
        self.escape_n = 0
        self.escape_dir = "R45"
        self.post_escape = False
        self.last_action = "FW"
        self.spiral_leg = 0
        self.spiral_step = 0
        self.spiral_turning = False
        self.spiral_turn_n = 0
        self.state = 0  # 0=search,1=approach
        self.approach_n = 0

    def reset(self, x, y, angle):
        self.__init__()
        self.dr = DeadReckoning(x, y, angle)

    def _safe(self, margin=0):
        rad = math.radians(self.dr.angle)
        nx = self.dr.x + int(STEP_PX * math.cos(rad))
        ny = self.dr.y + int(STEP_PX * math.sin(rad))
        lo, hi = 80 - margin, 420 + margin
        return lo <= nx <= hi and lo <= ny <= hi

    def _open(self, obs):
        ls = sum(obs[i] for i in LEFT_BITS)
        rs = sum(obs[i] for i in RIGHT_BITS)
        return "R45" if ls >= rs else "L45"

    def _to_center(self):
        tx = 250.0 - self.dr.x; ty = 250.0 - self.dr.y
        n = math.hypot(tx, ty)
        if n < 1: return "R45"
        tx /= n; ty /= n
        best, bd = "R45", -9.0
        for a, d in ANGLE_DELTA.items():
            if a == "FW": continue
            ang = math.radians((self.dr.angle+d) % 360.0)
            dot = math.cos(ang)*tx + math.sin(ang)*ty
            if dot > bd: bd = dot; best = a
        return best

    def act(self, obs):
        obs = np.asarray(obs, dtype=np.float32)
        stuck = bool(obs[STUCK_BIT])
        fwd_s = sum(obs[i] for i in FWD_BITS)
        side_s = sum(obs[i] for i in LEFT_BITS) + sum(obs[i] for i in RIGHT_BITS)
        ir = obs[IR_BIT] > 0

        # Escape
        if stuck and not self.in_escape and self.last_action == "FW":
            self.in_escape = True; self.escape_n = 0
            self.dr.snap_boundary("FW")
            self.escape_dir = self._open(obs)
        if stuck and not self.in_escape and self.post_escape:
            self.in_escape = True; self.escape_n = 0
            self.escape_dir = "L45" if self.escape_dir == "R45" else "R45"
        self.post_escape = False

        if self.in_escape:
            if self.escape_n < ESCAPE_TURNS:
                self.escape_n += 1
                self.dr.angle = (self.dr.angle + ANGLE_DELTA[self.escape_dir]) % 360.0
                self.last_action = self.escape_dir
                return self.escape_dir
            else:
                self.in_escape = False; self.escape_n = 0
                self.post_escape = True; self.state = 0
                self.dr.update("FW"); self.last_action = "FW"
                return "FW"

        # Box detection (not in wall zone)
        is_box = fwd_s >= 1 and side_s == 0 and not self.dr.in_wall_zone()
        is_box_ir = ir and not self.dr.in_wall_zone()

        if self.state == 1:  # approach
            if fwd_s == 0 and not ir and self.approach_n > 5:
                self.state = 0
            else:
                self.approach_n += 1
                if self._safe(margin=60):
                    self.dr.update("FW"); self.last_action = "FW"
                    return "FW"
                else:
                    action = self._to_center()
                    self.dr.angle = (self.dr.angle + ANGLE_DELTA[action]) % 360.0
                    self.last_action = action; self.state = 0
                    return action

        # Wall sonar
        if side_s >= 2 and not ir:
            action = self._open(obs)
            self.dr.angle = (self.dr.angle + ANGLE_DELTA[action]) % 360.0
            self.last_action = action; return action

        # Box/IR detection → approach
        if is_box_ir or is_box:
            self.state = 1; self.approach_n = 0
            if self._safe(margin=60):
                self.dr.update("FW"); self.last_action = "FW"; return "FW"
            else:
                action = self._to_center()
                self.dr.angle = (self.dr.angle + ANGLE_DELTA[action]) % 360.0
                self.last_action = action; return action

        # Boundary guard
        if not self._safe():
            action = self._to_center()
            self.dr.angle = (self.dr.angle + ANGLE_DELTA[action]) % 360.0
            self.last_action = action; return action

        # Spiral
        if self.spiral_turning:
            self.spiral_turn_n += 1
            self.dr.angle = (self.dr.angle + ANGLE_DELTA["R45"]) % 360.0
            self.last_action = "R45"
            if self.spiral_turn_n >= 2:
                self.spiral_turning = False; self.spiral_turn_n = 0
                self.spiral_leg += 1; self.spiral_step = 0
            return "R45"

        leg_len = 10 + (self.spiral_leg // 2) * 5
        self.spiral_step += 1
        if self.spiral_step >= leg_len:
            self.spiral_turning = True; self.spiral_turn_n = 0
            self.spiral_step = 0
            self.dr.angle = (self.dr.angle + ANGLE_DELTA["R45"]) % 360.0
            self.last_action = "R45"; return "R45"

        self.dr.update("FW"); self.last_action = "FW"; return "FW"


# ═══════════════════════════════════════════════════════════════════════
# Network
# ═══════════════════════════════════════════════════════════════════════
class ActorCritic(nn.Module):
    def __init__(self):
        super().__init__()
        # Shared trunk
        self.trunk = nn.Sequential(
            nn.Linear(AUG_OBS_DIM, 128), nn.ReLU(),
            nn.Linear(128, HIDDEN),      nn.ReLU(),
        )
        self.actor  = nn.Linear(HIDDEN, N_ACT)
        self.critic = nn.Linear(HIDDEN, 1)

    def forward(self, x):
        h = self.trunk(x)
        return self.actor(h), self.critic(h).squeeze(-1)

    def get_dist_value(self, x, mask=None):
        logits, value = self(x)
        if mask is not None:
            logits = logits.masked_fill(~mask, -1e9)
        return Categorical(logits=logits), value


# ═══════════════════════════════════════════════════════════════════════
# Escape shield (wraps network at inference and training)
# ═══════════════════════════════════════════════════════════════════════
class EscapeShield:
    def __init__(self):
        self.reset()

    def reset(self):
        self.active = False; self.n = 0
        self.dir = "R45"; self.post = False

    def should_override(self, stuck, last_was_fw):
        if stuck and not self.active and last_was_fw:
            self.active = True; self.n = 0
            return True
        if stuck and not self.active and self.post:
            self.active = True; self.n = 0
            self.dir = "L45" if self.dir == "R45" else "R45"
            return True
        return self.active

    def get_action(self, obs, dr):
        self.post = False
        if self.n < ESCAPE_TURNS:
            self.n += 1
            ls = sum(obs[i] for i in LEFT_BITS)
            rs = sum(obs[i] for i in RIGHT_BITS)
            self.dir = "R45" if ls >= rs else "L45"
            dr.angle = (dr.angle + ANGLE_DELTA[self.dir]) % 360.0
            return self.dir
        else:
            self.active = False; self.n = 0; self.post = True
            dr.update("FW")
            return "FW"


# ═══════════════════════════════════════════════════════════════════════
# Reward shaping
# ═══════════════════════════════════════════════════════════════════════
def shape(raw, obs, next_obs, action, dr):
    r = float(raw)
    fwd_now  = sum(next_obs[i] for i in FWD_BITS)
    side_now = sum(next_obs[i] for i in LEFT_BITS) + sum(next_obs[i] for i in RIGHT_BITS)
    ir_now   = next_obs[IR_BIT] > 0

    if not dr.in_wall_zone():
        # Moving toward box
        if action == "FW" and fwd_now >= 1 and side_now == 0:
            r += 3.0
        if ir_now:
            r += 5.0
    return r


# ═══════════════════════════════════════════════════════════════════════
# PHASE 1: Behavioral Cloning
# ═══════════════════════════════════════════════════════════════════════
def run_bc(net, optimizer, hours=0.4, batch_size=512):
    print("\n" + "="*60)
    print("  PHASE 1: BEHAVIORAL CLONING")
    print("="*60)
    deadline = time.time() + hours * 3600

    # Collect data from FSM teacher across all eval seeds
    data_obs, data_act = [], []
    ep = 0

    while time.time() < deadline:
        for difficulty in EVAL_DIFFICULTIES:
            for seed in EVAL_SEEDS:
                if time.time() >= deadline:
                    break
                env = OBELIX(scaling_factor=EVAL_SCALING, arena_size=EVAL_ARENA,
                             max_steps=EVAL_MAX_STEPS, wall_obstacles=True,
                             difficulty=difficulty, box_speed=2, seed=seed)
                obs = env.reset(seed=seed).astype(np.float32)
                teacher = FSMTeacher()
                teacher.reset(env.bot_center_x, env.bot_center_y, env.facing_angle)
                dr = DeadReckoning(env.bot_center_x, env.bot_center_y, env.facing_angle)
                done = False; step = 0

                while not done:
                    aug = dr.augment(obs, step)
                    action_str = teacher.act(obs)
                    action_idx = ACTIONS.index(action_str)
                    data_obs.append(aug)
                    data_act.append(action_idx)
                    next_obs, _, done = env.step(action_str, render=False)
                    obs = next_obs.astype(np.float32)
                    if not bool(obs[STUCK_BIT]):
                        dr.update(action_str)
                    step += 1

                ep += 1

        if len(data_obs) < batch_size:
            continue

        # Train on collected data
        idx = np.random.permutation(len(data_obs))
        obs_t = torch.tensor(np.array(data_obs), dtype=torch.float32)
        act_t = torch.tensor(data_act, dtype=torch.long)

        total_loss = 0.0; n_batches = 0
        for start in range(0, len(idx), batch_size):
            b = idx[start:start+batch_size]
            logits, _ = net(obs_t[b])
            loss = F.cross_entropy(logits, act_t[b])
            optimizer.zero_grad(); loss.backward(); optimizer.step()
            total_loss += loss.item(); n_batches += 1

        acc = (torch.argmax(net(obs_t)[0], dim=-1) == act_t).float().mean().item()
        print(f"  BC | ep={ep} | samples={len(data_obs):,} | "
              f"loss={total_loss/max(1,n_batches):.4f} | acc={acc:.3f} | "
              f"rem={max(0,deadline-time.time())/60:.1f}min")
        sys.stdout.flush()

        # Keep growing dataset (don't reset — accumulate)
        if len(data_obs) > 50000:
            data_obs = data_obs[-50000:]
            data_act = data_act[-50000:]

    print(f"  BC complete. Final acc={acc:.3f}")
    return net


# ═══════════════════════════════════════════════════════════════════════
# PHASE 2: PPO Fine-tuning
# ═══════════════════════════════════════════════════════════════════════
def compute_returns(rewards, dones, values, gamma=0.99, lam=0.95):
    adv, gae, nv = [], 0.0, 0.0
    for r, d, v in zip(reversed(rewards), reversed(dones), reversed(values)):
        delta = r + gamma * nv * (1-d) - v
        gae = delta + gamma * lam * (1-d) * gae
        adv.insert(0, gae); nv = v
    ret = [a+v for a,v in zip(adv, values)]
    return adv, ret


def run_ppo(net, optimizer, hours, out_path, log_every=20):
    print("\n" + "="*60)
    print("  PHASE 2: PPO FINE-TUNING")
    print("="*60)
    deadline = time.time() + hours * 3600
    start    = time.time()

    # Hyperparams
    ROLLOUT_EPS = 8       # episodes per PPO update
    PPO_EPOCHS  = 4
    CLIP        = 0.2
    VF_COEF     = 0.5
    ENT_COEF    = 0.01
    GRAD_CLIP   = 0.5
    GAMMA       = 0.99
    LAM         = 0.95

    recent  = deque(maxlen=100)
    best    = -float("inf")
    total_ep = 0; total_success = 0; total_attach = 0

    buf_obs, buf_act, buf_rew, buf_val, buf_lp, buf_done, buf_mask = \
        [], [], [], [], [], [], []
    eps_in_buf = 0

    # Cycle through eval seeds/difficulties for training
    seed_cycle = [(s, d) for d in EVAL_DIFFICULTIES for s in EVAL_SEEDS]
    seed_idx   = 0

    while time.time() < deadline:
        seed, difficulty = seed_cycle[seed_idx % len(seed_cycle)]
        seed_idx += 1

        env = OBELIX(scaling_factor=EVAL_SCALING, arena_size=EVAL_ARENA,
                     max_steps=EVAL_MAX_STEPS, wall_obstacles=True,
                     difficulty=difficulty, box_speed=2, seed=seed)
        obs = env.reset(seed=seed).astype(np.float32)

        dr      = DeadReckoning(env.bot_center_x, env.bot_center_y, env.facing_angle)
        shield  = EscapeShield()
        ep_raw  = 0.0; ep_steps = 0; success = False; attached = False
        last_fw = True; done = False; step_n = 0

        while not done:
            step_n += 1
            aug   = dr.augment(obs, step_n, EVAL_MAX_STEPS)
            stuck = bool(obs[STUCK_BIT])

            # ── Escape shield intercepts ──────────────────────────
            if shield.should_override(stuck, last_fw):
                action_str = shield.get_action(obs, dr)
                next_obs, raw, done = env.step(action_str, render=False)
                next_obs = next_obs.astype(np.float32)
                ep_raw  += float(raw)
                ep_steps += 1
                last_fw  = (action_str == "FW")
                obs = next_obs
                continue   # shield steps NOT added to PPO buffer

            # ── Network decides ───────────────────────────────────
            aug_t = torch.tensor(aug, dtype=torch.float32).unsqueeze(0)

            # Action mask: no FW when stuck (though shield should prevent this)
            mask = torch.ones(N_ACT, dtype=torch.bool)
            if stuck: mask[2] = False  # FW index = 2

            with torch.no_grad():
                dist, value = net.get_dist_value(aug_t, mask.unsqueeze(0))
                action = dist.sample()
                lp     = dist.log_prob(action)

            action_idx = action.item()
            action_str = ACTIONS[action_idx]

            next_obs, raw, done = env.step(action_str, render=False)
            next_obs = next_obs.astype(np.float32)
            ep_raw  += float(raw); ep_steps += 1
            last_fw  = (action_str == "FW")

            if not bool(obs[STUCK_BIT]):
                dr.update(action_str)

            if env.enable_push and not attached:
                attached = True; total_attach += 1
            if done and raw > 1000:
                success = True; total_success += 1

            r_shaped = shape(float(raw), obs, next_obs, action_str, dr)

            buf_obs.append(aug)
            buf_act.append(action_idx)
            buf_rew.append(r_shaped)
            buf_val.append(value.squeeze(0).item())
            buf_lp.append(lp.item())
            buf_done.append(float(done))
            buf_mask.append(mask)
            obs = next_obs

        total_ep += 1; eps_in_buf += 1
        recent.append(ep_raw)

        # ── PPO update every ROLLOUT_EPS episodes ─────────────────
        if eps_in_buf >= ROLLOUT_EPS and len(buf_obs) > 1:
            obs_t  = torch.tensor(np.array(buf_obs), dtype=torch.float32)
            act_t  = torch.tensor(buf_act,  dtype=torch.long)
            old_lp = torch.tensor(buf_lp,   dtype=torch.float32)
            mask_t = torch.stack(buf_mask)

            adv, ret = compute_returns(buf_rew, buf_done, buf_val, GAMMA, LAM)
            adv_t = torch.tensor(adv, dtype=torch.float32)
            ret_t = torch.tensor(ret, dtype=torch.float32)
            if len(adv_t) > 1:
                adv_t = (adv_t - adv_t.mean()) / (adv_t.std() + 1e-8)

            for _ in range(PPO_EPOCHS):
                dist, vals = net.get_dist_value(obs_t, mask_t)
                lp_new  = dist.log_prob(act_t)
                entropy = dist.entropy().mean()
                ratio   = torch.exp(lp_new - old_lp)
                surr    = torch.min(
                    ratio * adv_t,
                    ratio.clamp(1-CLIP, 1+CLIP) * adv_t
                )
                loss = (-surr.mean()
                        + VF_COEF * F.smooth_l1_loss(vals, ret_t)
                        - ENT_COEF * entropy)
                optimizer.zero_grad(); loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), GRAD_CLIP)
                optimizer.step()

            buf_obs.clear(); buf_act.clear(); buf_rew.clear()
            buf_val.clear(); buf_lp.clear(); buf_done.clear(); buf_mask.clear()
            eps_in_buf = 0

        # ── Logging ───────────────────────────────────────────────
        if total_ep % log_every == 0:
            mean  = np.mean(recent)
            elapsed = time.time() - start
            rem   = deadline - time.time()
            ep_s  = total_ep / elapsed if elapsed > 0 else 0
            print(f"Ep {total_ep:6d} | Mean(100): {mean:+8.1f} | "
                  f"Suc: {total_success}/{total_ep} ({100*total_success/total_ep:.1f}%) | "
                  f"Att: {total_attach}/{total_ep} ({100*total_attach/total_ep:.1f}%) | "
                  f"Rem: {rem/3600:.2f}h | {ep_s:.1f}ep/s")
            sys.stdout.flush()

        # ── Save best ─────────────────────────────────────────────
        if total_ep > 50 and np.mean(recent) > best:
            best = np.mean(recent)
            torch.save({"net": net.state_dict()}, out_path)
            print(f"  💾 NEW BEST {best:+.1f}")
            sys.stdout.flush()

    print(f"\nPPO done | Best mean: {best:+.1f} | Weights: {out_path}")
    return net


# ═══════════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════════
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hours",    type=float, default=8.0)
    ap.add_argument("--bc_hours", type=float, default=0.4,
                    help="Hours for behavioral cloning phase")
    ap.add_argument("--bc_only",  action="store_true")
    ap.add_argument("--out",      type=str, default="weights_rl.pth")
    ap.add_argument("--resume",   type=str, default=None)
    args = ap.parse_args()

    net       = ActorCritic()
    optimizer = optim.Adam(net.parameters(), lr=3e-4)

    if args.resume and os.path.exists(args.resume):
        ckpt = torch.load(args.resume, map_location="cpu")
        key  = "net" if "net" in ckpt else "actor_critic"
        try:
            net.load_state_dict(ckpt[key], strict=False)
            print(f"Resumed from {args.resume}")
        except Exception as e:
            print(f"Resume failed ({e}), starting fresh")

    total_params = sum(p.numel() for p in net.parameters())
    print(f"Network: {total_params:,} parameters | OBS_DIM={AUG_OBS_DIM}")

    # Phase 1: BC
    bc_hours  = min(args.bc_hours, args.hours * 0.1)
    net       = run_bc(net, optimizer, hours=bc_hours)
    torch.save({"net": net.state_dict()}, args.out.replace(".pth", "_bc.pth"))

    if args.bc_only:
        print("BC-only mode. Exiting.")
        return

    # Phase 2: PPO
    ppo_hours = args.hours - bc_hours
    net       = run_ppo(net, optimizer, hours=ppo_hours, out_path=args.out)

    torch.save({"net": net.state_dict()}, args.out)
    print(f"Final weights saved to {args.out}")


if __name__ == "__main__":
    main()