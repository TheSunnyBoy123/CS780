"""
world_model/train.py
====================
Recurrent World Model + Actor-Critic + Curiosity for OBELIX Level 1.

Key ideas:
  - GRU belief state accumulates evidence to disambiguate IR (wall vs box)
  - World model auxiliary loss forces latent state to encode causal info
  - PPO actor-critic on belief state (not raw obs) — stable recurrent training
  - ICM curiosity drives probing of ambiguous IR activations
  - Diverse seeds every episode for generalization
  - No frame stacking — GRU handles temporal context naturally
  - Batched rollouts (10 episodes) before each PPO update — stable critic

The fundamental insight: obs[16] (IR) fires on BOTH walls and box.
A reactive policy (DQN on obs) cannot disambiguate. A belief state
built from obs history + action consequences CAN disambiguate:
  - IR=1, FW → -200 several times → h_t encodes "wall ahead"
  - IR=1, FW → +100              → h_t encodes "box ahead"

Usage:
  python world_model/train.py --hours 36
  python world_model/train.py --hours 0.1   # smoke test
"""

from __future__ import annotations
import argparse, random, time, os, sys, json, logging
from collections import deque
from datetime import datetime
from typing import Tuple, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.distributions import Categorical

# ── Path setup ───────────────────────────────────────────────────────
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(SCRIPT_DIR))
from obelix import OBELIX

ACTIONS    = ["L45", "L22", "FW", "R22", "R45"]
N_ACTIONS  = len(ACTIONS)
OBS_DIM    = 18
ENC_DIM    = 64
GRU_DIM    = 128
DEVICE     = torch.device("cpu")

# ── Logging ──────────────────────────────────────────────────────────
LOG_DIR = os.path.join(SCRIPT_DIR, "logs")
os.makedirs(LOG_DIR, exist_ok=True)
_ts = datetime.now().strftime("%Y%m%d_%H%M%S")
log_file = os.path.join(LOG_DIR, f"train_{_ts}.log")

logging.basicConfig(
    level=logging.DEBUG,
    format="%(asctime)s | %(levelname)-8s | %(message)s",
    datefmt="%H:%M:%S",
    handlers=[
        logging.FileHandler(log_file),
        logging.StreamHandler(sys.stdout),
    ],
)
logger = logging.getLogger("WorldModel")


# ═══════════════════════════════════════════════════════════════════
# Network components
# ═══════════════════════════════════════════════════════════════════
class ObsEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(OBS_DIM, 64), nn.ELU(),
            nn.Linear(64, ENC_DIM),  nn.ELU(),
        )

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.net(obs.float())


class WorldModel(nn.Module):
    def __init__(self):
        super().__init__()
        gru_input_dim = ENC_DIM + N_ACTIONS + 1
        self.gru = nn.GRUCell(gru_input_dim, GRU_DIM)
        self.transition = nn.Sequential(
            nn.Linear(GRU_DIM + N_ACTIONS, 128), nn.ELU(),
            nn.Linear(128, ENC_DIM),
        )
        self.reward_pred = nn.Sequential(
            nn.Linear(GRU_DIM, 64), nn.ELU(),
            nn.Linear(64, 1),
        )

    def step(self, enc_obs: torch.Tensor, prev_action_oh: torch.Tensor,
             prev_reward: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
        gru_in = torch.cat([enc_obs, prev_action_oh, prev_reward], dim=-1)
        return self.gru(gru_in, h)

    def predict_transition(self, h: torch.Tensor,
                           action_oh: torch.Tensor) -> torch.Tensor:
        return self.transition(torch.cat([h, action_oh], dim=-1))

    def predict_reward(self, h: torch.Tensor) -> torch.Tensor:
        return self.reward_pred(h).squeeze(-1)

    def init_hidden(self, batch_size: int = 1) -> torch.Tensor:
        return torch.zeros(batch_size, GRU_DIM)


class ActorCritic(nn.Module):
    def __init__(self):
        super().__init__()
        self.actor = nn.Sequential(
            nn.Linear(GRU_DIM, 128), nn.ELU(),
            nn.Linear(128, 64),      nn.ELU(),
            nn.Linear(64, N_ACTIONS),
        )
        self.critic = nn.Sequential(
            nn.Linear(GRU_DIM, 128), nn.ELU(),
            nn.Linear(128, 64),      nn.ELU(),
            nn.Linear(64, 1),
        )

    def forward(self, h: torch.Tensor,
                mask: Optional[torch.Tensor] = None
                ) -> Tuple[Categorical, torch.Tensor]:
        logits = self.actor(h)
        if mask is not None:
            logits = logits.masked_fill(~mask, -1e9)
        dist  = Categorical(logits=logits)
        value = self.critic(h).squeeze(-1)
        return dist, value


class ICM(nn.Module):
    def __init__(self):
        super().__init__()
        self.inverse = nn.Sequential(
            nn.Linear(GRU_DIM * 2, 128), nn.ELU(),
            nn.Linear(128, N_ACTIONS),
        )
        self.forward_model = nn.Sequential(
            nn.Linear(GRU_DIM + N_ACTIONS, 128), nn.ELU(),
            nn.Linear(128, GRU_DIM),
        )

    def forward(self, h_t: torch.Tensor, h_t1: torch.Tensor,
                action_oh: torch.Tensor
                ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        inverse_logits = self.inverse(torch.cat([h_t, h_t1], dim=-1))
        h_pred = self.forward_model(torch.cat([h_t, action_oh], dim=-1))
        curiosity = 0.5 * ((h_pred - h_t1.detach()) ** 2).mean(dim=-1)
        return inverse_logits, h_pred, curiosity


# ═══════════════════════════════════════════════════════════════════
# Reward shaping
# ═══════════════════════════════════════════════════════════════════
def shape_reward(obs: np.ndarray, action_str: str,
                 raw: float, next_obs: np.ndarray) -> float:
    stuck = next_obs[17] > 0
    if raw <= -200 and stuck:
        r = -5.0
    else:
        r = float(raw)
        
    if not stuck and action_str == "FW":
        r += 1.0
        # THE BREADCRUMB: Heavily reward forward movement while the box is in front
        if obs[16] > 0: 
            r += 3.0 
            
    return r

# ═══════════════════════════════════════════════════════════════════
# Action masking
# ═══════════════════════════════════════════════════════════════════
def get_mask(obs: np.ndarray) -> torch.Tensor:
    mask = torch.ones(N_ACTIONS, dtype=torch.bool)
    if obs[17] > 0:
        mask[2] = False   # no FW when stuck
    return mask


# ═══════════════════════════════════════════════════════════════════
# Rollout buffer
# ═══════════════════════════════════════════════════════════════════
class RolloutBuffer:
    def __init__(self):
        self.reset()

    def reset(self):
        self.obs         = []
        self.beliefs     = []
        self.actions     = []
        self.action_ohs  = []
        self.rewards     = []
        self.raw_rewards = []
        self.values      = []
        self.log_probs   = []
        self.dones       = []
        self.masks       = []

    def add(self, obs, belief, action, action_oh, reward, raw_reward,
            value, log_prob, done, mask):
        self.obs.append(obs)
        self.beliefs.append(belief)
        self.actions.append(action)
        self.action_ohs.append(action_oh)
        self.rewards.append(reward)
        self.raw_rewards.append(raw_reward)
        self.values.append(value)
        self.log_probs.append(log_prob)
        self.dones.append(done)
        self.masks.append(mask)

    def extend(self, other: "RolloutBuffer"):
        """Merge another buffer into this one."""
        self.obs         += other.obs
        self.beliefs     += other.beliefs
        self.actions     += other.actions
        self.action_ohs  += other.action_ohs
        self.rewards     += other.rewards
        self.raw_rewards += other.raw_rewards
        self.values      += other.values
        self.log_probs   += other.log_probs
        self.dones       += other.dones
        self.masks       += other.masks

    def __len__(self):
        return len(self.rewards)


# ═══════════════════════════════════════════════════════════════════
# GAE
# ═══════════════════════════════════════════════════════════════════
def compute_gae(rewards, values, dones, last_value, gamma=0.99, lam=0.95):
    advantages = []
    gae      = 0.0
    next_val = last_value
    for r, v, d in zip(reversed(rewards), reversed(values), reversed(dones)):
        delta = r + gamma * next_val * (1 - d) - v
        gae   = delta + gamma * lam * (1 - d) * gae
        advantages.insert(0, gae)
        next_val = v
    returns = [a + v for a, v in zip(advantages, values)]
    return advantages, returns


# ═══════════════════════════════════════════════════════════════════
# PPO Update — called on BATCHED rollouts (10 episodes)
# ═══════════════════════════════════════════════════════════════════
def ppo_update(encoder, world_model, actor_critic, icm,
               optimizer, buffer, args):
    if len(buffer) < 2:
        return {}

    obs_t      = torch.tensor(np.array(buffer.obs),        dtype=torch.float32)
    beliefs_t  = torch.tensor(np.array(buffer.beliefs),    dtype=torch.float32)
    actions_t  = torch.tensor(buffer.actions,              dtype=torch.long)
    action_ohs = torch.tensor(np.array(buffer.action_ohs), dtype=torch.float32)
    rewards_t  = torch.tensor(buffer.rewards,              dtype=torch.float32)
    old_lps    = torch.tensor(buffer.log_probs,            dtype=torch.float32)
    masks_t    = torch.stack(buffer.masks)

    advantages, returns = compute_gae(
        buffer.rewards, buffer.values, buffer.dones, 0.0,
        gamma=args.gamma, lam=args.lam
    )
    advantages_t = torch.tensor(advantages, dtype=torch.float32)
    returns_t    = torch.tensor(returns,    dtype=torch.float32)

    if len(advantages_t) > 1:
        advantages_t = (advantages_t - advantages_t.mean()) / \
                       (advantages_t.std() + 1e-8)

    losses = {}
    for _ in range(args.ppo_epochs):
        dist, values_new = actor_critic(beliefs_t, masks_t)
        log_probs_new    = dist.log_prob(actions_t)
        entropy          = dist.entropy().mean()

        ratio       = torch.exp(log_probs_new - old_lps)
        surr1       = ratio * advantages_t
        surr2       = ratio.clamp(1 - args.clip_eps,
                                  1 + args.clip_eps) * advantages_t
        policy_loss = -torch.min(surr1, surr2).mean()
        value_loss  = F.smooth_l1_loss(values_new, returns_t)

        if len(obs_t) > 1:
            enc_obs      = encoder(obs_t)
            enc_obs_next = enc_obs[1:]
            h_curr       = beliefs_t[:-1]
            a_curr       = action_ohs[:-1]
            enc_pred     = world_model.predict_transition(h_curr, a_curr)
            trans_loss   = F.mse_loss(enc_pred, enc_obs_next.detach())
            r_pred       = world_model.predict_reward(beliefs_t)
            reward_loss  = F.mse_loss(r_pred, rewards_t)
            h_t          = beliefs_t[:-1]
            h_t1         = beliefs_t[1:]
            a_oh         = action_ohs[:-1]
            inv_logits, _, curiosity = icm(h_t, h_t1, a_oh)
            icm_inv_loss = F.cross_entropy(inv_logits, actions_t[:-1])
            icm_fwd_loss = curiosity.mean()
        else:
            trans_loss   = torch.tensor(0.0)
            reward_loss  = torch.tensor(0.0)
            icm_inv_loss = torch.tensor(0.0)
            icm_fwd_loss = torch.tensor(0.0)

        total_loss = (
            policy_loss
            + args.vf_coef  * value_loss
            - args.ent_coef * entropy
            + args.wm_coef  * trans_loss
            + args.wm_coef  * reward_loss
            + args.icm_coef * icm_inv_loss
            + args.icm_coef * icm_fwd_loss
        )

        optimizer.zero_grad()
        total_loss.backward()
        nn.utils.clip_grad_norm_(
            list(encoder.parameters()) +
            list(world_model.parameters()) +
            list(actor_critic.parameters()) +
            list(icm.parameters()),
            args.grad_clip
        )
        optimizer.step()

        losses = {
            "total":   total_loss.item(),
            "policy":  policy_loss.item(),
            "value":   value_loss.item(),
            "entropy": entropy.item(),
            "trans":   trans_loss.item(),
            "reward":  reward_loss.item(),
            "icm_inv": icm_inv_loss.item(),
            "icm_fwd": icm_fwd_loss.item(),
        }

    return losses


# ═══════════════════════════════════════════════════════════════════
# Args
# ═══════════════════════════════════════════════════════════════════
def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hours",             type=float, default=36.0)
    ap.add_argument("--scaling_factor",    type=int,   default=5)
    ap.add_argument("--arena_size",        type=int,   default=500)
    ap.add_argument("--max_steps",         type=int,   default=1000)
    ap.add_argument("--difficulty",        type=int,   default=0)
    ap.add_argument("--seed",              type=int,   default=42)
    ap.add_argument("--lr",                type=float, default=1e-4)
    ap.add_argument("--gamma",             type=float, default=0.99)
    ap.add_argument("--lam",               type=float, default=0.95)
    ap.add_argument("--clip_eps",          type=float, default=0.2)
    ap.add_argument("--vf_coef",           type=float, default=0.1)
    ap.add_argument("--ent_coef",          type=float, default=0.02)
    ap.add_argument("--wm_coef",           type=float, default=0.5)
    ap.add_argument("--icm_coef",          type=float, default=0.1)
    ap.add_argument("--icm_scale",         type=float, default=0.1)
    ap.add_argument("--grad_clip",         type=float, default=1.0)
    ap.add_argument("--ppo_epochs",        type=int,   default=4)
    ap.add_argument("--rollout_batch",     type=int,   default=10)
    ap.add_argument("--log_every",         type=int,   default=10)
    ap.add_argument("--milestone_every",   type=int,   default=200)
    ap.add_argument("--save_interval_min", type=int,   default=30)
    ap.add_argument("--resume",            type=str,   default=None)
    return ap.parse_args()


# ═══════════════════════════════════════════════════════════════════
# Training
# ═══════════════════════════════════════════════════════════════════
def train(args):
    logger.info("=" * 80)
    logger.info("  RECURRENT WORLD MODEL + PPO + ICM  (v2 — batched rollouts)")
    logger.info("=" * 80)
    logger.info(f"  Hours               : {args.hours}")
    logger.info(f"  Architecture        : ObsEncoder(18→64) + GRU(70→128) + "
                f"ActorCritic(128→5/1) + ICM")
    logger.info(f"  Key insight         : Policy on BELIEF STATE h_t, not raw obs")
    logger.info(f"  LR / Gamma / Lambda : {args.lr} / {args.gamma} / {args.lam}")
    logger.info(f"  PPO clip / epochs   : {args.clip_eps} / {args.ppo_epochs}")
    logger.info(f"  Rollout batch       : {args.rollout_batch} episodes per update")
    logger.info(f"  Coefs VF/ENT/WM/ICM : {args.vf_coef}/{args.ent_coef}/"
                f"{args.wm_coef}/{args.icm_coef}")
    logger.info(f"  Grad clip           : {args.grad_clip}")
    logger.info(f"  Log file            : {log_file}")
    logger.info("=" * 80)

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    # ── Models ──────────────────────────────────────────────────
    encoder      = ObsEncoder().to(DEVICE)
    world_model  = WorldModel().to(DEVICE)
    actor_critic = ActorCritic().to(DEVICE)
    icm          = ICM().to(DEVICE)

    all_params = (list(encoder.parameters()) +
                  list(world_model.parameters()) +
                  list(actor_critic.parameters()) +
                  list(icm.parameters()))
    logger.info(f"Total params: {sum(p.numel() for p in all_params):,}")

    optimizer = optim.Adam(all_params, lr=args.lr)

    if args.resume and os.path.exists(args.resume):
        ckpt = torch.load(args.resume, map_location=DEVICE)
        encoder.load_state_dict(ckpt["encoder"])
        world_model.load_state_dict(ckpt["world_model"])
        actor_critic.load_state_dict(ckpt["actor_critic"])
        icm.load_state_dict(ckpt["icm"])
        logger.info(f"Resumed from {args.resume}")

    # ── Environment ──────────────────────────────────────────────
    env = OBELIX(
        scaling_factor=args.scaling_factor,
        arena_size=args.arena_size,
        max_steps=args.max_steps,
        wall_obstacles=True,
        difficulty=args.difficulty,
        seed=args.seed,
    )
    logger.info(f"Arena {env.arena_size}x{env.arena_size} | "
                f"bot_radius={env.bot_radius} | obstacles={len(env.obstacles)}")

    # ── Training state ───────────────────────────────────────────
    start_time   = time.time()
    deadline     = start_time + args.hours * 3600
    training_sec = args.hours * 3600

    total_episodes  = 0
    global_steps    = 0
    total_updates   = 0
    saves_count     = 0
    last_save_time  = start_time

    recent_raw      = deque(maxlen=100)
    best_mean       = -float("inf")
    total_successes = 0
    total_attaches  = 0
    episodes_ir     = 0
    max_raw_ever    = -float("inf")
    min_raw_ever    =  float("inf")
    checkpoint_hist = []

    save_path      = os.path.join(SCRIPT_DIR, "weights.pth")
    save_path_best = os.path.join(SCRIPT_DIR, "weights_best.pth")

    def save_checkpoint(path):
        torch.save({
            "encoder":      encoder.state_dict(),
            "world_model":  world_model.state_dict(),
            "actor_critic": actor_critic.state_dict(),
            "icm":          icm.state_dict(),
        }, path)

    # ── Rollout accumulator for batched PPO updates ──────────────
    rollout_accumulator = RolloutBuffer()
    eps_since_update    = 0
    losses              = {}

    logger.info("")
    logger.info("🚀 TRAINING STARTED")
    logger.info(f"   Deadline: "
                f"{datetime.fromtimestamp(deadline).strftime('%Y-%m-%d %H:%M:%S')}")
    logger.info("-" * 80)

    # ═══════════════════════════════════════════════════════════
    # Episode loop
    # ═══════════════════════════════════════════════════════════
    while time.time() < deadline:
        total_episodes += 1
        ep       = total_episodes
        ep_start = time.time()

        elapsed      = time.time() - start_time
        frac         = min(1.0, elapsed / (training_sec * 0.15))
        max_steps_ep = int(300 + frac * 700)

        seed = args.seed + ep + random.randint(0, 9999)
        try:
            obs = env.reset(seed=seed).astype(np.float32)
        except Exception as e:
            logger.error(f"EP {ep}: reset failed: {e}")
            continue

        # Reset belief state each episode — no cross-episode memory
        h              = world_model.init_hidden(batch_size=1)
        prev_action_oh = torch.zeros(1, N_ACTIONS)
        prev_reward    = torch.zeros(1, 1)

        ep_buffer    = RolloutBuffer()
        ep_raw       = 0.0
        ep_steps     = 0
        stuck_steps  = 0
        ir_steps     = 0
        push_steps   = 0
        fwd_free     = 0
        fwd_stuck    = 0
        sensor_steps = 0
        attached     = False
        success      = False
        stuck_consec = 0
        done         = False
        ep_curiosity = 0.0

        # ── Step loop ────────────────────────────────────────────
        while not done and ep_steps < max_steps_ep:
            ep_steps += 1

            obs_t   = torch.tensor(obs, dtype=torch.float32).unsqueeze(0)
            enc_obs = encoder(obs_t)

            with torch.no_grad():
                h = world_model.step(enc_obs, prev_action_oh,
                                     prev_reward, h)

            mask   = get_mask(obs)
            mask_t = mask.unsqueeze(0)

            with torch.no_grad():
                dist, value = actor_critic(h, mask_t)
                action      = dist.sample()
                log_prob    = dist.log_prob(action)

            action_idx = action.item()
            action_str = ACTIONS[action_idx]
            action_oh  = F.one_hot(action, num_classes=N_ACTIONS).float()

            # ── render=False — never render during training ──────
            next_obs, r_raw, done = env.step(action_str, render=False)
            next_obs = next_obs.astype(np.float32)
            ep_raw  += float(r_raw)

            if any(next_obs[i] > 0 for i in range(17)):
                sensor_steps += 1
            if next_obs[17] > 0:
                stuck_steps  += 1
                stuck_consec += 1
            else:
                stuck_consec  = 0
            if next_obs[16] > 0:
                ir_steps += 1
            if env.enable_push:
                push_steps += 1
                if not attached:
                    attached = True
                    total_attaches += 1
            if done and r_raw > 1000:
                success = True
                total_successes += 1
            if action_str == "FW":
                if next_obs[17] > 0:
                    fwd_stuck += 1
                else:
                    fwd_free += 1

            if stuck_consec >= 10:
                done = True

            r_shaped = shape_reward(obs, action_str, float(r_raw), next_obs)

            # Curiosity intrinsic reward
            with torch.no_grad():
                next_obs_t  = torch.tensor(next_obs,
                                           dtype=torch.float32).unsqueeze(0)
                enc_next    = encoder(next_obs_t)
                h_next_pred = world_model.step(enc_next, action_oh,
                                               torch.tensor([[r_shaped]]), h)
                _, _, curiosity = icm(h.detach(), h_next_pred.detach(),
                                      action_oh)
                r_intrinsic  = args.icm_scale * curiosity.item()
                ep_curiosity += r_intrinsic

            r_total = r_shaped + r_intrinsic

            ep_buffer.add(
                obs=obs,
                belief=h.squeeze(0).detach().numpy(),
                action=action_idx,
                action_oh=action_oh.squeeze(0).numpy(),
                reward=r_total,
                raw_reward=float(r_raw),
                value=value.squeeze(0).item(),
                log_prob=log_prob.item(),
                done=float(done),
                mask=mask,
            )

            prev_action_oh = action_oh
            prev_reward    = torch.tensor([[r_shaped]])
            obs            = next_obs
            global_steps  += 1

        # ── Accumulate episode into rollout batch ─────────────────
        rollout_accumulator.extend(ep_buffer)
        eps_since_update += 1

        # ── PPO update every rollout_batch episodes ───────────────
        # Batching gives the critic ~3000 steps per update vs ~300,
        # which prevents the value function oscillation/collapse seen
        # when updating after every single episode.
        if eps_since_update >= args.rollout_batch:
            if len(rollout_accumulator) > 1:
                losses = ppo_update(
                    encoder, world_model, actor_critic, icm,
                    optimizer, rollout_accumulator, args
                )
                total_updates += 1
            rollout_accumulator = RolloutBuffer()
            eps_since_update    = 0

        # ── Episode complete ─────────────────────────────────────
        ep_elapsed = time.time() - ep_start
        recent_raw.append(ep_raw)
        max_raw_ever = max(max_raw_ever, ep_raw)
        min_raw_ever = min(min_raw_ever, ep_raw)
        if ir_steps > 0:
            episodes_ir += 1

        if success:
            done_reason = "SUCCESS"
        elif stuck_consec >= 10:
            done_reason = "stuck_terminated"
        elif ep_steps >= max_steps_ep:
            done_reason = "max_steps"
        else:
            done_reason = "env_done"

        # ── Per-episode logging ──────────────────────────────────
        if ep <= 20 or ep % args.log_every == 0:
            mean_raw = np.mean(recent_raw)
            tag = (" ★★★ SUCCESS ★★★" if success
                   else " ◆ATTACH"     if attached
                   else " ●IR"         if ir_steps > 0
                   else "")
            loss_str = (f"pol={losses.get('policy', 0):.3f} "
                        f"val={losses.get('value', 0):.3f} "
                        f"wm={losses.get('trans', 0):.3f} "
                        f"icm={losses.get('icm_fwd', 0):.3f}"
                        if losses else "pending")
            sensor_pct = 100 * sensor_steps / ep_steps if ep_steps else 0

            logger.info(
                f"EP {ep:6d} | Steps: {ep_steps:4d}/{max_steps_ep} | "
                f"Raw: {ep_raw:+9.1f} | Mean(100): {mean_raw:+9.1f} | "
                f"Curio: {ep_curiosity:+6.2f}{tag}"
            )
            logger.debug(
                f"  {loss_str} | "
                f"FW_free={fwd_free} FW_stuck={fwd_stuck} | "
                f"Stuck={stuck_steps} | IR={ir_steps} | Push={push_steps} | "
                f"Sensor={sensor_steps}/{ep_steps} ({sensor_pct:.0f}%) | "
                f"Done={done_reason} | {ep_elapsed:.2f}s"
            )

        # ── Milestone ────────────────────────────────────────────
        if ep % args.milestone_every == 0:
            elapsed_total = time.time() - start_time
            remaining     = deadline - time.time()
            mean_100      = np.mean(recent_raw)
            ep_s = ep / elapsed_total if elapsed_total else 0

            logger.info("")
            logger.info("━" * 80)
            logger.info(f"  MILESTONE Ep {ep:,} | "
                        f"{elapsed_total/3600:.2f}h | "
                        f"{remaining/3600:.2f}h remaining")
            logger.info("━" * 80)
            logger.info(f"  Mean(100) raw   │ {mean_100:+9.1f}")
            logger.info(f"  Best mean(100)  │ {best_mean:+9.1f}")
            logger.info(f"  Raw range       │ [{min_raw_ever:+.0f}, {max_raw_ever:+.0f}]")
            logger.info(f"  Global steps    │ {global_steps:,}")
            logger.info(f"  PPO updates     │ {total_updates:,}")
            logger.info(f"  Throughput      │ {ep_s:.2f} ep/s")
            logger.info(f"  IR rate         │ {episodes_ir}/{ep} "
                        f"({100*episodes_ir/ep:.1f}%)")
            logger.info(f"  Attach rate     │ {total_attaches}/{ep} "
                        f"({100*total_attaches/ep:.1f}%)")
            logger.info(f"  Success rate    │ {total_successes}/{ep} "
                        f"({100*total_successes/ep:.1f}%)")
            logger.info(f"  Curriculum      │ {max_steps_ep} steps/ep")
            if ep_s > 0:
                logger.info(f"  Est. remaining  │ ~{int(remaining*ep_s):,} eps")
            logger.info("━" * 80)

            if ep > 100 and mean_100 > best_mean:
                best_mean = mean_100
                saves_count += 1
                try:
                    save_checkpoint(save_path_best)
                    save_checkpoint(save_path)
                    fsize = os.path.getsize(save_path) / 1024
                    logger.info(
                        f"  💾 NEW BEST mean={best_mean:+.1f} | "
                        f"weights_best.pth ({fsize:.1f} KB) | #{saves_count}"
                    )
                except Exception as e:
                    logger.error(f"  Save failed: {e}")

        # ── Time-based checkpoint ────────────────────────────────
        if time.time() - last_save_time > args.save_interval_min * 60:
            last_save_time = time.time()
            elapsed_min    = (time.time() - start_time) / 60
            ckpt_path = os.path.join(SCRIPT_DIR,
                                     f"weights_ckpt_{int(elapsed_min)}min.pth")
            try:
                save_checkpoint(ckpt_path)
                save_checkpoint(save_path)
                mean_now = np.mean(recent_raw) if recent_raw else 0
                logger.info(
                    f"  ⏰ CKPT @{elapsed_min:.0f}min | Ep {ep:,} | "
                    f"Mean={mean_now:+.1f} | Steps={global_steps:,}"
                )
                checkpoint_hist.append({
                    "time_min": elapsed_min, "episode": ep,
                    "mean_raw": float(mean_now), "steps": global_steps,
                })
            except Exception as e:
                logger.error(f"  Checkpoint failed: {e}")

    # ═══════════════════════════════════════════════════════════
    # Training complete
    # ═══════════════════════════════════════════════════════════
    total_time = time.time() - start_time
    mean_final = np.mean(recent_raw) if recent_raw else 0

    logger.info("")
    logger.info("=" * 80)
    logger.info("  TRAINING COMPLETE")
    logger.info("=" * 80)
    logger.info(f"  Episodes        : {total_episodes:,}")
    logger.info(f"  Steps           : {global_steps:,}")
    logger.info(f"  PPO updates     : {total_updates:,}")
    logger.info(f"  Time            : {total_time/3600:.2f}h")
    logger.info(f"  Best mean(100)  : {best_mean:+.1f}")
    logger.info(f"  Final mean(100) : {mean_final:+.1f}")
    logger.info(f"  Success rate    : {total_successes}/{total_episodes} "
                f"({100*total_successes/max(1,total_episodes):.1f}%)")
    logger.info(f"  Attach rate     : {total_attaches}/{total_episodes} "
                f"({100*total_attaches/max(1,total_episodes):.1f}%)")
    logger.info(f"  IR rate         : {episodes_ir}/{total_episodes} "
                f"({100*episodes_ir/max(1,total_episodes):.1f}%)")
    logger.info(f"  Log             : {log_file}")

    try:
        save_checkpoint(os.path.join(SCRIPT_DIR, "weights_final.pth"))
        save_checkpoint(save_path)
    except Exception as e:
        logger.error(f"Final save failed: {e}")

    try:
        with open(os.path.join(SCRIPT_DIR, "checkpoint_history.json"), "w") as f:
            json.dump(checkpoint_hist, f, indent=2)
    except Exception as e:
        logger.error(f"History save failed: {e}")

    logger.info("=" * 80)


if __name__ == "__main__":
    args = parse_args()
    os.makedirs(SCRIPT_DIR, exist_ok=True)
    train(args)