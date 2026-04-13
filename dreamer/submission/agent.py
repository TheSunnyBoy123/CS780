"""
Submission template for Recurrent World Model + Actor-Critic (PPO).

The policy loads the saved weights (weights.pth) which contains the 
Encoder, World Model (GRU), and ActorCritic network states.
It maintains the hidden belief state (_H) across inference steps.
"""

import os
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ACTIONS = ["L45", "L22", "FW", "R22", "R45"]
N_ACTIONS = len(ACTIONS)
OBS_DIM = 18
ENC_DIM = 64
GRU_DIM = 128

# --- Global Models & State ---
_MODELS_LOADED = False
_ENCODER = None
_WORLD_MODEL = None
_ACTOR = None

_H = None
_PREV_ACTION_OH = None
_PREV_REWARD = None
_PREV_OBS = None
_PREV_ACTION_STR = None


# --- Network Definitions (Must match train.py exactly) ---
class ObsEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(OBS_DIM, 64), nn.ELU(),
            nn.Linear(64, ENC_DIM), nn.ELU(),
        )

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.net(obs.float())


class WorldModel(nn.Module):
    def __init__(self):
        super().__init__()
        gru_input_dim = ENC_DIM + N_ACTIONS + 1
        self.gru = nn.GRUCell(gru_input_dim, GRU_DIM)

    def step(self, enc_obs: torch.Tensor, prev_action_oh: torch.Tensor,
             prev_reward: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
        gru_in = torch.cat([enc_obs, prev_action_oh, prev_reward], dim=-1)
        return self.gru(gru_in, h)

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

    def forward(self, h: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        logits = self.actor(h)
        logits = logits.masked_fill(~mask, -1e9)
        return logits


def _load_once():
    """Loads the trained model weights into memory."""
    global _MODELS_LOADED, _ENCODER, _WORLD_MODEL, _ACTOR
    if _MODELS_LOADED:
        return

    submission_dir = os.path.dirname(__file__)
    # Ensure your best weights file is named exactly this in the submission folder!
    wpath = os.path.join(submission_dir, "weights.pth")

    _ENCODER = ObsEncoder()
    _WORLD_MODEL = WorldModel()
    _ACTOR = ActorCritic()

    # Load the checkpoint dictionary
    checkpoint = torch.load(wpath, map_location="cpu")
    
    _ENCODER.load_state_dict(checkpoint["encoder"])
    _WORLD_MODEL.load_state_dict(checkpoint["world_model"], strict=False) # strict=False avoids needing transition/reward heads
    _ACTOR.load_state_dict(checkpoint["actor_critic"], strict=False)      # strict=False avoids needing the critic head

    _ENCODER.eval()
    _WORLD_MODEL.eval()
    _ACTOR.eval()

    _MODELS_LOADED = True


def policy(obs: np.ndarray, rng: np.random.Generator) -> str:
    global _H, _PREV_ACTION_OH, _PREV_REWARD, _PREV_OBS, _PREV_ACTION_STR, _STUCK_COOLDOWN
    
    _load_once()
    
    # Initialize trackers
    if '_STUCK_COOLDOWN' not in globals():
        globals()['_STUCK_COOLDOWN'] = 0

    # --- THE EMERGENCY OVERRIDE ---
    # If the stuck bit is 1, or we are in a 'recovery' phase
    if obs[17] > 0 or _STUCK_COOLDOWN > 0:
        if obs[17] > 0:
            globals()['_STUCK_COOLDOWN'] = 15 # Force a 15-frame turn
        
        globals()['_STUCK_COOLDOWN'] -= 1
        # Randomly choose a sharp turn to get away from the wall
        return "R45"

    # 1. Initialize hidden states if this is the very first step
    if _H is None:
        _H = _WORLD_MODEL.init_hidden(1)
        _PREV_ACTION_OH = torch.zeros(1, N_ACTIONS)
        _PREV_REWARD = torch.zeros(1, 1)

    # 2. Reconstruct the shaped reward to feed the World Model
    if _PREV_OBS is not None:
        stuck = obs[17] > 0
        r = -5.0 if stuck else 0.0
        if not stuck and _PREV_ACTION_STR == "FW":
            r += 1.0
            # The Breadcrumb
            if _PREV_OBS[16] > 0:
                r += 3.0
        _PREV_REWARD = torch.tensor([[r]], dtype=torch.float32)

    # 3. Action Masking (Crucial for preventing wall-grinding)
    mask = torch.ones(N_ACTIONS, dtype=torch.bool)
    if obs[17] > 0:
        mask[2] = False  # Disable "FW" if stuck
    mask_t = mask.unsqueeze(0)

    # 4. Forward Pass through the Recurrent Architecture
    obs_t = torch.tensor(obs, dtype=torch.float32).unsqueeze(0)
    
    with torch.no_grad():
        enc_obs = _ENCODER(obs_t)
        _H = _WORLD_MODEL.step(enc_obs, _PREV_ACTION_OH, _PREV_REWARD, _H)
        
        # Get logits and pick the absolute best action (Deterministic / Greedy)
        logits = _ACTOR(_H, mask_t)
        action_idx = torch.argmax(logits, dim=-1).item()

    # 5. Update state trackers for the next frame
    action_str = ACTIONS[action_idx]
    
    _PREV_ACTION_OH = F.one_hot(torch.tensor([action_idx]), num_classes=N_ACTIONS).float()
    _PREV_OBS = obs.copy()
    _PREV_ACTION_STR = action_str

    return action_str