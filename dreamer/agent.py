import os
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ACTIONS = ["L45", "L22", "FW", "R22", "R45"]
N_ACTIONS = len(ACTIONS)
OBS_DIM, ENC_DIM, GRU_DIM = 18, 64, 128

_LOADED = False
_ENCODER, _WORLD_MODEL, _ACTOR = None, None, None
_H, _PREV_ACTION_OH, _PREV_REWARD, _PREV_OBS, _PREV_ACTION_STR = None, None, None, None, None
_STUCK_SEQUENCE = 0 

class ObsEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(OBS_DIM, 64), nn.ELU(), nn.Linear(64, ENC_DIM), nn.ELU())
    def forward(self, obs): return self.net(obs.float())

class WorldModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.gru = nn.GRUCell(ENC_DIM + N_ACTIONS + 1, GRU_DIM)
    def step(self, enc_obs, prev_action_oh, prev_reward, h):
        return self.gru(torch.cat([enc_obs, prev_action_oh, prev_reward], dim=-1), h)
    def init_hidden(self): return torch.zeros(1, GRU_DIM)

class ActorCritic(nn.Module):
    def __init__(self):
        super().__init__()
        self.actor = nn.Sequential(nn.Linear(GRU_DIM, 128), nn.ELU(), nn.Linear(128, 64), nn.ELU(), nn.Linear(64, N_ACTIONS))
    def forward(self, h, mask):
        logits = self.actor(h)
        return logits.masked_fill(~mask, -1e9)

def _load_once():
    global _LOADED, _ENCODER, _WORLD_MODEL, _ACTOR
    if _LOADED: return
    wpath = os.path.join(os.path.dirname(__file__), "weights_best.pth")
    _ENCODER, _WORLD_MODEL, _ACTOR = ObsEncoder(), WorldModel(), ActorCritic()
    ckpt = torch.load(wpath, map_location="cpu")
    _ENCODER.load_state_dict(ckpt["encoder"])
    _WORLD_MODEL.load_state_dict(ckpt["world_model"], strict=False)
    _ACTOR.load_state_dict(ckpt["actor_critic"], strict=False)
    for m in [_ENCODER, _WORLD_MODEL, _ACTOR]: m.eval()
    _LOADED = True

def policy(obs: np.ndarray, rng: np.random.Generator) -> str:
    global _H, _PREV_ACTION_OH, _PREV_REWARD, _PREV_OBS, _PREV_ACTION_STR, _STUCK_SEQUENCE
    _load_once()

    # 1. THE SAFETY SHIELD (Prevents -350,000 scores)
    # If we hit a wall, perform a mandatory 3-step escape sequence
    if obs[17] > 0 or _STUCK_SEQUENCE > 0:
        if obs[17] > 0: _STUCK_SEQUENCE = 3
        
        if _STUCK_SEQUENCE == 3:
            _STUCK_SEQUENCE -= 1
            return "R45" # Turn away
        if _STUCK_SEQUENCE == 2:
            _STUCK_SEQUENCE -= 1
            return "R45" # Turn more (90 deg total)
        if _STUCK_SEQUENCE == 1:
            _STUCK_SEQUENCE -= 1
            return "FW"  # Physically move away from collision box

    # 2. STATE INITIALIZATION (Resets every new episode automatically)
    # If sensors are all zero and we have a history, it's likely a new episode
    if _H is None or (np.sum(obs) == 0 and _PREV_OBS is not None):
        _H = _WORLD_MODEL.init_hidden()
        _PREV_ACTION_OH = torch.zeros(1, N_ACTIONS)
        _PREV_REWARD = torch.tensor([[0.0]])

    # 3. REWARD RECONSTRUCTION (Crucial for GRU belief)
    if _PREV_OBS is not None:
        r = -5.0 if obs[17] > 0 else 0.0
        if not obs[17] and _PREV_ACTION_STR == "FW":
            r += 1.0
            if _PREV_OBS[16] > 0: r += 3.0
        _PREV_REWARD = torch.tensor([[r]])

    # 4. NEURAL INFERENCE (The Brain)
    mask = torch.ones(N_ACTIONS, dtype=torch.bool)
    if obs[17] > 0: mask[2] = False # No FW if stuck
    
    with torch.no_grad():
        enc = _ENCODER(torch.tensor(obs).unsqueeze(0))
        _H = _WORLD_MODEL.step(enc, _PREV_ACTION_OH, _PREV_REWARD, _H)
        logits = _ACTOR(_H, mask.unsqueeze(0))
        action_idx = torch.argmax(logits).item()

    # 5. TRACKING
    action_str = ACTIONS[action_idx]
    _PREV_ACTION_OH = F.one_hot(torch.tensor([action_idx]), N_ACTIONS).float()
    _PREV_OBS, _PREV_ACTION_STR = obs.copy(), action_str
    return action_str