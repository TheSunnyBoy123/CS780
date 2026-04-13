"""
Submission file for OBELIX (uses trained PPO + BC weights)

IMPORTANT:
- Place your trained weights file (weights_rl.pth) in the same folder
- This includes:
    • Dead-reckoning (state reconstruction)
    • Escape shield (critical for robustness)
    • Augmented observations (23D)

Evaluator calls: policy(obs, rng)
"""

import os
import math
import numpy as np

ACTIONS = ("L45", "L22", "FW", "R22", "R45")
N_ACT = 5

# === Constants (must match training) ===
STEP_PX = 5
ANGLE_DELTA = {"L45": 45.0, "L22": 22.5, "FW": 0.0, "R22": -22.5, "R45": -45.0}

BOT_MIN, BOT_MAX = 40, 460
WALL_X_LO, WALL_X_HI = 155, 345

LEFT_BITS  = [0,1,2,3]
RIGHT_BITS = [12,13,14,15]
FWD_BITS   = [4,5,6,7,8,9,10,11]
IR_BIT, STUCK_BIT = 16, 17

ESCAPE_TURNS = 4

_MODEL = None
_STATE = None


# ═══════════════════════════════════════════════════════════════
# Dead-reckoning (same as training)
# ═══════════════════════════════════════════════════════════════
class DeadReckoning:
    def __init__(self):
        self.x = 250.0
        self.y = 250.0
        self.angle = 0.0

    def update(self, action):
        self.angle = (self.angle + ANGLE_DELTA[action]) % 360.0
        if action == "FW":
            rad = math.radians(self.angle)
            self.x += int(STEP_PX * math.cos(rad))
            self.y += int(STEP_PX * math.sin(rad))

    def snap_boundary(self):
        self.x = min(max(self.x, BOT_MIN), BOT_MAX)
        self.y = min(max(self.y, BOT_MIN), BOT_MAX)

    def augment(self, obs, step):
        extra = np.array([
            self.x / 500.0,
            self.y / 500.0,
            math.cos(math.radians(self.angle)),
            math.sin(math.radians(self.angle)),
            step / 1000.0,
        ], dtype=np.float32)

        return np.concatenate([obs.astype(np.float32), extra])


# ═══════════════════════════════════════════════════════════════
# Escape Shield
# ═══════════════════════════════════════════════════════════════
class EscapeShield:
    def __init__(self):
        self.active = False
        self.n = 0
        self.dir = "R45"
        self.post = False

    def reset(self):
        self.__init__()

    def should_override(self, stuck, last_fw):
        if stuck and not self.active and last_fw:
            self.active = True
            self.n = 0
            return True
        return self.active

    def get_action(self, obs, dr):
        if self.n < ESCAPE_TURNS:
            self.n += 1
            ls = sum(obs[i] for i in LEFT_BITS)
            rs = sum(obs[i] for i in RIGHT_BITS)
            self.dir = "R45" if ls >= rs else "L45"
            dr.angle = (dr.angle + ANGLE_DELTA[self.dir]) % 360.0
            return self.dir
        else:
            self.active = False
            self.n = 0
            dr.update("FW")
            return "FW"


# ═══════════════════════════════════════════════════════════════
# Network (must match training exactly)
# ═══════════════════════════════════════════════════════════════
def _load_once():
    global _MODEL
    if _MODEL is not None:
        return

    import torch
    import torch.nn as nn

    class ActorCritic(nn.Module):
        def __init__(self):
            super().__init__()
            self.trunk = nn.Sequential(
                nn.Linear(23, 128), nn.ReLU(),
                nn.Linear(128, 128), nn.ReLU(),
            )
            self.actor = nn.Linear(128, 5)

        def forward(self, x):
            h = self.trunk(x)
            return self.actor(h)

    submission_dir = os.path.dirname(__file__)
    wpath = os.path.join(submission_dir, "weights_rl.pth")

    model = ActorCritic()
    ckpt = torch.load(wpath, map_location="cpu")
    model.load_state_dict(ckpt["net"], strict=False)
    model.eval()

    _MODEL = model


# ═══════════════════════════════════════════════════════════════
# Global state (persists across steps)
# ═══════════════════════════════════════════════════════════════
class AgentState:
    def __init__(self):
        self.dr = DeadReckoning()
        self.shield = EscapeShield()
        self.step = 0
        self.last_fw = True


# ═══════════════════════════════════════════════════════════════
# Policy
# ═══════════════════════════════════════════════════════════════
def policy(obs: np.ndarray, rng: np.random.Generator) -> str:
    global _STATE

    _load_once()

    import torch

    if _STATE is None:
        _STATE = AgentState()

    dr = _STATE.dr
    shield = _STATE.shield

    stuck = bool(obs[STUCK_BIT])
    _STATE.step += 1

    # === Escape override ===
    if shield.should_override(stuck, _STATE.last_fw):
        action = shield.get_action(obs, dr)
        _STATE.last_fw = (action == "FW")
        return action

    # === Augment observation ===
    aug = dr.augment(obs, _STATE.step)
    x = torch.tensor(aug, dtype=torch.float32).unsqueeze(0)

    with torch.no_grad():
        logits = _MODEL(x).squeeze(0).numpy()

    action_idx = int(np.argmax(logits))
    action = ACTIONS[action_idx]

    # === Update DR ===
    if not stuck:
        dr.update(action)
    else:
        dr.snap_boundary()

    _STATE.last_fw = (action == "FW")

    return action