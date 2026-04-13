"""
RLHF Agent for OBELIX evaluation.
Loads trained policy from weights.pth
"""

import os
import numpy as np

ACTIONS = ("L45", "L22", "FW", "R22", "R45")
_MODEL = None


def _load_once():
    """Load the trained model and weights."""
    global _MODEL
    if _MODEL is not None:
        return

    submission_dir = os.path.dirname(__file__)
    wpath = os.path.join(submission_dir, "weights.pth")

    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class ActorCritic(nn.Module):
        def __init__(self):
            super().__init__()
            self.trunk = nn.Sequential(
                nn.Linear(18, 256),
                nn.ReLU(),
                nn.Linear(256, 128),
                nn.ReLU(),
                nn.Linear(128, 64),
                nn.ReLU()
            )
            self.actor = nn.Linear(64, 5)
            self.critic = nn.Linear(64, 1)

        def forward(self, x):
            h = self.trunk(x)
            return self.actor(h), self.critic(h).squeeze(-1)

    model = ActorCritic()
    sd = torch.load(wpath, map_location="cpu")
    
    if isinstance(sd, dict) and "state_dict" in sd and isinstance(sd["state_dict"], dict):
        sd = sd["state_dict"]
    
    model.load_state_dict(sd, strict=True)
    model.eval()

    _MODEL = model


def policy(obs: np.ndarray, rng: np.random.Generator) -> str:
    """Use the trained model to choose the best action."""
    _load_once()

    import torch
    import torch.nn.functional as F
    
    x = torch.from_numpy(obs.astype(np.float32)).unsqueeze(0)

    with torch.no_grad():
        logits, _ = _MODEL(x)
        probs = F.softmax(logits, dim=-1)
        action_idx = torch.argmax(probs, dim=-1).item()

    return ACTIONS[action_idx]