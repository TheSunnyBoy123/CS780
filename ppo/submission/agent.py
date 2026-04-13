"""
Submission template (USES trained weights).

Use this template if your agent depends on a trained neural network.
Place your saved model file (weights.pth) inside the submission folder.

The policy loads the model and uses it to predict the best action
from the observation.

The evaluator will import this file and call `policy(obs, rng)`.
"""

import os
import numpy as np

ACTIONS = ("L45", "L22", "FW", "R22", "R45")
_MODEL = None  # stores the loaded model

# ── Escape shield state (persists across steps, resets each episode) ──
_step_n     = 0
_last_fw    = True
_prev_sonar = 0
_in_esc     = False
_esc_n      = 0
_esc_dir    = "R45"
_post_esc   = False

_LEFT  = [12, 13, 14, 15]
_RIGHT = [0, 1, 2, 3]
_FWD   = [4, 5, 6, 7, 8, 9, 10, 11]
_IR    = 16
_STUCK = 17


def _load_once():
    """Load the trained model and weights."""
    global _MODEL
    if _MODEL is not None:
        return

    submission_dir = os.path.dirname(__file__)
    wpath = os.path.join(submission_dir, "weights_v5.pth")

    import torch
    import torch.nn as nn

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.net = nn.Sequential(
                nn.Linear(18, 64),
                nn.ReLU(),
                nn.Linear(64, 64),
                nn.ReLU(),
                nn.Linear(64, 5),
            )

        def forward(self, x):
            return self.net(x)

    model = Net()
    model.load_state_dict(torch.load(wpath, map_location="cpu"))
    model.eval()

    _MODEL = model


def policy(obs: np.ndarray, rng: np.random.Generator) -> str:
    """Use the trained model to choose the best action."""
    global _step_n, _last_fw, _prev_sonar
    global _in_esc, _esc_n, _esc_dir, _post_esc

    _load_once()

    obs = np.asarray(obs, dtype=np.float32)

    # ── Episode reset detection ───────────────────────────────────
    total = sum(obs[i] for i in _FWD + _LEFT + _RIGHT) + obs[_IR]
    if (_step_n >= 1000 or
            (_step_n > 20 and total == 0 and
             _prev_sonar > 2 and not obs[_STUCK] and not _in_esc)):
        _step_n = 0; _last_fw = True
        _in_esc = False; _esc_n = 0; _post_esc = False
    _prev_sonar = total
    _step_n += 1

    stuck = bool(obs[_STUCK])

    # ── Escape shield: 4 turns then FW when stuck ─────────────────
    if stuck and not _in_esc and _last_fw:
        _in_esc = True; _esc_n = 0
        ls = sum(obs[i] for i in _LEFT); rs = sum(obs[i] for i in _RIGHT)
        _esc_dir = "R45" if ls >= rs else "L45"

    if stuck and not _in_esc and _post_esc:
        _in_esc = True; _esc_n = 0
        _esc_dir = "L45" if _esc_dir == "R45" else "R45"

    _post_esc = False

    if _in_esc:
        if _esc_n < 4:
            _esc_n += 1; _last_fw = False
            return _esc_dir
        else:
            _in_esc = False; _esc_n = 0; _post_esc = True
            _last_fw = True; return "FW"

    # ── Network policy ────────────────────────────────────────────
    import torch
    x = torch.from_numpy(obs.astype(np.float32)).unsqueeze(0)

    with torch.no_grad():
        logits = _MODEL(x).squeeze(0).numpy()

    if stuck:
        logits[2] = -1e9  # disable FW when stuck

    action = ACTIONS[int(np.argmax(logits))]
    _last_fw = (action == "FW")
    return action