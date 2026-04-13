import os
import pickle
import numpy as np
from typing import Sequence

ACTIONS: Sequence[str] = ("L45", "L22", "FW", "R22", "R45")

_Q_TABLE = None

def _load_once():
    global _Q_TABLE
    if _Q_TABLE is not None:
        return
    submission_dir = os.path.dirname(__file__)
    wpath = os.path.join(submission_dir, "q_table.pkl")
    with open(wpath, "rb") as f:
        _Q_TABLE = pickle.load(f)

def policy(obs: np.ndarray, rng: np.random.Generator) -> str:
    global _Q_TABLE
    _load_once()
    if np.sum(obs[0:15]) == 0 and obs[16] == 0:
        return "L45"
    if obs[17] > 0:
        return "R45"
    state_tuple = tuple(int(x) for x in obs)

    if state_tuple in _Q_TABLE:
        q_values = _Q_TABLE[state_tuple]
        max_q = np.max(q_values)
        best_actions = np.where(q_values == max_q)[0]
        
        action_idx = rng.choice(best_actions)
        return ACTIONS[int(action_idx)]
    else:
        return "L45"