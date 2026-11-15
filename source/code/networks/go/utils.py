import numpy as np
import torch
import source

from ... import rl
from ...simulators import go_env

def choose_action(policy, board, T=0):
    """Choose a legal action of ``policy`` for one ``(9, 9)`` board.

    The plan:
    - infers the policy
    - masks illegal moves
    - samples from resulting logits (should use rl.utils.sample_action)

    Parameters
    ----------
    policy : torch.nn.Module
        Maps a board to the logits of all actions.
    board : numpy.ndarray
        Board of shape ``(9, 9)`` from the point of view of the player to move.
    T : float
        Temperature of the choice, see ``rl.utils.sample_action``. ``T = 0``
        always takes the most likely action.

    Returns
    -------
    int
        Index of the chosen action.
    """
    with torch.no_grad():
        logits = policy(torch.as_tensor(board).unsqueeze(0).long())[0]
    mask = torch.as_tensor(go_env.legal_mask(board), dtype=torch.bool)
    logits = logits.masked_fill(~mask, float("-inf"))
    action = rl.utils.sample_action(logits, T=T)
    return action
