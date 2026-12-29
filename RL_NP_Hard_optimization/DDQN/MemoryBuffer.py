"""Replay buffer. None next_state marks a terminal transition."""
import random
from collections import namedtuple, deque
import torch

Transition = namedtuple("Transition", ("state", "action", "next_state", "reward"))

def _snapshot(state):
    if state is None:
        return None
    static = {"graph", "adjacency", "scaledGraph", "closedNeighborhood",
              "nodeEncoding", "edgeBias", "paddingMask"}
    return {key: (value.detach().cpu().clone() if key not in static else value.detach().cpu())
            if torch.is_tensor(value) else value for key, value in state.items()}

class MemoryBuffer:
    def __init__(self, capacity):
        if capacity <= 0:
            raise ValueError("capacity must be positive.")
        self.memory = deque(maxlen=capacity)
    def add(self, state, action, next_state, reward):
        self.memory.append(Transition(_snapshot(state), int(action), _snapshot(next_state), float(reward)))
    def sample(self, batchSize):
        if batchSize < 1 or batchSize > len(self):
            raise ValueError("batchSize must be between 1 and the buffer length.")
        return random.sample(self.memory, batchSize)
    def __len__(self):
        return len(self.memory)
