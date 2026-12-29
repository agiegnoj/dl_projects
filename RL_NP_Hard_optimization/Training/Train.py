from __future__ import annotations

import torch

from DDQN.DDQN import training as DDQNTraining
from PPO.PPO import training as PPOTraining
from REINFORCE.REINFORCE import training as REINFORCETraining


MIN_NODES = 200
MAX_NODES = 500
LEARNING_RATE = 3e-4

ALGORITHMS = ("ddqn", "dqn", "ppo", "reinforce")
MODES = ("TSP", "MDS", "MaxClique")


def main(algorithm: str, mode: str):
    algorithm = algorithm.lower()
    if algorithm not in ALGORITHMS:
        raise ValueError(f"Unknown algorithm {algorithm!r}. Choose from {ALGORITHMS}.")
    if mode not in MODES:
        raise ValueError(f"Unknown mode {mode!r}. Choose from {MODES}.")

    torch.set_num_threads(1)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    n_nodes = (MIN_NODES, MAX_NODES)

    kwargs = dict(
        n_nodes=n_nodes,
        target_size=None,
        k=32,
        num_layers=2,
        num_heads=8,
        model_dim=64,
        max_nodes=MAX_NODES,
        gamma=1.0,
        seed=0,
        device=device,
        verbose=True,
        return_details=True,
        shaping_weight=0.25,
        terminal_bonus=0.0,
    )

    print(
        f"Training {algorithm}-{mode.lower()} | device={device} | "
        f"nodes={n_nodes}"
    )

    if algorithm in ("ddqn", "dqn"):
        dqn_override = {"ddqn": False} if algorithm == "dqn" else {}
        return DDQNTraining(
            mode,
            episodes=3000,
            lr=LEARNING_RATE,
            updates_per_episode=1,
            **kwargs,
            **dqn_override,
        )

    if algorithm == "ppo":
        return PPOTraining(
            mode,
            epochs=3000,
            actor_lr=LEARNING_RATE,
            numUpdates=4,
            **kwargs,
        )

    return REINFORCETraining(
        mode,
        epochs=3000,
        actor_lr=LEARNING_RATE,
        **kwargs,
    )


if __name__ == "__main__":
    main("reinforce", "MDS")
    main("reinforce", "MaxClique")
    main("dqn", "MDS")
    main("dqn", "MaxClique")


