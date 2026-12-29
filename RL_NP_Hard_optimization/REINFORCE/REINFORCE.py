from __future__ import annotations

from pathlib import Path

import torch
from torch import nn, optim
from Training.Environment import Environment
from GraphTransformer.GraphTransformer import GraphTransformer
from Training.Utils import seed_everything, episode_metrics
from GraphTransformer.Preprocessing import state_to_device
from Training.Utils import seed_everything, episode_metrics, save_checkpoint
from Training.Validate import validate_model

def getRollout(mode, actor, env, gamma= 0.98):
    if actor.mode != mode or env.mode != mode:
        raise ValueError(
            "Actor, environment and requested mode must agree."
        )

    env.k = actor.k
    env.max_nodes = actor.maxNodes

    state, _ = env.reset()

    # Move static tensors once. Subsequent states share their storage.
    state = state_to_device(state, actor.device)
    env.state = state

    actor_static = actor.encode_static(state)

    states = []
    actions = []
    log_probs = []
    values = []
    rewards = []

    done = False


    while not done:
        action, log_probability, _ = actor.select_action(
            state,
            training=True,
            algorithm="reinforce",
            static_h=actor_static,
        )

        states.append(state)
        actions.append(action)
        log_probs.append(log_probability)

        state, reward, done, truncated, info = env.step(action)
        rewards.append(float(reward))

    returns = []
    G = 0.0
    for r in reversed(rewards):
        G = r + gamma * G
        returns.append(G)
    returns.reverse()

    return {
        "states": states,
        "actions": torch.tensor(
            actions,
            dtype=torch.long,
            device=actor.device,
        ),
        "log_probs": torch.stack(log_probs),
        "rewards": torch.tensor(
            returns,
            dtype=torch.float32,
            device=actor.device,
        ),
        "info": info,
    }


def optimizeModel(actor,  optimizerActor, rollout, max_grad_norm=0.5):
    log_probs, rewards = rollout["log_probs"], rollout["rewards"]
    loss = -(log_probs*rewards).mean()
    optimizerActor.zero_grad(set_to_none=True)
    loss.backward()
    nn.utils.clip_grad_norm_(actor.parameters(), max_grad_norm)
    optimizerActor.step()
    actor_loss = float(loss.detach())
    return {"actor_loss": actor_loss}


def training(mode: str, epochs=10000,  k=8,
             n_nodes=(3, 5000), target_size=None, num_layers=2, num_heads=4,
             model_dim=64, max_nodes=5000, gamma=0.98,
             actor_lr=3e-4,  seed=0, device="cpu", env=None, verbose=True,
             return_details=False, shaping_weight=0.25, terminal_bonus=0.0):


    seed_everything(seed)
    env = env or Environment(mode, n_nodes, seed, target_size, k, max_nodes,
                             terminal_bonus, shaping_weight=shaping_weight, shaping_gamma=gamma)
    if env.mode != mode:
        raise ValueError("Environment mode differs from training mode.")
    env.k, env.max_nodes, env.shaping_gamma = k, max_nodes, gamma
    actor = GraphTransformer(num_layers, num_heads, mode, k, max_nodes, modelDim=model_dim).to(device)

    actor.train()

    optimizerActor = optim.Adam(actor.parameters(), lr=actor_lr)
    history = []
    for epoch in range(epochs):
        rollout = getRollout(mode, actor, env)
        losses = optimizeModel(actor,  optimizerActor, rollout)
        metrics = episode_metrics(epoch + 1, rollout["rewards"].tolist(), rollout["info"], **losses)
        history.append(metrics)
        if epoch >= 2000 and epoch % 100 == 0:
            output = Path("models") / f"{mode.lower()}_REINFORCE_{max_nodes}_EPOCHS_{epoch}" / "model.pt"
            output.parent.mkdir(parents=True, exist_ok=True)
            save_checkpoint(output, actor, "REINFORCE")
            print(f"Saved checkpoint: {output}")
            summary_path = output.parent / "validation_summary.json"
            validate_model(summary_path, model=actor, env=env, count=50)
        elif epoch %100 ==0:
            print(metrics)

    actor.eval()
    actor.training_history = history
    if return_details:
        return {"model": actor,  "history": history,
                "optimizerActor": optimizerActor, "critic": None}
    return actor
