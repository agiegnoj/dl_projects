from __future__ import annotations
import random
from pathlib import Path

import torch
from torch import nn, optim
from Training.Environment import Environment
from GraphTransformer.GraphTransformer import GraphTransformer
from Training.Utils import seed_everything, episode_metrics
from GraphTransformer.Preprocessing import state_to_device
from Training.Utils import seed_everything, episode_metrics, save_checkpoint
from Training.Validate import validate_model

@torch.no_grad()
def getRollout(mode, actor, env, critic=None):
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

    # Separate networks need separate static encodings.
    actor_static = actor.encode_static(state)
    critic_static = critic.encode_static(state)

    states = []
    actions = []
    old_log_probs = []
    values = []
    rewards = []

    done = False

    while not done:
        action, log_probability, _ = actor.select_action(
            state,
            training=True,
            algorithm="ppo",
            static_h=actor_static,
        )

        value = (
            critic.value(state, static_h=critic_static)
            if critic is not None
            else torch.zeros((), device=actor.device)
        )

        states.append(state)
        actions.append(action)
        old_log_probs.append(log_probability)
        values.append(value)

        state, reward, done, truncated, info = env.step(action)

        if truncated:
            raise RuntimeError(
                "This rollout/GAE implementation assumes complete "
                "episodes, not truncated trajectories."
            )

        rewards.append(reward)

    return {
        "states": states,
        "actions": torch.tensor(
            actions,
            dtype=torch.long,
            device=actor.device,
        ),
        "old_log_probs": torch.stack(old_log_probs).detach(),
        "values": torch.stack(values).detach(),
        "rewards": torch.tensor(
            rewards,
            dtype=torch.float32,
            device=actor.device,
        ),
        "info": info,
    }

@torch.no_grad()
def compute_gae(rewards, values, gamma=1.0, gae_lambda=0.95):
    if rewards.shape != values.shape or rewards.ndim != 1:
        raise ValueError("GAE expects aligned one-dimensional rewards and values.")
    advantages = torch.zeros_like(rewards)
    accumulated = torch.zeros((), device=rewards.device)
    next_value = torch.zeros((), device=rewards.device)
    for t in reversed(range(len(rewards))):
        delta = rewards[t] + gamma * next_value - values[t]
        accumulated = delta + gamma * gae_lambda * accumulated
        advantages[t] = accumulated
        next_value = values[t]
    return advantages, advantages + values


def evaluate(actor, critic, states, actions):
    """Evaluate states from ONE graph with current parameters.
    Encodings are shared within this forward pass only.
    """
    if len(states) == 0:
        raise ValueError("Cannot evaluate an empty minibatch.")
    if len(states) != len(actions):
        raise ValueError("States and actions must be aligned.")

    # Recompute with current parameters.
    # Gradients from all minibatch states flow into these encodings.
    actor_static = actor.encode_static(states[0])
    critic_static = critic.encode_static(states[0])

    values = []
    log_probs = []
    entropies = []

    for state, action in zip(states, actions):
        logits = actor.action_values(
            state,
            static_h=actor_static,
        )

        distribution = torch.distributions.Categorical(
            logits=logits
        )

        log_probs.append(
            distribution.log_prob(action.to(actor.device))
        )
        entropies.append(distribution.entropy())

        values.append(
            critic.value(state, static_h=critic_static)
        )

    return (
        torch.stack(values),
        torch.stack(log_probs),
        torch.stack(entropies),
    )


def optimizeModel(actor, critic, optimizerActor, optimizerCritic, rollout,
                  numUpdates=4, epsilon=0.2, gamma=1.0, gae_lambda=0.95,
                  entropy_coefficient=0.01, batch_size=32, max_grad_norm=0.5):

    advantages, returns = compute_gae(rollout["rewards"], rollout["values"], gamma, gae_lambda)
    if advantages.numel() > 1:
        advantages = (advantages - advantages.mean()) / advantages.std(unbiased=False).clamp_min(1e-8)
    actor_losses, critic_losses, entropies = [], [], []
    n = len(rollout["states"])
    for _ in range(numUpdates):
        order = list(range(n))
        random.shuffle(order)
        for start in range(0, n, batch_size):
            indices = order[start:start + batch_size]
            states = [rollout["states"][i] for i in indices]
            V, log_probs, entropy = evaluate(actor, critic, states, rollout["actions"][indices])
            old = rollout["old_log_probs"][indices]
            ratios = (log_probs - old).exp()
            batch_advantages = advantages[indices]
            unclipped = ratios * batch_advantages
            clipped = ratios.clamp(1 - epsilon, 1 + epsilon) * batch_advantages
            actor_loss = -torch.minimum(unclipped, clipped).mean() - entropy_coefficient * entropy.mean()
            critic_loss = nn.functional.mse_loss(V, returns[indices])
            if not torch.isfinite(actor_loss) or not torch.isfinite(critic_loss):
                raise FloatingPointError("PPO loss became nonfinite.")
            optimizerActor.zero_grad(set_to_none=True)
            actor_loss.backward()
            nn.utils.clip_grad_norm_(actor.parameters(), max_grad_norm)
            optimizerActor.step()
            optimizerCritic.zero_grad(set_to_none=True)
            critic_loss.backward()
            nn.utils.clip_grad_norm_(critic.parameters(), max_grad_norm)
            optimizerCritic.step()
            actor_losses.append(float(actor_loss.detach()))
            critic_losses.append(float(critic_loss.detach()))
            entropies.append(float(entropy.mean().detach()))
    return {"actor_loss": sum(actor_losses) / len(actor_losses),
            "critic_loss": sum(critic_losses) / len(critic_losses),
            "entropy": sum(entropies) / len(entropies)}


def training(mode: str, epochs=10000, numUpdates=4, k=8, epsilon=0.2, *,
             n_nodes=(3, 5000), target_size=None, num_layers=2, num_heads=4,
             model_dim=64, max_nodes=5000, gamma=1.0, gae_lambda=0.95,
             actor_lr=3e-4, critic_lr=1e-4, entropy_coefficient=0.01,
             batch_size=32, seed=0, device="cpu", env=None, verbose=True,
             return_details=False, shaping_weight=0.25, terminal_bonus=0.0):
    if min(epochs, numUpdates, batch_size) < 1 or min(actor_lr, critic_lr) <= 0:
        raise ValueError("Epoch/update/batch counts and learning rates must be positive.")
    if not 0 < epsilon < 1 or not 0 <= gamma <= 1 or not 0 <= gae_lambda <= 1 or entropy_coefficient < 0:
        raise ValueError("Invalid PPO hyperparameters.")
    seed_everything(seed)
    env = env or Environment(mode, n_nodes, seed, target_size, k, max_nodes,
                             terminal_bonus, shaping_weight=shaping_weight, shaping_gamma=gamma)
    if env.mode != mode:
        raise ValueError("Environment mode differs from training mode.")
    env.k, env.max_nodes, env.shaping_gamma = k, max_nodes, gamma
    actor = GraphTransformer(num_layers, num_heads, mode, k, max_nodes, modelDim=model_dim).to(device)
    critic = GraphTransformer(num_layers, num_heads, mode, k, max_nodes, outputDim=1, modelDim=model_dim).to(device)
    actor.train()
    critic.train()
    optimizerActor = optim.Adam(actor.parameters(), lr=actor_lr)
    optimizerCritic = optim.Adam(critic.parameters(), lr=critic_lr)
    history = []
    for epoch in range(epochs):
        rollout = getRollout(mode, actor, env, critic)
        losses = optimizeModel(actor, critic, optimizerActor, optimizerCritic, rollout,
                               numUpdates, epsilon, gamma, gae_lambda, entropy_coefficient, batch_size)
        metrics = episode_metrics(epoch + 1, rollout["rewards"].tolist(), rollout["info"], **losses)
        history.append(metrics)
        if  epoch >= 400 and epoch % 100 == 0:
            output = Path("models") / f"{mode.lower()}_PPO_{max_nodes}_EPOCHS_{epoch}" / "model.pt"
            output.parent.mkdir(parents=True, exist_ok=True)
            save_checkpoint(output, actor, "PPO")
            print(f"Saved checkpoint: {output}")
            summary_path = output.parent / "validation_summary.json"
            validate_model(summary_path=summary_path, model=actor, env=env, count=50)
        elif epoch %100 ==0:
            print(metrics)
    actor.eval()
    critic.eval()
    actor.training_history = history
    if return_details:
        return {"model": actor, "critic": critic, "history": history,
                "optimizerActor": optimizerActor, "optimizerCritic": optimizerCritic}
    return actor
