from __future__ import annotations

from pathlib import Path

import torch
from torch import nn, optim
from Training.Environment import Environment
from .MemoryBuffer import MemoryBuffer
from GraphTransformer.GraphTransformer import GraphTransformer
from Training.Utils import seed_everything, episode_metrics, save_checkpoint
from Training.Validate import validate_model

# These tensors must remain unchanged throughout one graph's trajectory.
_STATIC_KEYS = frozenset({
    "graph", "nodeEncoding", "paddingMask", "edgeBias", "scaledGraph",
    "adjacency", "adjacencyFloat", "closedNeighborhood",
})


def _move_state(state, device, static_cache):
    """Move the supplied flat state dictionary, sharing static tensor copies.

    Cache is local to one rollout or one optimization forward pass.
    Dynamic tensors are not modified in place.
    """
    device = torch.device(device)
    new = dict(state)
    for name, tensor in state.items():
        if not torch.is_tensor(tensor):
            continue
        if name in _STATIC_KEYS:
            key = (id(tensor), device)
            if key not in static_cache:
                # Keep the source alive as well, preventing identity reuse.
                static_cache[key] = (tensor, tensor.to(device))
            new[name] = static_cache[key][1]
        else:
            new[name] = tensor.to(device)
    return new


def optimizeModel(policyNetwork, targetNetwork, optimizer, memory, gamma=1.0,
                  batchSize=32, max_grad_norm=1.0, ddqn : bool = True):
    if len(memory) < batchSize:
        return None
    if policyNetwork.device != targetNetwork.device:
        raise ValueError("Online and target networks must share a device.")

    transitions = memory.sample(batchSize)
    optimizer.zero_grad(set_to_none=True)

    # All caches expire when this optimization call ends.
    tensor_cache, prepared = {}, {}
    online_static, online_next_static, target_static = {}, {}, {}
    chosen_values, targets = [], []

    def prepare(state):
        key = id(state)
        if key not in prepared:
            prepared[key] = _move_state(
                state, policyNetwork.device, tensor_cache
            )
        return prepared[key]

    for transition in transitions:
        state = prepare(transition.state)
        graph_key = id(transition.state["graph"])

        # Differentiable static encoding: once per distinct current graph.
        if graph_key not in online_static:
            online_static[graph_key] = policyNetwork.encode_static(state)

        q = policyNetwork.action_values(
            state, static_h=online_static[graph_key]
        )[transition.action]
        chosen_values.append(q)

        with torch.no_grad():
            target = q.detach().new_tensor(float(transition.reward))

            if transition.next_state is not None:
                next_state = prepare(transition.next_state)
                next_key = id(transition.next_state["graph"])

                # Online network selects the next action. Reuse its encoding
                # when graph storage is shared; no target-path gradients.
                if next_key in online_static:
                    next_h = online_static[next_key].detach()
                else:
                    if next_key not in online_next_static:
                        online_next_static[next_key] = (
                            policyNetwork.encode_static(next_state)
                        )
                    next_h = online_next_static[next_key]

                next_action = policyNetwork.action_values(
                    next_state, static_h=next_h
                ).argmax(-1)

                # Target network evaluates the online network's choice in DDQN mode.
                if next_key not in target_static:
                    target_static[next_key] = targetNetwork.encode_static(
                        next_state
                    ) if ddqn else policyNetwork.encode_static(next_state)
                next_q = targetNetwork.action_values(
                    next_state, static_h=target_static[next_key]
                )[next_action] if ddqn else targetNetwork.action_values(next_state, static_h=target_static[next_key])[next_action]
                target = target + gamma * next_q

            targets.append(target)

    loss = nn.functional.smooth_l1_loss(
        torch.stack(chosen_values), torch.stack(targets)
    )
    if not bool(torch.isfinite(loss)):
        raise FloatingPointError("DDQN loss became nonfinite.")

    loss.backward()
    nn.utils.clip_grad_norm_(policyNetwork.parameters(), max_grad_norm)
    optimizer.step()
    return float(loss.detach())


@torch.no_grad()
def soft_update(policyNetwork, targetNetwork, tau):
    if not 0 < tau <= 1:
        raise ValueError("tau must be in (0,1].")
    for target, online in zip(
        targetNetwork.parameters(), policyNetwork.parameters()
    ):
        target.lerp_(online, tau)

    for target, online in zip(
        targetNetwork.buffers(), policyNetwork.buffers()
    ):
        target.copy_(online)


def training(mode: str, gamma=1.0, epsilon=1.0, tau=0.005, lr=3e-4,
             episodes=10000, k=8, *, n_nodes=(3, 5000), target_size=None,
             num_layers=2, num_heads=4, model_dim=64, max_nodes=5000,
             batch_size=32, capacity=20000, epsilon_min=0.05, seed=0,
             device="cpu", updates_per_episode=1, env=None, verbose=True,
             return_details=False, shaping_weight=0.25, terminal_bonus=0.0,
             replay_device="cpu", max_grad_norm=1.0, ddqn: bool = True):

    seed_everything(seed)
    if env is None:
        env = Environment(
            mode, n_nodes, seed, target_size, k, max_nodes, terminal_bonus,
            shaping_weight=shaping_weight, shaping_gamma=gamma,
        )
    if env.mode != mode:
        raise ValueError("Environment mode differs from training mode.")
    env.k, env.max_nodes, env.shaping_gamma = k, max_nodes, gamma

    policy = GraphTransformer(
        num_layers, num_heads, mode, k, max_nodes, modelDim=model_dim
    ).to(device)
    target = GraphTransformer(**policy.config).to(device)
    target.load_state_dict(policy.state_dict())
    target.requires_grad_(False)


    policy.eval()
    target.eval()

    optimizer = optim.Adam(policy.parameters(), lr=lr, amsgrad=True)
    memory, history = MemoryBuffer(capacity), []
    replay_device = torch.device(replay_device)
    decay_episodes = max(1, episodes // 2)

    for episode in range(episodes):
        exploration = max(
            epsilon_min,
            epsilon - (epsilon - epsilon_min) * episode / decay_episodes,
        )
        state, _ = env.reset()
        state = _move_state(state, policy.device, {})
        env.state = state

        # Share CPU replay copies of static tensors throughout this episode.
        replay_cache = {}
        replay_state = _move_state(state, replay_device, replay_cache)
        rewards, done = [], False

        with torch.no_grad():
            # Parameters are fixed for the whole rollout.
            static_h = policy.encode_static(state)
            while not done:
                action, _, _ = policy.select_action(
                    state, training=True, epsilon=exploration,
                    algorithm="ddqn", static_h=static_h,
                )
                next_state, reward, done, truncated, info = env.step(action)
                if truncated:
                    raise RuntimeError(
                        "This loop assumes complete, non-truncated episodes."
                    )
                replay_next = (
                    None if done else _move_state(
                        next_state, replay_device, replay_cache
                    )
                )
                memory.add(replay_state, action, replay_next, reward)
                rewards.append(reward)
                state, replay_state = next_state, replay_next

        # Do not retain rollout embeddings across optimizer updates.
        del static_h, replay_cache

        losses = []
        loss = optimizeModel(
            policy, target, optimizer, memory,
            gamma=gamma, batchSize=batch_size,
            max_grad_norm=max_grad_norm,
        )
        if loss is not None:
            losses.append(loss)
            soft_update(policy, target, tau)

        metrics = episode_metrics(
            episode + 1, rewards, info, epsilon=exploration,
            loss=sum(losses) / len(losses) if losses else None,
        )
        history.append(metrics)
        algo = "DDQN" if ddqn else "DQN"
        if episode >= 2000 and episode % 100 == 0:
            output = Path("models") / f"{mode.lower()}_{algo}_{max_nodes}_EPISODES_{episode}" / "model.pt"
            output.parent.mkdir(parents=True, exist_ok=True)
            save_checkpoint(output, policy, algo)
            print(f"Saved checkpoint: {output}")
            summary_path = output.parent / "validation_summary.json"
            validate_model(summary_path, model=policy, env=env, count=50)
        elif episode %200 ==0:
            print(metrics)

    policy.eval()
    policy.training_history = history
    if return_details:
        return {
            "model": policy, "history": history, "optimizer": optimizer,
            "target": target, "memory": memory,
        }
    return policy
