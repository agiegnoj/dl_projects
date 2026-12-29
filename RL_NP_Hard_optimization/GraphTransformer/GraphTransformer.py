from __future__ import annotations
import math
import random
import torch
from torch import nn
from .Preprocessing import (make_state, advance_state, state_to_device,
                           is_terminal, DYNAMIC_FEATURE_NAMES)
from .MultiHeadAttention import MultiHeadAttention

class MLP(nn.Module):
    def __init__(self, modelDim):
        super().__init__()
        self.seq = nn.Sequential(nn.Linear(modelDim, 4 * modelDim), nn.GELU(),
                                 nn.Linear(4 * modelDim, modelDim))
    def forward(self, x):
        return self.seq(x)

class EncoderLayer(nn.Module):
    def __init__(self, modelDim, numHeads):
        super().__init__()
        self.selfAttention = MultiHeadAttention(modelDim, numHeads)
        self.mlp = MLP(modelDim)
        self.norm1, self.norm2 = nn.LayerNorm(modelDim), nn.LayerNorm(modelDim)
    def forward(self, H, attentionBias=None, mask=None):
        normalized = self.norm1(H)
        x = H + self.selfAttention(normalized, normalized, normalized, mask, attentionBias)
        return x + self.mlp(self.norm2(x))

class GraphTransformer(nn.Module):
    def __init__(self, numEncLayers: int = 2,numHeads: int = 4,mode: str = "TSP",k: int = 8,maxNodes: int = 5000,
                 outputDim=None,modelDim=None):
        super().__init__()

        if mode not in ("TSP", "MDS", "MaxClique"):
            raise ValueError(
                "mode must be TSP, MDS, MaxClique."
            )

        if min(numEncLayers, numHeads, k, maxNodes) < 1:
            raise ValueError(
                "Layer/head counts, k and maxNodes must be positive."
            )

        feature_dim = 2 * k + 2
        dimension = (
            math.ceil(feature_dim / numHeads) * numHeads
            if modelDim is None
            else modelDim
        )

        if dimension <= 0 or dimension % numHeads:
            raise ValueError("modelDim must be divisible by numHeads.")

        self.mode = mode
        self.k = k
        self.maxNodes = maxNodes
        self.modelDim = dimension
        self.is_critic = outputDim == 1

        self.config = dict(
            numEncLayers=numEncLayers,
            numHeads=numHeads,
            mode=mode,
            k=k,
            maxNodes=maxNodes,
            outputDim=outputDim,
            modelDim=dimension,
        )

        self.dynamic_feature_names = DYNAMIC_FEATURE_NAMES[mode]
        dynamic_dim = len(self.dynamic_feature_names)

        # Expensive encoder: static features only.
        self.nodeProj = nn.Linear(feature_dim, dimension)

        self.biasProj = nn.Sequential(
            nn.Linear(k + 1, dimension),
            nn.GELU(),
            nn.Linear(dimension, numHeads),
        )

        self.encoder = nn.ModuleList([
            EncoderLayer(dimension, numHeads)
            for _ in range(numEncLayers)
        ])

        self.finalNorm = nn.LayerNorm(dimension)

        # Lightweight dynamic decoder: recomputed every action.
        self.dynamicProj = nn.Sequential(
            nn.Linear(dynamic_dim, dimension),
            nn.GELU(),
            nn.Linear(dimension, dimension),
        )
        self.dynamicNorm = nn.LayerNorm(dimension)

        self.pointerKey = nn.Linear(dimension, dimension)
        self.pointerQuery = nn.Linear(4 * dimension, dimension)

        self.valueHead = nn.Sequential(
            nn.Linear(4 * dimension, dimension),
            nn.GELU(),
            nn.Linear(dimension, 1),
        )

    @property
    def device(self):
        return next(self.parameters()).device

    def _prepare_state(self, state):
        if state.get("mode") != self.mode:
            raise ValueError("Model and state mode must agree.")

        return state_to_device(state, self.device)

    def encode_static(self, state):
        """Encode a graph once for a fixed version of model parameters.
        """
        state = self._prepare_state(state)

        nodes = state["nodeEncoding"]
        padding_mask = state["paddingMask"]

        h = self.nodeProj(nodes).unsqueeze(0)

        pair_features = torch.cat(
            (
                state["edgeBias"],
                state["scaledGraph"].unsqueeze(-1),
            ),
            dim=-1,
        )

        attention_bias = (self.biasProj(pair_features).permute(2, 0, 1).unsqueeze(0))

        for layer in self.encoder:
            h = layer(h, attention_bias, padding_mask.unsqueeze(0))

        return (self.finalNorm(h.squeeze(0))  * padding_mask.unsqueeze(-1).to(h.dtype))

    def _encode(self, state, static_h=None):
        """Update dynamic embeddings and decoder context.

        If static_h is supplied, no graph attention is recomputed.
        """
        state = self._prepare_state(state)

        if static_h is None:
            static_h = self.encode_static(state)

        expected_shape = (
            state["nodeEncoding"].shape[0],
            self.modelDim,
        )
        if tuple(static_h.shape) != expected_shape:
            raise ValueError(
                f"static_h must have shape {expected_shape}."
            )
        if static_h.device != self.device:
            raise ValueError("static_h must be on the model device.")

        padding_mask = state["paddingMask"].bool()

        dynamic_h = self.dynamicProj(state["nodeDynamic"])
        h = self.dynamicNorm(static_h + dynamic_h)
        h = h * padding_mask.unsqueeze(-1).to(h.dtype)

        # Stable graph context from static embeddings.
        pooled = (
            static_h.sum(dim=0)
            / padding_mask.sum().clamp_min(1)
        )

        # State-dependent context from remaining candidates.
        candidate_mask = (
            state["candidates"].bool() & padding_mask
        ).to(h.dtype)

        residual = (
            (h * candidate_mask.unsqueeze(-1)).sum(dim=0)
            / candidate_mask.sum().clamp_min(1)
        )

        zero = torch.zeros_like(pooled)

        last_node = int(state["last_node"])
        start_node = int(state["start_node"])

        last = h[last_node] if last_node >= 0 else zero
        start = h[start_node] if start_node >= 0 else zero

        context = torch.cat(
            (pooled, residual, last, start),
            dim=-1,
        )

        return h, context, state

    def _pointer_values(self, h, context, state):
        action_mask = state["actionMask"].bool()

        if not bool(action_mask.any()):
            raise RuntimeError(
                "Terminal states have no available actions."
            )

        query = self.pointerQuery(context)

        projected_query = self.pointerKey.weight.T @ query
        scores = h @ projected_query

        if self.pointerKey.bias is not None:
            scores = scores + torch.dot(self.pointerKey.bias, query)

        values = scores / math.sqrt(self.modelDim)

        return values.masked_fill(
            ~action_mask,
            float("-inf"),
        )

    def action_values(self, state, static_h=None):
        h, context, state = self._encode(state, static_h)
        return self._pointer_values(h, context, state)

    def value(self, state, static_h=None):
        _, context, _ = self._encode(state, static_h)
        return self.valueHead(context).squeeze(-1)


    def select_action(self,state,training=False,epsilon=0.0,algorithm="ppo", *,static_h=None):
        if algorithm not in ("ppo", "ddqn", "dqn", "reinforce"):
            raise ValueError("Unknown algorithm.")
        if not 0 <= epsilon <= 1:
            raise ValueError("epsilon must be within [0, 1].")

        logits = self.action_values(state, static_h)
        dist = torch.distributions.Categorical(logits=logits)

        if ( training and (algorithm == "ddqn" or algorithm == "dqn") and random.random() < epsilon ):
            valid = (  torch.nonzero(torch.isfinite(logits)).flatten() .tolist())
            action = torch.tensor(
                random.choice(valid),
                dtype=torch.long,
                device=self.device,
            )
        elif training and algorithm in ["ppo", "reinforce"]:
            action = dist.sample()
        else:
            action = logits.argmax(dim=-1)

        return int(action.item()), dist.log_prob(action), logits

    @torch.inference_mode()
    def beam_search(self, env, beam_width: int = 6):
        """
        Rank same-depth prefixes by cumulative masked log-softmax scores and
        completed paths by their true objective.
        """
        if type(beam_width) is not int or beam_width < 1:
            raise ValueError("beam_width must be a positive integer.")
        if env.state is None or env.state["cursor"] != 0:
            raise ValueError("Call env.reset(...) before beam_search.")
        if self.training:
            raise RuntimeError("Call model.eval() before beam_search.")

        initial = self._prepare_state(env.state)
        static_h = self.encode_static(initial)

        # Use argmax explicitly so width 1 matches select_action's tie handling.
        state, greedy = initial, []
        while not is_terminal(state):
            action = int(self.action_values(state, static_h).argmax().item())
            greedy.append(action)
            state = advance_state(state, action, self.mode)

        def evaluate(path):
            result = env.evaluate_solution(path)
            if not result.feasible or result.objective_value is None:
                raise RuntimeError(f"Invalid terminal solution: {result.certificate}")
            return result

        best = evaluate(greedy)
        if beam_width == 1 or is_terminal(initial):
            return best

        direction = -1 if self.mode == "MaxClique" else 1
        # Each entry holds (cumulative score, action path, independent state).
        active = [(0.0, (), initial)]
        while active:
            proposals = []
            for score, path, state in active:
                values = self.action_values(state, static_h)

                k = min(beam_width, int(state["actionMask"].sum().item()))
                log_probs = torch.log_softmax(values.float(), dim=-1)
                scores, actions = log_probs.topk(k)
                proposals.extend(
                    (score + delta, path, state, action)
                    for delta, action in zip(scores.tolist(), actions.tolist())
                )

            proposals.sort(key=lambda item: item[0], reverse=True)
            active = []
            for score, path, state, action in proposals[:beam_width]:
                child = advance_state(state, action, self.mode)
                path = (*path, action)
                if is_terminal(child):
                    result = evaluate(path)
                    if direction * result.objective_value < direction * best.objective_value:
                        best = result
                else:
                    active.append((score, path, child))
        return best