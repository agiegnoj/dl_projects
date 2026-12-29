from __future__ import annotations
from dataclasses import dataclass
from itertools import combinations
from numbers import Integral
import math
import random
import torch
from GraphTransformer.Preprocessing import (MODES, validate_graph, make_state, advance_state,
                           is_terminal, residual_potential)

@dataclass
class GraphInstance:
    graph: torch.Tensor
    mode: str
    optimal_indices: list[int]
    optimal_value: float | None
    optimal_certificate: dict

    @property
    def size(self):
        return len(self.optimal_indices)

    @property
    def cost(self):
        return self.optimal_value

@dataclass
class SolutionResult:
    indices: list[int]
    structure: list
    objective_value: float | None
    immediate_rewards: list[float]
    final_reward: float
    training_rewards: list[float]
    certificate: dict

    @property
    def feasible(self):
        return self.certificate["feasible"]

    @property
    def size(self):
        return len(self.indices)

    @property
    def cost(self):
        return self.objective_value

class Environment:
    """Feasibility-preserving node-pointer construction.

    All actions are node IDs. MDS ends at full coverage; MaxClique ends when
    no compatible candidate remains; TSP ends after n nodes on a complete graph.
    Training reward = normalized objective utility + potential-based shaping;
    the terminal reward is reduced by the relative optimality gap when known.
    """
    def __init__(self, mode: str, n_nodes: int | tuple[int, int],
                 seed: int | None = None, target_size: int | None = None,
                 k: int = 8, max_nodes: int = 200, terminal_bonus: float = 0.0,
                 *, shaping_weight: float = 0.25, shaping_gamma: float = 1.0,
                 infeasible_penalty: float = 1.0,
                 optimality_gap_weight: float = 1.0):
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}.")
        bounds = (n_nodes, n_nodes) if isinstance(n_nodes, Integral) else tuple(n_nodes)
        if len(bounds) != 2 or not all(isinstance(v, Integral) for v in bounds):
            raise ValueError("n_nodes must be an integer or inclusive (min,max) pair.")
        if not 3 <= bounds[0] <= bounds[1] <= max_nodes:
            raise ValueError("Generated graphs require 3 <= min_nodes <= max_nodes <= model limit.")
        if k < 1 or not math.isfinite(terminal_bonus) or terminal_bonus < 0:
            raise ValueError("k must be positive and terminal_bonus finite and nonnegative.")
        if not math.isfinite(shaping_weight) or shaping_weight < 0 or not 0 <= shaping_gamma <= 1:
            raise ValueError("shaping_weight must be finite/nonnegative and shaping_gamma in [0,1].")
        if not math.isfinite(infeasible_penalty) or infeasible_penalty <= 0:
            raise ValueError("infeasible_penalty must be finite and positive.")
        if not math.isfinite(optimality_gap_weight) or optimality_gap_weight < 0:
            raise ValueError("optimality_gap_weight must be finite and nonnegative.")
        if target_size is not None:
            limit = bounds[0] // 2 if mode == "MDS" else bounds[0]
            if mode == "TSP" or not isinstance(target_size, Integral) or not 1 <= target_size <= limit:
                raise ValueError("target_size must be valid for every generated graph (not used for TSP).")
        self.mode, self.bounds, self.target_size = mode, bounds, target_size
        self.rng = random.Random(seed)
        self.seed, self.k, self.max_nodes = seed, k, max_nodes
        self.terminal_bonus = float(terminal_bonus)
        self.shaping_weight, self.shaping_gamma = float(shaping_weight), float(shaping_gamma)
        self.infeasible_penalty = float(infeasible_penalty)
        self.optimality_gap_weight = float(optimality_gap_weight)
        self._training_rewards, self._objective_rewards, self._shaping_rewards = [], [], []
        self.instance = None
        self.state = None
        self.indices = []

    def make_graph(self, n_nodes: int | None = None, Training=True) -> GraphInstance:
        n = self.rng.randint(self.bounds[0]//2 if Training else self.bounds[0], self.bounds[1]//2 if Training else self.bounds[1]) if n_nodes is None else n_nodes

        if  not 3 <= n <= self.max_nodes:
            raise ValueError("n_nodes must be between 3 and max_nodes.")
        A = torch.zeros(n, n, dtype=torch.float32)
        labels = list(range(n))
        self.rng.shuffle(labels)
        # Local RNG preserves reproducibility without changing global torch RNG.
        generator = torch.Generator().manual_seed(self.rng.getrandbits(63))
        if self.mode == "TSP":
            base = self.rng.randint(1, 10)
            # Row blocks bound temporary allocation; avoid millions of scalar writes.
            for start in range(0, n, 256):
                stop = min(n, start + 256)
                block = torch.randint(base + 1, 4 * base + 11, (stop - start, n),
                                      generator=generator).to(torch.float32)
                upper = torch.arange(n)[None, :] > torch.arange(start, stop)[:, None]
                A[start:stop] = block * upper
            A += A.T.clone()
            for i in range(n):
                a, b = labels[i], labels[(i + 1) % n]
                A[a, b] = A[b, a] = base
            optimum, value = labels, float(n * base)
            witness = {"kind": "minimum_edge_lower_bound", "minimum_edge": base,
                       "lower_bound": value,
                       "proof": "Every Hamiltonian cycle has n edges, each at least the planted weight."}
        elif self.mode == "MDS":
            m = self.target_size or self.rng.randint(1, n // 2)
            if m > n // 2:
                raise ValueError("MDS target_size needs at least two vertices per star.")
            sizes = [2] * m
            for _ in range(n - 2 * m):
                sizes[self.rng.randrange(m)] += 1
            groups, offset = [], 0
            for size in sizes:
                groups.append(labels[offset:offset + size])
                offset += size
            optimum = [group[0] for group in groups]
            for group in groups:
                for leaf in group[1:]:
                    A[group[0], leaf] = A[leaf, group[0]] = 1
            centres = torch.tensor(optimum, dtype=torch.long)
            for start in range(0, m, 256):
                stop = min(m, start + 256)
                edges = torch.rand((stop - start, m), generator=generator) < 0.5
                upper = torch.arange(m)[None, :] > torch.arange(start, stop)[:, None]
                rows, cols = (edges & upper).nonzero(as_tuple=True)
                a, b = centres[rows + start], centres[cols]
                A[a, b] = A[b, a] = 1
            value = float(m)
            witness = {"kind": "disjoint_private_leaf_neighborhoods", "lower_bound": m,
                       "private_leaves": [group[1] for group in groups],
                       "closed_neighborhoods": [[group[0], group[1]] for group in groups],
                       "proof": "Each private leaf requires a distinct choice from its disjoint closed neighborhood."}
        else:
            r = self.target_size or self.rng.randint(2, n)
            if r > n:
                raise ValueError("MaxClique target_size cannot exceed graph size.")
            parts = [[labels[i]] for i in range(r)]
            for node in labels[r:]:
                parts[self.rng.randrange(r)].append(node)
            membership = torch.empty(n, dtype=torch.long)
            for part_id, part in enumerate(parts):
                membership[part] = part_id
            for start in range(0, n, 256):
                stop = min(n, start + 256)
                A[start:stop] = (membership[start:stop, None] != membership[None, :]).float()
            optimum, value = [part[0] for part in parts], float(r)
            witness = {"kind": "independent_partition_upper_bound", "upper_bound": r,
                       "parts": parts,
                       "proof": "A clique contains at most one vertex from each independent part."}
        self.instance = GraphInstance(A, self.mode, optimum.copy(), value, witness)
        self.state, self.indices = None, []
        return self.instance



    def set_graph(self, graph, optimal_indices=None, optimal_value=None):
        """Load an external graph. Supplied reference optimum is trusted, not proved.
        """
        graph = validate_graph(graph).cpu().clone()
        if graph.shape[0] > self.max_nodes:
            raise ValueError("Graph exceeds max_nodes.")
        if optimal_value is not None and (not math.isfinite(optimal_value) or optimal_value < 0):
            raise ValueError("optimal_value must be finite and nonnegative.")
        reference_indices = list(optimal_indices) if optimal_indices is not None else []
        self.instance = GraphInstance(graph, self.mode, reference_indices, optimal_value,
                                      {"kind": "external_reference", "proved": False})
        self.state, self.indices = None, []
        return self.instance

    def reset(self, seed=None, instance: GraphInstance | None = None, Training=True):
        if seed is not None:
            self.rng.seed(seed)
        if instance is None:
            self.make_graph(Training=Training)
        else:
            if instance.mode != self.mode:
                raise ValueError("Instance mode differs from environment mode.")
            self.set_graph(instance.graph, instance.optimal_indices, instance.optimal_value)
            self.instance.optimal_certificate = instance.optimal_certificate
        self.state = make_state(self.instance.graph, self.mode, self.k, self.max_nodes)
        self.indices = []
        self._training_rewards, self._objective_rewards, self._shaping_rewards = [], [], []
        return self.state, {"optimal_value": self.instance.optimal_value,
                            "optimal_indices": self.instance.optimal_indices.copy()}

    @property
    def reward_scale(self):
        if self.instance is None:
            raise RuntimeError("Generate or load a graph first.")
        n = self.instance.graph.shape[0]
        return max(1.0, n * float(self.instance.graph.max())) if self.mode == "TSP" else float(n)

    def to_training_reward(self, immediate_reward):
        # TSP is already a utility. Set-size signs describe costs, so invert them.
        sign = 1 if self.mode == "TSP" else -1
        return sign * float(immediate_reward) / self.reward_scale

    def _calculate_optimality_gaps(self, objective_value):
        """Return (absolute, relative) gaps, or (None, None) without a reference.

        TSP and MDS are minimization objectives; MaxClique is maximization.
        The relative gap is normalized by the reference value's magnitude, with
        an absolute-gap fallback when that reference is zero.
        """
        optimal_value = self.instance.optimal_value
        if objective_value is None or optimal_value is None:
            return None, None
        objective_value, optimal_value = float(objective_value), float(optimal_value)
        if self.mode in ("TSP", "MDS"):
            absolute_gap = max(0.0, objective_value - optimal_value)
        else:
            absolute_gap = max(0.0, optimal_value - objective_value)
        relative_gap = absolute_gap / abs(optimal_value) if optimal_value != 0 else absolute_gap
        return absolute_gap, relative_gap

    def evaluate_solution(self, predicted_indices) -> SolutionResult:
        """Verify any set/tour independently of the constructor.

        training_rewards here contain unshaped objective utilities + terminal
        reward. The result returned by step() instead contains the actual online
        shaped trajectory rewards; arbitrary sets need not be legal trajectories.
        """
        if self.instance is None:
            raise RuntimeError("Generate or load a graph first.")
        if torch.is_tensor(predicted_indices):
            predicted_indices = predicted_indices.detach().cpu().tolist()
        raw_indices = list(predicted_indices)
        A, n = self.instance.graph, self.instance.graph.shape[0]
        violations = []
        if any(not isinstance(i, Integral) or isinstance(i, bool) for i in raw_indices):
            violations.append("Indices must be integers (not floats or booleans).")
        indices = [int(i) for i in raw_indices if isinstance(i, Integral) and not isinstance(i, bool)]

        if self.mode == "TSP" and len(indices) == n + 1 and indices[0] == indices[-1]:
            indices = indices[:-1]
        if any(i < 0 or i >= n for i in indices):
            violations.append("Indices out of range.")
        if len(set(indices)) != len(indices):
            violations.append("Duplicate indices.")
        well_formed = not violations
        valid_indices = sorted(set(i for i in indices if 0 <= i < n))
        details, structure, objective = {}, [], None
        if self.mode == "TSP":
            if len(indices) != n or len(valid_indices) != n:
                violations.append("A TSP tour must visit every vertex exactly once.")
            complete = well_formed and len(indices) == n
            structure = [(indices[i], indices[(i + 1) % n]) for i in range(n)] if complete and n > 1 else []
            missing = [(a, b) for a, b in structure if A[a, b] <= 0]
            details["missing_edges"] = missing
            if missing:
                violations.append("Tour uses nonexistent edges.")
            if complete and not missing:
                objective = float(sum(float(A[a, b]) for a, b in structure))
            immediate = []
            for i, node in enumerate(indices):
                reward = 0.0
                if i > 0:
                    prev = indices[i - 1]
                    weight = float(A[prev, node]) if 0 <= prev < n and 0 <= node < n else 0
                    reward = -weight if weight > 0 else -self.reward_scale
                if complete and i == n - 1 and n > 1:
                    weight = float(A[node, indices[0]])
                    reward += -weight if weight > 0 else -self.reward_scale
                immediate.append(reward)
        elif self.mode == "MDS":
            covered = set(valid_indices)
            for node in valid_indices:
                covered.update(torch.nonzero(A[node] > 0).flatten().tolist())
            uncovered = sorted(set(range(n)) - covered)
            details.update(covered_vertices=sorted(covered), uncovered_vertices=uncovered)
            if uncovered:
                violations.append("Selected set does not dominate every vertex.")
            structure, immediate = valid_indices, [1.0] * len(indices)
            objective = float(len(indices)) if well_formed else None
        else:
            missing = [(a, b) for a, b in combinations(valid_indices, 2) if A[a, b] <= 0]
            details["missing_edges"] = missing
            if missing:
                violations.append("Selected vertices are not pairwise adjacent.")
            structure = list(combinations(valid_indices, 2))
            immediate = [-1.0] * len(indices)
            objective = float(len(indices)) if well_formed else None
        feasible = not violations
        # Feasibility is checked independently; a supplied reference optimum is
        # used only to calculate a terminal optimality-gap penalty.
        absolute_gap, relative_gap = (self._calculate_optimality_gaps(objective)
                                      if feasible else (None, None))
        gap_penalty = (self.optimality_gap_weight * relative_gap
                       if relative_gap is not None else 0.0)
        certificate = {"mode": self.mode, "indices": indices, "feasible": feasible,
                       "objective_value": objective, "violations": violations,
                       "details": details, "reference_optimal_value": self.instance.optimal_value,
                       "absolute_optimality_gap": absolute_gap,
                       "optimality_gap": relative_gap,
                       "optimality_gap_penalty": gap_penalty}
        final_reward = (self.terminal_bonus - gap_penalty
                        if feasible else -self.infeasible_penalty)
        utilities = [self.to_training_reward(r) for r in immediate]
        if utilities:
            utilities[-1] += final_reward
        else:
            utilities = [final_reward]
        return SolutionResult(indices, structure, objective, immediate, final_reward, utilities, certificate)


    def computeRewardsPerStep(self, predicted_indices):
        return self.evaluate_solution(predicted_indices).immediate_rewards

    def computeRewards(self, predicted_indices):
        return self.computeRewardsPerStep(predicted_indices)

    def step(self, action):
        if self.state is None:
            raise RuntimeError("Call reset before step.")
        if torch.is_tensor(action) and action.numel() == 1:
            action = action.item()
        if not isinstance(action, Integral) or isinstance(action, bool):
            raise ValueError("Action must be an integer node ID.")
        action = int(action)
        old = self.state
        new = advance_state(old, action, self.mode)
        self.indices.append(action)
        n = self.instance.graph.shape[0]
        if self.mode == "TSP":
            raw = -float(self.instance.graph[old["last_node"], action]) if old["last_node"] >= 0 else 0.0
            if is_terminal(new):
                raw -= float(self.instance.graph[action, new["start_node"]])
        else:
            raw = 1.0 if self.mode == "MDS" else -1.0
        terminated = is_terminal(new)
        objective_reward = self.to_training_reward(raw)
        shaping_reward = self.shaping_weight * (
            self.shaping_gamma * residual_potential(new, self.mode)
            - residual_potential(old, self.mode))
        reward = objective_reward + shaping_reward
        info = {"immediate_reward": raw, "objective_reward": objective_reward,
                "shaping_reward": shaping_reward, "final_reward": 0.0,
                "selected_count": len(self.indices),
                "candidate_count": int(new["candidates"].sum())}
        if self.mode == "MDS":
            info.update(newly_covered=int(old["uncovered"].sum() - new["uncovered"].sum()),
                        uncovered_count=int(new["uncovered"].sum()))
        result = None
        if terminated:
            result = self.evaluate_solution(self.indices)
            if not result.feasible:
                raise RuntimeError(f"Feasibility invariant violated: {result.certificate['violations']}")
            reward += result.final_reward
        self._objective_rewards.append(objective_reward)
        self._shaping_rewards.append(shaping_reward)
        self._training_rewards.append(reward)
        if result is not None:
            result.training_rewards = self._training_rewards.copy()
            info.update(final_reward=result.final_reward,
                        optimality_gap=result.certificate["optimality_gap"],
                        absolute_optimality_gap=result.certificate["absolute_optimality_gap"],
                        optimality_gap_penalty=result.certificate["optimality_gap_penalty"],
                        certificate=result.certificate, result=result,
                        optimal_value=self.instance.optimal_value,
                        objective_return=sum(self._objective_rewards),
                        shaping_return=sum(self._shaping_rewards),
                        construction_steps=len(self.indices))
        self.state = new
        return new, reward, terminated, False, info
