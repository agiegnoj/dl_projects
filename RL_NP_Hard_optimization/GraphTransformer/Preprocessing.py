from __future__ import annotations
import torch
import numpy as np

from scipy.linalg import eigh as scipy_eigh
from scipy.sparse import csr_matrix, diags
from scipy.sparse.linalg import eigsh


MODES = ("TSP", "MDS", "MaxClique")

def validate_graph(A: torch.Tensor) -> torch.Tensor:
    A = torch.as_tensor(A, dtype=torch.float32).detach()
    if A.ndim != 2 or A.shape[0] != A.shape[1] or A.shape[0] == 0:
        raise ValueError("A graph must be a nonempty square adjacency matrix.")
    if not torch.isfinite(A).all() or (A < 0).any():
        raise ValueError("Edge weights must be finite and nonnegative; zero means absent.")
    if not torch.equal(A > 0, A.T > 0):
        raise ValueError("Edge presence must be symmetric (undirected).")
    if not torch.allclose(A, A.T, atol=1e-6, rtol=1e-6):
        raise ValueError("The adjacency matrix must be symmetric (undirected).")
    if not torch.allclose(A.diag(), torch.zeros_like(A.diag())):
        raise ValueError("Self-loops are not supported.")
    return A

def degreeMatrix(A: torch.Tensor):
    return torch.diag(A.sum(1))

def normalizedAdjacencyMatrix(A: torch.Tensor, D: torch.Tensor):
    """Row-stochastic random-walk matrix; isolated rows stay zero."""
    degree = D.diag()
    return A / degree.clamp_min(1e-12).unsqueeze(1)

def laplacianTopKEigenvectors(Anorm: torch.Tensor, k: int):
    """Return the k smallest-eigenvalue Laplacian vectors using SciPy/ARPACK.

    For k < n, ``scipy.sparse.linalg.eigsh`` uses the implicitly restarted
    Lanczos method on a CSR Laplacian, avoiding a full dense eigendecomposition.
    If all n eigenvectors are requested, a dense SciPy solve is necessary because
    Lanczos cannot provide the complete basis more cheaply.
    """
    if k < 1:
        raise ValueError("k must be positive.")
    if Anorm.ndim != 2 or Anorm.shape[0] != Anorm.shape[1] or Anorm.shape[0] == 0:
        raise ValueError("Anorm must be a nonempty square matrix.")
    if not torch.allclose(Anorm, Anorm.T, atol=1e-6, rtol=1e-6):
        raise ValueError("Use symmetric normalization for Laplacian eigenvectors.")

    n = Anorm.shape[0]
    count = min(n, k)
    # ARPACK operates on CPU; use float64 for stable Ritz values, then return
    # features on the original device/dtype used by the graph model.
    dense = Anorm.detach().to(device="cpu", dtype=torch.float64).numpy()
    active = (np.abs(dense).sum(axis=1) > 0).astype(np.float64)
    laplacian = diags(active, format="csr") - csr_matrix(dense)
    laplacian.eliminate_zeros()

    if count == n:
        # Small-graph edge case (k >= n): a full basis is explicitly requested.
        vectors = scipy_eigh(laplacian.toarray(), subset_by_index=(0, n - 1),
                             driver="evr", check_finite=False)[1]
    else:
        # Deterministic start vector avoids ARPACK's random initial state.
        v0 = np.linspace(1.0, 2.0, n, dtype=np.float64)
        values, vectors = eigsh(
            laplacian,
            k=count,
            sigma=-1e-5,
            which="LM",
            ncv=min(n - 1, max(4 * count + 1, 30)),
            tol=1e-6,
            maxiter=max(1000, 20 * n),
        )

        vectors = vectors[:, np.argsort(values)[:count]]

    vectors = torch.as_tensor(vectors, device=Anorm.device, dtype=Anorm.dtype)
    # Fix arbitrary eigenvector signs. Repeated eigenspaces remain basis-dependent.
    pivots = vectors.abs().argmax(0)
    signs = vectors[pivots, torch.arange(vectors.shape[1], device=vectors.device)].sign()
    vectors = vectors * torch.where(signs == 0, torch.ones_like(signs), signs)
    return torch.nn.functional.pad(vectors, (0, max(0, k - count)))

def randomWalkProbabilities(Anorm: torch.Tensor, k: int):
    """Pair features I,P,...,P^(k-1); node return features diag(P),...,diag(P^k)."""
    if k < 1:
        raise ValueError("k must be positive.")
    power = torch.eye(Anorm.shape[0], device=Anorm.device, dtype=Anorm.dtype)
    pairs, returns = [], []
    for _ in range(k):
        pairs.append(power)
        power = power @ Anorm
        returns.append(power.diag())
    return torch.stack(pairs, -1), torch.stack(returns, -1)

def nodeStats(A: torch.Tensor):
    degree = (A > 0).sum(1).to(A.dtype)
    mean_weight = A.sum(1) / degree.clamp_min(1)
    return torch.stack((degree / max(1, A.shape[0] - 1), mean_weight), -1)

@torch.no_grad()
def preprocessGraph(A: torch.Tensor, max_nodes: int, target_k: int,
                    pad_to: int | None = None):
    """Return [N,2*k+2], [N,N,k], [N] (True means a real node).

    max_nodes is a safety limit, NOT an allocation size. Padding is opt-in.
    Spectral features use symmetric normalization, walks use row normalization.
    """
    A = validate_graph(A)
    n = A.shape[0]
    if n > max_nodes or target_k < 1:
        raise ValueError("Graph exceeds max_nodes or target_k is nonpositive.")
    scaled = A / A.max().clamp_min(1e-12)
    D = degreeMatrix(scaled)
    walk = normalizedAdjacencyMatrix(scaled, D)
    inv = torch.where(D.diag() > 0, D.diag().clamp_min(1e-12).rsqrt(), 0.0)
    symmetric = inv[:, None] * scaled * inv[None, :]
    eigen = laplacianTopKEigenvectors(symmetric, target_k)
    pairs, returns = randomWalkProbabilities(walk, target_k)
    nodes = torch.cat((eigen, returns, nodeStats(scaled)), -1)
    size = n if pad_to is None else pad_to
    if size < n or size > max_nodes:
        raise ValueError("pad_to must be between graph size and max_nodes.")
    if size > n:
        nodes = torch.nn.functional.pad(nodes, (0, 0, 0, size - n))
        pairs = torch.nn.functional.pad(pairs, (0, 0, 0, size - n, 0, size - n))
    mask = torch.arange(size, device=A.device) < n
    return nodes, pairs, mask

COMMON_DYNAMIC_FEATURES = ("selected", "admissible", "last", "start", "step_fraction")
DYNAMIC_FEATURE_NAMES = {
    "MDS": COMMON_DYNAMIC_FEATURES + (
        "uncovered", "coverage_count", "new_coverage_gain", "available_dominators",
        "forced_dominator", "uncovered_fraction"),
    "MaxClique": COMMON_DYNAMIC_FEATURES + (
        "selected_conflicts", "candidate_degree", "clique_fraction", "candidate_fraction"),
    "TSP": COMMON_DYNAMIC_FEATURES + (
        "cost_from_last", "cost_to_start", "cheapest_remaining_edge",
        "mean_remaining_edge", "remaining_fraction"),
}


def is_terminal(state):
    """Termination depends on the residual problem, not on visiting n indices."""
    return bool(state["terminated"])


@torch.no_grad()
def _refresh_residual(state, mode):
    """Rebuild dynamic descriptors; never modify an earlier state's tensors."""
    new = dict(state)
    A, selected = state["graph"], state["selected"]
    adjacency = state["adjacency"]
    n, dtype, device = len(selected), A.dtype, A.device
    ids = torch.arange(n, device=device)
    remaining = ~selected
    count = int(selected.sum().item())
    extra = []
    if mode == "MDS":
        closed = state["closedNeighborhood"]
        coverage_count = closed @ selected.to(dtype)
        covered = coverage_count > 0
        uncovered = ~covered
        gain = closed @ uncovered.to(dtype)
        candidates = remaining & (gain > 0)
        # Only positive-gain, unselected vertices can still dominate an uncovered node.
        available = closed @ candidates.to(dtype)
        sole_needed = uncovered & (available == 1)
        forced = (closed @ sole_needed.to(dtype) > 0) & candidates
        new.update(coverage_count=coverage_count, covered=covered,
                   uncovered=uncovered, coverage_gain=gain,
                   available_dominators=available, forced_dominator=forced)
        extra = [uncovered.to(dtype), coverage_count / n, gain / n,
                 available / n, forced.to(dtype),
                 torch.full_like(gain, float(uncovered.sum()) / n)]
        terminated = bool(covered.all())
    elif mode == "MaxClique":
        selected_neighbors = adjacency.to(dtype) @ selected.to(dtype)
        # Ignore self-conflict for vertices already in the clique.
        conflicts = (count - selected_neighbors - selected.to(dtype)).clamp_min(0)
        candidates = remaining & (conflicts == 0)
        candidate_degree = adjacency.to(dtype) @ candidates.to(dtype)
        new.update(conflicts=conflicts, candidate_degree=candidate_degree)
        extra = [conflicts / max(1, count), candidate_degree / n,
                 torch.full_like(candidate_degree, count / n),
                 torch.full_like(candidate_degree, float(candidates.sum()) / n)]
        terminated = not bool(candidates.any())
    else:
        candidates = remaining
        scaled = state["scaledGraph"]
        from_last = scaled[state["last_node"]] if state["last_node"] >= 0 else torch.zeros(n, device=device, dtype=dtype)
        to_start = scaled[:, state["start_node"]] if state["start_node"] >= 0 else torch.zeros_like(from_last)
        other_remaining = remaining[None, :] & adjacency
        cheapest = scaled.masked_fill(~other_remaining, float("inf")).amin(1)
        cheapest = torch.where(torch.isfinite(cheapest), cheapest, 0.0)
        mean = (scaled * other_remaining).sum(1) / other_remaining.sum(1).clamp_min(1)
        extra = [from_last, to_start, cheapest, mean,
                 torch.full_like(mean, float(remaining.sum()) / n)]
        terminated = not bool(remaining.any())
    if terminated:
        candidates = torch.zeros_like(remaining)
    common = [selected.to(dtype), candidates.to(dtype),
              (ids == state["last_node"]).to(dtype),
              (ids == state["start_node"]).to(dtype),
              torch.full((n,), state["cursor"] / n, dtype=dtype, device=device)]
    new.update(candidates=candidates, actionMask=candidates.clone(),
               nodeDynamic=torch.stack(common + extra, -1), terminated=terminated)
    return new


def make_state(graph, mode, k=8, max_nodes=5000):
    """All modes use node IDs 0..n-1 as actions, with no binary/STOP action.

    MDS stops at full closed-neighborhood coverage. MaxClique stops at candidate
    exhaustion. TSP requires a complete graph (n >= 3); sparse Hamiltonian-tour
    construction cannot be guaranteed by a visited-node mask alone.
    """
    if mode not in MODES:
        raise ValueError(f"Unknown problem mode: {mode}")
    graph = validate_graph(graph)
    n = graph.shape[0]
    adjacency = graph > 0
    if mode == "TSP" and (n < 3 or not bool((adjacency | torch.eye(n, dtype=torch.bool, device=graph.device)).all())):
        raise ValueError("TSP node-pointer construction requires a complete graph with at least 3 nodes; zero off-diagonal weights mean absent edges.")
    nodes, pairs, mask = preprocessGraph(graph, max_nodes, k)
    state = {"mode": mode, "graph": graph, "adjacency": adjacency,
             "scaledGraph": graph / graph.max().clamp_min(1e-12),
             "nodeEncoding": nodes, "edgeBias": pairs, "paddingMask": mask,
             "selected": torch.zeros(n, dtype=torch.bool, device=graph.device),
             "cursor": 0, "last_node": -1, "start_node": -1}
    if mode == "MDS":
        # Float closed-neighborhood incidence is static and shared across steps.
        state["closedNeighborhood"] = (adjacency | torch.eye(n, dtype=torch.bool, device=graph.device)).to(graph.dtype)
    return _refresh_residual(state, mode)


def advance_state(state, action: int, mode: str):
    """Select a valid node; static tensors share storage, dynamic tensors do not."""
    from numbers import Integral
    if mode not in MODES or state["mode"] != mode:
        raise ValueError("State and requested mode must agree.")
    if is_terminal(state):
        raise RuntimeError("Cannot advance a terminal state.")
    if torch.is_tensor(action) and action.numel() == 1:
        action = action.item()
    if not isinstance(action, Integral) or isinstance(action, bool):
        raise ValueError("Action must be an integer node ID.")
    action = int(action)
    if action < 0 or action >= len(state["actionMask"]) or not bool(state["actionMask"][action]):
        raise ValueError("Invalid or masked node action.")
    new = dict(state)
    new["selected"] = state["selected"].clone()
    new["selected"][action] = True
    new["cursor"] = state["cursor"] + 1  # Number of selections, not an index-order cursor.
    new["last_node"] = action
    if state["cursor"] == 0:
        new["start_node"] = action
    return _refresh_residual(new, mode)


def residual_potential(state, mode):
    """Bounded potential with exactly zero at all terminal states.

    MDS: negative uncovered fraction -> positive feedback for coverage gains.
    MaxClique: candidate fraction -> feedback for retaining future extensions.
    TSP already receives edge-cost feedback; no additional shaping is applied.
    """
    if is_terminal(state):
        return 0.0
    n = state["graph"].shape[0]
    if mode == "MDS":
        return -float(state["uncovered"].sum()) / n
    if mode == "MaxClique":
        return float(state["candidates"].sum()) / n
    return 0.0


def state_to_device(state, device):
    return {key: value.to(device) if torch.is_tensor(value) else value
            for key, value in state.items()}
