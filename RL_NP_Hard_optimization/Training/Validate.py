from __future__ import annotations

import json
import math
import statistics
import time
from pathlib import Path

import torch

from Training.Utils import  reference_is_optimal
from .SolutionImprovement import improveSolution
from Training.Environment import Environment, GraphInstance


MIN_NODES = 200
MAX_NODES = 500


def _sync_for_timing(device):
    """Wait for queued CUDA work so wall-clock validation timings are accurate."""
    if device is not None and torch.device(device).type == "cuda":
        torch.cuda.synchronize(torch.device(device))


def _reference_gaps(objective_value, mode, reference):
    difference = objective_value - reference
    gap = -difference if mode == "MaxClique" else difference
    relative_gap = gap / max(abs(reference), 1e-12)
    if relative_gap < -1e-5:
        raise AssertionError("Solution beats the claimed reference optimum.")
    return max(0.0, gap), max(0.0, relative_gap)


def _describe(values):
    values = [float(value) for value in values if value is not None]
    return {
        "count": len(values),
        "mean": statistics.mean(values) if values else None,
        "median": statistics.median(values) if values else None,
        "sample_stddev": statistics.stdev(values) if len(values) > 1 else None,
        "min": min(values, default=None),
        "max": max(values, default=None),
    }


def _summarize(records):
    episodes = len(records)
    feasible = [r for r in records if r["feasible"]]
    with_reference = [r for r in records if r["optimal_value"] is not None]
    feasible_with_reference = [r for r in with_reference if r["feasible"]]

    optimal_count = sum(bool(r["optimal"]) for r in feasible_with_reference)
    improved_reference_matches = sum(
        bool(r["improved_is_optimal"]) for r in with_reference
    )

    gap_reductions = [
        r["optimality_gap"] - r["optimality_gap_after_improvement"]
        for r in feasible_with_reference
        if r["optimality_gap_after_improvement"] is not None
    ]

    return {
        "testGraphs": episodes,
        "feasible_count": len(feasible),
        "feasibility_rate": len(feasible) / episodes if episodes else None,
        "feasible_with_reference_count": len(feasible_with_reference),
        "optimal_count": optimal_count,
        "optimal_rate_among_feasible_with_reference": (
            optimal_count / len(feasible_with_reference)
            if feasible_with_reference
            else None
        ),
        "episodes_with_reference": len(with_reference),
        "improved_reference_match_count": improved_reference_matches,
        "improved_reference_match_rate": (
            improved_reference_matches / len(with_reference)
            if with_reference
            else None
        ),
        "graph_size": _describe(r["n_nodes"] for r in records),
        "solving_time_seconds": _describe(r["solving_time_seconds"] for r in records),
        "improvement_time_seconds": _describe(r["improvement_time"] for r in records),
        "objective_value_feasible": _describe(r["objective_value"] for r in feasible),
        "optimality_gap": _describe(r["optimality_gap"] for r in records),
        "relative_gap": _describe(r["relative_gap"] for r in records),
        "optimality_gap_after_improvement": _describe(
            r["optimality_gap_after_improvement"] for r in records
        ),
        "relative_gap_after_improvement": _describe(
            r["relative_gap_after_improvement"] for r in records
        ),
    }


@torch.no_grad()
def validate_model(summary_path, model, env, count=50, device=None):

    model.eval()
    env.k, env.max_nodes = model.k, model.maxNodes
    _sync_for_timing(device)
    validationGraphs = load_or_generate_test_graphs(env=env, count=count)

    records = []
    for g, instance in enumerate(validationGraphs):
        _sync_for_timing(device)

        state, _ = env.reset(Training=False, instance=instance)
        graph = env.instance.graph
        reference = env.instance.optimal_value

        episode_started = time.perf_counter()

        result = model.beam_search(env, 6)
        indices = result.certificate["indices"]
        cost = result.objective_value
        rewards = result.immediate_rewards
        rewards.append(result.final_reward)

        _sync_for_timing(device)
        solving_time = time.perf_counter() - episode_started

        comparable = result.feasible and reference is not None
        model_gap, model_relative_gap = (
            _reference_gaps(cost, env.mode, reference)
            if comparable
            else (None, None)
        )

        improvement_started = time.perf_counter()
        _, improved_value = improveSolution(env.mode, graph, indices, cost, env)
        improvement_time = time.perf_counter() - improvement_started

        model_gap_improved, model_relative_gap_improved = (
            _reference_gaps(improved_value, env.mode, reference)
            if reference is not None
            else (None, None)
        )
        improved_is_optimal = (
            reference is not None
            and math.isclose(improved_value, reference, rel_tol=1e-6, abs_tol=1e-6)
        )

        records.append({
            "graph no": g + 1,
            "n_nodes": graph.shape[0],
            "problem": env.mode,
            "solving_time_seconds": solving_time,
            "optimal_value": reference,
            "objective_value": cost,
            "objective_difference": cost - reference if comparable else None,
            "optimality_gap": model_gap,
            "feasible": result.feasible,
            "optimal": comparable and reference_is_optimal(result, reference),
            "relative_gap": model_relative_gap,
            "improvement_time": improvement_time,
            "improved_value": improved_value,
            "optimality_gap_after_improvement": model_gap_improved,
            "relative_gap_after_improvement": model_relative_gap_improved,
            "improved_is_optimal": improved_is_optimal,
            "return": sum(rewards),
            "construction_steps": len(indices),
        })

    _sync_for_timing(device)
    summary = _summarize(records)

    if summary_path is not None:
        summary_path = Path(summary_path)
        summary_path.parent.mkdir(parents=True, exist_ok=True)

        with summary_path.open("w", encoding="utf-8") as file:
            json.dump(summary, file, indent=2, ensure_ascii=False, default=_json_default)

        print(f"Saved summary to: {summary_path.resolve()}")

def _json_default(value):
    if hasattr(value, "item"):      # e.g. NumPy scalar or scalar tensor
        return value.item()
    if hasattr(value, "tolist"):    # e.g. NumPy array or tensor
        return value.tolist()
    raise TypeError(f"Cannot JSON-serialize {type(value).__name__}")



def load_or_generate_test_graphs(env, count=50, *, cache_dir="test_graphs", seed=12345):
    if count < 1:
        raise ValueError("count must be positive.")

    lo, hi = env.bounds
    if hi > env.max_nodes:
        raise ValueError(
            f"Test graphs can have up to {hi} nodes, "
            f"but the model supports only {env.max_nodes}."
        )

    cache_path = Path(cache_dir) / (
        f"v1_{env.mode}_{lo}-{hi}_target-{env.target_size}"
        f"_n-{count}_seed-{seed}.pt"
    )

    if cache_path.is_file():
        rows = torch.load(cache_path, map_location="cpu", weights_only=True)
        if len(rows) != count:
            raise ValueError(f"Expected {count} graphs in {cache_path}.")
        print(f"Loaded {count} test graphs from {cache_path}")
    else:
        generator = Environment(
            mode=env.mode,
            n_nodes=(lo, hi),
            seed=seed,
            target_size=env.target_size,
            max_nodes=env.max_nodes,
        )
        rows = []
        for _ in range(count):
            instance = generator.make_graph(Training=False)
            rows.append({
                "graph": instance.graph,
                "mode": instance.mode,
                "optimal_indices": instance.optimal_indices,
                "optimal_value": instance.optimal_value,
                "optimal_certificate": instance.optimal_certificate,
            })

        cache_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(rows, cache_path)
        print(f"Generated and saved {count} test graphs to {cache_path}")

    return [GraphInstance(**row) for row in rows]



