from pathlib import Path
import random
import math
import numpy as np
import torch
from  GraphTransformer.GraphTransformer import GraphTransformer

CHECKPOINT_VERSION = 2

def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def save_checkpoint(path, model, algorithm):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = {"format_version": CHECKPOINT_VERSION, "model_config": model.config,
            "model_state_dict": model.state_dict(), "algorithm": algorithm,
            "mode": model.mode,
            "torch_version": str(torch.__version__)}

    torch.save(data, path)
    return path

def load_checkpoint(path, device="cpu"):
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    if checkpoint.get("format_version") != CHECKPOINT_VERSION:
        raise ValueError("Unsupported checkpoint format.")
    model = GraphTransformer(**checkpoint["model_config"]).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model, checkpoint

def reference_is_optimal(result, reference):
    """Optional benchmark comparison, independent of feasibility certificates/rewards."""
    if reference is None:
        return None
    return bool(result.feasible and result.objective_value is not None and
                math.isclose(result.objective_value, reference, rel_tol=1e-6, abs_tol=1e-6))

def episode_metrics(episode, rewards, info, **extra):
    result = info["result"]
    return {"episode": episode, "return": sum(rewards),
            "objective": result.objective_value, "feasible": result.feasible,
            "optimal": reference_is_optimal(result, info.get("optimal_value")),
            "construction_steps": info.get("construction_steps", len(rewards)),
            "objective_return": info.get("objective_return"),
            "shaping_return": info.get("shaping_return"), **extra}
