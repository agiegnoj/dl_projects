import numpy as np
import torch
from itertools import combinations


def improveSolution(mode: str, graph: torch.Tensor, vertices, setSize, env):
    if mode == "TSP":
        return twoOpt(graph, vertices, setSize)
    elif mode == "MDS":
        return annealing(graph, vertices, setSize, env, mode)
    elif mode ==  "MaxClique":
        return annealing(graph, vertices, setSize, env, mode)

def twoOpt(graph: torch.Tensor, tour, cost):
    n = graph.size(0)
    graph = graph.detach().cpu().numpy()

    bestTour = tour
    bestCost = cost

    improved = True

    while improved:
      improved = False

      for i in range(1, n-2):
        for j in range(i+1, n-1):
            prevStart = bestTour[i-1]
            start = bestTour[i]
            end = bestTour[j]
            endSucc = bestTour[j+1]
            oldEdgeCosts = graph[prevStart, start]  + graph[end, endSucc]
            newEdgeCosts = graph[prevStart, end]+ graph[start, endSucc]
            if newEdgeCosts < oldEdgeCosts:
                bestCost = bestCost - oldEdgeCosts + newEdgeCosts
                bestTour[i:j+1] = bestTour[i: j+1][::-1]
                improved = True
    return bestTour, float(bestCost)



def annealing(graph: torch.Tensor, vertices, value, env, mode: str):
    n = graph.size(0)
    currentSet = np.unique(np.asarray(vertices, dtype=np.intp))

    temperature = 0.8
    alpha = 0.99

    present = np.zeros(n, dtype=bool)
    present[currentSet] = True

    currentScore = value
    bestSet = currentSet.copy()
    bestScore = value

    while temperature > 0.05:
        remove = np.random.uniform(0, 1) <= (0.8 if mode == "MDS" else 0.2)
        removed = None
        added = None

        if remove and currentSet.size:
            index = np.random.randint(currentSet.size)
            removed = int(currentSet[index])
            candidate = np.delete(currentSet, index)
        else:
            available = np.flatnonzero(~present)
            if available.size == 0:
                temperature *= alpha
                continue

            added = int(available[np.random.randint(available.size)])
            candidate = np.append(currentSet, added)

        valid = isValid(graph, candidate, mode, n)
        penalty = 0 if valid else n
        candidateScore = (
            penalty + candidate.size
            if mode == "MDS"
            else penalty - candidate.size
        )

        delta = candidateScore - currentScore
        if delta <= 0 or np.random.uniform(0, 1) <= np.exp(-delta / temperature):
            currentSet = candidate
            currentScore = candidateScore

            if removed is not None:
                present[removed] = False
            if added is not None:
                present[added] = True

            if valid and candidateScore < bestScore:
                bestSet = candidate.copy()
                bestScore = candidateScore


        temperature *= alpha

    return bestSet.tolist(), float(bestSet.size)

def isValid(graph: torch.Tensor, vertices: np.ndarray, mode: str, n):

    if mode == "MDS":
        covered = set(vertices)
        for node in vertices:
            covered.update(torch.nonzero(graph[node] > 0).flatten().tolist())
        uncovered = sorted(set(range(n)) - covered)
        if uncovered:
            return False
    elif mode == "MaxClique":
        missing = [(a, b) for a, b in combinations(vertices, 2) if graph[a, b] <= 0]
        if missing:
            return False
    return True

