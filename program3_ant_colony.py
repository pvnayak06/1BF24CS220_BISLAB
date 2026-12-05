"""
Program 3: Ant Colony Optimization - shortest sightseeing route (TSP)
A tourist starts at the Fort, visits 4 other spots once each and returns.
Structure follows the Ant System of Dorigo, Maniezzo and Colorni (1996),
as in the open-source Python implementation by X. Ma (ant_system.py):
roulette-wheel path construction, evaporation, deposit of Q / length.
"""
import math
import random

# ---------- Step 1: Define the problem ----------
NAMES = ["Fort", "Museum", "Waterfall", "Temple", "Lake"]
COORD_X = [0, 4, 6, 3, 0]
COORD_Y = [0, 0, 3, 5, 4]
N = len(NAMES)

DIS = [[math.hypot(COORD_X[i] - COORD_X[j], COORD_Y[i] - COORD_Y[j])
        for j in range(N)] for i in range(N)]

# ---------- Step 2: Initialize parameters ----------
POP = 10             # number of ants
ALPHA = 1            # importance of pheromone
BETA = 5             # importance of heuristic (1 / distance)
RHO = 0.1            # evaporation rate
Q = 10               # pheromone constant
ITERATIONS = 50


def path_length(path):
    return sum(DIS[path[i]][path[i + 1]] for i in range(len(path) - 1))


def roulette(pooling):
    total = sum(pooling)
    pick = random.random()
    probability = 0
    for i, w in enumerate(pooling):
        probability += w / total
        if probability >= pick:
            return i
    return len(pooling) - 1


# ---------- Step 3: Construct solutions ----------
def construct_path(pheromone):
    path = [0]                                   # start at the Fort
    current = 0
    unvisited = list(range(1, N))
    for _ in range(N - 1):
        pooling = [(pheromone[current][c] ** ALPHA)
                   * ((1 / DIS[current][c]) ** BETA) for c in unvisited]
        idx = roulette(pooling)
        current = unvisited.pop(idx)
        path.append(current)
    path.append(0)                               # return to the Fort
    return path


def ant_colony():
    pheromone = [[1.0] * N for _ in range(N)]
    best_path, best_length = None, float("inf")

    # ---------- Step 5: Iterate ----------
    for it in range(1, ITERATIONS + 1):
        paths, lengths = [], []
        for _ in range(POP):
            p = construct_path(pheromone)
            paths.append(p)
            lengths.append(path_length(p))
        if min(lengths) < best_length:
            best_length = min(lengths)
            best_path = paths[lengths.index(best_length)]

        # ---------- Step 4: Update pheromones ----------
        for i in range(N):
            for j in range(N):
                pheromone[i][j] *= (1 - RHO)             # evaporation
        for p, length in zip(paths, lengths):
            delta = Q / length
            for k in range(N):
                pheromone[p[k]][p[k + 1]] += delta
                pheromone[p[k + 1]][p[k]] += delta

        if it % 10 == 0:
            print(f"Iteration {it:2d} | Best route length so far: "
                  f"{best_length:.3f} km")

    return best_path, best_length


# ---------- Step 6: Output the best solution ----------
if __name__ == "__main__":
    path, length = ant_colony()
    print("\nBest route:", " -> ".join(NAMES[i] for i in path))
    for k in range(N):
        a, b = path[k], path[k + 1]
        print(f"  {NAMES[a]:9s} -> {NAMES[b]:9s}: {DIS[a][b]:.2f} km")
    print(f"Total distance: {length:.3f} km")
