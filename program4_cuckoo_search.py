"""
Program 4: Cuckoo Search - cheapest open-top water tank
Tank volume = 8 cubic metres. Choose length x and width y so that the
sheet metal area is minimum.  Height h = 8 / (x * y).
Structure follows the CS of EvoloPy (Faris et al., 2016), based on
Yang and Deb (2009): Levy flights (get_cuckoos), replacement of nests
(get_best_nest) and abandoning nests with probability pa (empty_nests).
"""
import math
import random
import numpy as np

# ---------- Step 1: Define the problem ----------
VOLUME = 8.0


def tank_area(nest):
    x, y = nest
    h = VOLUME / (x * y)
    return x * y + 2 * h * (x + y)           # base + four sides (open top)


# ---------- Step 2: Initialize parameters ----------
N_NESTS = 15
PA = 0.25                 # probability of discovery of an alien egg
ITERATIONS = 100
DIM = 2
LB, UB = 0.5, 6.0         # allowed range for x and y (metres)


# ---------- Step 5: Generate new solutions via Levy flights ----------
def get_cuckoos(nest, best):
    new_nest = np.array(nest)
    beta = 3 / 2
    num = math.gamma(1 + beta) * math.sin(math.pi * beta / 2)
    den = math.gamma((1 + beta) / 2) * beta * 2 ** ((beta - 1) / 2)
    sigma = (num / den) ** (1 / beta)
    for j in range(N_NESTS):
        s = nest[j, :]
        u = np.random.randn(DIM) * sigma
        v = np.random.randn(DIM)
        step = u / abs(v) ** (1 / beta)            # Levy flight step
        step_size = 0.01 * (step * (s - best))
        s = s + step_size * np.random.randn(DIM)
        new_nest[j, :] = np.clip(s, LB, UB)
    return new_nest


# ---------- Step 4: Evaluate fitness / keep better nests ----------
def get_best_nest(nest, new_nest, fitness):
    temp_nest = np.copy(nest)
    for j in range(N_NESTS):
        f_new = tank_area(new_nest[j, :])
        if f_new <= fitness[j]:
            fitness[j] = f_new
            temp_nest[j, :] = new_nest[j, :]
    k = np.argmin(fitness)
    return fitness[k], temp_nest[k, :], temp_nest, fitness


# ---------- Step 6: Abandon worst nests ----------
def empty_nests(nest):
    k = np.random.uniform(0, 1, (N_NESTS, DIM)) > PA
    step_size = random.random() * (nest[np.random.permutation(N_NESTS), :]
                                   - nest[np.random.permutation(N_NESTS), :])
    return nest + step_size * k


def cuckoo_search():
    # ---------- Step 3: Initialize population ----------
    nest = np.random.uniform(LB, UB, (N_NESTS, DIM))
    new_nest = np.copy(nest)
    fitness = np.full(N_NESTS, np.inf)
    f_min, best_nest, nest, fitness = get_best_nest(nest, new_nest, fitness)

    # ---------- Step 7: Iterate ----------
    for it in range(ITERATIONS):
        new_nest = get_cuckoos(nest, best_nest)
        f_new, best, nest, fitness = get_best_nest(nest, new_nest, fitness)

        new_nest = np.clip(empty_nests(new_nest), LB, UB)
        f_new, best, nest, fitness = get_best_nest(nest, new_nest, fitness)

        if f_new < f_min:
            f_min, best_nest = f_new, best

        if (it + 1) % 10 == 0:
            print(f"Iteration {it + 1:3d} | Best area so far: {f_min:.6f} m^2")

    return best_nest, f_min


# ---------- Step 8: Output the best solution ----------
if __name__ == "__main__":
    best, area = cuckoo_search()
    x, y = best
    print(f"\nBest length x : {x:.4f} m")
    print(f"Best width y  : {y:.4f} m")
    print(f"Height h      : {VOLUME / (x * y):.4f} m")
    print(f"Minimum area  : {area:.4f} m^2")
