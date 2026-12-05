"""
Program 5: Grey Wolf Optimizer - locating a wireless sensor
The sensor measures its distance to three anchor nodes. Find the position
(x, y) whose distances best match the measurements.
Structure follows the GWO of EvoloPy (Faris et al., 2016), based on
Mirjalili, Mirjalili and Lewis (2014): alpha, beta and delta wolves guide
the pack, parameter a decreases linearly from 2 to 0.
"""
import math
import random
import numpy as np

# ---------- Step 1: Define the problem ----------
ANCHORS = [(0, 0), (10, 0), (5, 10)]                 # known positions (km)
TRUE_POS = (4, 6)                    # used only to create the measurements
MEASURED = [math.dist(TRUE_POS, a) for a in ANCHORS]


def objective(pos):
    """Total squared error between calculated and measured distances."""
    return sum((math.dist(pos, a) - d) ** 2 for a, d in zip(ANCHORS, MEASURED))


# ---------- Step 2: Initialize parameters ----------
SEARCH_AGENTS = 20
MAX_ITER = 50
DIM = 2
LB, UB = 0.0, 10.0


def gwo():
    alpha_pos, alpha_score = np.zeros(DIM), float("inf")
    beta_pos, beta_score = np.zeros(DIM), float("inf")
    delta_pos, delta_score = np.zeros(DIM), float("inf")

    # ---------- Step 3: Initialize population ----------
    positions = np.random.uniform(LB, UB, (SEARCH_AGENTS, DIM))

    # ---------- Step 6: Iterate ----------
    for l in range(MAX_ITER):
        # ---------- Step 4: Evaluate fitness ----------
        for i in range(SEARCH_AGENTS):
            positions[i, :] = np.clip(positions[i, :], LB, UB)
            fitness = objective(positions[i, :])

            if fitness < alpha_score:                 # new alpha
                delta_score, delta_pos = beta_score, beta_pos.copy()
                beta_score, beta_pos = alpha_score, alpha_pos.copy()
                alpha_score, alpha_pos = fitness, positions[i, :].copy()
            elif fitness < beta_score:                # new beta
                delta_score, delta_pos = beta_score, beta_pos.copy()
                beta_score, beta_pos = fitness, positions[i, :].copy()
            elif fitness < delta_score:               # new delta
                delta_score, delta_pos = fitness, positions[i, :].copy()

        a = 2 - l * (2 / MAX_ITER)                    # decreases from 2 to 0

        # ---------- Step 5: Update positions ----------
        for i in range(SEARCH_AGENTS):
            for j in range(DIM):
                A1 = 2 * a * random.random() - a
                C1 = 2 * random.random()
                X1 = alpha_pos[j] - A1 * abs(C1 * alpha_pos[j] - positions[i, j])

                A2 = 2 * a * random.random() - a
                C2 = 2 * random.random()
                X2 = beta_pos[j] - A2 * abs(C2 * beta_pos[j] - positions[i, j])

                A3 = 2 * a * random.random() - a
                C3 = 2 * random.random()
                X3 = delta_pos[j] - A3 * abs(C3 * delta_pos[j] - positions[i, j])

                positions[i, j] = (X1 + X2 + X3) / 3

        if (l + 1) % 10 == 0:
            print(f"Iteration {l + 1:2d} | Best fitness so far: {alpha_score:.6f}")

    return alpha_pos, alpha_score


# ---------- Step 7: Output the best solution ----------
if __name__ == "__main__":
    pos, score = gwo()
    error = math.dist(pos, TRUE_POS)
    print(f"\nEstimated sensor position: x = {pos[0]:.3f} km, y = {pos[1]:.3f} km")
    print(f"True sensor position     : x = {TRUE_POS[0]} km, y = {TRUE_POS[1]} km")
    print(f"Final fitness            : {score:.8f}")
    print(f"Position error           : {error * 1000:.1f} meters")
