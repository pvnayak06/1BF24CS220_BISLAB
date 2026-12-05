"""
Program 2: Particle Swarm Optimization - best warehouse location
Find the point (x, y) that minimizes the total distance to four shops.
Structure and constants follow the PSO of EvoloPy (Faris et al., 2016):
Vmax = 6, inertia decreasing from 0.9 to 0.2, c1 = c2 = 2.
"""
import numpy as np

# ---------- Step 1: Define the problem ----------
SHOPS = np.array([(2, 3), (8, 2), (5, 9), (9, 8)], dtype=float)   # km


def total_distance(pos):
    return float(np.sum(np.sqrt(np.sum((SHOPS - pos) ** 2, axis=1))))


# ---------- Step 2: Initialize parameters ----------
NUM_PARTICLES = 20
ITERATIONS = 50
DIM = 2
LB, UB = 0.0, 10.0                    # the map is 10 km x 10 km
V_MAX = 6.0
W_MAX, W_MIN = 0.9, 0.2               # inertia weight (decreases linearly)
C1, C2 = 2.0, 2.0                     # cognitive and social coefficients


def pso():
    # ---------- Step 3: Initialize particles ----------
    pos = np.random.uniform(LB, UB, (NUM_PARTICLES, DIM))
    vel = np.zeros((NUM_PARTICLES, DIM))
    p_best = pos.copy()
    p_best_score = np.full(NUM_PARTICLES, np.inf)
    g_best = np.zeros(DIM)
    g_best_score = np.inf

    # ---------- Step 6: Iterate ----------
    for it in range(ITERATIONS):
        w = W_MAX - it * ((W_MAX - W_MIN) / ITERATIONS)

        # ---------- Step 4: Evaluate fitness ----------
        for i in range(NUM_PARTICLES):
            pos[i] = np.clip(pos[i], LB, UB)
            fit = total_distance(pos[i])
            if fit < p_best_score[i]:
                p_best_score[i] = fit
                p_best[i] = pos[i].copy()
            if fit < g_best_score:
                g_best_score = fit
                g_best = pos[i].copy()

        # ---------- Step 5: Update velocities and positions ----------
        r1 = np.random.random((NUM_PARTICLES, DIM))
        r2 = np.random.random((NUM_PARTICLES, DIM))
        vel = w * vel + C1 * r1 * (p_best - pos) + C2 * r2 * (g_best - pos)
        vel = np.clip(vel, -V_MAX, V_MAX)
        pos = pos + vel

        if (it + 1) % 5 == 0:
            print(f"Iteration {it + 1:2d} | Best total distance so far: "
                  f"{g_best_score:.4f} km")

    return g_best, g_best_score


# ---------- Step 7: Output the best solution ----------
if __name__ == "__main__":
    best_pos, best_dist = pso()
    print(f"\nBest warehouse location: x = {best_pos[0]:.3f} km, "
          f"y = {best_pos[1]:.3f} km")
    print(f"Total distance to all shops: {best_dist:.4f} km")
    for name, shop in zip("ABCD", SHOPS):
        d = np.linalg.norm(best_pos - shop)
        print(f"  Distance to shop {name}: {d:.3f} km")
