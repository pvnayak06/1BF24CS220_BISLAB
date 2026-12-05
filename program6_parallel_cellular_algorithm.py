"""
Program 6: Parallel Cellular Algorithm (MPCA-SA = Parallel Cellular Automata
+ Simulated Annealing)
Bi-objective operation of the Dez-Gotvand-Masjed Soleyman reservoir system,
60 months: minimise water shortage and maximise hydropower.
Paper: Afshar & Hajiabadi, Water 2021, 13(19), 2740.

FROM THE PAPER : Tables 1 and 2 (all three reservoirs), Eq. 1-9, 11-14, 18-23,
                 cell = time point, cell state = [S_Dez, S_Gotvand, S_Masjed],
                 neighbours = previous/next cell, SA equilibrium loop only (10),
                 archive size 20, lambda = 0.1 (SA3), Masjed -> Gotvand link (Fig. 3).
ASSUMED (mine) : inflows, demand curves (read roughly from Fig. 4), initial storage,
                 T0, alpha, SA step size, penalty factor, 3000 iterations (paper: 8000),
                 C = 2.592 MCM per m3/s (30-day month), Ahwaz demand ignored.
"""
import time
import numpy as np

rng = np.random.default_rng(7)
NAMES = ["Dez", "Gotvand", "Masjed"]

# ---------- Step 1: Define the problem - paper data (Tables 1 and 2) ----------
S_MIN = np.array([467.0, 500.0, 210.0])
S_MAX = np.array([3174.0, 4671.0, 261.0])
PF    = np.array([0.44, 0.30, 0.25])
ETA   = np.array([0.90, 0.93, 0.92])
P_MAX = np.array([520.0, 1500.0, 2000.0])
Q_MAX = np.array([357.0, 1265.0, 1600.0])                   # m3/s
A1 = np.array([1e-9, 4e-9, 9e-6]);        B1 = np.array([-1e-5, -3e-5, -5.7e-3])
C1 = np.array([0.0544, 0.0942, 1.3671]);  D1 = np.array([251.81, 104.73, 247.53])
A2 = np.array([-5e-10, -2e-11, -4e-11]);  B2 = np.array([1e-6, 2e-7, 1e-7])
C2 = np.array([0.0122, -1e-5, 0.0028]);   D2 = np.array([170.54, 88.005, 228.62])
RHO, G = 1000.0, 9.81

# ---------------- Assumed data ----------------
C_CONV = 2.592
R_MAX = Q_MAX * C_CONV                                       # MCM / month
NT = 60
m = np.arange(NT)
season = np.sin(2 * np.pi * (m - 3) / 12)
INFLOW = np.stack([400 + 250 * season,                       # Dez
                   100 + 60 * season,                        # Gotvand (local)
                   700 + 400 * season], axis=1)              # Masjed
DEMAND = np.stack([375 + 215 * np.sin(2 * np.pi * (m - 2) / 12),   # Dez
                   275 + 135 * np.sin(2 * np.pi * (m - 1) / 12),   # Gotvand
                   np.zeros(NT)], axis=1)                          # Masjed: none
D_MAX = DEMAND.max(axis=0); D_MAX[2] = 1.0
S_INIT = np.array([2000.0, 2500.0, 235.0])
PEN = 50.0


# ---------- Step 4: Evaluate fitness (releases, power, F_ws, F_Hy) ----------
def releases(Sa, Sb, t):
    """Eq. 3 with connectivity M: Masjed release also flows into Gotvand."""
    R = np.empty_like(Sa)
    R[:, 2] = Sa[:, 2] + INFLOW[t, 2] - Sb[:, 2]
    R[:, 0] = Sa[:, 0] + INFLOW[t, 0] - Sb[:, 0]
    R[:, 1] = Sa[:, 1] + INFLOW[t, 1] + R[:, 2] - Sb[:, 1]
    return R


def power(R, Sa, Sb):
    """Eq. 6-9 (as printed in the paper)."""
    E = lambda S: A1 * S**3 + B1 * S**2 + C1 * S + D1
    Rc = np.clip(R, 0, None)
    head = 0.5 * (E(Sa) + E(Sb)) - (A2 * Rc**3 + B2 * Rc**2 + C2 * Rc + D2)
    Q = np.minimum(Rc / C_CONV, Q_MAX)
    P = RHO * G * ETA * Q * np.maximum(head, 0) / (1e6 * PF)
    return np.minimum(P, P_MAX)


def month_terms(Sa, Sb, t):
    R = releases(Sa, Sb, t)
    ws = (np.maximum(DEMAND[t] - R, 0) / D_MAX) ** 2                      # Eq. 1
    hy = (1 - power(R, Sa, Sb) / P_MAX) ** 2                              # Eq. 2
    viol = (np.maximum(-R, 0) + np.maximum(R - R_MAX, 0)) / R_MAX         # Eq. 5
    return ws.sum(1), hy.sum(1), viol.sum(1)


def total_objectives(S):
    ws, hy, v = month_terms(S[:-1], S[1:], m)
    return ws.sum(), hy.sum(), v.sum()


def local_cost(k, S, cand):
    """Eq. 18 / 19: local objective + penalty of every cell j=1..NT (vectorised)."""
    j = np.arange(1, NT + 1)
    a = month_terms(S[j - 1], cand, j - 1)                 # month before the cell
    cost = a[k] + PEN * a[2]
    inner = j < NT                                         # last cell has no next month
    jj = j[inner]
    b = month_terms(cand[inner], S[jj + 1], jj)            # month after the cell
    cost[inner] += b[k] + PEN * b[2]
    return cost


# ---------- Step 5: Update states (SA transition rule applied to every cell) ----------
def ca_iteration(k, S, T, step, kmax=10):
    """Every cell: SA equilibrium loop with others fixed; then update all at once."""
    cur = S[1:].copy()
    cur_cost = local_cost(k, S, cur)
    for _ in range(kmax):
        cand = np.clip(cur + rng.normal(0, 1, cur.shape) * step, S_MIN, S_MAX)
        cand_cost = local_cost(k, S, cand)
        dF = cand_cost - cur_cost
        acc = (dF < 0) | (rng.random(NT) < np.exp(-np.maximum(dF, 0) / T))   # Eq. 20
        cur = np.where(acc[:, None], cand, cur)
        cur_cost = np.where(acc, cand_cost, cur_cost)
    new = S.copy()
    new[1:] = cur
    return new


# ---------- Pareto archive ----------
def non_dominated(f):
    return [i for i, p in enumerate(f)
            if not any(q[0] <= p[0] and q[1] <= p[1] and (q[0] < p[0] or q[1] < p[1])
                       for jx, q in enumerate(f) if jx != i)]


def crowding_trim(arch, size):
    while len(arch) > size:
        f = np.array([a[0] for a in arch])
        order = np.argsort(f[:, 0])
        dist = np.full(len(arch), np.inf)
        span = f.max(0) - f.min(0) + 1e-12
        for i in range(1, len(order) - 1):
            dist[order[i]] = np.sum(np.abs(f[order[i + 1]] - f[order[i - 1]]) / span)
        arch.pop(int(np.argmin(dist)))
    return arch


def update_archive(arch, S, size):
    ws, hy, v = total_objectives(S)
    if v > 1e-9:
        return arch
    arch.append(((ws, hy), S.copy()))
    arch = [arch[i] for i in non_dominated([a[0] for a in arch])]
    seen, uniq = set(), []
    for a in arch:
        key = (round(a[0][0], 6), round(a[0][1], 6))
        if key not in seen:
            seen.add(key); uniq.append(a)
    return crowding_trim(uniq, size)


# ---------- Steps 2, 3, 6: parameters, random initial cells, iterate ----------
def run(mode="SA3", itmax=3000, lam=0.1, size=20, kmax=10, T0=0.05, alpha=0.997):
    def init():
        S = rng.uniform(S_MIN, S_MAX, (NT + 1, 3))
        S[0] = S_INIT
        return S
    S = [init(), init()]                       # CA-1: water supply, CA-2: hydropower
    arch, T = [], T0
    for it in range(1, itmax + 1):
        step = (0.002 + 0.05 * T / T0) * (S_MAX - S_MIN)
        for k in (0, 1):
            S[k] = ca_iteration(k, S[k], T, step, kmax)
        if mode == "SA2":
            x = it / itmax
            p_ex = lam * np.exp(-x / (1 - x + 1e-12))              # Eq. 23
        else:
            p_ex = lam                                             # Eq. 22
        if rng.random() <= p_ex:                                   # exchange
            k = rng.integers(2)
            S[k] = (arch[rng.integers(len(arch))][1].copy()
                    if mode == "SA3" and arch else S[1 - k].copy())
        for k in (0, 1):
            arch = update_archive(arch, S[k], size)
        T = max(T * alpha, 1e-7)                                   # Eq. 21 (geometric)
    return sorted(arch, key=lambda a: a[0][0])


# ---------- Step 7: Output the best solutions ----------
if __name__ == "__main__":
    ITMAX = 3000
    t0 = time.time()
    front = run("SA3", itmax=ITMAX)
    print(f"MPCA-SA3 | 3 reservoirs | 60 months | iterations = {ITMAX} | "
          f"time = {time.time()-t0:.1f} s\n")
    print("Pareto archive:")
    print(f"{'No.':>3} {'F_ws':>10} {'F_Hy':>10}")
    for i, (f, _) in enumerate(front, 1):
        print(f"{i:>3} {f[0]:>10.4f} {f[1]:>10.4f}")
    hy_best = min(front, key=lambda a: a[0][1])
    print(f"\nMin F_ws = {front[0][0][0]:.4f}  (F_Hy there = {front[0][0][1]:.4f})")
    print(f"Min F_Hy = {hy_best[0][1]:.4f}  (F_ws there = {hy_best[0][0]:.4f})")

    S = front[len(front) // 2][1]
    R = releases(S[:-1], S[1:], m)
    P = power(R, S[:-1], S[1:])
    print("\nMiddle trade-off schedule, first 12 months "
          "(storage / release in MCM, power in MW):")
    print(f"{'Mon':>3} | {'S_Dez':>7} {'S_Got':>7} {'S_Mas':>6} | "
          f"{'R_Dez':>6} {'R_Got':>6} {'R_Mas':>6} | {'D_Dez':>6} {'D_Got':>6} | "
          f"{'P_Dez':>6} {'P_Got':>6} {'P_Mas':>6}")
    for t in range(12):
        print(f"{t+1:>3} | {S[t,0]:>7.1f} {S[t,1]:>7.1f} {S[t,2]:>6.1f} | "
              f"{R[t,0]:>6.1f} {R[t,1]:>6.1f} {R[t,2]:>6.1f} | "
              f"{DEMAND[t,0]:>6.1f} {DEMAND[t,1]:>6.1f} | "
              f"{P[t,0]:>6.1f} {P[t,1]:>6.1f} {P[t,2]:>6.1f}")
