"""
policy_lib.py - optimal truck policy for one station (dynamic programming),
plus exact (Van Loan) and Monte Carlo evaluation of any policy / truck schedule.

Depends on ecobici_bd.py (bin_rates, generator) and on truck events as produced
by estimate_truck_event (dicts with daytype, edge, p_visit, sizes, probs,
direction, T).  Time unit: hours.  Bins are those of the rates table.
"""
import numpy as np
import pandas as pd
from scipy.linalg import expm
import ecobici_bd as bd


# ----------------------------------------------------------------------------
# 1. Per-bin matrices (Van Loan)
# ----------------------------------------------------------------------------
def bin_matrices(rates, daytype, C, start_h=5.0, end_h=24.0, lam_col="lam", mu_col="mu"):
    """For each bin b in [start_h, end_h):
        P[b]  = e^{Q_b D}                      transition matrix over the bin
        F[b]  = int_0^D e^{Q_b s} ds           expected time in each state (rows = start state)
        lost_p[b][m] = mu_b * F[b][m, 0]       expected lost pickups in the bin from m
        lost_r[b][m] = lam_b * F[b][m, C]      expected lost returns in the bin from m
    Computed with one expm of [[Q D, I D], [0, 0]] per bin."""
    bm = rates.attrs["bin_minutes"]
    if (start_h * 60) % bm or (end_h * 60) % bm:
        raise ValueError("start_h and end_h must be bin edges")
    lam, mu = bd.bin_rates(rates, daytype, lam_col, mu_col)
    K, D = C + 1, bm / 60
    b0, b1 = int(round(start_h * 60 / bm)), int(round(end_h * 60 / bm))
    out = {"b0": b0, "b1": b1, "bm": bm, "P": {}, "F": {}, "lost_p": {}, "lost_r": {}, "lam": lam, "mu": mu}
    for b in range(b0, b1):
        M = np.zeros((2 * K, 2 * K))
        M[:K, :K] = bd.generator(lam[b], mu[b], C)
        M[:K, K:] = np.eye(K)
        E = expm(M * D)
        out["P"][b], out["F"][b] = E[:K, :K], E[:K, K:]
        out["lost_p"][b] = mu[b] * E[:K, K:][:, 0]
        out["lost_r"][b] = lam[b] * E[:K, K:][:, C]
    return out


# ----------------------------------------------------------------------------
# 2. Optimal policy by backward induction
# ----------------------------------------------------------------------------
def optimal_policy(rates, daytype, C, c_lost=1.0, c_move=0.1, c_visit=3.0, start_h=5.0, end_h=24.0,
                   decision_hours=None, max_visits=None, max_move=None, BM=None):
    """Dynamic programming over bins b = b0..b1-1 (decisions at the start of each bin).

        V_{b1}(n) = 0
        V_b(n) = min_m [ c_visit 1{m != n} + c_move |m - n| + c_lost l_b(m) + sum_n' P_b[m, n'] V_{b+1}(n') ]

    m = level right after the truck action (m = n: no visit).  l_b(m) = expected lost
    customers in bin b starting from m.  decision_hours: list of hours where a visit is
    allowed (None = every bin edge).  max_visits: limit per day (None = unlimited); then
    the state is (v, n) with v = visits used.  max_move: max bikes moved per visit
    (|m - n| <= max_move; None = unlimited).
    Returns dict with 'policy' {b: array (L, C+1) of m*} and 'V0' (L, C+1) at start_h."""
    BM = BM or bin_matrices(rates, daytype, C, start_h, end_h)
    b0, b1, bm = BM["b0"], BM["b1"], BM["bm"]
    K = C + 1
    L = 1 if max_visits is None else max_visits + 1
    allowed = (lambda b: True) if decision_hours is None else \
        (lambda b: any(abs(b * bm / 60 - h) < 1e-9 for h in decision_hours))
    n_idx = np.arange(K)
    dist = np.abs(n_idx[:, None] - n_idx[None, :])                    # [n, m]
    move_cost = c_visit + c_move * dist
    if max_move is not None:
        move_cost = np.where(dist <= max_move, move_cost, np.inf)
    V_next = np.zeros((L, K))
    policy, values = {}, {}
    for b in range(b1 - 1, b0 - 1, -1):
        # cost of starting bin b at level m (after any action), per visit layer
        cont = c_lost * (BM["lost_p"][b] + BM["lost_r"][b])[None, :] + V_next @ BM["P"][b].T  # (L, K)
        V = cont.copy()
        act = np.tile(n_idx, (L, 1))
        if allowed(b):
            for l in range(L):
                tgt = l if max_visits is None else l + 1
                if tgt >= L:
                    continue
                cand = move_cost + cont[tgt][None, :]               # [n, m]
                cand[n_idx, n_idx] = cont[l]                         # m = n: no visit, no cost
                m_star = cand.argmin(axis=1)
                best = cand[n_idx, m_star]
                keep = cont[l] <= best + 1e-12                       # ties -> do nothing
                m_star[keep] = n_idx[keep]
                act[l] = m_star
                V[l] = np.where(keep, cont[l], best)
        policy[b], values[b] = act, V
        V_next = V
    return {"policy": policy, "V": values, "V0": V_next, "L": L, "max_visits": max_visits,
            "max_move": max_move, "costs": (c_lost, c_move, c_visit), "BM": BM}


def policy_table(pol, layer=0):
    """Readable policy: per decision time, the 'raise to' and 'lower to' rules."""
    BM, rows = pol["BM"], []
    for b in sorted(pol["policy"]):
        a = pol["policy"][b][layer]
        n = np.arange(len(a))
        up, down = n[a > n], n[a < n]
        rows.append({"hour": b * BM["bm"] / 60,
                     "raise_if_n_at_most": int(up.max()) if up.size else None,
                     "raise_to": int(a[up].max()) if up.size else None,
                     "lower_if_n_at_least": int(down.min()) if down.size else None,
                     "lower_to": int(a[down].min()) if down.size else None})
    return pd.DataFrame(rows).set_index("hour")


# ----------------------------------------------------------------------------
# 3. Exact evaluation (Van Loan) of trucks and/or a policy
# ----------------------------------------------------------------------------
def _truck_jumps(trucks, daytype):
    out = {}
    for ev in sorted([e for e in (trucks or []) if e and e["daytype"] == daytype], key=lambda e: e["tau_h"]):
        out.setdefault(ev["edge"], []).append(ev)
    return out


def evaluate_exact(rates, daytype, C, n0, start_h=5.0, end_h=24.0, trucks=None, pol=None,
                   substeps=4, BM=None, c=None):
    """Exact expected daily totals and the distribution of N(t) on a fine grid.
    Order at the start of each bin b: scheduled trucks with edge == b, then policy action.
    Returns (totals dict, ts, ps) with ps[i] = distribution of N at ts[i]."""
    BM = BM or (pol["BM"] if pol else bin_matrices(rates, daytype, C, start_h, end_h))
    K, bm = C + 1, BM["bm"]
    L = pol["L"] if pol else 1
    jumps = _truck_jumps(trucks, daytype)
    p = np.zeros((L, K)); p[0, n0] = 1.0
    tot = dict(lost_pickups=0.0, lost_returns=0.0, hours_empty=0.0, hours_full=0.0,
               policy_bikes_moved=0.0, policy_visits=0.0, truck_bikes_moved=0.0)
    n_idx = np.arange(K)
    sub = {b: expm(bd.generator(BM["lam"][b], BM["mu"][b], C) * (bm / 60 / substeps)) for b in BM["P"]}
    ts, ps = [], []
    for b in range(BM["b0"], BM["b1"]):
        t_b = b * bm / 60
        for ev in jumps.get(b, []):                       # scheduled trucks
            T = ev["T"]
            dist = np.abs(n_idx[:, None] - n_idx[None, :])        # |m - n|
            tot["truck_bikes_moved"] += float(p.sum(0) @ (T * dist).sum(1))
            p = p @ T
        if pol is not None:                               # policy action (deterministic map)
            act = pol["policy"][b]
            q = np.zeros_like(p)
            for l in range(L):
                moved = act[l] != n_idx
                tot["policy_bikes_moved"] += float(p[l] @ np.abs(act[l] - n_idx))
                tot["policy_visits"] += float(p[l][moved].sum())
                tgt = l if pol["max_visits"] is None else l + 1
                np.add.at(q[l], act[l][~moved], p[l][~moved])
                if moved.any():
                    np.add.at(q[min(tgt, L - 1)], act[l][moved], p[l][moved])
            p = q
        ts.append(t_b); ps.append(p.sum(0).copy())
        pF = (p.sum(0)) @ BM["F"][b]
        tot["lost_pickups"] += BM["mu"][b] * pF[0]
        tot["lost_returns"] += BM["lam"][b] * pF[C]
        tot["hours_empty"] += pF[0]
        tot["hours_full"] += pF[C]
        for s in range(substeps):                         # fine grid for plotting
            p = p @ sub[b]
            ts.append(t_b + (s + 1) * bm / 60 / substeps); ps.append(p.sum(0).copy())
    tot["lost_total"] = tot["lost_pickups"] + tot["lost_returns"]
    if c is not None:
        c_lost, c_move, c_visit = c
        tot["cost"] = c_lost * tot["lost_total"] + c_move * tot["policy_bikes_moved"] + c_visit * tot["policy_visits"]
    return tot, np.array(ts), np.array(ps)


# ----------------------------------------------------------------------------
# 4. Monte Carlo
# ----------------------------------------------------------------------------
def simulate_day2(rates, daytype, C, n0, start_h=5.0, end_h=24.0, trucks=None, pol=None, seed=None,
                  record_path=False):
    """One day with latent demand (blocked requests counted as lost).
    Same order as evaluate_exact: at each bin start, trucks then policy."""
    rng = np.random.default_rng(seed)
    rng_truck = np.random.default_rng(None if seed is None else seed + 10**6)
    bm = rates.attrs["bin_minutes"]
    lam, mu = bd.bin_rates(rates, daytype)
    jumps = _truck_jumps(trucks, daytype)
    b0, b1 = int(round(start_h * 60 / bm)), int(round(end_h * 60 / bm))
    n, layer = int(n0), 0
    s = dict(lost_pickups=0, lost_returns=0, pickups=0, returns=0, hours_empty=0.0, hours_full=0.0,
             policy_bikes_moved=0, policy_visits=0, truck_bikes_moved=0)
    path_t, path_n = [start_h], [n]
    for b in range(b0, b1):
        t, t_edge = b * bm / 60, (b + 1) * bm / 60
        for ev in jumps.get(b, []):
            if rng_truck.random() < ev["p_visit"]:
                k = int(rng_truck.choice(ev["sizes"], p=ev["probs"]))
                old = n
                n = min(n + k, C) if ev["direction"] > 0 else max(n - k, 0)
                s["truck_bikes_moved"] += abs(n - old)
        if pol is not None:
            m = int(pol["policy"][b][layer][n])
            if m != n:
                s["policy_bikes_moved"] += abs(m - n)
                s["policy_visits"] += 1
                n = m
                if pol["max_visits"] is not None:
                    layer = min(layer + 1, pol["L"] - 1)
        if record_path:
            path_t.append(t); path_n.append(n)
        a = lam[b] + mu[b]
        while True:
            dt = rng.exponential(1 / a) if a > 0 else np.inf
            if t + dt >= t_edge:
                s["hours_empty"] += (t_edge - t) * (n == 0)
                s["hours_full"] += (t_edge - t) * (n == C)
                break
            s["hours_empty"] += dt * (n == 0)
            s["hours_full"] += dt * (n == C)
            t += dt
            if rng.random() < lam[b] / a:
                if n < C:
                    n += 1; s["returns"] += 1
                else:
                    s["lost_returns"] += 1
            else:
                if n > 0:
                    n -= 1; s["pickups"] += 1
                else:
                    s["lost_pickups"] += 1
            if record_path:
                path_t.append(t); path_n.append(n)
    s["n_end"] = n
    s["lost_total"] = s["lost_pickups"] + s["lost_returns"]
    if record_path:
        path_t.append(end_h); path_n.append(n)
        s["path"] = (np.array(path_t), np.array(path_n))
    return s


def monte_carlo2(rates, daytype, C, n0, R=1000, start_h=5.0, end_h=24.0, trucks=None, pol=None, seed_base=12345):
    return pd.DataFrame([simulate_day2(rates, daytype, C, n0, start_h, end_h, trucks, pol, seed_base + r)
                         for r in range(R)])
