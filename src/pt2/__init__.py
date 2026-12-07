import argparse
import os
import math
import random
import time

import numpy as np
import scipy.spatial as cKDTree

class Instance:
    """Reads an instance of the TTP file and gets all variables
    """
    def __init__(self, path):
        self.path = path
        header, coords, items = {}, [], []
        section = None
        with open(path, 'r') as f:
            for raw in f:
                line = raw.strip()
                if not line:
                    continue
                if line.startswith('NODE_COORD_SECTION'):
                    section = "nodes"
                    continue
                if line.startswith('ITEMS SECTION'):
                    section = "items"
                    continue
                if section is None:
                    key, _, value = line.partition(':')
                    header[key.strip()] = value.strip()
                elif section == "nodes":
                    _, x, y = line.split()
                    coords.append((float(x), float(y)))
                else:
                    _, p, w, c = line.split()
                    # 0 based city
                    items.append((float(p), float(w), int(c) - 1))

        self.name = header.get("PROBLEM NAME", os.path.basename(path))
        self.n = int(header["DIMENSION"])
        self.m = int(header["NUMBER OF ITEMS"])
        self.capacity = float(header["CAPACITY OF KNAPSACK"])
        self.vmin = float(header["MIN SPEED"])
        self.vmax = float(header["MAX SPEED"])
        self.R = float(header["RENTING RATIO"])
        self.nu = (self.vmax - self.vmin) / self.capacity

        self.coords = np.array(coords)
        items = np.array(items)
        self.profit = items[:, 0]
        self.weight = items[:, 1]
        self.item_city = items[:, 2].astype(int)

        # Precompute items at each city for faster packing
        self.items_at_city = [[] for _ in range(self.n)]
        for i, c in enumerate(self.item_city):
            self.items_at_city[c].append(i)

    def dist(self, a, b):
        """CEIL_2D distance between city arrays (or scalars) a and b.
        """
        d = self.coords[a] - self.coords[b]
        return np.ceil(np.hypot(d[..., 0], d[..., 1]))

def leg_lengths(inst, tour):
    """Distance of each leg: tour[k] to tour[k+1], last leg back to tour[0].
    """
    return inst.dist(tour, np.roll(tour, -1))

def evaluate(inst, tour, picked, legs=None):
    """profit - R * time. `picked` is a boolean array over items.
    Returns -inf if the knapsack is over capacity.
    """
    if legs is None:
        legs = leg_lengths(inst, tour)
    idx = np.flatnonzero(picked)
    city_w = np.bincount(inst.item_city[idx], weights=inst.weight[idx], minlength=inst.n)
    w_along = np.cumsum(city_w[tour]) #weight along the tour, at each city
    if w_along[-1] > inst.capacity:
        return -math.inf
    t = np.sum(legs / (inst.vmax - inst.nu * w_along))
    return inst.profit[idx].sum() - inst.R * t

def pack(inst, tour, legs=None, theta=1.0):
    """Score items by profit^theta / (weight^theta * distance still to carry),
    add them in that order in chunks, halving the chunk when a chunk makes the
    objective worse.
    """
    if legs is None:
        legs = leg_lengths(inst, tour)

    # remaining distance from position k back to the start
    dist_to_end = np.cumsum(legs[::-1])[::-1]
    pos = np.empty(inst.n, dtype=int)
    pos[tour] = np.arange(inst.n)
    d_item = dist_to_end[pos[inst.item_city]]

    score = inst.profit ** theta / (inst.weight ** theta * d_item)
    order = np.argsort(-score)

    picked = np.zeros(inst.m, dtype=bool)
    best = evaluate(inst, tour, picked, legs)
    W = 0.0
    i = 0
    chunk = max(1, inst.m // 20)
    while chunk >= 1 and i < len(order):
        added, j = [], i
        while j < len(order) and len(added) < chunk:
            it = order[j]
            if W + inst.weight[it] <= inst.capacity:
                added.append(it)
                W += inst.weight[it]
            j += 1
        if not added:
            break
        picked[added] = True
        val = evaluate(inst, tour, picked, legs)
        if val > best:
            best, i = val, j
        else:               # try smaller chunk
            picked[added] = False
            W -= inst.weight[added].sum()
            chunk //= 2

    return picked, best

def best_packing(inst, tour, thetas=(1.0,)):
    """Try the tour in both directions (and several thetas); keep the best.
    """
    best = (None, None, -math.inf)
    rev = np.concatenate(([tour[0]], tour[1:][::-1]))
    for t in (tour, rev):
        legs = leg_lengths(inst, t)
        for th in thetas:
            picked, val = pack(inst, t, legs, th)
            if val > best[2]:
                best = (t, picked, val)

    return best

def bitflip(inst, tour, picked, value, deadline):
    """Local search: flip each item in random order, keep the flip if it improves the objective.
    """
    legs = leg_lengths(inst, tour)
    W = inst.weight[picked].sum()
    improved = True
    while improved and time.time() < deadline:
        improved = False
        for i in np.random.permutation(inst.m):
            if time.time() > deadline:
                break
            if not picked[i] and W + inst.weight[i] > inst.capacity:
                continue
            picked[i] = not picked[i]
            v = evaluate(inst, tour, picked, legs)
            if v > value:
                value, improved = v, True
                W += inst.weight[i] if picked[i] else -inst.weight[i]
            else:
                picked[i] = not picked[i]
    return picked, value


class ACO:
    def __init__(self, inst, n_ants=20, alpha=1.0, beta=3.0, rho=0.1, k=15):
        self.inst = inst
        self.n_ants, self.alpha, self.beta, self.rho = n_ants, alpha, beta, rho
        n = inst.n
        # candidate list: k nearest neighbours for each city
        k = min(k, n - 1)
        _, nn = cKDTree.cKDTree(inst.coords).query(inst.coords, k=k + 1)
        self.cand = nn[:, 1:]
        self.eta = 1.0 / (inst.dist(np.arange(n)[:, None], self.cand) + 0.1)
        self.tau_max, self.tau_min = 1.0, 1.0 / (2 * n)
        self.tau = np.full((n, n), self.tau_max)

    def build_tour(self):
        inst, n = self.inst, self.inst.n
        visited = np.zeros(n , dtype=bool)
        tour = np.empty(n, dtype=int)
        cur = 0
        tour[0], visited[0] = 0, True
        for step in range(1, n):
            cands = self.cand[cur]
            free = ~visited[cands]
            if free.any():
                c = cands[free]
                w = (self.tau[cur, c] ** self.alpha) * (self.eta[cur][free] ** self.beta)
                nxt = c[np.searchsorted(np.cumsum(w), random.random() * w.sum())]
            else:       # all neighbours visited, pick nearest unvisited city
                rest = np.flatnonzero(~visited)
                nxt = rest[np.argmin(inst.dist(cur, rest))]
            tour[step], visited[nxt] = nxt, True
            cur = nxt
        return tour

    def deposit(self, tour):
        self.tau *= (1 - self.rho)
        a, b = tour, np.roll(tour, -1)
        self.tau[a, b] += self.rho * self.tau_max
        self.tau[b, a] += self.rho * self.tau_max
        np.clip(self.tau, self.tau_min, self.tau_max, out=self.tau)

def write_solution(inst, tour, picked, algname, start_time):
    fname = f"{inst.path}.{algname}.{int(start_time * 1000)}"
    with open(fname, "w") as f:
        f.write("[" + ",".join(str(c + 1) for c in tour) + "]\n")
        f.write("[" + ",".join(str(i + 1) for i in np.flatnonzero(picked)) + "]\n")
    return fname

def nearest_neighbour_tour(inst):
    """simple nearest neighbour heuristic to get a starting tour
    """
    visited = np.zeros(inst.n, dtype=bool)
    tour, cur = [0], 0
    visited[0] = True
    for _ in range(inst.n -1):
        rest = np.flatnonzero(~visited)
        cur = rest[np.argmin(inst.dist(cur, rest))]
        visited[cur] = True
        tour.append(cur)
    return np.array(tour)

def solve(path, time_limit=600, seed=0, algname="ACOTTP"):
    """Solves a TTP instance using Ant Colony Optimization and local search.
    """
    start = time.time()
    deadline = start + time_limit - 15
    random.seed(seed)
    np.random.seed(seed)

    inst = Instance(path)
    aco = ACO(inst)

    best_tour, best_picked, best_val = best_packing(inst, nearest_neighbour_tour(inst))
    print(f"nearest neighbour start: {best_val:.1f}")

    it = 0
    while time.time() < deadline - 0.2 * time_limit:
        it += 1
        it_best = (None, None, -math.inf)
        for _ in range(aco.n_ants):
            sol = best_packing(inst, aco.build_tour())
            if sol[2] > it_best[2]:
                it_best = sol
        if it_best[2] > best_val:
            best_tour, best_picked, best_val = it_best
            print(f"iter {it:4d}  new best {best_val:.1f}  "
                  f"({time.time() - start:.0f}s)")
        # deposit the best tour of this iteration every 5 iterations, otherwise deposit the best tour overall
        aco.deposit(best_tour if it % 5 == 0 else it_best[0])

    t, p, v = best_packing(inst, best_tour, thetas=(0.5, 1.0, 2.0, 4.0))
    if v > best_val:
        best_tour, best_picked, best_val = t, p, v
    best_picked, best_val = bitflip(inst, best_tour, best_picked.copy(), best_val, deadline)
    print(f"final: {best_val:.1f}  ({it} iterations, {time.time() - start:.0f}s)")
    print("written to", write_solution(inst, best_tour, best_picked, algname, start))
    return best_tour, best_picked, best_val

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("instance")
    ap.add_argument("--time", type=float, default=600, help="seconds")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    solve(args.instance, args.time, args.seed)


