"""Routing and packing for the CA2 ACO.

leg_lengths, evaluate, pack and best_packing are adapted from Danielcook234,
Nature-Inspired-TTP, src/pt2/__init__.py at b7d563e. See README.md.
"""
import math

import numpy as np
from scipy.spatial import cKDTree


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

    score = (inst.profit / inst.weight) ** theta / np.maximum(d_item, 1e-12)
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


class Instance:
    """NumPy view of the same validated problem used by the independent scorer."""
    def __init__(self, problem):
        if problem.renting_ratio is None:
            raise ValueError("This solver needs RENTING RATIO in the input header.")
        self.coords = np.asarray(problem.coordinates[1:])
        self.n, self.m = problem.city_count, problem.item_count
        self.capacity = problem.capacity
        self.vmax = problem.max_speed
        self.nu = (problem.max_speed - problem.min_speed) / self.capacity
        self.R = problem.renting_ratio
        self.weight = np.fromiter((i.weight for i in problem.items), dtype=np.int64)
        self.profit = np.fromiter((i.profit for i in problem.items), dtype=np.int64)
        self.item_city = np.fromiter((i.city - 1 for i in problem.items), dtype=np.intp)

    def dist(self, a, b):
        delta = self.coords[a] - self.coords[b]
        return np.ceil(np.hypot(delta[..., 0], delta[..., 1]))


class Colony:
    """Store pheromone only on edges that an ant can consult when drawing a move."""
    def __init__(self, inst, k=15):
        self.inst = inst
        self.tree = cKDTree(inst.coords)
        n = inst.n
        k = min(k, n - 1)
        _, neighbours = self.tree.query(inst.coords, k=k + 1)
        self.candidates = np.empty((n, k), dtype=np.intp)
        for city, row in enumerate(neighbours):
            # Some cities have identical coordinates, so self may not be first.
            self.candidates[city] = row[row != city][:k]
        distances = inst.dist(np.arange(n)[:, None], self.candidates)
        order = np.lexsort((self.candidates, distances), axis=1)
        self.greedy_order = np.take_along_axis(self.candidates, order, axis=1)
        self.boundary = distances[:, -1]
        self.visibility = (1.0 / (distances + 0.1)) ** 3
        self.tau = np.ones((n, k))
        self.minimum = 1.0 / (2 * n)

    def nearest_free(self, city, visited):
        """Match Daniel's CEIL_2D nearest city, including the lowest-ID tie break."""
        row = self.greedy_order[city]
        free = row[~visited[row]]
        if len(free):
            first = free[0]
            radius = self.inst.dist(city, first)
            if radius < self.boundary[city]:
                return first
        else:
            count = self.candidates.shape[1] + 1
            while not len(free):
                count = min(2 * count, self.inst.n)
                _, near = self.tree.query(self.inst.coords[city], k=count)
                free = near[~visited[near]]
            radius = self.inst.dist(city, free[0])
        near = np.asarray(self.tree.query_ball_point(self.inst.coords[city], radius))
        return near[~visited[near]].min()

    def tour(self, rng, *, greedy=False):
        """First use a nearest-neighbour tour. Later ants sample by pheromone and distance."""
        n = self.inst.n
        route = np.empty(n, dtype=np.intp)
        visited = np.zeros(n, dtype=bool)
        city = 0
        for step in range(n):
            route[step] = city
            visited[city] = True
            if step + 1 == n:
                break
            row = self.candidates[city]
            slots = np.flatnonzero(~visited[row])
            if greedy or not len(slots):
                city = self.nearest_free(city, visited)
            else:
                cumulative = np.cumsum(self.tau[city, slots] * self.visibility[city, slots])
                choice = cumulative.searchsorted(rng.random() * cumulative[-1])
                city = row[slots[min(choice, len(slots) - 1)]]
        return route

    def deposit(self, route):
        """Evaporate all stored edges and reinforce both directions along the tour."""
        prev_city = np.empty_like(route)
        next_city = np.empty_like(route)
        prev_city[route] = np.roll(route, 1)
        next_city[route] = np.roll(route, -1)
        self.tau *= 0.9
        self.tau += 0.1 * (self.candidates == prev_city[:, None])
        self.tau += 0.1 * (self.candidates == next_city[:, None])
        np.clip(self.tau, self.minimum, 1.0, out=self.tau)

    def shorten(self, route):
        """Try the single best candidate-edge 2-opt move. The depot stays first."""
        route = route.copy()
        n = len(route)
        steps = np.arange(n)
        position = np.empty_like(route)
        position[route] = steps
        # Cut (a,b) and (c,d); reverse b..c so the new edges are (a,c) and (b,d).
        a, b = route[:, None], np.roll(route, -1)[:, None]
        c = self.candidates[route]
        j = position[c]
        d = route[(j + 1) % n]
        legs = self.inst.dist(a, b)
        gain = legs + legs[j, 0] - self.inst.dist(a, c) - self.inst.dist(b, d)
        gain[j <= steps[:, None] + 1] = 0
        gain[0, j[0] == n - 1] = 0
        i, slot = np.unravel_index(gain.argmax(), gain.shape)
        if gain[i, slot] > 0:
            end = j[i, slot] + 1
            route[i + 1:end] = route[i + 1:end][::-1]
        return route


def improve_items(inst, solution, indices):
    """Try one-bit moves without replacement. Only the legs after pickup change speed."""
    tour, original, _ = solution
    picked = original.copy()
    legs = leg_lengths(inst, tour)
    loads = np.cumsum(np.bincount(inst.item_city[picked], weights=inst.weight[picked],
                                  minlength=inst.n)[tour])
    position = np.empty(inst.n, dtype=np.intp)
    position[tour] = np.arange(inst.n)
    accepted = 0
    for i in indices:
        sign = -1 if picked[i] else 1
        delta_weight = sign * inst.weight[i]
        if loads[-1] + delta_weight > inst.capacity:
            continue
        start = position[inst.item_city[i]]
        old_speed = inst.vmax - inst.nu * loads[start:]
        new_speed = old_speed - inst.nu * delta_weight
        delta_time = np.sum(legs[start:] * (1.0 / new_speed - 1.0 / old_speed))
        if sign * inst.profit[i] - inst.R * delta_time > 1e-8:
            picked[i] = not picked[i]
            loads[start:] += delta_weight
            accepted += 1
    return (tour, picked, evaluate(inst, tour, picked, legs)), accepted


def front_on_tour(problem, inst, tour, best_picked):
    """Keep the scalar winner and vary the load on its tour to sample two-objective choices."""
    route = tuple((tour + 1).tolist())
    def assess(bits):
        return problem.evaluate(route, bits.tobytes())

    choices = [assess(best_picked)]
    legs = leg_lengths(inst, tour)
    remaining = np.empty(inst.n)
    remaining[tour] = np.cumsum(legs[::-1])[::-1]
    priority = (inst.profit / inst.weight) / np.maximum(remaining[inst.item_city], 1e-12)
    mask = np.zeros(inst.m, dtype=bool)
    choices.append(assess(mask))
    total = 0
    threshold = 1
    for i in np.argsort(-priority, kind="stable"):
        if total + inst.weight[i] > inst.capacity:
            continue
        total += inst.weight[i]
        mask[i] = True
        if total * 8 >= threshold * inst.capacity:
            choices.append(assess(mask))
            threshold = int(total * 8 // inst.capacity) + 1
    choices.append(assess(mask))
    # At equal travel time consider highest profit first. A slower point must earn more.
    choices.sort(key=lambda s: (s.time, -s.profit))
    front = []
    for choice in choices:
        if not front or choice.profit > front[-1].profit:
            front.append(choice)
    return front
