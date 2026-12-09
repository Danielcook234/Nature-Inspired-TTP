"""TTP input, independent evaluation and competition output."""
from dataclasses import dataclass
from math import ceil, hypot, isfinite
from pathlib import Path


@dataclass(frozen=True, slots=True)
class Item:
    """An item and the city where it can be picked up."""
    id: int
    profit: int
    weight: int
    city: int


@dataclass(frozen=True, slots=True)
class Solution:
    """An evaluated route and packing plan."""
    route: tuple
    packing: bytes
    time: float
    profit: int
    weight: int
    score: float | None = None


LIMITS = {
    "a280-n279": 100, "a280-n1395": 100, "a280-n2790": 100,
    "fnl4461-n4460": 50, "fnl4461-n22300": 50, "fnl4461-n44600": 50,
    "pla33810-n33809": 20, "pla33810-n169045": 20, "pla33810-n338090": 20,
}
PARETO_COLUMNS = ["instance", "seed", "solution_index", "travel_time", "profit", "weight",
                  "renting_ratio", "score"]


@dataclass
class Problem:
    """A validated CEIL_2D competition instance."""
    name: str
    city_count: int
    item_count: int
    capacity: int
    min_speed: float
    max_speed: float
    coordinates: tuple
    items: tuple
    renting_ratio: float

    def score(self, profit, travel_time):
        """Return the profit after renting charges."""

        rental_cost = self.renting_ratio * travel_time
        return profit - rental_cost

    def evaluate(self, route, packing):
        """Score a complete decision independently of the vectorised ACO."""
        route = tuple(route)
        if (len(route) != self.city_count or route[0] != 1
                or len(set(route)) != self.city_count or min(route) != 1
                or max(route) != self.city_count
                or any(type(city) is not int for city in route)):
            raise ValueError("A route must start at 1 and visit every city exactly once.")
        if len(packing) != self.item_count:
            raise ValueError("The packing plan must have one bit per item row.")
        packing = bytes(packing)
        if max(packing, default=0) > 1:
            raise ValueError("Packing entries must be 0 or 1.")


        weight_at_city = [0] * (self.city_count + 1)
        profit = 0
        for take, item in zip(packing, self.items):
            if take:
                weight_at_city[item.city] += item.weight
                profit += item.profit
        if sum(weight_at_city) > self.capacity:
            raise ValueError("The requested items exceed the knapsack capacity.")

        carried = 0
        time = 0.0
        for step, city in enumerate(route):
            carried += weight_at_city[city]  # Pick up items before leaving this city
            speed = self.max_speed - (carried / self.capacity) * (self.max_speed - self.min_speed)
            next_city = route[(step + 1) % self.city_count]  # The last leg returns to the depot
            x1, y1 = self.coordinates[city]
            x2, y2 = self.coordinates[next_city]
            distance = ceil(hypot(x2 - x1, y2 - y1))
            time += distance / speed


        score = self.score(profit, time)
        return Solution(route, packing, time, profit, carried, score=score)

def load_problem(path):
    """Read and validate cities, items, capacity and speed from a TTP instance."""
    path = Path(path)
    header = {}
    coordinates = [None]  # City IDs start at 1
    items = []
    item_ids = set()
    section = "header"
    with path.open(encoding="utf-8-sig") as source:
        for line_number, line in enumerate(source, start=1):
            line = line.strip()
            if not line:
                continue
            if line.upper() == "EOF":
                break
            if line.upper().startswith("NODE_COORD_SECTION"):
                section = "cities"
                continue
            if line.upper().startswith(("ITEMS SECTION", "ITEMS_SECTION")):
                section = "items"
                continue
            try:
                if section == "header":
                    key, value = line.split(":", 1)
                    header[key.strip().upper()] = value.strip()
                elif section == "cities":
                    index, x, y = line.split()
                    if int(index) != len(coordinates):
                        raise ValueError("city IDs must be listed as 1, 2, ..., n")
                    xy = (float(x), float(y))
                    if not all(map(isfinite, xy)):
                        raise ValueError("each coordinate must be finite")
                    coordinates.append(xy)
                else:
                    number, profit, weight, city = map(int, line.split())
                    if number < 1 or number in item_ids:
                        raise ValueError("item IDs must be positive and unique")
                    if not 1 <= city < len(coordinates) or profit < 0 or weight <= 0:
                        raise ValueError("check the item city, profit and weight")
                    items.append(Item(number, profit, weight, city))
                    item_ids.add(number)
            except ValueError as error:
                raise ValueError(f"{path.name}, line {line_number}: {error}") from error

    try:
        n = int(header["DIMENSION"])
        m = int(header["NUMBER OF ITEMS"])
        capacity = int(header["CAPACITY OF KNAPSACK"])
        low = float(header["MIN SPEED"])
        high = float(header["MAX SPEED"])
        edge_type = header["EDGE_WEIGHT_TYPE"]

        renting_ratio = float(header["RENTING RATIO"])
    except (KeyError, ValueError) as error:
        raise ValueError(f"{path.name}: missing or invalid instance header ({error}).") from error
    if n < 2 or m < 0 or len(coordinates) != n + 1 or len(items) != m:
        raise ValueError(f"{path.name}: city or item count does not match the header.")
    if edge_type != "CEIL_2D" or capacity <= 0 or not (0 < low <= high and isfinite(high)):
        raise ValueError(f"{path.name}: require CEIL_2D, positive capacity and valid speeds.")
    if not isfinite(renting_ratio) or renting_ratio < 0:
        raise ValueError(f"{path.name}: RENTING RATIO must be finite and non-negative.")

    return Problem(path.stem, n, m, capacity, low, high, tuple(coordinates), tuple(items),
                   renting_ratio)

def write_front(folder, team, name, front):
    """Write paired decisions (.x) and objectives (.f) in competition format."""
    limit = LIMITS.get(name, len(front))
    if len(front) > limit:
        # Sample the time-sorted front evenly while preserving both endpoints.
        last = len(front) - 1
        front = [front[round(i * last / (limit - 1))] for i in range(limit)]
    prefix = f"{team}_{name}"
    with (folder / (prefix + ".x")).open("w", encoding="ascii") as decisions, \
         (folder / (prefix + ".f")).open("w", encoding="ascii") as objectives:
        for s in front:
            decisions.write(" ".join(map(str, s.route)) + "\n")
            # Bit j indicates whether to pick up the item in input row j.
            bits = ("1" if bit else "0" for bit in s.packing)
            decisions.write(" ".join(bits) + "\n\n")
            objectives.write(f"{s.time:.17g} {s.profit}\n")
    return front


def write_solution_scores(writer, problem, seed, front):
    """Put the time, profit and net score of each actual solution on one CSV row."""
    for index, solution in enumerate(front, start=1):
        writer.writerow([problem.name, seed, index, solution.time, solution.profit, solution.weight,
                         problem.renting_ratio, solution.score])
