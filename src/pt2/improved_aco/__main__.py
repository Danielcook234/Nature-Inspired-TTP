"""Run Daniel's ACO variant on one GECCO 2019 instance or all nine; see README.md."""
import argparse
import csv
import json
import math
import re
import sys
import tempfile
from datetime import datetime
from pathlib import Path
from time import perf_counter

import numpy as np

from .operators import Colony, Instance, best_packing, evaluate, front_on_tour, improve_items
from .problem import LIMITS, PARETO_COLUMNS, load_problem, write_front, write_solution_scores


def read_daniel_solution(problem, path):
    """Read Daniel's two bracketed ID lists; validate the complete tour and every pickup."""
    rows = [s for s in path.read_text().splitlines() if s.strip()]
    if len(rows) != 2:
        raise ValueError(f"{path.name}: expected a route and a list of picked item positions.")
    route, indices = map(json.loads, rows)
    if not isinstance(route, list) or not isinstance(indices, list):
        raise ValueError(f"{path.name}: expected two lists.")
    if (any(type(i) is not int or not 1 <= i <= problem.item_count for i in indices)
            or len(indices) != len(set(indices))):
        raise ValueError(f"{path.name}: invalid or duplicate item position.")
    picked = np.zeros(problem.item_count, dtype=bool)
    picked[np.asarray(indices, dtype=np.intp) - 1] = True
    checked = problem.evaluate(route, picked.tobytes())
    return np.asarray(route) - 1, picked, checked.score


def solve(problem, seed, ants, rounds, flips, two_opt, incumbent=None):
    """Build tours, search for a high net score, then evaluate feasible load alternatives."""
    rng = np.random.default_rng(seed)
    inst = Instance(problem)
    colony = Colony(inst)
    best = best_packing(inst, colony.tour(rng, greedy=True))
    start_score = best[2]
    if incumbent is not None and incumbent[2] > best[2]:
        best = incumbent
    for iteration in range(1, rounds + 1):
        round_best = max((best_packing(inst, colony.tour(rng)) for _ in range(ants)),
                         key=lambda solution: solution[2])
        if round_best[2] > best[2]:
            best = round_best
        # Follow the actual upstream deposit rule (its inline comment reverses it).
        colony.deposit(best[0] if iteration % 5 == 0 else round_best[0])

    repacked = best_packing(inst, best[0], thetas=(0.5, 1.0, 2.0, 4.0))
    if repacked[2] > best[2]:
        best = repacked
    before_flips = best[2]
    indices = rng.choice(inst.m, size=min(flips, inst.m), replace=False)
    improved, accepted = improve_items(inst, best, indices)
    control_score = improved[2]
    shortcut_score = None
    route = improved[0]
    best_fixed = None
    for _ in range(two_opt):
        next_route = colony.shorten(route)
        if np.array_equal(next_route, route):
            break
        route = next_route
        # A shorter route can carry heavy items for longer. Check the actual score
        # after EACH reversal, retaining the original bags as a valid alternative.
        fixed = (route, improved[1], evaluate(inst, route, improved[1]))
        if best_fixed is None or fixed[2] > best_fixed[2]:
            best_fixed = fixed
    if best_fixed is not None:
        repacked = best_packing(inst, best_fixed[0], thetas=(0.5, 1.0, 2.0, 4.0))
        candidate = max((best_fixed, repacked), key=lambda s: s[2])
        candidate, candidate_accepted = improve_items(inst, candidate, indices)
        shortcut_score = candidate[2]
        if shortcut_score > control_score:
            improved, accepted = candidate, candidate_accepted
    front = front_on_tour(problem, inst, improved[0], improved[1])
    best_score = max(s.score for s in front)
    if best_score + 1e-5 < improved[2] or improved[2] + 1e-5 < before_flips:
        raise ValueError("Net score decreased during local search or front construction.")
    # The project scorer uses a city-by-city loop; the ACO uses NumPy arrays.
    rescored = problem.evaluate(tuple((improved[0] + 1).tolist()), improved[1].tobytes())
    if not math.isclose(rescored.score, improved[2], rel_tol=1e-10, abs_tol=1e-5):
        raise ValueError("The independent scorer disagrees with the ACO.")
    return front, (start_score, before_flips, control_score, shortcut_score, improved[2],
                   best_score, accepted, colony.tau.nbytes)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--all", action="store_true", help="run the nine official inputs from --data-dir")
    mode.add_argument("--instance", type=Path, help="one input; the default is a280-n279")
    parser.add_argument("--data-dir", type=Path, help="directory with the nine official .txt files")
    parser.add_argument("--ants", type=int, default=4, help="tours per round")
    parser.add_argument("--rounds", type=int, default=2, help="pheromone updates per instance")
    parser.add_argument("--flips", type=int, default=128, help="maximum item flips tried in the final search")
    parser.add_argument("--two-opt", type=int, default=4, help="route reversals to try; 0 disables this comparison")
    parser.add_argument("--start-from", type=Path, help="Daniel's saved two-line solution for this same instance")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--team", default="DanielACO", help="output filename prefix")
    parser.add_argument("--out", type=Path, help="a new output folder")
    args = parser.parse_args()
    if args.start_from and not args.instance:
        parser.error("--start-from requires one explicit --instance.")
    if min(args.ants, args.rounds) < 1 or min(args.flips, args.seed, args.two_opt) < 0:
        parser.error("ants and rounds must be positive; flips, two-opt and seed must be nonnegative.")
    if not re.fullmatch(r"[A-Za-z0-9-]+", args.team):
        parser.error("Use letters, digits or hyphens for the team prefix.")
    if args.all and args.data_dir is None:
        parser.error("--all requires --data-dir pointing to the official GECCO files.")
    data = args.data_dir
    paths = [data / (name + ".txt") for name in LIMITS] if args.all else [
        args.instance or Path(__file__).resolve().parents[1] / "a280_n279_bounded-strongly-corr_02.ttp"]
    target = args.out or Path.cwd() / "runs" / datetime.now().strftime("daniel-aco-%Y%m%d-%H%M%S-%f")
    target = target.resolve()
    if target.exists():
        parser.error(f"Output directory already exists: {target}")
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
        staging = Path(tmp) / "results"
        staging.mkdir()
        with (staging / "summary.csv").open("w", newline="") as summary_file, \
             (staging / "pareto_solutions.csv").open("w", newline="") as scores_file:
            summary, scores = csv.writer(summary_file), csv.writer(scores_file)
            summary.writerow(["instance", "seed", "ants_per_round", "rounds", "flip_budget", "two_opt_budget",
                              "input_solution_score", "initial_score", "before_flips", "control_net_score", "two_opt_net_score",
                              "retained_net_score", "best_net_score",
                              "accepted_flips", "pheromone_bytes", "exported_solutions", "seconds"])
            scores.writerow(PARETO_COLUMNS)
            for path in paths:
                start = perf_counter()
                problem = load_problem(path)
                incumbent = read_daniel_solution(problem, args.start_from) if args.start_from else None
                front, stats = solve(problem, args.seed, args.ants, args.rounds, args.flips,
                                     args.two_opt, incumbent)
                saved = write_front(staging, args.team, problem.name, front)
                write_solution_scores(scores, problem, args.seed, saved)
                seconds = perf_counter() - start
                summary.writerow([problem.name, args.seed, args.ants, args.rounds, args.flips, args.two_opt,
                                  incumbent[2] if incumbent is not None else None, *stats,
                                  len(saved), round(seconds, 3)])
                print(f"{problem.name}: {len(saved)} trade-offs, best net score {stats[5]:,.2f}, "
                      f"{seconds:.1f} s", flush=True)
        staging.rename(target)
    print(f"Results: {target}", flush=True)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError) as error:
        sys.exit(f"Cannot complete run: {error}")
