"""Replay synthetic embedding bags and compare full-precision fetch planners."""

import argparse
from collections import defaultdict
import csv
import heapq
import itertools
import math
import random
import statistics
import sys
import time


ROW_WIDTH = 256
ROW_BYTES = ROW_WIDTH * 4
BAG_SIZE = 32
TOLERANCE = 1e-15


def row_error(row):
    # Match the synthetic FP32 table in baselines.h.
    values = [((row * 2654435761 + col * 40503) & 1023) / 1024 - 0.5
              for col in range(ROW_WIDTH)]
    scale = max(map(abs, values)) / 127
    return max(abs(value - round(value / scale) * scale) for value in values)


def independent(bags, budget):
    selected = set()
    for bag in bags:
        excess = sum(bag.values()) - budget
        for row in sorted(bag, key=bag.get, reverse=True):
            if excess <= TOLERANCE:
                break
            selected.add(row)
            excess -= bag[row]
    return selected


def reuse(bags, budget):
    selected = set()
    for bag in bags:
        unrefined = {row: error for row, error in bag.items() if row not in selected}
        excess = sum(unrefined.values()) - budget
        if excess <= TOLERANCE:
            continue
        for row in sorted(unrefined, key=unrefined.get, reverse=True):
            selected.add(row)
            excess -= unrefined[row]
            if excess <= TOLERANCE:
                break
    return selected


def prune(bags, budget):
    selected = independent(bags, budget)
    remaining = [sum(error for row, error in bag.items() if row not in selected)
                 for bag in bags]
    edges = incidence(bags)
    # Try dropping rows with the smallest initial total contribution first.
    for row in sorted(selected, key=lambda row: (sum(error for _, error in edges[row]), row)):
        if all(remaining[bag] + error <= budget for bag, error in edges[row]):
            selected.remove(row)
            for bag, error in edges[row]:
                remaining[bag] += error
    return selected


def incidence(bags):
    edges = defaultdict(list)
    for index, bag in enumerate(bags):
        for row, error in bag.items():
            edges[row].append((index, error))
    return edges


def shared_first(bags, budget):
    edges = incidence(bags)
    deficit = [max(0, sum(bag.values()) - budget) for bag in bags]
    selected = set()

    def savings(row):
        gains = [min(deficit[bag], error) for bag, error in edges[row]]
        # Count only the benefit beyond the best individual bag.
        return sum(gains) - max(gains)

    shared = (row for row, uses in edges.items() if len(uses) > 1)
    for row in sorted(shared, key=lambda row: (-savings(row), row)):
        if savings(row) <= TOLERANCE:
            continue
        selected.add(row)
        for bag, error in edges[row]:
            deficit[bag] = max(0, deficit[bag] - error)

    for index, bag in enumerate(bags):
        for row in sorted(bag, key=bag.get, reverse=True):
            if deficit[index] <= TOLERANCE:
                break
            if row in selected:
                continue
            selected.add(row)
            for affected, error in edges[row]:
                deficit[affected] = max(0, deficit[affected] - error)
    return selected


def joint(bags, budget, strategy):
    deficit = [max(0, sum(bag.values()) - budget) for bag in bags]
    edges = incidence(bags)

    def score(row):
        return sum(min(deficit[bag], error) for bag, error in edges[row])

    def select(row):
        selected.add(row)
        for bag, error in edges[row]:
            deficit[bag] = max(0, deficit[bag] - error)

    selected = set()
    if strategy == "static":
        for row in sorted(edges, key=lambda row: (-score(row), row)):
            if score(row) > TOLERANCE:
                select(row)
    elif strategy == "rescan":
        candidates = set(edges)
        while candidates:
            value, neg_row = max((score(row), -row) for row in candidates)
            if value <= TOLERANCE:
                break
            row = -neg_row
            candidates.remove(row)
            select(row)
    else:
        queue = [(-score(row), row) for row in edges]
        heapq.heapify(queue)
        while queue:
            _, row = heapq.heappop(queue)
            value = score(row)
            if value <= TOLERANCE:
                continue
            # Cached scores upper-bound current scores as deficits only fall.
            if queue and (-value, row) > queue[0]:
                heapq.heappush(queue, (-value, row))
            else:
                select(row)
    return selected


def workload(seed, alpha, ids_per_batch, batches, errors):
    rng = random.Random(seed)
    rows = list(range(len(errors)))
    distribution = list(itertools.accumulate((rank + 1) ** -alpha for rank in rows))
    for _ in range(batches):
        ids = rng.choices(rows, cum_weights=distribution, k=ids_per_batch)
        bags = []
        for start in range(0, len(ids), BAG_SIZE):
            bag = defaultdict(float)
            for row in ids[start:start + BAG_SIZE]:
                bag[row] += rng.random() * errors[row] / BAG_SIZE
            bags.append(dict(bag))
        yield bags


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batches", type=int, default=12)
    parser.add_argument("--rescan", action="store_true", help="run the slow reference at 1,024 IDs")
    args = parser.parse_args()
    if args.batches < 1:
        parser.error("--batches must be positive")
    # synthetic_value repeats every 1,024 row IDs.
    period = [row_error(row) for row in range(1024)]
    errors = [period[row % len(period)] for row in range(100_000)]

    writer = csv.writer(sys.stdout)
    writer.writerow(["ids", "alpha", "budget_fraction", "planner",
                     "mean_pcie_bytes", "median_planner_ms", "max_bound"])
    for ids, alpha in itertools.product((1024, 8192), (0.6, 1.0, 1.2)):
        batches = list(workload(42, alpha, ids, args.batches, errors))
        reference = statistics.median(sum(bag.values()) for batch in batches for bag in batch)
        for fraction in (0.10, 0.40, 0.70):
            budget = fraction * reference
            planners = {"independent": independent, "reuse": reuse, "prune": prune,
                        "shared_first": shared_first}
            for strategy in ("static", "lazy", "rescan"):
                if strategy != "rescan" or (args.rescan and ids == 1024):
                    planners[strategy] = lambda bags, limit, mode=strategy: joint(bags, limit, mode)
            results = {name: [] for name in planners}
            for index, batch in enumerate(batches):
                names = list(planners)
                offset = index % len(names)
                selected = {}
                for name in names[offset:] + names[:offset]:
                    start = time.perf_counter_ns()
                    rows = planners[name](batch, budget)
                    elapsed = (time.perf_counter_ns() - start) / 1e6
                    bound = max(math.fsum(error for row, error in bag.items() if row not in rows)
                                for bag in batch)
                    if bound > budget + BAG_SIZE * TOLERANCE:
                        raise ValueError(f"{name} exceeded budget {budget}: {bound}")
                    selected[name] = rows
                    results[name].append((len(rows) * ROW_BYTES, elapsed, bound))
                if "rescan" in selected and selected["rescan"] != selected["lazy"]:
                    raise ValueError("Lazy greedy disagrees with full rescoring")
            for name, samples in results.items():
                bytes_, times, bounds = zip(*samples)
                writer.writerow([ids, alpha, fraction, name, round(statistics.mean(bytes_)),
                                 round(statistics.median(times), 6), max(bounds)])
            sys.stdout.flush()


if __name__ == "__main__":
    main()
