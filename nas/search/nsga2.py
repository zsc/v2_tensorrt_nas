from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence


def dominates(a: Sequence[float], b: Sequence[float]) -> bool:
    """Return True if objective vector a dominates b (minimization)."""
    if len(a) != len(b):
        raise ValueError("Objective vectors must have same length.")
    le_all = True
    lt_any = False
    for ai, bi in zip(a, b, strict=True):
        if ai > bi:
            le_all = False
            break
        if ai < bi:
            lt_any = True
    return le_all and lt_any


def fast_non_dominated_sort(objs: list[Sequence[float]]) -> list[list[int]]:
    n = len(objs)
    S: list[list[int]] = [[] for _ in range(n)]
    n_dom = [0 for _ in range(n)]
    fronts: list[list[int]] = [[]]

    for p in range(n):
        for q in range(n):
            if p == q:
                continue
            if dominates(objs[p], objs[q]):
                S[p].append(q)
            elif dominates(objs[q], objs[p]):
                n_dom[p] += 1
        if n_dom[p] == 0:
            fronts[0].append(p)

    i = 0
    while fronts[i]:
        next_front: list[int] = []
        for p in fronts[i]:
            for q in S[p]:
                n_dom[q] -= 1
                if n_dom[q] == 0:
                    next_front.append(q)
        i += 1
        fronts.append(next_front)

    if not fronts[-1]:
        fronts.pop()
    return fronts


def crowding_distance(front: list[int], objs: list[Sequence[float]]) -> dict[int, float]:
    if not front:
        return {}
    m = len(objs[0])
    dist = {i: 0.0 for i in front}
    for k in range(m):
        front_sorted = sorted(front, key=lambda idx: float(objs[idx][k]))
        dist[front_sorted[0]] = float("inf")
        dist[front_sorted[-1]] = float("inf")
        f_min = float(objs[front_sorted[0]][k])
        f_max = float(objs[front_sorted[-1]][k])
        if f_max == f_min:
            continue
        for j in range(1, len(front_sorted) - 1):
            prev_v = float(objs[front_sorted[j - 1]][k])
            next_v = float(objs[front_sorted[j + 1]][k])
            dist[front_sorted[j]] += (next_v - prev_v) / (f_max - f_min)
    return dist


@dataclass(frozen=True)
class Nsga2Ranks:
    rank: dict[int, int]
    crowding: dict[int, float]


def assign_rank_and_crowding(objs: list[Sequence[float]]) -> Nsga2Ranks:
    fronts = fast_non_dominated_sort(objs)
    rank: dict[int, int] = {}
    crowding: dict[int, float] = {}
    for r, front in enumerate(fronts):
        for idx in front:
            rank[idx] = r
        cd = crowding_distance(front, objs)
        crowding.update(cd)
    return Nsga2Ranks(rank=rank, crowding=crowding)

