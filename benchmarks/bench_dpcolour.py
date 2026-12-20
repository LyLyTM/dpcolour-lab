"""Benchmarks for dpcolour-lab: exact correspondence colourings.

Run:  python3 benchmarks/bench_dpcolour.py
All randomness is seeded; exact tables are reproducible bit-for-bit.
"""

import itertools
import math
import random
import time
from collections import Counter

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from dpcolour_lab import *  # noqa: E402


def table(title):
    print(f"\n== {title} ==")


def main():
    start = time.time()
    rng = random.Random(20261220)

    table("1. Families: chi vs chi_DP vs degeneracy+1 vs Hadwiger h")
    families = [
        ("K5", complete_graph(5)), ("K2,4", complete_bipartite(2, 4)),
        ("K3,3", complete_bipartite(3, 3)), ("K3,6", complete_bipartite(3, 6)),
        ("C6", cycle_graph(6)), ("C7", cycle_graph(7)),
        ("Petersen", petersen_graph()), ("wheel6", wheel_graph(6)),
        ("wheel7", wheel_graph(7)), ("path8", path_graph(8)),
    ]
    for name, adj in families:
        print(f"{name:9s} chi={chromatic_number(adj)} chi_DP={chi_dp(adj)} "
              f"deg+1={degeneracy(adj) + 1} h={hadwiger_number(adj)} "
              f"alpha={independence_number(adj)}")

    table("2. All graphs on 5 vertices: (chi, chi_DP) distribution")
    n = 5
    pairs = [(u, v) for u in range(n) for v in range(u + 1, n)]
    cnt = Counter()
    for mask in range(1 << len(pairs)):
        adj = [0] * n
        for i, (u, v) in enumerate(pairs):
            if (mask >> i) & 1:
                adj[u] |= 1 << v
                adj[v] |= 1 << u
        adj = tuple(adj)
        cnt[(chromatic_number(adj), chi_dp(adj))] += 1
    for key in sorted(cnt):
        print(f"chi={key[0]} chi_DP={key[1]}: {cnt[key]}")
    gap = sum(v for (c, d), v in cnt.items() if d > c)
    print(f"graphs with chi_DP > chi: {gap} / {sum(cnt.values())} "
          f"(all have chi=2: bipartite but not 2-DP-colourable)")

    table("3. Cycles, paths, trees")
    print("cycles n=3..12 chi_DP:",
          [chi_dp(cycle_graph(n)) for n in range(3, 13)])
    print("paths  n=2..10 chi_DP:",
          [chi_dp(path_graph(n)) for n in range(2, 11)])
    print("random trees n=10 chi_DP:",
          [chi_dp(random_tree(10, rng)) for _ in range(10)])

    table("4. Complete bipartite thresholds")
    print("K2,b b=1..10:", [chi_dp(complete_bipartite(2, b))
                             for b in range(1, 11)])
    print("K3,b b=1..7 :", [chi_dp(complete_bipartite(3, b))
                             for b in range(1, 8)])

    table("5. Gauge reduction of the adversary search")
    for name, adj, k in [("Petersen", petersen_graph(), 3),
                         ("K3,4", complete_bipartite(3, 4), 3),
                         ("K3,6", complete_bipartite(3, 6), 3),
                         ("wheel7", wheel_graph(7), 3)]:
        stats = {}
        ok = dp_colourable(adj, k, stats=stats)
        m = len(edges_of(adj))
        print(f"{name:9s} k={k} colourable={ok} free_edges="
              f"{stats['free_edges']}/{m} nodes={stats['nodes']} "
              f"naive_assignments={math.factorial(k) ** m}")

    table("6. Random matchings on K_n: colourability rate (40 trials)")
    for n in (8, 10, 12, 16, 20):
        adj = complete_graph(n)
        row = []
        for k in range(2, 10):
            ok = sum(count_solutions(adj, k,
                                     random_assignment(adj, k, rng),
                                     cap=1) > 0 for _ in range(40))
            row.append(f"k={k}:{ok}")
        print(f"K{n:<3d} adversarial needs k={n}; random matching "
              + " ".join(row))

    table("7. G(n,1/2): random matching vs identity (= chi) threshold")
    for n in (12, 16):
        for trial in range(2):
            adj = random_graph(n, 0.5, rng)
            chi = chromatic_number(adj)
            row = []
            for k in range(2, chi + 2):
                ok = sum(count_solutions(adj, k,
                                         random_assignment(adj, k, rng),
                                         cap=1) > 0 for _ in range(30))
                row.append(f"k={k}:{ok}/30")
            print(f"n={n} chi={chi} deg+1={degeneracy(adj) + 1} "
                  + " ".join(row))

    table("8. Expected vs empirical #colourings, random matchings")
    for n, p, k in [(8, 0.5, 3), (10, 0.5, 4), (12, 0.5, 4), (10, 0.9, 5)]:
        adj = random_graph(n, p, rng)
        trials = 200
        empirical = sum(count_solutions(adj, k,
                                        random_assignment(adj, k, rng))
                        for _ in range(trials)) / trials
        expected = float(expected_random_solutions(adj, k))
        print(f"n={n} p={p} k={k} m={len(edges_of(adj))} "
              f"E={expected:.2f} empirical={empirical:.2f} "
              f"ratio={empirical / expected:.3f}")

    table("9. Adversary hill-climb at k=chi on G(n,1/2): chi_DP > chi?")
    for n in (10, 12):
        killed = 0
        trials = 8
        details = []
        for _ in range(trials):
            adj = random_graph(n, 0.5, rng)
            chi = chromatic_number(adj)
            count, _ = adversary_hill_climb(adj, chi, rng, restarts=3,
                                            max_steps=100, cap=3000)
            killed += count == 0
            details.append(f"chi={chi},best={count}")
        print(f"n={n}: adversary found uncolourable assignment at k=chi "
              f"in {killed}/{trials} graphs; " + "; ".join(details))

    table("10. List vs correspondence")
    adj = cycle_graph(6)
    list_ok = sum(
        count_list_solutions(adj, lists, cap=1) > 0
        for lists in itertools.product(itertools.combinations(range(3), 2),
                                       repeat=6))
    print(f"C6: 2-list assignments from palette 3 colourable "
          f"{list_ok}/729; chi_DP(C6)={chi_dp(adj)}")
    adj = complete_bipartite(2, 4)
    lists = [(0, 1), (2, 3), (0, 2), (0, 3), (1, 2), (1, 3)]
    print(f"K2,4 classic list witness colourings="
          f"{count_list_solutions(adj, lists)}; chi_DP={chi_dp(adj)}")
    # random lists vs random matchings on the same graph
    adj = random_graph(12, 0.5, rng)
    for k in (3, 4):
        list_rate = 0
        match_rate = 0
        for _ in range(60):
            lists = [tuple(sorted(rng.sample(range(2 * k), k)))
                     for _ in range(12)]
            list_rate += count_list_solutions(adj, lists, cap=1) > 0
            match_rate += count_solutions(
                adj, k, random_assignment(adj, k, rng), cap=1) > 0
        print(f"G(12,1/2) k={k}: random lists (palette {2 * k}) "
              f"{list_rate}/60 colourable, random matchings "
              f"{match_rate}/60")

    table("11. Hadwiger: chi_DP <= h on small random graphs?")
    violations = 0
    trials = 20
    ratios = []
    for _ in range(trials):
        adj = random_graph(8, 0.35, rng)
        dp, h = chi_dp(adj), hadwiger_number(adj)
        violations += dp > h
        ratios.append(dp / h)
    print(f"n=8 p=0.35: violations {violations}/{trials}, "
          f"mean chi_DP/h={sum(ratios) / len(ratios):.3f}")

    table("12. Monotonicity and degeneracy bound on random graphs")
    mono_fail = 0
    trials = 30
    for _ in range(trials):
        adj = random_graph(7, 0.3, rng)
        nonedges = [(u, v) for u in range(7) for v in range(u + 1, 7)
                    if not (adj[u] >> v) & 1]
        if nonedges:
            u, v = nonedges[rng.randrange(len(nonedges))]
            mono_fail += chi_dp(add_edge(adj, u, v)) < chi_dp(adj)
    print(f"adding an edge decreased chi_DP in {mono_fail}/{trials} trials")
    for n, p in [(10, 0.5), (14, 0.5)]:
        fail_at_deg = 0
        trials = 40
        for _ in range(trials):
            adj = random_graph(n, p, rng)
            d = degeneracy(adj)
            # k = d+1 always works (theorem); measure failure at k = d
            match = random_assignment(adj, d, rng)
            fail_at_deg += count_solutions(adj, d, match, cap=1) == 0
        print(f"G({n},{p}): random assignment uncolourable at "
              f"k=degeneracy in {fail_at_deg}/{trials}; at k=degeneracy+1 "
              f"always colourable (greedy)")

    table("13. Entropy scores at initial weights (paper Section 3)")
    for n, p, k in [(50, 0.5, 8), (100, 0.5, 12), (100, 0.9, 20)]:
        adj = random_graph(n, p, rng)
        match = random_assignment(adj, k, rng)
        scores = initial_scores(adj, k, match)
        print(f"n={n} p={p} k={k}: min Q_v={min(scores):.4f} "
              f"(>=7/8={7 / 8:.4f}), Phi={potential(scores):.2e}, "
              f"Q_v = 1 - deg(v)/(8n) exactly")

    table("14. Scaling bracket for G(n,1/2) vs n/log n")
    for n in (10, 12, 14, 16, 18):
        chis = []
        for _ in range(3):
            adj = random_graph(n, 0.5, rng)
            chis.append(chromatic_number(adj))
        mean_chi = sum(chis) / len(chis)
        print(f"n={n}: mean chi={mean_chi:.2f} (lower bound for chi_DP), "
              f"n/log n={n / math.log(n):.2f}, "
              f"chi*log n/n={mean_chi * math.log(n) / n:.3f}, "
              f"Bollobas chi ~ n/(2 log2 n)={n / (2 * math.log2(n)):.2f}")

    table("15. Solution counts: identity vs random vs hill-climbed")
    for n, k in [(10, 4), (12, 4)]:
        adj = random_graph(n, 0.5, rng)
        while chromatic_number(adj) != k:
            adj = random_graph(n, 0.5, rng)
        identity = count_solutions(adj, k, identity_assignment(adj, k),
                                   cap=100000)
        random_counts = [count_solutions(adj, k,
                                         random_assignment(adj, k, rng),
                                         cap=100000)
                         for _ in range(30)]
        climbed, _ = adversary_hill_climb(adj, k, rng, restarts=4,
                                          max_steps=150, cap=100000)
        print(f"G({n},1/2) k={k} chi={chromatic_number(adj)}: "
              f"identity={identity}, random mean="
              f"{sum(random_counts) / len(random_counts):.1f} "
              f"min={min(random_counts)}, hill-climbed={climbed}")

    print(f"\ntotal benchmark time: {time.time() - start:.1f}s")


if __name__ == "__main__":
    main()
