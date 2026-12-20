import itertools
import random
import unittest
from collections import Counter
from fractions import Fraction

from dpcolour_lab import *


class TestColouringOracle(unittest.TestCase):
    def test_count_matches_brute_force(self):
        rng = random.Random(11)
        for n, p, k in [(6, 0.5, 3), (7, 0.4, 3), (8, 0.6, 4), (6, 0.9, 2)]:
            adj = random_graph(n, p, rng)
            match = random_assignment(adj, k, rng)
            self.assertEqual(count_solutions(adj, k, match),
                             brute_count_solutions(adj, k, match))

    def test_identity_count_is_proper_colourings(self):
        # P_n with k colours: k (k-1)^(n-1); C_n: (k-1)^n + (-1)^n (k-1)
        self.assertEqual(
            count_solutions(path_graph(6), 3,
                            identity_assignment(path_graph(6), 3)),
            3 * 2 ** 5)
        self.assertEqual(
            count_solutions(cycle_graph(6), 3,
                            identity_assignment(cycle_graph(6), 3)),
            2 ** 6 + 2)
        self.assertEqual(
            count_solutions(complete_graph(5), 5,
                            identity_assignment(complete_graph(5), 5)),
            120)

    def test_find_solution_valid(self):
        rng = random.Random(3)
        adj = random_graph(10, 0.5, rng)
        match = random_assignment(adj, 5, rng)
        sel = find_solution(adj, 5, match)
        self.assertIsNotNone(sel)
        self.assertEqual(conflict_count(adj, match, sel), 0)

    def test_relabel_invariance(self):
        rng = random.Random(5)
        adj = random_graph(8, 0.5, rng)
        match = random_assignment(adj, 3, rng)
        sigmas = []
        for _ in range(8):
            s = list(range(3))
            rng.shuffle(s)
            sigmas.append(tuple(s))
        relabelled = relabel_assignment(adj, 3, match, sigmas)
        self.assertEqual(count_solutions(adj, 3, match),
                         count_solutions(adj, 3, relabelled))

    def test_gauge_normalise_tree_identity(self):
        rng = random.Random(6)
        adj = random_graph(9, 0.5, rng)
        match = random_assignment(adj, 4, rng)
        normalised, _ = gauge_normalise(adj, 4, match)
        for e in spanning_forest(adj):
            self.assertEqual(normalised[e], (0, 1, 2, 3))
        self.assertEqual(count_solutions(adj, 4, match),
                         count_solutions(adj, 4, normalised))

    def test_expected_random_solutions_exact(self):
        adj = complete_graph(4)
        self.assertEqual(expected_random_solutions(adj, 2),
                         Fraction(2 ** 4) * Fraction(1, 2) ** 6)
        rng = random.Random(9)
        adj = random_graph(7, 0.5, rng)
        trials = 400
        empirical = sum(
            count_solutions(adj, 3, random_assignment(adj, 3, rng))
            for _ in range(trials)) / trials
        expected = float(expected_random_solutions(adj, 3))
        self.assertAlmostEqual(empirical, expected, delta=0.35 * expected)


class TestExactChiDP(unittest.TestCase):
    def test_complete_graphs(self):
        for n in range(1, 8):
            self.assertEqual(chi_dp(complete_graph(n)), n)

    def test_cycles_need_three(self):
        # even cycles are 2-choosable but NOT 2-DP-colourable
        for n in range(4, 13):
            self.assertEqual(chi_dp(cycle_graph(n)), 3)

    def test_trees_and_paths(self):
        rng = random.Random(2)
        for n in range(2, 11):
            self.assertEqual(chi_dp(random_tree(n, rng)), 2)
            self.assertEqual(chi_dp(path_graph(n)), 2)

    def test_complete_bipartite_thresholds(self):
        self.assertEqual([chi_dp(complete_bipartite(2, b))
                          for b in range(1, 9)],
                         [2, 3, 3, 3, 3, 3, 3, 3])
        self.assertEqual([chi_dp(complete_bipartite(3, b))
                          for b in range(1, 8)],
                         [2, 3, 3, 3, 3, 4, 4])

    def test_petersen_and_wheels(self):
        self.assertEqual(chromatic_number(petersen_graph()), 3)
        self.assertEqual(chi_dp(petersen_graph()), 3)
        self.assertEqual(chi_dp(wheel_graph(6)), 4)   # rim C5
        self.assertEqual(chi_dp(wheel_graph(7)), 3)   # rim C6

    def test_witness_is_uncolourable(self):
        adj = complete_bipartite(2, 4)
        ok, witness = dp_colourable(adj, 2, return_witness=True)
        self.assertFalse(ok)
        self.assertEqual(count_solutions(adj, 2, witness), 0)
        ok, witness = dp_colourable(adj, 3, return_witness=True)
        self.assertTrue(ok)
        self.assertIsNone(witness)

    def test_bounds_chi_le_dp_le_degeneracy_plus_one(self):
        rng = random.Random(13)
        for _ in range(20):
            adj = random_graph(8, 0.3, rng)
            self.assertLessEqual(chromatic_number(adj), chi_dp(adj))
            self.assertLessEqual(chi_dp(adj), degeneracy(adj) + 1)

    def test_all_graphs_n5_distribution(self):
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
        self.assertEqual(sorted(cnt.items()),
                         [((1, 1), 1), ((2, 2), 290), ((2, 3), 85),
                          ((3, 3), 582), ((4, 4), 65), ((5, 5), 1)])

    def test_monotone_under_adding_edges(self):
        rng = random.Random(17)
        for _ in range(15):
            adj = random_graph(7, 0.3, rng)
            nonedges = [(u, v) for u in range(7) for v in range(u + 1, 7)
                        if not (adj[u] >> v) & 1]
            if not nonedges:
                continue
            u, v = nonedges[rng.randrange(len(nonedges))]
            self.assertLessEqual(chi_dp(adj), chi_dp(add_edge(adj, u, v)))


class TestListColouring(unittest.TestCase):
    def test_even_cycle_two_choosable_but_not_dp(self):
        adj = cycle_graph(6)
        # every 2-list assignment from palette {0,1,2} is colourable
        for lists in itertools.product(
                itertools.combinations(range(3), 2), repeat=6):
            self.assertGreater(count_list_solutions(adj, lists, cap=1), 0)
        self.assertFalse(dp_colourable(adj, 2))

    def test_k24_not_two_choosable(self):
        adj = complete_bipartite(2, 4)
        # classic witness: left lists {0,1},{2,3}; right lists all cross pairs
        lists = [(0, 1), (2, 3), (0, 2), (0, 3), (1, 2), (1, 3)]
        self.assertEqual(count_list_solutions(adj, lists), 0)

    def test_list_is_partial_matching(self):
        adj = path_graph(3)
        lists = [(0, 1), (1, 2), (0, 2)]
        match = list_assignment(adj, lists)
        self.assertEqual(match[(0, 1)], (-1, 0))
        self.assertEqual(count_list_solutions(adj, lists),
                         brute_count_solutions(adj, 2, match))


class TestHadwiger(unittest.TestCase):
    def test_known_values(self):
        self.assertEqual(hadwiger_number(complete_graph(5)), 5)
        self.assertEqual(hadwiger_number(cycle_graph(6)), 3)
        self.assertEqual(hadwiger_number(complete_bipartite(2, 4)), 3)
        self.assertEqual(hadwiger_number(complete_bipartite(3, 3)), 4)
        self.assertEqual(hadwiger_number(petersen_graph()), 5)
        self.assertEqual(hadwiger_number(path_graph(6)), 2)
        self.assertEqual(hadwiger_number((0, 0, 0)), 1)  # discard vertices

    def test_dp_le_hadwiger_small_sample(self):
        rng = random.Random(19)
        for _ in range(15):
            adj = random_graph(7, 0.35, rng)
            self.assertLessEqual(chi_dp(adj), hadwiger_number(adj))


class TestHeuristicsAndScores(unittest.TestCase):
    def test_hill_climb_finds_witness_below_chi_dp(self):
        rng = random.Random(23)
        adj = complete_bipartite(3, 6)  # chi_DP = 4
        count, match = adversary_hill_climb(adj, 3, rng, restarts=6,
                                            max_steps=300, cap=5000)
        self.assertEqual(count, 0)
        self.assertEqual(count_solutions(adj, 3, match), 0)

    def test_min_conflicts_solves_random_assignment(self):
        rng = random.Random(29)
        adj = complete_graph(12)
        match = random_assignment(adj, 6, rng)
        conflicts, sel = min_conflicts(adj, 6, match, rng)
        self.assertEqual(conflicts, 0)
        self.assertEqual(conflict_count(adj, match, sel), 0)

    def test_initial_scores_at_least_seven_eighths(self):
        rng = random.Random(31)
        for n, p, k in [(20, 0.5, 4), (50, 0.5, 8), (30, 0.9, 6)]:
            adj = random_graph(n, p, rng)
            match = random_assignment(adj, k, rng)
            scores = initial_scores(adj, k, match)
            self.assertGreaterEqual(min(scores), 7 / 8 - 1e-12)
            self.assertAlmostEqual(potential(scores), 0.0, places=12)
            # exact form: Q_v = 1 - deg(v)/(8n)
            for v, q in enumerate(scores):
                self.assertAlmostEqual(
                    q, 1 - bin(adj[v]).count("1") / (8 * n), places=12)

    def test_entropy_q_concave_and_normalised(self):
        m, k = 0.1, 20
        self.assertAlmostEqual(entropy_q(1 / k, m, k), 1 / k, places=12)
        ts = [i * m / 20 for i in range(21)]
        qs = [entropy_q(t, m, k) for t in ts]
        for i in range(1, 20):
            self.assertGreaterEqual(qs[i] + 1e-15,
                                    (qs[i - 1] + qs[i + 1]) / 2)


if __name__ == "__main__":
    unittest.main()
