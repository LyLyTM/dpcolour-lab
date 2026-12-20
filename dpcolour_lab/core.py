"""Exact small-scale simulation of correspondence (DP) colourings.

Motivated by Chen, Liu & Yan, "Correspondence colourings of dense random
graphs" (arXiv:2612.27872): for fixed 0<p<1, chi_DP(G(n,p)) = Theta(n/log n)
with high probability.

Model
-----
A graph is a tuple of adjacency bitmasks.  A correspondence assignment with
list size k gives every vertex a private list {0,...,k-1} and, for every
edge (u, v) with u < v, a matching encoded as a tuple ``pi`` where colour
``i`` at ``u`` conflicts with colour ``pi[i]`` at ``v``.  Perfect matchings
are permutations; partial matchings use -1 for unmatched colours (list
colouring is the special case where matched colours are equal).  Adding
conflicts can only destroy colourings, so the adversary in chi_DP may be
assumed to use perfect matchings.

Exact decision of chi_DP(G) <= k uses gauge freedom: relabelling the list
at each vertex independently does not change colourability, and the
relabellings can be chosen so every edge of a spanning forest carries the
identity matching.  Only the cyclomatic number of edges remain free, and
the first free permutation may be restricted to cycle-type representatives
under the residual simultaneous conjugation.  A partial assignment that is
already uncolourable prunes the adversary search.  Two trivial bounds
bracket the search: chi(G) <= chi_DP(G) (identity matchings) and
chi_DP(G) <= degeneracy(G) + 1 (greedy along a degeneracy ordering: each
already coloured neighbour forbids at most one colour).
"""

from __future__ import annotations

import itertools
import math
import random
from fractions import Fraction

__all__ = [
    "edges_of", "degrees", "complete_graph", "cycle_graph", "path_graph",
    "complete_bipartite", "petersen_graph", "wheel_graph", "random_graph",
    "random_tree", "complement", "add_edge", "remove_edge",
    "chromatic_number", "independence_number", "degeneracy",
    "degeneracy_ordering", "identity_assignment", "random_assignment",
    "count_solutions", "find_solution", "brute_count_solutions",
    "relabel_assignment", "gauge_normalise", "spanning_forest",
    "dp_colourable", "chi_dp", "list_assignment", "count_list_solutions",
    "hadwiger_number", "expected_random_solutions",
    "adversary_hill_climb", "min_conflicts", "conflict_count",
    "entropy_q", "initial_scores", "potential",
]


# ---------------------------------------------------------------- graphs

def edges_of(adj):
    n = len(adj)
    return [(u, v) for u in range(n) for v in range(u + 1, n)
            if (adj[u] >> v) & 1]


def degrees(adj):
    return [bin(a).count("1") for a in adj]


def _from_edges(n, edges):
    adj = [0] * n
    for u, v in edges:
        adj[u] |= 1 << v
        adj[v] |= 1 << u
    return tuple(adj)


def complete_graph(n):
    return tuple(((1 << n) - 1) ^ (1 << i) for i in range(n))


def cycle_graph(n):
    return _from_edges(n, [(i, (i + 1) % n) for i in range(n)])


def path_graph(n):
    return _from_edges(n, [(i, i + 1) for i in range(n - 1)])


def complete_bipartite(a, b):
    return _from_edges(a + b, [(u, a + v) for u in range(a) for v in range(b)])


def petersen_graph():
    es = ([(i, (i + 1) % 5) for i in range(5)]
          + [(i, i + 5) for i in range(5)]
          + [(5 + i, 5 + (i + 2) % 5) for i in range(5)])
    return _from_edges(10, es)


def wheel_graph(n):
    """Wheel on n vertices: rim C_{n-1} plus a hub."""
    es = [(i, (i + 1) % (n - 1)) for i in range(n - 1)]
    es += [(i, n - 1) for i in range(n - 1)]
    return _from_edges(n, es)


def random_graph(n, p, rng):
    return _from_edges(n, [(u, v) for u in range(n) for v in range(u + 1, n)
                           if rng.random() < p])


def random_tree(n, rng):
    if n == 1:
        return (0,)
    prufer = [rng.randrange(n) for _ in range(n - 2)]
    deg = [1] * n
    for x in prufer:
        deg[x] += 1
    import heapq
    leaves = [i for i in range(n) if deg[i] == 1]
    heapq.heapify(leaves)
    es = []
    for x in prufer:
        leaf = heapq.heappop(leaves)
        es.append((leaf, x))
        deg[leaf] -= 1
        deg[x] -= 1
        if deg[x] == 1:
            heapq.heappush(leaves, x)
    es.append((heapq.heappop(leaves), heapq.heappop(leaves)))
    return _from_edges(n, es)


def complement(adj):
    n = len(adj)
    full = (1 << n) - 1
    return tuple(full ^ adj[i] ^ (1 << i) for i in range(n))


def add_edge(adj, u, v):
    adj = list(adj)
    adj[u] |= 1 << v
    adj[v] |= 1 << u
    return tuple(adj)


def remove_edge(adj, u, v):
    adj = list(adj)
    adj[u] &= ~(1 << v)
    adj[v] &= ~(1 << u)
    return tuple(adj)


# ------------------------------------------------------- classical numbers

def chromatic_number(adj):
    """Exact chi(G) by DSATUR branch and bound."""
    n = len(adj)
    if n == 0:
        return 0
    colour = [-1] * n
    best = [n]

    def rec(done, used):
        if used >= best[0]:
            return
        if done == n:
            best[0] = used
            return
        # vertex with largest saturation, tie-break largest degree
        bv, bsat, bdeg = -1, -1, -1
        for v in range(n):
            if colour[v] >= 0:
                continue
            sat = 0
            nb = adj[v]
            while nb:
                lsb = nb & -nb
                u = lsb.bit_length() - 1
                nb -= lsb
                if colour[u] >= 0:
                    sat |= 1 << colour[u]
            s = bin(sat).count("1")
            d = bin(adj[v]).count("1")
            if (s, d) > (bsat, bdeg):
                bv, bsat, bdeg, bmask = v, s, d, sat
        for c in range(min(used + 1, best[0] - 1) + 1):
            if (bmask >> c) & 1:
                continue
            colour[bv] = c
            rec(done + 1, max(used, c + 1))
            colour[bv] = -1

    rec(0, 0)
    return best[0]


def independence_number(adj):
    n = len(adj)
    best = 0
    for mask in range(1 << n):
        size = bin(mask).count("1")
        if size <= best:
            continue
        ok = True
        m = mask
        while m and ok:
            lsb = m & -m
            u = lsb.bit_length() - 1
            m -= lsb
            if adj[u] & mask:
                ok = False
        if ok:
            best = size
    return best


def degeneracy_ordering(adj):
    """Ordering v_1..v_n where each v_i has <= degeneracy neighbours later."""
    n = len(adj)
    alive = [True] * n
    order = []
    for _ in range(n):
        v = min((i for i in range(n) if alive[i]),
                key=lambda i: bin(adj[i] & sum(1 << j for j in range(n)
                                               if alive[j])).count("1"))
        order.append(v)
        alive[v] = False
    return order


def degeneracy(adj):
    order = degeneracy_ordering(adj)
    pos = {v: i for i, v in enumerate(order)}
    return max((sum(1 for u in range(len(adj))
                     if (adj[v] >> u) & 1 and pos[u] > pos[v])
                for v in range(len(adj))), default=0)


# ------------------------------------------------------------- assignments

def identity_assignment(adj, k):
    return {e: tuple(range(k)) for e in edges_of(adj)}


def random_assignment(adj, k, rng):
    out = {}
    for e in edges_of(adj):
        pi = list(range(k))
        rng.shuffle(pi)
        out[e] = tuple(pi)
    return out


def _conflict_masks(adj, k, match):
    """conf[v][u] is a list: colour c at u forbids mask conf[v][u][c] at v."""
    n = len(adj)
    conf = [[None] * n for _ in range(n)]
    for (u, v), pi in match.items():
        fwd = [0] * k
        bwd = [0] * k
        for i, j in enumerate(pi):
            if j >= 0:
                fwd[i] = 1 << j
                bwd[j] = 1 << i
        conf[v][u] = fwd
        conf[u][v] = bwd
    return conf


def count_solutions(adj, k, match, cap=None):
    """Exact number of correspondence colourings (stops early at cap)."""
    n = len(adj)
    conf = _conflict_masks(adj, k, match)
    full = (1 << k) - 1
    neighbours = [[u for u in range(n) if (adj[v] >> u) & 1]
                  for v in range(n)]
    total = [0]
    limit = cap if cap is not None else math.inf

    def rec(assigned, domains):
        if total[0] >= limit:
            return
        if assigned == (1 << n) - 1:
            total[0] += 1
            return
        # MRV: unassigned vertex with smallest domain
        bv, bsz = -1, k + 1
        for v in range(n):
            if (assigned >> v) & 1:
                continue
            sz = bin(domains[v]).count("1")
            if sz < bsz:
                bv, bsz = v, sz
                if sz <= 1:
                    break
        if bsz == 0:
            return
        dom = domains[bv]
        while dom:
            lsb = dom & -dom
            c = lsb.bit_length() - 1
            dom -= lsb
            new = list(domains)
            ok = True
            for u in neighbours[bv]:
                if (assigned >> u) & 1:
                    continue
                cm = conf[u][bv]
                if cm is not None:
                    new[u] = domains[u] & ~cm[c]
                    if new[u] == 0:
                        ok = False
                        break
            if ok:
                rec(assigned | (1 << bv), tuple(new))
            if total[0] >= limit:
                return

    rec(0, tuple([full] * n))
    return total[0]


def find_solution(adj, k, match):
    n = len(adj)
    conf = _conflict_masks(adj, k, match)
    full = (1 << k) - 1
    neighbours = [[u for u in range(n) if (adj[v] >> u) & 1]
                  for v in range(n)]
    assign = [-1] * n

    def rec(assigned, domains):
        if assigned == (1 << n) - 1:
            return True
        bv, bsz = -1, k + 1
        for v in range(n):
            if (assigned >> v) & 1:
                continue
            sz = bin(domains[v]).count("1")
            if sz < bsz:
                bv, bsz = v, sz
                if sz <= 1:
                    break
        if bsz == 0:
            return False
        dom = domains[bv]
        while dom:
            lsb = dom & -dom
            c = lsb.bit_length() - 1
            dom -= lsb
            new = list(domains)
            ok = True
            for u in neighbours[bv]:
                if (assigned >> u) & 1:
                    continue
                cm = conf[u][bv]
                if cm is not None:
                    new[u] = domains[u] & ~cm[c]
                    if new[u] == 0:
                        ok = False
                        break
            if ok:
                assign[bv] = c
                if rec(assigned | (1 << bv), tuple(new)):
                    return True
                assign[bv] = -1
        return False

    return tuple(assign) if rec(0, tuple([full] * n)) else None


def brute_count_solutions(adj, k, match):
    """Oracle: enumerate all k^n selections."""
    es = edges_of(adj)
    total = 0
    for sel in itertools.product(range(k), repeat=len(adj)):
        if all(match[e][sel[e[0]]] != sel[e[1]] for e in es if e in match):
            total += 1
    return total


def conflict_count(adj, match, sel):
    return sum(1 for (u, v), pi in match.items() if pi[sel[u]] == sel[v])


def relabel_assignment(adj, k, match, sigmas):
    """Apply per-vertex relabellings: pi' = sigma_v^{-1} o pi o sigma_u."""
    out = {}
    for (u, v), pi in match.items():
        su, sv = sigmas[u], sigmas[v]
        inv_v = [0] * k
        for i, j in enumerate(sv):
            inv_v[j] = i
        out[(u, v)] = tuple(
            inv_v[pi[su[i]]] if pi[su[i]] >= 0 else -1 for i in range(k))
    return out


def spanning_forest(adj):
    n = len(adj)
    seen = [False] * n
    tree = []
    for s in range(n):
        if seen[s]:
            continue
        seen[s] = True
        stack = [s]
        while stack:
            u = stack.pop()
            nb = adj[u]
            while nb:
                lsb = nb & -nb
                v = lsb.bit_length() - 1
                nb -= lsb
                if not seen[v]:
                    seen[v] = True
                    tree.append((min(u, v), max(u, v)))
                    stack.append(v)
    return tree


def gauge_normalise(adj, k, match):
    """Relabel so every spanning-forest edge carries the identity.

    Returns (normalised_match, sigmas).  Requires perfect matchings.
    """
    n = len(adj)
    tree = set(spanning_forest(adj))
    sigmas = [None] * n
    for s in range(n):
        if sigmas[s] is not None:
            continue
        sigmas[s] = tuple(range(k))
        stack = [s]
        while stack:
            u = stack.pop()
            nb = adj[u]
            while nb:
                lsb = nb & -nb
                v = lsb.bit_length() - 1
                nb -= lsb
                if (min(u, v), max(u, v)) not in tree or sigmas[v] is not None:
                    continue
                # need sigma_v^{-1} o pi_uv o sigma_u = id
                if u < v:
                    pi = match[(u, v)]
                    sigmas[v] = tuple(pi[sigmas[u][i]] for i in range(k))
                else:
                    pi = match[(v, u)]
                    inv = [0] * k
                    for i, j in enumerate(pi):
                        inv[j] = i
                    sigmas[v] = tuple(inv[sigmas[u][i]] for i in range(k))
                stack.append(v)
    return relabel_assignment(adj, k, match, sigmas), sigmas


# --------------------------------------------------------- exact chi_DP

def _cycle_type_representatives(k):
    """One permutation per cycle type (conjugacy class) of S_k."""
    seen = set()
    reps = []
    for pi in itertools.permutations(range(k)):
        visited = [False] * k
        lengths = []
        for i in range(k):
            if not visited[i]:
                j, length = i, 0
                while not visited[j]:
                    visited[j] = True
                    j = pi[j]
                    length += 1
                lengths.append(length)
        key = tuple(sorted(lengths, reverse=True))
        if key not in seen:
            seen.add(key)
            reps.append(pi)
    return reps



def _selection_masks(adj, k, tree, free):
    """Bitmasks over all k^n selections surviving each edge matching.

    Returns (initial_mask, per_free_edge) where per_free_edge[i] maps a
    permutation to the mask of selections it does not kill.  Intersecting
    masks is the adversary search: empty mask = uncolourable assignment.
    """
    n = len(adj)
    total = k ** n
    digit = []
    for v in range(n):
        block = k ** v
        period = block * k
        row = []
        for c in range(k):
            pattern = ((1 << block) - 1) << (c * block)
            mask = 0
            shift = 0
            while shift < total:
                mask |= pattern << shift
                shift += period
            row.append(mask)
        digit.append(row)
    full = (1 << total) - 1

    def survive(u, v, pi):
        conflict = 0
        for c in range(k):
            if pi[c] >= 0:
                conflict |= digit[u][c] & digit[v][pi[c]]
        return full ^ conflict

    initial = full
    for (u, v) in tree:
        initial &= survive(u, v, tuple(range(k)))
    per_edge = []
    for (u, v) in free:
        per_edge.append({pi: survive(u, v, pi)
                         for pi in itertools.permutations(range(k))})
    return initial, per_edge

def dp_colourable(adj, k, return_witness=False, stats=None):
    """Decide chi_DP(G) <= k exactly.

    Returns True/False, or (bool, witness) where witness is an uncolourable
    assignment when the answer is False (None otherwise).  ``stats`` if
    given collects adversary search nodes and the number of free edges.
    """
    n = len(adj)
    if stats is not None:
        stats["nodes"] = 0
        stats["free_edges"] = 0
    if k <= 0:
        result = n == 0
        return (result, None if result else {}) if return_witness else result
    if k > degeneracy(adj):
        return (True, None) if return_witness else True
    if k < chromatic_number(adj):
        witness = identity_assignment(adj, k)
        return (False, witness) if return_witness else False

    tree = set(spanning_forest(adj))
    free = [e for e in edges_of(adj) if e not in tree]
    if stats is not None:
        stats["free_edges"] = len(free)
    perms = list(itertools.permutations(range(k)))
    reps = _cycle_type_representatives(k)
    match = {e: tuple(range(k)) for e in tree}
    witness = [None]

    if k ** n <= 300000:
        initial, per_edge = _selection_masks(adj, k, tree, free)
        failed = set()
        chosen = [None] * len(free)

        def rec_mask(i, alive):
            if stats is not None:
                stats["nodes"] += 1
            if alive == 0:
                full = dict(match)
                for e, pi in zip(free, chosen):
                    full[e] = pi if pi is not None else tuple(range(k))
                witness[0] = full
                return False
            if i == len(free):
                return True
            key = (i, alive)
            if key in failed:
                return True
            options = reps if i == 0 else perms
            # adversary-first ordering: kill as many selections as possible
            options = sorted(options,
                             key=lambda pi: (alive & per_edge[i][pi]).bit_count())
            for pi in options:
                chosen[i] = pi
                if not rec_mask(i + 1, alive & per_edge[i][pi]):
                    chosen[i] = None
                    return False
                chosen[i] = None
            if len(failed) < 20000:
                failed.add(key)
            return True

        result = rec_mask(0, initial)
        if return_witness:
            return result, (None if result else witness[0])
        return result

    def rec(i):
        if stats is not None:
            stats["nodes"] += 1
        if count_solutions(adj, k, match, cap=1) == 0:
            # partial assignment already uncolourable: complete arbitrarily
            full = dict(match)
            for e in free:
                full.setdefault(e, tuple(range(k)))
            witness[0] = full
            return False
        if i == len(free):
            return True
        e = free[i]
        for pi in (reps if i == 0 else perms):
            match[e] = pi
            if not rec(i + 1):
                del match[e]
                return False
            del match[e]
        return True

    result = rec(0)
    if return_witness:
        return result, (None if result else witness[0])
    return result


def chi_dp(adj):
    """Exact correspondence chromatic number."""
    if len(adj) == 0:
        return 0
    lo = chromatic_number(adj)
    hi = degeneracy(adj) + 1
    for k in range(lo, hi + 1):
        if dp_colourable(adj, k):
            return k
    return hi  # unreachable: degeneracy bound always works


# ------------------------------------------------------------ list colouring

def list_assignment(adj, lists):
    """Encode list colouring as a (partial) correspondence assignment.

    ``lists[v]`` is a tuple of palette colours; local index i at v is
    palette colour lists[v][i].  Equal palette colours conflict.
    """
    k = len(lists[0])
    match = {}
    for (u, v) in edges_of(adj):
        pos_v = {c: i for i, c in enumerate(lists[v])}
        match[(u, v)] = tuple(pos_v.get(c, -1) for c in lists[u])
    return match


def count_list_solutions(adj, lists, cap=None):
    return count_solutions(adj, len(lists[0]),
                           list_assignment(adj, lists), cap=cap)


# ---------------------------------------------------------------- Hadwiger

def hadwiger_number(adj):
    """Largest t with a K_t minor, by brute-force branch-set partitions."""
    n = len(adj)
    if n == 0:
        return 0

    def has_minor(t):
        assign = [-2] * n  # -1 = discarded vertex

        def check():
            groups = [[v for v in range(n) if assign[v] == g]
                      for g in range(t)]
            if any(not g for g in groups):
                return False
            for g in groups:  # connected?
                seen = {g[0]}
                stack = [g[0]]
                members = set(g)
                while stack:
                    u = stack.pop()
                    for v in members:
                        if v not in seen and (adj[u] >> v) & 1:
                            seen.add(v)
                            stack.append(v)
                if seen != members:
                    return False
            for a in range(t):
                for b in range(a + 1, t):
                    if not any((adj[u] >> v) & 1
                               for u in groups[a] for v in groups[b]):
                        return False
            return True

        def rec(v, used):
            if v == n:
                return used == t and check()
            for g in range(-1, min(used + 1, t)):
                assign[v] = g
                if rec(v + 1, max(used, g + 1)):
                    return True
                assign[v] = -2
            return False

        return rec(0, 0)

    for t in range(n, 0, -1):
        if has_minor(t):
            return t
    return 0


# ------------------------------------------------------- random assignments

def expected_random_solutions(adj, k):
    """E[#colourings] for independent uniform perfect matchings.

    Each of the k^n selections conflicts on a given edge with probability
    exactly 1/k, independently across edges.
    """
    n, m = len(adj), len(edges_of(adj))
    return Fraction(k ** n) * Fraction(k - 1, k) ** m


def adversary_hill_climb(adj, k, rng, restarts=8, max_steps=400, cap=20000):
    """Heuristic adversary: minimise the (capped) number of colourings.

    Moves swap two images inside one edge matching.  Returns
    (best_count, best_assignment); best_count == 0 certifies chi_DP > k.
    """
    es = edges_of(adj)
    best_count, best_match = None, None
    for r in range(restarts):
        match = (identity_assignment(adj, k) if r == 0
                 else random_assignment(adj, k, rng))
        cur = count_solutions(adj, k, match, cap=cap)
        for _ in range(max_steps):
            if cur == 0:
                break
            e = es[rng.randrange(len(es))]
            a, b = rng.sample(range(k), 2)
            pi = list(match[e])
            pi[a], pi[b] = pi[b], pi[a]
            old = match[e]
            match[e] = tuple(pi)
            new = count_solutions(adj, k, match, cap=cap)
            if new <= cur:
                cur = new
            else:
                match[e] = old
        if best_count is None or cur < best_count:
            best_count, best_match = cur, dict(match)
        if best_count == 0:
            break
    return best_count, best_match


def min_conflicts(adj, k, match, rng, restarts=20, max_steps=2000):
    """Local-search colouring solver; returns (conflicts, selection)."""
    n = len(adj)
    neighbours = [[u for u in range(n) if (adj[v] >> u) & 1]
                  for v in range(n)]
    best = (math.inf, None)
    for _ in range(restarts):
        sel = [rng.randrange(k) for _ in range(n)]

        def local_conflicts(v, c):
            total = 0
            for u in neighbours[v]:
                if v < u:
                    total += match[(v, u)][c] == sel[u]
                else:
                    total += match[(u, v)][sel[u]] == c
            return total

        for _step in range(max_steps):
            bad = [v for v in range(n) if local_conflicts(v, sel[v]) > 0]
            if not bad:
                return 0, tuple(sel)
            v = bad[rng.randrange(len(bad))]
            scores = [local_conflicts(v, c) for c in range(k)]
            low = min(scores)
            sel[v] = rng.choice([c for c in range(k) if scores[c] == low])
        total = conflict_count(adj, match, sel)
        if total < best[0]:
            best = (total, tuple(sel))
    return best


# ------------------------------------------------- entropy score (Section 3)

def entropy_q(t, m, k):
    """q(t) = t log(m/t) / log(k m), the paper's concave entropy term."""
    if t <= 0:
        return 0.0
    return t * math.log(m / t) / math.log(k * m)


def initial_scores(adj, k, match):
    """Scores Q_v at the initial weights w_i = 1/k.

    With a = k/(8n) and s_i = sum of weights of colours conflicting with i,
    Q_v = sum_{i in L(v)} (q(w_i) - a w_i s_i).  The paper notes
    s_i <= n/k, hence Q_v >= 7/8 initially.
    """
    n = len(adj)
    m = max(2.0 / k, 1.0 / n)  # cap m > 1/k; q(1/k) = 1/k for every m
    a = k / (8 * n)
    w = 1.0 / k
    scores = []
    for v in range(n):
        # perfect matchings: colour i conflicts with exactly deg(v) colours
        s_i = bin(adj[v]).count("1") * w
        scores.append(k * (entropy_q(w, m, k) - a * w * s_i))
    return scores


def potential(scores):
    """Phi = sum_v (7/8 - Q_v)_+^2, the paper's potential."""
    return sum(max(0.0, 7 / 8 - q) ** 2 for q in scores)
