import os


def solve_one(n, adj):
    """Minimum vertex cover size = n - (maximum independent set size)."""
    deg = [a.bit_count() for a in adj]
    mask = (1 << n) - 1
    alpha = 0

    # Kernel reduction: a vertex of degree 0 is in some maximum independent
    # set, and so is a leaf (its neighbour then is not).  Taking all such
    # vertices repeatedly strips trees, paths and pendant structures off
    # the hard core before any branching happens.
    queue = [v for v, d in enumerate(deg) if d <= 1]
    while queue:
        v = queue.pop()
        bit = 1 << v
        if not mask & bit:
            continue
        d = deg[v]
        if d > 1:
            continue
        if d == 0:
            alpha += 1
            mask ^= bit
            continue
        nbrs = adj[v] & mask
        if not nbrs:
            alpha += 1
            mask ^= bit
            continue
        ubit = nbrs & -nbrs
        u = ubit.bit_length() - 1
        alpha += 1
        mask ^= bit | ubit
        rest = (adj[v] | adj[u]) & mask
        while rest:
            lsb = rest & -rest
            w = lsb.bit_length() - 1
            rest ^= lsb
            deg[w] -= 1
            if deg[w] <= 1:
                queue.append(w)

    if not mask:
        return n - alpha

    # Split the remaining core into connected components; each is solved
    # apart, so disjoint unions never multiply the search.
    components = []
    remaining = mask
    while remaining:
        seed = remaining & -remaining
        comp = seed
        frontier = seed
        remaining ^= seed
        while frontier:
            nbrs = 0
            f = frontier
            while f:
                lsb = f & -f
                nbrs |= adj[lsb.bit_length() - 1]
                f ^= lsb
            frontier = nbrs & remaining
            comp |= frontier
            remaining ^= frontier
        components.append(comp)

    best = 0

    def expand(cmask, depth, adj=adj):
        # Branch and bound for a maximum independent set in the induced
        # subgraph cmask (equivalently a maximum clique in the complement).
        # The bound is a greedy clique cover of cmask: an independent set
        # meets each clique at most once, so its size is at most the number
        # of cliques.  Cover classes are extracted one at a time; the
        # vertices that may still join the current class are exactly the
        # common neighbours of the vertices already in it, which one AND
        # per chosen vertex maintains.
        nonlocal best
        order = []
        append = order.append
        color = 0
        p = cmask
        while p:
            color += 1
            q = p
            while q:
                lsb = q & -q
                v = lsb.bit_length() - 1
                append(v | (color << 6))
                p ^= lsb
                q &= adj[v]
        # Branch on vertices from the last cover class backwards.  For the
        # vertex coded at position i, every candidate not yet branched on
        # lies among the first i+1 coded vertices, whose cover uses at most
        # its colour many classes, so depth + colour bounds this branch.
        for code in reversed(order):
            if depth + (code >> 6) <= best:
                return
            v = code & 63
            bit = 1 << v
            # Take v into the independent set: v and its neighbours leave.
            new_mask = (cmask & ~adj[v]) ^ bit
            if new_mask:
                if depth + 1 + new_mask.bit_count() > best:
                    expand(new_mask, depth + 1)
            elif depth + 1 > best:
                best = depth + 1
            # Otherwise v is left out for the remaining branches.
            cmask ^= bit

    def sparse_alpha(comp, verts, incumbent):
        # Exact maximum independent set for a low-degree component, where
        # the clique-cover bound above is weak (its classes are mostly
        # single edges).  Instead branch on a vertex of most neighbours:
        # either it joins the set, deleting it and its neighbours, or it
        # is left out.  Before branching, every vertex of degree at most
        # one is taken at once -- leaves are pairwise non-adjacent except
        # for a lone edge, of which one end is taken -- which cascades
        # through the sparse graph as branches delete vertices.
        best_local = incumbent

        def rec(mask, active, depth, adj=adj):
            nonlocal best_local
            while True:
                k = len(active)
                if depth + k <= best_local:
                    return
                if not k:
                    best_local = depth
                    return
                degs = [(adj[v] & mask).bit_count() for v in active]
                if min(degs) > 1:
                    break
                take = 0
                remove = 0
                for v, d in zip(active, degs):
                    if d <= 1:
                        bit = 1 << v
                        if d and remove & bit:
                            continue
                        take += 1
                        remove |= bit | (adj[v] & mask)
                depth += take
                mask &= ~remove
                active = [v for v in active if not (remove >> v) & 1]
            mx = max(degs)
            if mx <= 2:
                # Only cycles are left; each contributes half its length.
                add = 0
                remaining = mask
                while remaining:
                    seed = remaining & -remaining
                    comp_mask = seed
                    frontier = seed
                    remaining ^= seed
                    while frontier:
                        nbrs = 0
                        f = frontier
                        while f:
                            lsb = f & -f
                            nbrs |= adj[lsb.bit_length() - 1]
                            f ^= lsb
                        frontier = nbrs & remaining
                        comp_mask |= frontier
                        remaining ^= frontier
                    add += comp_mask.bit_count() // 2
                if depth + add > best_local:
                    best_local = depth + add
                return
            if k <= 22 or depth + k - best_local <= 10:
                # Clique-cover bound, as in expand, when it can plausibly
                # prune: the cover has at least as many classes as the
                # incumbent still allows only near the leaves of the search.
                colors = 0
                p = mask
                while p:
                    colors += 1
                    q = p
                    while q:
                        lsb = q & -q
                        v = lsb.bit_length() - 1
                        p ^= lsb
                        q &= adj[v]
                if depth + colors <= best_local:
                    return
            idx = degs.index(mx)
            v = active[idx]
            removed = (1 << v) | (adj[v] & mask)
            rec(mask & ~removed,
                [u for u in active if not (removed >> u) & 1], depth + 1)
            rec(mask ^ (1 << v), active[:idx] + active[idx + 1:], depth)

        rec(comp, verts, 0)
        return best_local

    for comp in components:
        size = comp.bit_count()
        if size <= 2:
            alpha += 1
            continue
        # Greedy independent set, lowest degree first, as the incumbent.
        verts = []
        deg_sum = 0
        m = comp
        while m:
            lsb = m & -m
            v = lsb.bit_length() - 1
            verts.append(v)
            deg_sum += deg[v]
            m ^= lsb
        verts.sort(key=deg.__getitem__)
        blocked = 0
        best = 0
        for v in verts:
            bit = 1 << v
            if not blocked & bit:
                best += 1
                blocked |= adj[v] | bit
        if best < size:
            # Low average degree: branch on a vertex of most neighbours
            # with leaf reductions.  Denser: the clique-cover bound of
            # expand is tight enough to search far fewer nodes.
            if deg_sum <= 10 * size:
                best = sparse_alpha(comp, verts, best)
            else:
                expand(comp, 0)
        alpha += best

    return n - alpha


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR") or "/input"
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR") or "/output"
    name = os.listdir(in_dir)[0]
    with open(os.path.join(in_dir, name), "rb") as f:
        nums = list(map(int, f.read().split()))
    answers = []
    i = 1
    for _ in range(nums[0]):
        n = nums[i]
        m = nums[i + 1]
        i += 2
        adj = [0] * n
        for _ in range(m):
            u = nums[i]
            v = nums[i + 1]
            i += 2
            adj[u] |= 1 << v
            adj[v] |= 1 << u
        answers.append(str(solve_one(n, adj)))
    stem = name[:-3] if name.endswith(".in") else name
    with open(os.path.join(out_dir, stem + ".out"), "w") as f:
        f.write("\n".join(answers) + "\n")


main()
