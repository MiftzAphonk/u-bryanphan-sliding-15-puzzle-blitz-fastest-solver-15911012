"""Sliding 15-puzzle: exact fewest moves for each board in the input file.

Method: IDA* (iterative-deepening A*) with a transposition table, guided by
additive (disjoint) pattern databases.  The 15 tiles are split into three
groups of five; each table in table.txt gives, for every placement of its
group's tiles and the blank, the fewest moves of that group's tiles needed
to bring them home (blank moves through other tiles cost nothing in that
group, so the three group values add up to an admissible bound).  The same
tables are read a second way on the transposed board, which is the same
puzzle with rows and columns swapped, giving a second partition of the
tiles; the bound is the larger of the two sums.  Tables store
(value - group Manhattan distance) // 2 capped at 3 (capping only lowers
the bound, so it stays admissible), packed two bits per blank position,
lzma-compressed and base64-encoded as text.  The search only
stops when a solution is found inside a bound that no shorter solution can
beat, so every answer is proven optimal by the search itself.
"""
import array
import base64
import lzma
import os
import sys

# Neighbours of each cell, as (cell, blank * 16 + cell, 2 * cell,
# 2 * transposed cell); the last two are bit shifts into the packed tables.
NB2 = []
for _p in range(16):
    _r, _c = divmod(_p, 4)
    _ns = []
    if _r > 0:
        _ns.append(_p - 4)
    if _r < 3:
        _ns.append(_p + 4)
    if _c > 0:
        _ns.append(_p - 1)
    if _c < 3:
        _ns.append(_p + 1)
    NB2.append(tuple((nb, _p * 16 + nb, 2 * nb, 2 * ((nb % 4) * 4 + nb // 4))
                     for nb in _ns))

# Transpose of the board (cell -> cell); its own inverse.
TR = [0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15]

# Tile groups of the partition.  G0/SH0: group and slot of each tile in the
# plain reading; G1/SH1: the same for the transposed reading, where tile x
# plays the role of the tile whose home is the transpose of x's home.
GROUPS = ((1, 2, 5, 6, 9), (3, 4, 7, 8, 12), (10, 11, 13, 14, 15))
G0 = [0] * 16
SH0 = [0] * 16
G1 = [0] * 16
SH1 = [0] * 16
for _gi, _tiles in enumerate(GROUPS):
    for _i, _t in enumerate(_tiles):
        G0[_t] = _gi
        SH0[_t] = 4 * _i
        _x = TR[_t - 1] + 1
        G1[_x] = _gi
        SH1[_x] = 4 * _i

# Per tile and per (blank, neighbour) pair, indexed by blank * 16 + neighbour:
# Manhattan-distance change, group-code change in each reading, and the
# packed-board (4 bits per cell) change for the transposition table key.
MD = [[0] * 16 for _ in range(16)]
for _t in range(1, 16):
    for _p in range(16):
        MD[_t][_p] = abs(_p // 4 - (_t - 1) // 4) + abs(_p % 4 - (_t - 1) % 4)
DATA = [[None] * 256 for _ in range(16)]
for _t in range(1, 16):
    for _blank in range(16):
        for _nb in range(16):
            DATA[_t][_blank * 16 + _nb] = (
                MD[_t][_blank] - MD[_t][_nb],
                (_blank - _nb) << SH0[_t],
                (TR[_blank] - TR[_nb]) << SH1[_t],
                (_t << (4 * _blank)) - (_t << (4 * _nb)))

TABLES = None


def load_tables():
    global TABLES
    if TABLES is None:
        path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                            'table.txt')
        with open(path, 'rb') as f:
            sections = f.read().split(b'\n\n')
        TABLES = []
        for s in sections:
            if s.strip():
                a = array.array('I')
                a.frombytes(lzma.decompress(base64.b64decode(s)))
                TABLES.append(a)
    return TABLES


def solve_manhattan(board, blank0, m0, limit=10000):
    """IDA* on Manhattan distance alone; None if it grows past limit nodes.

    Only used for boards near the goal, so easy files never pay for
    unpacking the pattern tables.  Same exact search, weaker bound.
    """
    bd = list(board)
    state0 = 0
    for i, t in enumerate(board):
        state0 |= t << (4 * i)
    tt = {}
    nodes = [0]
    nextb = [0]

    def dfs(g, blank, prev, m, state, bound):
        nodes[0] += 1
        if nodes[0] > limit:
            raise TimeoutError
        if m == 0:
            return g
        rem = bound - g
        old = tt.get(state)
        if old is not None and old >= rem:
            return None
        tt[state] = rem
        for nb, idx, _sh, _sh1 in NB2[blank]:
            if nb == prev:
                continue
            t = bd[nb]
            dm, _dt0, _dt1, ds = DATA[t][idx]
            m2 = m + dm
            f = g + 1 + m2
            if f > bound:
                if f < nextb[0]:
                    nextb[0] = f
                continue
            bd[blank] = t
            bd[nb] = 0
            r = dfs(g + 1, nb, blank, m2, state + ds, bound)
            if r is not None:
                return r
            bd[blank] = 0
            bd[nb] = t
        return None

    bound = m0
    try:
        while True:
            nextb[0] = 10 ** 9
            r = dfs(0, blank0, -1, m0, state0, bound)
            if r is not None:
                return r
            bound = nextb[0]
    except TimeoutError:
        return None


def solve(board):
    pos = [0] * 16
    for i, t in enumerate(board):
        pos[t] = i
    blank0 = pos[0]
    m0 = 0
    for t in range(1, 16):
        m0 += MD[t][pos[t]]
    if m0 == 0:
        return 0
    if TABLES is None and m0 <= 26:
        r = solve_manhattan(board, blank0, m0)
        if r is not None:
            return r
    tabs = load_tables()
    tab0 = [tabs[G0[t]] if t else None for t in range(16)]
    tab1 = [tabs[G1[t]] if t else None for t in range(16)]
    codes0 = [0, 0, 0]
    codes1 = [0, 0, 0]
    for x in range(1, 16):
        codes0[G0[x]] |= pos[x] << SH0[x]
        codes1[G1[x]] |= TR[pos[x]] << SH1[x]
    vals0 = [(tabs[g][codes0[g]] >> (2 * blank0)) & 3 for g in range(3)]
    vals1 = [(tabs[g][codes1[g]] >> (2 * TR[blank0])) & 3 for g in range(3)]
    s0 = vals0[0] + vals0[1] + vals0[2]
    s1 = vals1[0] + vals1[1] + vals1[2]
    bound = m0 + 2 * (s0 if s0 > s1 else s1)
    bd = list(board)
    state0 = 0
    for i, t in enumerate(board):
        state0 |= t << (4 * i)
    tt = {}
    nextb = [0]
    sys.setrecursionlimit(10000)

    def dfs(g, blank, prev, m, s0, s1, state, bound,
            bd=bd, codes0=codes0, codes1=codes1, vals0=vals0, vals1=vals1,
            nb2=NB2, g0=G0, g1=G1, tab0=tab0, tab1=tab1,
            data=DATA, tt=tt, nextb=nextb):
        if m == 0:
            return g
        rem = bound - g
        old = tt.get(state)
        if old is not None and old >= rem:
            return None
        tt[state] = rem
        g1_ = g + 1
        for nb, idx, sh, sh1 in nb2[blank]:
            if nb == prev:
                continue
            t = bd[nb]
            dm, dt0, dt1, ds = data[t][idx]
            m2 = m + dm
            gt = g0[t]
            oc = codes0[gt]
            nc = oc + dt0
            nv = (tab0[t][nc] >> sh) & 3
            s02 = s0 + nv - vals0[gt]
            # Prune on the first partition alone when it already busts
            # the bound: the true f (with max(s02, s12)) can only be
            # larger, so skipping the second table lookup is safe, and
            # recording this lower f as the next bound still keeps the
            # bound at or below the optimum (the optimal path's first
            # over-bound node has f <= optimum), so the first solution
            # found remains proven optimal.
            f0 = g1_ + m2 + 2 * s02
            if f0 > bound:
                if f0 < nextb[0]:
                    nextb[0] = f0
                continue
            gt1 = g1[t]
            oc1 = codes1[gt1]
            nc1 = oc1 + dt1
            nv1 = (tab1[t][nc1] >> sh1) & 3
            s12 = s1 + nv1 - vals1[gt1]
            f = g1_ + m2 + 2 * (s02 if s02 > s12 else s12)
            if f > bound:
                if f < nextb[0]:
                    nextb[0] = f
                continue
            bd[blank] = t
            bd[nb] = 0
            codes0[gt] = nc
            codes1[gt1] = nc1
            ov = vals0[gt]
            ov1 = vals1[gt1]
            vals0[gt] = nv
            vals1[gt1] = nv1
            r = dfs(g1_, nb, blank, m2, s02, s12, state + ds, bound)
            if r is not None:
                return r
            bd[blank] = 0
            bd[nb] = t
            codes0[gt] = oc
            codes1[gt1] = oc1
            vals0[gt] = ov
            vals1[gt1] = ov1
        return None

    while True:
        nextb[0] = 10 ** 9
        r = dfs(0, blank0, -1, m0, s0, s1, state0, bound)
        if r is not None:
            return r
        bound = nextb[0]


def main():
    in_dir = os.environ.get('MAKEFUN_INPUT_DIR') or '/input'
    out_dir = os.environ.get('MAKEFUN_OUTPUT_DIR') or '/output'
    name = None
    data = None
    if os.path.isdir(in_dir):
        files = sorted(os.listdir(in_dir))
        if files:
            name = files[0]
            with open(os.path.join(in_dir, name), 'rb') as f:
                data = f.read()
    if data is None:
        data = sys.stdin.buffer.read()
    nums = list(map(int, data.split()))
    answers = []
    for i in range(0, len(nums) - 15, 16):
        answers.append(str(solve(nums[i:i + 16])))
    out = ('\n'.join(answers) + '\n') if answers else ''
    if name is not None and os.path.isdir(out_dir):
        with open(os.path.join(out_dir, name.rsplit('.', 1)[0] + '.out'),
                  'w') as f:
            f.write(out)
    else:
        sys.stdout.write(out)


if __name__ == '__main__':
    main()
