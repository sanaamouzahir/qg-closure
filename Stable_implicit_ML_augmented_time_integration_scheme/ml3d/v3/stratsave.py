"""ml3d/v3/stratsave.py -- stratified choice of the saved steps of a generating run (--save-spacing strat:K; default OFF,
the default stays even:16 until Sanaa decides).  Pure Python + numpy (no JAX): the data lane (v3/data.py) feeds it.

Every step is solved to its fixed point anyway; the lane logs cheap per-step scalars of ALL steps (steps_log.jsonl) and this
selector chooses the K steps whose full fields and passes are kept, ON THE FLY:
  * cells   time quarters Q1..Q4 of the planned steps 0 .. nst-1 (index i -> quarter min(3, 4 i // nst); steps past nst after
            a dt halving count to Q4) x contraction-rate bands of the 1-D band table (v3/train.BANDS) [0, 0.01), [0.01, 0.1),
            [0.1, 0.4), [0.4, 1] by the step's q_med = median measured pass rate (q >= 1 -> the top band);
  * quotas  K/4 saves per quarter (a remainder of K mod 4 goes to the earliest quarters); within a quarter one save per band;
  * spool   at most CAP = 4 candidates per (quarter, band) cell on disk, kept evenly spread in time by a stride rule: the
            cell keeps its n-th step when n mod stride = 0 (even bands) or stride - 1 (odd bands; stride starts at 1); when a 5th candidate would be kept, the
            stride doubles and the candidates off the new stride are dropped -- so the kept steps are spread evenly over
            the cell's steps so far; at most 16 candidates in the spool at once (one quarter is open at a time);
  * commit  at the end of each quarter: K/4 saves, round-robin over the bands starting from the RAREST band (fewest steps
            of the quarter in it); among the candidates the combination (one per slot, from the slot's band) that keeps the
            spacing and has the largest smallest gap to the other saves is taken (exhaustive: <= 4^(K/4) combinations); an EMPTY band's slot goes to the nearest band with candidates (the adjacent higher-q band
            first, then the lower one, then further out); a band whose candidates all break the spacing gives its slot to
            any candidate by time spacing (the one farthest from the saves already made); the spool is then discarded;
  * spacing saves at least Nt / (2K) steps apart (Nt = the run's planned steps), across quarters too;
  * small   a run with nst = Nt - 3 <= K saves every step.
Recorded (describe()): per-cell step / candidate / save counts, the band coverage achieved per quarter, every fill
decision, any shortfall, the largest spool size seen, and the saved step indices."""
import os
import pickle

import numpy as np

from ml3d.stepslog import BANDS, band_of   # noqa: F401  the 1-D band table (== v3/train.BANDS) and the band of a q_med

CAP = 4


def fill_order(b, nb=len(BANDS)):
    """the bands that take an empty band b's slot, nearest first, the higher-q neighbour before the lower one"""
    out = []
    for d in range(1, nb):
        for c in (b + d, b - d):
            if 0 <= c < nb:
                out.append(c)
    return out


class StratSelector:
    def __init__(self, K, nst, spool_dir, Nt=None, cap=CAP):
        self.K, self.nst, self.cap = int(K), max(int(nst), 1), int(cap)
        self.Nt = int(Nt) if Nt else self.nst + 3
        self.every = self.nst <= self.K
        self.min_gap = self.Nt / (2.0 * self.K)
        self.spool_dir = spool_dir
        self.slots = [self.K // 4 + (1 if q < self.K % 4 else 0) for q in range(4)]
        self.seen = [[0] * len(BANDS) for _ in range(4)]       # steps of each cell
        self.cand = {}                                          # (Q, b) -> sorted step indices in the spool
        self.saved = []                                         # committed step indices (all quarters)
        self.cells = {}                                         # (Q, b) -> dict(steps, candidates, saved)
        self.fills, self.shortfall, self.coverage = [], [], {}
        self.max_spool = 0
        self.closed = set()
        self.stride, self.ordinal = {}, {}
        if not self.every:
            os.makedirs(spool_dir, exist_ok=True)

    # ---------------------------------------------------------------------------------------------- per step
    def quarter(self, i):
        return min(3, (4 * int(i)) // self.nst)

    def last_of_quarter(self, i):
        """True when step i closes its quarter (the next planned step is in another quarter); Q4 closes at finish()"""
        Q = self.quarter(i)
        return Q < 3 and self.quarter(i + 1) != Q

    def _path(self, i):
        return os.path.join(self.spool_dir, 'cand_%07d.pkl' % int(i))

    @staticmethod
    def _on(n, stride, b):
        """the stride rule of band b: the FIRST step of each stride block for even bands, the LAST for odd bands (both nested
        under doubling); the two phases keep neighbouring bands' candidates apart in time"""
        return n % stride == (0 if b % 2 == 0 else stride - 1)

    def spool_size(self):
        return sum(len(v) for v in self.cand.values())

    def offer(self, i, q_med, payload):
        """step i with its q_med; payload() builds the dict kept for a save (called only when the step enters the spool).
        Returns True when the step is in the spool after the offer."""
        if self.every:
            return True
        b = band_of(q_med)
        Q = self.quarter(i)
        if b is None:
            return False
        n = self.seen[Q][b]                                     # this step is the cell's n-th (from 0)
        self.seen[Q][b] += 1
        c = self.cand.setdefault((Q, b), [])
        stride = self.stride.setdefault((Q, b), 1)
        keep = self._on(n, stride, b)
        if keep and len(c) >= self.cap:                         # double the stride: keep every other candidate
            stride *= 2
            self.stride[(Q, b)] = stride
            for j in [j for j in c if not self._on(self.ordinal[j], stride, b)]:
                c.remove(j)
                os.remove(self._path(j))
            keep = self._on(n, stride, b)
        if keep:
            with open(self._path(i), 'wb') as fh:
                pickle.dump(payload(), fh, protocol=pickle.HIGHEST_PROTOCOL)
            c.append(int(i))
            self.ordinal[int(i)] = n
        self.cand[(Q, b)] = sorted(c)
        self.max_spool = max(self.max_spool, self.spool_size())
        return keep

    # ---------------------------------------------------------------------------------------------- per quarter
    def _ok(self, i, chosen):
        return all(abs(i - j) >= self.min_gap for j in list(self.saved) + chosen)

    def _far(self, pool, chosen):
        ref = list(self.saved) + chosen
        return max(pool, key=lambda i: (min([abs(i - j) for j in ref]) if ref else 0, -i))

    def _best(self, assign, cand, limit=200000):
        """the spacing-valid choice of one distinct candidate per slot with, in this order of preference: the fewest slots
        drawn from a band other than their own / their nearest band (a filled slot may draw from any band with candidates,
        ranked by fill_order), then the largest smallest gap to every other save.  None when no spacing-valid choice exists
        (or the search is larger than limit)."""
        import itertools
        pools, rank = [], []
        for b, src in assign:
            if src == b:
                pools.append(list(cand[b]))
                rank.append({i: 0 for i in cand[b]})
            else:
                order = [c for c in fill_order(b) if cand[c]]
                pools.append([i for c in order for i in cand[c]])
                rank.append({i: k for k, c in enumerate(order) for i in cand[c]})
        if not pools or any(not p for p in pools) or np.prod([len(p) for p in pools], dtype=float) > limit:
            return None
        best, bkey = None, None
        for combo in itertools.product(*pools):
            if len(set(combo)) < len(combo):
                continue
            pts = sorted(list(self.saved) + list(combo))
            gaps = [y - x for x, y in zip(pts, pts[1:])]
            if gaps and min(gaps) < self.min_gap:
                continue
            key = (-sum(r[i] for r, i in zip(rank, combo)), min(gaps) if gaps else 0, -sum(combo))
            if bkey is None or key > bkey:
                best, bkey = list(combo), key
        return best

    def close_quarter(self, Q):
        """commit quarter Q's saves; returns [(step index, payload)] sorted by step index; the quarter's spool is removed"""
        if self.every or Q in self.closed:
            return []
        self.closed.add(Q)
        nb = len(BANDS)
        cand = {b: list(self.cand.get((Q, b), [])) for b in range(nb)}
        order = sorted(range(nb), key=lambda b: (self.seen[Q][b], b))            # the rarest band first
        ncand = sum(len(v) for v in cand.values())
        assign = []                                                              # (slot band, its nearest band with candidates)
        while len(assign) < min(self.slots[Q], ncand):
            for b in order:
                if len(assign) >= min(self.slots[Q], ncand):
                    break
                assign.append((b, b if cand[b] else next((c for c in fill_order(b) if cand[c]), None)))
        n_assigned = len(assign)
        chosen = self._best(assign, cand) if assign else []
        if chosen is None:                                      # no spacing-valid choice of all slots: greedy, by time
            chosen = []
            for b, src in assign:
                pool = [i for v in cand.values() for i in v if i not in chosen and self._ok(i, chosen)]
                if not pool:
                    self.shortfall.append(dict(quarter=Q + 1, band=b, reason='no candidate at spacing >= %.3g steps'
                                               % self.min_gap))
                    continue
                own = [i for i in pool if band_of_step(cand, i) == src]
                chosen.append(self._far(own or pool, chosen))
        for (b, src), i in zip(assign, chosen):                 # record every slot not filled from its own band
            got = band_of_step(cand, i)
            if got != b:
                self.fills.append(dict(quarter=Q + 1, band=b, empty=not cand[b], filled_from=got, nearest=src,
                                       rule='nearest band' if got == src else 'time spacing (nearest band too close)'))
        for k in range(n_assigned, self.slots[Q]):
            self.shortfall.append(dict(quarter=Q + 1, slot=k, reason='fewer candidates than slots'))
        out = []
        for i in sorted(chosen):
            with open(self._path(i), 'rb') as fh:
                out.append((i, pickle.load(fh)))
        for b in range(nb):
            sv = [i for i in chosen if i in cand[b]]
            self.cells[(Q, b)] = dict(steps=self.seen[Q][b], candidates=len(cand[b]), saved=len(sv))
            for i in cand[b]:
                p = self._path(i)
                if os.path.exists(p):
                    os.remove(p)
            self.cand.pop((Q, b), None)
        self.coverage[Q + 1] = sorted({b for b in range(nb) if self.cells[(Q, b)]['saved']})
        self.saved.extend(sorted(chosen))
        return out

    def finish(self):
        """close every open quarter (Q4 and any quarter that saw no closing step); returns the commits"""
        out = []
        for Q in range(4):
            out += self.close_quarter(Q)
        if not self.every and os.path.isdir(self.spool_dir):
            for f in os.listdir(self.spool_dir):
                if f.startswith('cand_') and f.endswith('.pkl'):
                    os.remove(os.path.join(self.spool_dir, f))
            try:
                os.rmdir(self.spool_dir)
            except OSError:
                pass
        return out

    def describe(self):
        if self.every:
            return dict(rule='strat', K=self.K, planned_steps=self.nst, every_step=True,
                        note='nst = Nt - 3 <= K: every step saved')
        return dict(rule='strat', K=self.K, planned_steps=self.nst, Nt=self.Nt, every_step=False, cap_per_cell=self.cap,
                    bands=[list(b) for b in BANDS], slots_per_quarter=self.slots, min_gap_steps=self.min_gap,
                    cells={'Q%d_b%d' % (Q + 1, b): v for (Q, b), v in sorted(self.cells.items())},
                    coverage={'Q%d' % k: v for k, v in self.coverage.items()}, fills=self.fills, shortfall=self.shortfall,
                    max_spool=self.max_spool, saved=sorted(self.saved))


def band_of_step(cand, i):
    for b, v in cand.items():
        if i in v:
            return b
    return None
