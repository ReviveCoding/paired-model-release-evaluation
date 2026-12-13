"""A deterministic release decision over validated, possibly partial paired scores."""

from itertools import product

import numpy as np

UNKNOWN = 2
CATEGORIES = ("base", "miss_func", "miss_param", "long_context")


class Gate:
    def __init__(self, suite, groups, floor=20, loss=20, retention=True):
        if not isinstance(suite, str) or suite not in ("BFCL", "IFEval"):
            raise ValueError("unknown evaluation suite")
        self.suite = suite
        self.groups = np.asarray(groups)
        allowed = CATEGORIES if suite == "BFCL" else ("single", "multiple")
        if self.groups.ndim != 1 or any(
            not isinstance(item, str) or item not in allowed for item in self.groups
        ):
            raise ValueError(f"each {suite} item must have one registered group")
        self.n = len(groups)
        if suite == "BFCL":
            scope = [self.groups == category for category in CATEGORIES]
            self.crit = scope[1] | scope[2]
            self.critical_parts = [1, 2]
        else:
            scope = [np.ones(self.n, dtype=bool), self.groups == "multiple"]
            self.crit = scope[1]
            self.critical_parts = [1]

        self.scope = np.asarray(scope)
        if not self.scope.any(axis=1).all() or not self.crit.any():
            raise ValueError("empty required group")
        self.floor = floor
        self.loss = loss
        self.retention = retention

        types = [0] * len(scope)
        masks = list(scope)
        if floor:
            types.extend([1] * len(scope))
            masks.extend(scope)
        if retention:
            types.append(2)
            masks.append(self.crit)
        self.types = np.asarray(types, np.int32)
        self.mask = np.ascontiguousarray(masks, dtype=np.int32)

        self.lo = np.empty((3, 9), np.int32)
        self.hi = np.empty_like(self.lo)
        for old, new in product(range(3), repeat=2):
            old_values = (0, 1) if old == UNKNOWN else (old,)
            new_values = (0, 1) if new == UNKNOWN else (new,)
            feasible = [
                (1 + 20 * (b - a), 100 * b - floor, loss * a - 100 * a * (1 - b))
                for a, b in product(old_values, new_values)
            ]
            column = 3 * old + new
            self.lo[:, column] = np.min(feasible, axis=0)
            self.hi[:, column] = np.max(feasible, axis=0)

        # Each bin is one contract membership pattern and one observed score pair.
        memberships, group_ids = np.unique(self.mask.T, axis=0, return_inverse=True)
        self._score_offsets = 9 * group_ids
        self._group_scope = memberships[:, :len(scope)].T
        self._critical_groups = memberships[:, self.critical_parts].any(axis=1)
        row_membership = memberships.T[:, :, None]
        shape = (len(types), 9 * len(memberships))
        lower = (row_membership * self.lo[self.types, None, :]).reshape(shape)
        upper = (row_membership * self.hi[self.types, None, :]).reshape(shape)
        self._bound_weights = np.vstack((lower, upper)).astype(np.int64)

    def score_counts(self, r, y):
        pairs = (3 * r + y).astype(np.intp, casting="same_kind", copy=False)
        return np.bincount(self._score_offsets + pairs, minlength=self._bound_weights.shape[1])

    def observe(self, counts, observed, arm, span, values):
        """Move newly scored pairs between bins, retaining cached observations."""
        old, new = observed[:, span]
        fresh = observed[arm, span] == UNKNOWN
        offsets = self._score_offsets[span][fresh]
        np.add.at(counts, offsets + 3 * old[fresh] + new[fresh], -1)
        observed[arm, span][fresh] = values[fresh]
        np.add.at(counts, offsets + 3 * old[fresh] + new[fresh], 1)
        return len(offsets)

    def bounds(self, r, y):
        return self._bounds_from_counts(self.score_counts(r, y))

    def _bounds_from_counts(self, counts):
        margins = self._bound_weights @ counts
        rows = len(self.types)
        return margins[:rows], margins[rows:]

    def census(self, r, y):
        """Independent reference written in terms of counts rather than possible-score bounds."""
        old = self.scope @ r.astype(int)
        new = self.scope @ y.astype(int)
        sizes = self.scope.sum(axis=1)
        passes = np.all(20 * (new - old) + sizes >= 0) and np.all(100 * new >= self.floor * sizes)
        prior_successes = int(r[self.crit].sum())
        lost = int(((r == 1) & (y == 0) & self.crit).sum())
        return int(passes and (not self.retention or 100 * lost <= self.loss * prior_successes))

    def decide(self, r, y, use_joint=True):
        return self.decide_counts(self.score_counts(r, y), use_joint)

    def decide_counts(self, counts, use_joint=True):
        lo, hi = self._bounds_from_counts(counts)
        if (lo >= 0).all():
            return 1, "all_lower", lo, hi
        if (hi < 0).any():
            return 0, "row_upper", lo, hi
        bins = counts.reshape(-1, 9)
        if not use_joint or not self.retention or not bins[:, 6:].any():
            return -1, "open", lo, hi

        # The upper relative margin is N + 20 * (max new passes - min old passes).
        # Each extra incumbent success spends 20 units of that group's margin.
        capacity = hi[:len(self.scope)] // 20
        # Pair columns for (unknown, 1) and (unknown, unknown).
        potential = bins[:, 7:].sum(axis=1) * self._critical_groups
        available = self._group_scope @ potential
        if self.suite == "BFCL":
            extra = sum(min(capacity[j], available[j]) for j in self.critical_parts)
        else:
            extra = min(capacity[0], capacity[1], available[1])

        critical = bins[self._critical_groups]
        current = int(critical[:, 3:6].sum())
        lost = int(critical[:, 3].sum())
        if self.loss * (current + int(extra)) < 100 * lost:
            return 0, "joint_infeasible", lo, hi
        return -1, "open", lo, hi

    def check_infeasible(self,r,y):
        """Independent general integer formulation, aggregating equivalent mask / observed pairs."""
        from scipy.optimize import milp,LinearConstraint,Bounds
        from collections import Counter
        classes=Counter((tuple(self.mask[:,i]),int(r[i]),int(y[i])) for i in range(self.n))
        cols=[];totals=[]
        for j,((mask,rr,yy),num) in enumerate(classes.items()):
            totals.append(num)
            for a,b in product((0,1),repeat=2):
                if rr not in (a,2) or yy not in (b,2):continue
                contribution=np.asarray((1+20*(b-a),100*b-self.floor,self.loss*a-100*a*(1-b)),float)
                cols.append((j,contribution[self.types]*mask,num))
        arr=np.zeros((len(classes)+len(self.mask),len(cols)))
        for i,(j,contrib,n) in enumerate(cols):arr[j,i]=1;arr[len(classes):,i]=contrib
        rhs=np.asarray(totals+[0]*len(self.mask))
        ans=milp(np.zeros(len(cols)),integrality=np.ones(len(cols)),bounds=Bounds(0,[v[2] for v in cols]),constraints=LinearConstraint(arr,rhs,totals+[np.inf]*len(self.mask)),options={'time_limit':5})
        return ans.status==2
