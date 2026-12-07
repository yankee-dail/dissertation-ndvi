#!/usr/bin/env python3
"""
Рецензія EEET: залежність пар спостережень у Полтаві й умовна частка пропусків серед прийнятих оцінок.

Вхід - ряди NDVI ділянок 160 × 160 м, витягнуті тим самим load_zone, що й field_state.py:
    python - <<'EOF'
    import sys, numpy as np; sys.path.insert(0, 'scripts'); from pathlib import Path; from field_state import load_zone
    out = {}
    for z in ('calib', 'test'):
        s, sc = load_zone(Path('data/l2a/poltava2021/zones') / z, 8, 0.9)
        out[z] = np.array([(k[0], k[1], k[2], t, v) for k, d in s.items() for t, v in d.items()], float)
    np.savez_compressed('results/eeet_revision/poltava_plot_series.npz', **out)
    EOF
Далі:
    python scripts/field_state_bootstrap.py --series results/eeet_revision/poltava_plot_series.npz \
        --out results/eeet_revision/poltava_dependence.json

Рахує (калібрування gap×month, як у field_state.py, α = 0,1): покриття на test; 95 % інтервали з кластерного
бутстрепу за фрагментами 2,56 км (перевибірка фрагментів calib і test, перекалібрування щоразу) і за цільовими
датами; частку ділянко-днів сезону, що потребують перевірки; для Δ = 0,10/0,15/0,20 - частку прийнятих пар
(h ≤ Δ), P(|e| > Δ | h ≤ Δ), P(|e| > Δ і h ≤ Δ) і покриття прийнятих інтервалів.
"""
import argparse
import json
from datetime import date

import numpy as np

GAP = ((1, 10), (11, 20), (21, 40), (41, 60))


def gbin(g):
    out = np.full(g.shape, -1)
    for i, (lo, hi) in enumerate(GAP):
        out[(g >= lo) & (g <= hi)] = i
    return out


def pairs(A, maxgap=60):
    key = A[:, 0] * 10000 + A[:, 1] * 100 + A[:, 2]
    o = np.lexsort((A[:, 3], key)); A, key = A[o], key[o]
    st = np.r_[0, np.flatnonzero(np.diff(key)) + 1, len(A)]
    rows = []
    for s, e in zip(st[:-1], st[1:]):
        t, v = A[s:e, 3], A[s:e, 4]
        for i in range(1, len(t)):
            for j in range(i):
                if t[i] - t[j] <= maxgap:
                    rows.append((A[s, 0], t[i], t[i] - t[j], v[i] - v[j], key[s]))
    return np.array(rows)


def conf_q(r, a=0.1):
    r = np.sort(r); n = len(r)
    return np.nan if n == 0 else r[min(int(np.ceil((n + 1) * (1 - a))), n) - 1]


def q_table(r, b, m):
    qg = {i: conf_q(r[b == i]) for i in range(4)}
    Q = np.zeros((4, 13))
    for i in range(4):
        for mo in range(1, 13):
            s = (b == i) & (m == mo)
            Q[i, mo] = conf_q(r[s]) if s.sum() >= 200 else qg[i]
    return Q


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--series", required=True)
    ap.add_argument("--season", nargs=2, default=["2021-04-01", "2021-10-15"])
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    z = np.load(a.series)
    mon = lambda t: np.array([date.fromordinal(int(x)).month for x in t])
    Pc, Pt = pairs(z["calib"]), pairs(z["test"])
    mc, mt, bc, bt = mon(Pc[:, 1]), mon(Pt[:, 1]), gbin(Pc[:, 2]), gbin(Pt[:, 2])
    rc, rt = np.abs(Pc[:, 3]), np.abs(Pt[:, 3])
    Q = q_table(rc, bc, mc); ht = Q[bt, mt]

    # щоденні записи: лічильники (фрагмент, інтервал пропуску, місяць)
    A = z["test"]; s0, s1 = (date.fromisoformat(d).toordinal() for d in a.season)
    days = np.arange(s0, s1 + 1); dmon = mon(days)
    key = A[:, 0] * 10000 + A[:, 1] * 100 + A[:, 2]; o = np.lexsort((A[:, 3], key)); A2, k2 = A[o], key[o]
    st = np.r_[0, np.flatnonzero(np.diff(k2)) + 1, len(A2)]
    patches = np.unique(A[:, 0]).astype(int); pidx = {p: i for i, p in enumerate(patches)}
    N = np.zeros((len(patches), 5, 13)); N0 = np.zeros(len(patches))
    for s, e in zip(st[:-1], st[1:]):
        t = A2[s:e, 3]; pi = pidx[int(A2[s, 0])]
        j = np.searchsorted(t, days, side="right") - 1
        ok = j >= 0; g = days[ok] - t[j[ok]]; mm = dmon[ok]
        N0[pi] += (g == 0).sum()
        b = gbin(g); b[g > 60] = 4; sel = g > 0
        np.add.at(N[pi], (b[sel], mm[sel]), 1)

    def share(Qx, D, w=None):
        w = np.ones(len(patches)) if w is None else w
        Nw = (N * w[:, None, None]).sum(0); tot = Nw.sum() + (N0 * w).sum()
        need = Nw[4].sum() + sum(Nw[i, m] for i in range(4) for m in range(1, 13) if Qx[i, m] > D)
        return need / tot

    rng = np.random.default_rng(0)
    pc, pt = Pc[:, 0].astype(int), Pt[:, 0].astype(int)
    ci_ = {p: np.flatnonzero(pc == p) for p in np.unique(pc)}; ti_ = {p: np.flatnonzero(pt == p) for p in np.unique(pt)}
    covs, shares, conds = [], [], []
    for _ in range(a.boot):
        cp = rng.choice(list(ci_), len(ci_)); tp = rng.choice(list(ti_), len(ti_))
        ic = np.concatenate([ci_[p] for p in cp]); it = np.concatenate([ti_[p] for p in tp])
        Qb = q_table(rc[ic], bc[ic], mc[ic]); h, r = Qb[bt[it], mt[it]], rt[it]
        covs.append((r <= h).mean())
        acc = h <= 0.15
        if acc.any():
            conds.append((r[acc] > 0.15).mean())
        shares.append(share(Qb, 0.15, np.array([np.sum(tp == p) for p in patches], float)))
    conds_fixed = []  # калібрування фіксоване, перевибираються лише тестові фрагменти
    for _ in range(a.boot):
        it = np.concatenate([ti_[p] for p in rng.choice(list(ti_), len(ti_))])
        acc = ht[it] <= 0.15
        conds_fixed.append((rt[it][acc] > 0.15).mean())
    tdates = np.unique(Pt[:, 1]); di = {d: np.flatnonzero(Pt[:, 1] == d) for d in tdates}
    covd = [(rt[it] <= ht[it]).mean() for it in
            (np.concatenate([di[d] for d in rng.choice(tdates, len(tdates))]) for _ in range(a.boot))]
    ci = lambda x: [round(float(np.percentile(x, 2.5)), 3), round(float(np.percentile(x, 97.5)), 3)]
    res = {"pairs": {"calib": int(len(Pc)), "test": int(len(Pt))}, "test_patches": len(ti_), "calib_patches": len(ci_),
           "test_target_dates": int(len(tdates)), "plots_test": int(len(np.unique(Pt[:, 4]))),
           "coverage_gapxmonth": float((rt <= ht).mean()),
           "coverage_ci95_patch_bootstrap_calib_and_test": ci(covs), "coverage_ci95_date_bootstrap": ci(covd),
           "coverage_per_patch_p5_p95": ci([(rt[i] <= ht[i]).mean() for i in ti_.values()]),
           "check_share": {str(D): float(share(Q, D)) for D in (0.10, 0.15, 0.20)},
           "check_share_0.15_ci95_patch_bootstrap": ci(shares),
           "accepted": {str(D): {"share_pairs": float((ht <= D).mean()),
                                 "P_miss_given_accepted": float((rt[ht <= D] > D).mean()),
                                 "P_miss_and_accepted": float(((ht <= D) & (rt > D)).mean()),
                                 "coverage_within_accepted": float((rt[ht <= D] <= ht[ht <= D]).mean())}
                        for D in (0.10, 0.15, 0.20)},
           "P_miss_given_accepted_0.15_ci95_patch_bootstrap": ci(conds),
           "P_miss_given_accepted_0.15_ci95_test_patches_only": ci(conds_fixed), "B": a.boot}
    with open(a.out, "w") as f:
        json.dump(res, f, indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
