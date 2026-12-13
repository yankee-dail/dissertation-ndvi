#!/usr/bin/env python3
"""
Конформні пороги тривоги: спільний (marginal) і окремий для кожної групи (Mondrian).

Група - комбінація доступних джерел даних на момент прогнозу, наприклад
    (бін давності опорного знімка Sentinel-2, чи був Sentinel-1 між опорним знімком і ціллю).
Поріг групи - скоригований квантиль оцінок невідповідності на калібрувальних пікселях цієї групи:
    q_g = s_(⌈(n_g + 1)(1 − α)⌉),  тоді P(s > q_g | група g) ≤ α для обмінюваних даних.
Якщо в групі менше min_n калібрувальних пар, береться поріг батьківської групи
(без останньої ознаки), а за її відсутності - спільний; що саме взято, записується у fallback.

Оцінки невідповідності s мають бути «більше = гірше» (наприклад NDVI(μ) − NDVI(y)).
Калібрувальні пікселі однієї ділянки залежні; гарантія тоді наближена, а її фактичне
виконання перевіряється на окремій тестовій зоні (scripts/hail_swath_eval.py).
"""
import numpy as np


def conformal_quantile(scores, alpha):
    """s_(⌈(n+1)(1−α)⌉); +inf, якщо n замале для рівня α (поріг, що ніколи не спрацює)."""
    s = np.sort(np.asarray(scores, float))
    s = s[np.isfinite(s)]
    n = len(s)
    k = int(np.ceil((n + 1) * (1 - alpha)))
    return np.inf if n == 0 or k > n else float(s[k - 1])


def group_keys(*columns):
    """Рядки-ключі груп з кількох цілочисельних ознак: (2, 1) -> '2|1'."""
    cols = [np.asarray(c).astype(int).ravel() for c in columns]
    if not cols:
        return np.array([])
    # рядки будуються лише для унікальних комбінацій, далі - індексація (швидко на мільйонах пікселів)
    uniq, inv = np.unique(np.stack(cols, axis=1), axis=0, return_inverse=True)
    names = np.array(["|".join(map(str, t)) for t in uniq])
    return names[np.asarray(inv).ravel()]


class Thresholds:
    def __init__(self, alpha=0.1, min_n=200):
        self.alpha, self.min_n = alpha, min_n
        self.q_all, self.q, self.n, self.fallback = None, {}, {}, {}

    def fit(self, scores, keys):
        scores, keys = np.asarray(scores, float), np.asarray(keys)
        self.q_all = conformal_quantile(scores, self.alpha)
        uniq = np.unique(keys)
        # спершу всі «батьківські» групи (префікси ключа), щоб було куди відступати
        prefixes = {k.rsplit("|", d)[0] for k in uniq for d in range(1, k.count("|") + 1)}
        for g in sorted(set(uniq) | prefixes, key=lambda x: x.count("|")):
            m = keys == g if g in uniq else np.char.startswith(keys.astype(str), g + "|")
            self.n[g] = int(m.sum())
            if self.n[g] >= self.min_n:
                self.q[g], self.fallback[g] = conformal_quantile(scores[m], self.alpha), None
            else:
                parent = g.rsplit("|", 1)[0] if "|" in g else None
                while parent is not None and parent not in self.q:
                    parent = parent.rsplit("|", 1)[0] if "|" in parent else None
                self.q[g] = self.q[parent] if parent is not None else self.q_all
                self.fallback[g] = parent or "all"
        return self

    def threshold(self, keys, mode="mondrian"):
        keys = np.asarray(keys)
        if mode == "marginal":
            return np.full(keys.shape, self.q_all)
        out = np.empty(keys.shape)
        for g in np.unique(keys):
            q = self.q.get(g)
            if q is None:  # група, якої не було в калібруванні: найближчий відомий префікс
                p = g
                while "|" in p and q is None:
                    p = p.rsplit("|", 1)[0]
                    q = self.q.get(p)
                q = self.q_all if q is None else q
            out[keys == g] = q
        return out

    def alarm(self, scores, keys, mode="mondrian"):
        return np.asarray(scores, float) > self.threshold(keys, mode)

    def table(self):
        return [{"group": g, "n_calib": self.n[g], "threshold": self.q[g], "fallback": self.fallback[g]}
                for g in sorted(self.q)]


def _selftest(seed=0):
    """Синтетика: дві групи з різним розкидом. Спільний поріг дає нерівні частки тривог,
    окремі - близькі до α в обох."""
    rng = np.random.default_rng(seed)
    n = 20000
    g = rng.integers(0, 2, n)
    s = rng.normal(0, np.where(g == 0, 0.05, 0.15))
    keys = group_keys(g)
    cal, tst = slice(0, n // 2), slice(n // 2, n)
    th = Thresholds(alpha=0.1, min_n=50).fit(s[cal], keys[cal])
    res = {}
    for mode in ("marginal", "mondrian"):
        a = th.alarm(s[tst], keys[tst], mode)
        res[mode] = [float(a[g[tst] == i].mean()) for i in (0, 1)]
    assert abs(res["mondrian"][0] - 0.1) < 0.02 and abs(res["mondrian"][1] - 0.1) < 0.02, res
    assert res["marginal"][0] < 0.05 and res["marginal"][1] > 0.15, res
    # відступ до батьківської групи
    k2 = group_keys(g, rng.integers(0, 2, n))
    k2[:10] = "0|9"  # мала підгрупа
    th2 = Thresholds(alpha=0.1, min_n=50).fit(s, k2)
    assert th2.fallback["0|9"] == "0" and th2.q["0|9"] == th2.q["0"]
    return res


if __name__ == "__main__":
    print(_selftest())
