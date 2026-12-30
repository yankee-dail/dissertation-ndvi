#!/usr/bin/env python3
"""
Кроки 5–8: оцінювання детектора пошкоджень на смугах граду MRMS MESH.

Вхід - по одному npz на подію (готує hail_swath_predict.py) на сітці Sentinel-2 20 м:
    score_<det>      (H, W) оцінка невідповідності «більше = гірше», det ∈ ndvi, ndre, ms, dndvi
                     (dndvi - проста різниця NDVI до/після, без моделі)
    mesh             (H, W) MESH доби граду, мм (передискретизовано з 1 км)
    mesh_window_max  (H, W) максимум MESH за D−3 … D+3, мм
    dist_km          (H, W) відстань до межі смуги, км (від'ємна всередині смуги)
    crop             (H, W) клас CDL (1 кукурудза, 5 соя, інше - інші)
    valid            (H, W) bool: чистий піксель цілі й опорного знімка, вегетація на опорному знімку
    ref_age_days     скаляр або (H, W): давність опорного знімка, діб
    s1               скаляр 0/1: чи був Sentinel-1 між опорним знімком і ціллю
    days_after       скаляр: діб від граду до цільового знімка
    spc_rc           (k, 2) рядок/стовпчик точкових звітів SPC у сітці події (може бути порожнім)
і один npz калібрування (каліброва зона без граду): score_<det>, ref_age_days, s1 - 1-D по пікселях.

Що рахується (α задається, типово 0,1 і 0,05):
  * ВАЛІДНІСТЬ (без міток граду): частка тривог на контрольних пікселях (mesh_window_max = 0 і
    dist_km > --buffer-km) - загалом і для кожної групи джерел, спільний поріг проти Mondrian;
  * ЧУТЛИВІСТЬ: частка тривог у смузі за бінами MESH (25–40, 40–60, >60 мм), за культурою,
    за діб після граду, за кільцями відстані від межі смуги (−5 … +10 км);
  * ROC AUC смуга проти контролю для кожної події (без порогу), медіана за подіями;
  * СТІЙКІСТЬ до зсуву смуги: та сама чутливість для смуги, зсунутої на 2 км (середнє 4 напрямків);
  * ЛОКАЛЬНЕ КАЛІБРУВАННЯ (режим local): поріг події - конформний квантиль на полях 5–10 км від смуги
    (чорні квадрати шахового поділу ~2,4 км); хибні тривоги всіх режимів перевіряються на білих квадратах;
  * ТОЧКА ПРОТИ СМУГИ: схема ESWD (вікно 7,7 км навколо звіту SPC проти 8 вікон на відстані
    --point-off-km, типово 9 км - стільки вміщує сітка події з кільцем 8 км; у монографії було 18 км)
    і схема смуги на тих самих подіях. Вікно, що не вміщується в сітку, пропускається.
Оцінки можуть мати вісь запусків моделі (S, H, W): пороги калібруються для кожного запуску окремо,
метрики події усереднюються за запусками, ДІ - бутстреп за подіями. Події, де опорний знімок
не раніше доби граду (ref_before_event = False), не оцінюються.
95 % ДІ - бутстреп за подіями (перевибірка подій, пороги фіксовані).

    python scripts/hail_swath_eval.py --events data/hail_swath/pred --calib data/hail_swath/calib.npz \
        --out results/hail_swath/summary.json
    python scripts/hail_swath_eval.py --selftest
"""
import argparse
import json
import sys
import time
from pathlib import Path

import warnings

import numpy as np

warnings.filterwarnings("ignore", category=RuntimeWarning)

sys.path.insert(0, str(Path(__file__).parent))
from mondrian import Thresholds, conformal_quantile, group_keys

DETS = ("ndvi", "ndre", "ms", "dndvi", "dndre")   # оцінки, яких немає у файлах подій, пропускаються
MODES = ("marginal", "mondrian", "local")          # також: cfar, lcp (--modes)
AGE_BINS = (0, 10, 20, 10_000)   # 0–10, 11–20, >20 діб
MESH_BINS = ((25, 40), (40, 60), (60, 1e9))
RINGS = ((-1e9, -2), (-2, 0), (0, 2), (2, 5), (5, 10))
PX_KM = 0.02
LOCAL_BLOCK_KM = 2.4   # квадрат шахового поділу полів довкола смуги
LOCAL_MIN_N = 200      # мінімум калібрувальних пікселів для порогу події
LOCAL_RING = (5.0, 10.0)   # кільце полів довкола смуги, км від межі
LOCAL_SPLIT = "checker"    # checker - шаховий поділ; halves - дві протилежні половини кільця
LOCAL_GAP_KM = 0.0         # перевірочні пікселі не ближче за цю відстань до краю свого квадрата (до калібрувальних)
LCP_H_KM = 5.0             # ширина ядра локалізованого конформного порогу (Guan 2023)


def _far_split(ev, valid, px_km):
    """Калібрувальні й перевірочні пікселі на полях довкола смуги."""
    d0 = ev["dist_km"]
    r1, r2 = LOCAL_RING
    far = valid & (d0 >= r1) & (d0 < r2) & (ev["mesh_window_max"] < 25)
    rr, cc = np.indices(valid.shape)
    if LOCAL_SPLIT == "halves":
        sw = d0 < 0
        cy, cx = (rr[sw].mean(), cc[sw].mean()) if sw.any() else ((valid.shape[0] - 1) / 2, (valid.shape[1] - 1) / 2)
        up = np.arctan2(rr - cy, cc - cx) >= 0
        return far & up, far & ~up
    bpx = max(1, int(round(LOCAL_BLOCK_KM / px_km)))
    black = ((rr // bpx + cc // bpx) % 2) == 0
    cal, val = far & black, far & ~black
    if LOCAL_GAP_KM > 0:
        g = int(round(LOCAL_GAP_KM / px_km))
        pr, pc = rr % bpx, cc % bpx
        val &= (pr >= g) & (pr < bpx - g) & (pc >= g) & (pc < bpx - g)
    return cal, val


def _block_threshold(ev, s, valid, cal, alpha, mode, px_km):
    """Поріг на блоках 2,4 км: cfar - квантиль усіх чинних пікселів у кільці r1–r2 км довкола блоку
    (як в радарному CFAR, без знання про смугу); lcp - зважений квантиль калібрувальних пікселів,
    вага exp(-d²/2h²) від центру блоку, з вагою 1 для самої тестової точки (Guan 2023)."""
    key = ("_thr", mode, alpha)
    if key in ev:
        return ev[key]
    H, W = s.shape
    bpx = max(1, int(round(LOCAL_BLOCK_KM / px_km)))
    rr, cc = np.indices(s.shape)
    if mode == "cfar":
        ref = valid.copy(); ref[1::2, :] = False; ref[:, 1::2] = False   # кожен другий піксель
    else:
        ref = cal
    ry, rx = rr[ref] * px_km, cc[ref] * px_km
    rs = s[ref]
    order = np.argsort(rs); ry, rx, rs = ry[order], rx[order], rs[order]
    thr = np.full(s.shape, np.nan, np.float32)
    r1, r2 = LOCAL_RING
    for by in range(0, H, bpx):
        for bx in range(0, W, bpx):
            yc, xc = (by + min(bpx, H - by) / 2) * px_km, (bx + min(bpx, W - bx) / 2) * px_km
            d = np.hypot(ry - yc, rx - xc)
            if mode == "cfar":
                sel = (d >= r1) & (d < r2)
                q = conformal_quantile(rs[sel], alpha) if sel.sum() >= LOCAL_MIN_N else np.nan
            else:
                w = np.exp(-0.5 * (d / LCP_H_KM) ** 2)
                if len(w) < LOCAL_MIN_N:
                    q = np.nan
                else:
                    cw = np.cumsum(w) / (w.sum() + 1.0)
                    j = np.searchsorted(cw, 1 - alpha)
                    q = rs[j] if j < len(rs) else np.inf
            thr[by:by + bpx, bx:bx + bpx] = q
    ev[key] = thr
    return thr


def age_bin(age):
    return np.digitize(np.asarray(age, float), AGE_BINS[1:-1], right=True)


def keys_for(age, s1, shape=None, month=None):
    """Група: бін давності опорного знімка | Sentinel-1 (1, 0, −1 невідомо) [| місяць]."""
    a = age_bin(age if shape is None else np.broadcast_to(age, shape))
    s = np.broadcast_to(np.asarray(s1, int), a.shape)
    cols = [a.ravel(), s.ravel()]
    if month is not None:
        cols.append(np.broadcast_to(np.asarray(month, int), a.shape).ravel())
    return group_keys(*cols).reshape(a.shape)


def window_means(alarm, valid, centre_rc, half_px):
    """Частка тривог у квадратному вікні; NaN, якщо вікно не вміщується в сітку події цілком."""
    r, c = centre_rc
    H, W = alarm.shape
    if r - half_px < 0 or c - half_px < 0 or r + half_px + 1 > H or c + half_px + 1 > W:
        return np.nan
    sl = (slice(r - half_px, r + half_px + 1), slice(c - half_px, c + half_px + 1))
    v = valid[sl]
    return np.nan if v.sum() < 50 else float(alarm[sl][v].mean())


def _shift(a, dy, dx, fill):
    out = np.full_like(a, fill, dtype=float)
    H, W = a.shape
    ys, yd = (slice(0, H - dy), slice(dy, H)) if dy >= 0 else (slice(-dy, H), slice(0, H + dy))
    xs, xd = (slice(0, W - dx), slice(dx, W)) if dx >= 0 else (slice(-dx, W), slice(0, W + dx))
    out[yd, xd] = a[ys, xs]
    return out


def _event_keys(ev, shape):
    """Групи пікселів події: унікальні ключі й індекс пікселя в них (рахується один раз на подію)."""
    if "_uk" not in ev:
        keys = keys_for(ev["ref_age_days"], ev["s1"], shape, ev.get("month"))
        uk, inv = np.unique(keys, return_inverse=True)
        ev["_uk"], ev["_kinv"] = uk, np.asarray(inv).reshape(shape)
    return ev["_uk"], ev["_kinv"]


def per_event(ev, th, det, mode, buffer_km, shift_px=None, point_off_km=9.0, light=False):
    s = np.asarray(ev[f"score_{det}"], np.float32)
    valid = ev["valid"].astype(bool) & np.isfinite(s)
    s = np.where(np.isfinite(s), s, -np.inf)
    px_km = float(ev.get("px_km", PX_KM))
    uk, kinv = _event_keys(ev, s.shape)
    # поля довкола смуги (5–10 км, без MESH ≥ 25 мм за ±3 доби), поділені шахово на квадрати ~2,4 км:
    # чорні - калібрування порогу події (режим local), білі - перевірка хибних тривог для всіх режимів
    far_cal, far_val = _far_split(ev, valid, px_km)
    if mode in ("cfar", "lcp"):
        thr = _block_threshold(ev, s, valid, far_cal, th[det].alpha, mode, px_km)
        valid = valid & np.isfinite(thr)
        alarm = (s > np.where(np.isfinite(thr), thr, np.inf)) & valid
        far_val = far_val & valid
    elif mode == "local":
        q = conformal_quantile(s[far_cal], th[det].alpha) if far_cal.sum() >= LOCAL_MIN_N else np.nan
        alarm = (s > q) & valid if np.isfinite(q) else np.zeros(s.shape, bool)
        if not np.isfinite(q):
            valid = np.zeros(s.shape, bool)  # подія без достатнього калібрування не оцінюється
            far_val = valid
    else:
        alarm = (s > th[det].threshold(uk, mode)[kinv]) & valid
    dist, mesh = ev["dist_km"], ev["mesh"]
    if shift_px:  # зсув смуги (dy, dx) у пікселях без загортання країв: звільнене місце - «далеко від смуги»
        dy, dx = shift_px
        dist, mesh = _shift(dist, dy, dx, 1e9), _shift(mesh, dy, dx, 0.0)
    ctrl = valid & (ev["mesh_window_max"] <= 0) & (dist > buffer_km)
    sw = valid & (dist < 0)
    out = {"control": float(alarm[ctrl].mean()) if ctrl.sum() >= 100 else np.nan,
           "swath": float(alarm[sw].mean()) if sw.sum() >= 100 else np.nan,
           "n_swath": int(sw.sum()), "n_control": int(ctrl.sum()),
           "far_val": float(alarm[far_val].mean()) if far_val.sum() >= 100 else np.nan}
    if light:  # для зсунутої смуги потрібна лише частка тривог у смузі
        return out
    for lo, hi in MESH_BINS:
        m = sw & (mesh >= lo) & (mesh < hi)
        out[f"mesh_{lo}"] = float(alarm[m].mean()) if m.sum() >= 50 else np.nan
    for lo, hi in RINGS:
        m = valid & (dist >= lo) & (dist < hi)
        out[f"ring_{lo}_{hi}"] = float(alarm[m].mean()) if m.sum() >= 50 else np.nan
    for name, code in (("corn", 1), ("soy", 5)):
        m = sw & (ev["crop"] == code)
        out[f"crop_{name}"] = float(alarm[m].mean()) if m.sum() >= 50 else np.nan
    # контраст усередині події: смуга (і її найсильніша частина) мінус поле за 5–10 км від смуги;
    # зсув рівня тривог між роками й районами однаково зачіпає обидві частини й скорочується
    far = out["ring_5_10"]
    out["swath_minus_far"] = out["swath"] - far
    for lo, _ in MESH_BINS:
        out[f"mesh_{lo}_minus_far"] = out[f"mesh_{lo}"] - far
    # ROC AUC смуга проти контролю (Манн–Вітні), без порогу
    a, b = s[sw], s[ctrl]
    if len(a) >= 100 and len(b) >= 100:
        rng = np.random.default_rng(0)
        a = rng.choice(a, min(len(a), 20000), replace=False); b = rng.choice(b, min(len(b), 20000), replace=False)
        ranks = np.argsort(np.argsort(np.r_[a, b])) + 1
        out["auc"] = float((ranks[:len(a)].sum() - len(a) * (len(a) + 1) / 2) / (len(a) * len(b)))
    else:
        out["auc"] = np.nan
    # точка проти смуги: схема ESWD навколо кожного звіту SPC
    half = int(round(3.85 / px_km)); off = int(round(point_off_km / px_km))
    pts = []
    for r, c in np.asarray(ev.get("spc_rc", np.zeros((0, 2))), int):
        e = window_means(alarm, valid, (r, c), half)
        cs = [window_means(alarm, valid, (r + dr * off, c + dc * off), half)
              for dr in (-1, 0, 1) for dc in (-1, 0, 1) if (dr, dc) != (0, 0)]
        cs = [x for x in cs if np.isfinite(x)]
        if np.isfinite(e) and len(cs) >= 4:
            pts.append(e - float(np.mean(cs)))
    out["point_minus_control"] = float(np.mean(pts)) if pts else np.nan
    n_al = np.bincount(kinv[ctrl], weights=alarm[ctrl], minlength=len(uk))
    n_all = np.bincount(kinv[ctrl], minlength=len(uk))
    out["keys_control"] = {str(uk[i]): [int(n_al[i]), int(n_all[i])] for i in np.nonzero(n_all)[0]}
    n_al = np.bincount(kinv[far_val], weights=alarm[far_val], minlength=len(uk))
    n_all = np.bincount(kinv[far_val], minlength=len(uk))
    out["keys_far"] = {str(uk[i]): [int(n_al[i]), int(n_all[i])] for i in np.nonzero(n_all)[0]}
    return out


def boot_ci(x, B=1000, seed=0):
    x = np.asarray([v for v in x if np.isfinite(v)], float)
    if len(x) < 3:
        return [float(np.mean(x)) if len(x) else np.nan, np.nan, np.nan, len(x)]
    rng = np.random.default_rng(seed)
    m = np.array([rng.choice(x, len(x)).mean() for _ in range(B)])
    return [float(x.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5)), len(x)]


def boot_ci_days(x, days, B=1000, seed=0):
    """Бутстреп за конвективними добами: смуги однієї доби разом (спільна погода й знімки)."""
    x = np.asarray(x, float); days = np.asarray(days); ok = np.isfinite(x)
    x, days = x[ok], days[ok]
    if len(x) < 3:
        return [np.nan, np.nan, np.nan, len(x), 0]
    u, inv = np.unique(days, return_inverse=True)
    sums, cnt = np.bincount(inv, weights=x), np.bincount(inv)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(u), (B, len(u)))
    m = sums[idx].sum(1) / cnt[idx].sum(1)
    return [float(x.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5)), len(x), len(u)]


def _seed_view(ev, k):
    v = dict(ev)
    for d in [d for d in DETS if f"score_{d}" in ev]:
        a = np.asarray(ev[f"score_{d}"], np.float32)
        v[f"score_{d}"] = a[k] if a.ndim == 3 else a
    return v


def evaluate(events, calib, alphas=(0.1, 0.05), buffer_km=3.0, B=1000, point_off_km=9.0, use_month=True):
    events = [e for e in events if bool(e.get("ref_before_event", True))]
    c0 = np.asarray(calib["score_ndvi"])
    n_seeds = c0.shape[0] if c0.ndim == 2 else 1
    month = calib.get("month") if use_month else None
    if not use_month:
        for e in events:
            e.pop("month", None)
    for e in events:  # ключі груп один раз на подію; _seed_view копіює їх разом з подією
        a = np.asarray(e["score_ndvi"])
        _event_keys(e, a.shape[-2:])
    ckeys_all = keys_for(np.asarray(calib["ref_age_days"]), np.asarray(calib["s1"]),
                         month=None if month is None else np.asarray(month))
    res = {"n_events": len(events), "n_seeds": n_seeds}
    t0 = time.time()
    for alpha in alphas:
        th_seed = []
        for k in range(n_seeds):
            th = {}
            for d in DETS:
                if f"score_{d}" not in calib:   # оцінка без калібрувального набору: лише пороги з полів довкола
                    th[d] = Thresholds(alpha=alpha); continue
                sc = np.asarray(calib[f"score_{d}"], np.float32)
                sc = sc[k] if sc.ndim == 2 else sc
                ok = np.isfinite(sc)
                th[d] = Thresholds(alpha=alpha).fit(sc[ok], ckeys_all[ok])
            th_seed.append(th)
        for det in [d for d in DETS if f"score_{d}" in events[0]]:
            for mode in MODES:
                if mode in ("marginal", "mondrian") and f"score_{det}" not in calib:
                    continue
                per_seed, shifted_seed = [], []
                for k in range(n_seeds):
                    evs = [_seed_view(ev, k) for ev in events]
                    per_seed.append([per_event(e, th_seed[k], det, mode, buffer_km, point_off_km=point_off_km)
                                     for e in evs])
                    px = [float(e.get("px_km", PX_KM)) for e in evs]
                    shifted_seed.append([np.nanmean([per_event(e, th_seed[k], det, mode, buffer_km,
                                                               shift_px=sh, point_off_km=point_off_km,
                                                               light=True)["swath"]
                                                     for sh in ((int(round(2 / p)), 0), (-int(round(2 / p)), 0),
                                                                (0, int(round(2 / p))), (0, -int(round(2 / p))))])
                                         for e, p in zip(evs, px)])
                keys_metric = [k for k in per_seed[0][0] if k not in ("keys_control", "keys_far")]
                rows = [{m: np.nanmean([per_seed[k][i][m] for k in range(n_seeds)]) for m in keys_metric}
                        for i in range(len(events))]
                agg = {m: boot_ci([r[m] for r in rows], B) for m in keys_metric}
                if alpha == alphas[0]:  # рядки подій (середнє за запусками) для тестів тренду й розбивок за роками
                    agg["per_event"] = [dict(id=str(e.get("_id", i)), mesh_max=float(np.nanmax(e["mesh"])),
                                             days_after=float(e.get("days_after", np.nan)),
                                             **{m: (None if not np.isfinite(r[m]) else round(float(r[m]), 5))
                                                for m in keys_metric})
                                        for i, (e, r) in enumerate(zip(events, rows))]
                days = [str(e.get("_id", i))[:8] for i, e in enumerate(events)]
                for m in ("far_val", "swath", "swath_minus_far"):
                    agg[f"{m}_by_day"] = boot_ci_days([r[m] for r in rows], days, B)
                fv = np.array([r["far_val"] for r in rows], float); fv = fv[np.isfinite(fv)]
                if len(fv):
                    agg["far_val_per_storm"] = {"median": float(np.median(fv)), "p05": float(np.percentile(fv, 5)),
                                                "p95": float(np.percentile(fv, 95)),
                                                "within_half_alpha": float(np.mean(np.abs(fv - alpha) <= alpha / 2)),
                                                "n": int(len(fv))}
                agg["swath_shift2km"] = boot_ci(np.nanmean(np.array(shifted_seed, float), axis=0), B)
                agg["by_seed_control"] = [float(np.nanmean([r["control"] for r in per_seed[k]])) for k in range(n_seeds)]
                agg["by_seed_swath"] = [float(np.nanmean([r["swath"] for r in per_seed[k]])) for k in range(n_seeds)]
                tot = {}
                for k in range(n_seeds):
                    for r in per_seed[k]:
                        for g, (n_al, n) in r["keys_control"].items():
                            t = tot.setdefault(g, [0, 0]); t[0] += n_al; t[1] += n
                agg["control_by_group"] = {g: {"alarm_rate": a / n if n else np.nan, "n": n} for g, (a, n) in tot.items()}
                tot = {}
                for k in range(n_seeds):
                    for r in per_seed[k]:
                        for g, (n_al, n) in r["keys_far"].items():
                            t = tot.setdefault(g, [0, 0]); t[0] += n_al; t[1] += n
                agg["far_val_by_group"] = {g: {"alarm_rate": a / n if n else np.nan, "n": n} for g, (a, n) in tot.items()}
                agg["thresholds_seed0"] = th_seed[0][det].table() if th_seed[0][det].q_all is not None else []
                res[f"alpha{alpha}/{det}/{mode}"] = agg
                print(f"[{time.time() - t0:7.0f} с] α={alpha} {det:5s} {mode:9s} контроль "
                      f"{agg['control'][0]:.3f}  поля 5–10 км (перевірка) {agg['far_val'][0]:.3f}  смуга {agg['swath'][0]:.3f}  "
                      f"AUC {agg['auc'][0]:.3f}", flush=True)
    return res


def load_events(folder):
    paths = sorted(Path(folder).glob("*.npz"))
    out = []
    for i, p in enumerate(paths):
        e = dict(np.load(p, allow_pickle=True))
        e["_id"] = p.stem
        out.append(e)
        if (i + 1) % 100 == 0 or i + 1 == len(paths):
            print(f"прочитано подій: {i + 1}/{len(paths)}", flush=True)
    return out


def selftest():
    """Синтетика: шум, що залежить від давності опорного знімка; у смузі - зсув оцінки, що росте з MESH.
    Очікуємо: Mondrian тримає α на контролі в кожній групі, спільний поріг - ні; тривоги ростуть з MESH."""
    rng = np.random.default_rng(1)
    sd = {0: 0.04, 1: 0.07, 2: 0.12}

    def scene(age, s1, hail=True, n=200):
        ab = int(age_bin(age))
        base = rng.normal(0, sd[ab] * (0.8 if s1 else 1.0), (n, n))
        yy, xx = np.mgrid[0:n, 0:n]
        dist = (np.abs(yy - n / 2) - 15) * PX_KM if hail else np.full((n, n), 99.0)
        mesh = np.where(dist < 0, 25 + 50 * np.clip(-dist / 0.3, 0, 1), 0.0)
        eff = np.where(mesh >= 60, 0.25, np.where(mesh >= 40, 0.12, np.where(mesh >= 25, 0.05, 0)))
        ev = {f"score_{d}": base + eff * (1.0 if d != "dndvi" else 0.7) for d in DETS}
        ev.update(mesh=mesh, mesh_window_max=mesh, dist_km=dist, crop=np.where(xx < n / 2, 1, 5),
                  valid=np.ones((n, n), bool), ref_age_days=age, s1=s1, days_after=3,
                  spc_rc=np.array([[n // 2, n // 2]]))
        return ev

    cal = [scene(a, s, hail=False, n=120) for a in (5, 15, 30) for s in (0, 1) for _ in range(3)]
    calib = {f"score_{d}": np.concatenate([c[f"score_{d}"].ravel() for c in cal]) for d in DETS}
    calib["ref_age_days"] = np.concatenate([np.full(c["score_ndvi"].size, c["ref_age_days"]) for c in cal])
    calib["s1"] = np.concatenate([np.full(c["score_ndvi"].size, c["s1"]) for c in cal])
    events = [scene(a, s) for a in (5, 15, 30) for s in (0, 1) for _ in range(4)]
    res = evaluate(events, calib, alphas=(0.1,), buffer_km=0.5, B=200, use_month=False)
    mo, ma = res["alpha0.1/ndvi/mondrian"], res["alpha0.1/ndvi/marginal"]
    # те саме з віссю запусків (2 однакові запуски) і місяцем у ключах
    ev2 = [dict(e, **{f"score_{d}": np.stack([e[f"score_{d}"]] * 2) for d in DETS}, month=7) for e in events[:6]]
    cal2 = dict(calib, **{f"score_{d}": np.stack([calib[f"score_{d}"]] * 2) for d in DETS},
                month=np.full(calib["s1"].shape, 7))
    r2 = evaluate(ev2, cal2, alphas=(0.1,), buffer_km=0.5, B=50)
    assert r2["n_seeds"] == 2 and abs(r2["alpha0.1/ndvi/mondrian"]["control"][0] - 0.1) < 0.03, r2["alpha0.1/ndvi/mondrian"]["control"]
    gm = [v["alarm_rate"] for v in mo["control_by_group"].values()]
    gma = [v["alarm_rate"] for v in ma["control_by_group"].values()]
    assert max(abs(g - 0.1) for g in gm) < 0.02, gm
    assert max(gma) - min(gma) > 0.1, gma
    assert mo["mesh_25"][0] < mo["mesh_40"][0] < mo["mesh_60"][0], (mo["mesh_25"], mo["mesh_40"], mo["mesh_60"])
    assert mo["auc"][0] > 0.6
    # локальне калібрування: шум подій удвічі більший, ніж у калібрувальній зоні (зсув району/року).
    # Спільний і груповий пороги дають забагато тривог, поріг з полів довкола смуги - близько α.
    def scene_far(age, s1, scale):
        e = scene(age, s1)
        n = e["score_ndvi"].shape[0]
        for d in DETS:
            e[f"score_{d}"] = e[f"score_{d}"] * scale
        yy = np.mgrid[0:n, 0:n][0]
        e["dist_km"] = (np.abs(yy - n / 2) - 15) * 0.08
        e["px_km"] = 0.08
        return e
    evf = [scene_far(a, s, 2.0) for a in (5, 15, 30) for s in (0, 1) for _ in range(2)]
    rf = evaluate(evf, calib, alphas=(0.1,), buffer_km=0.5, B=50, use_month=False)
    loc, mon = rf["alpha0.1/ndvi/local"]["far_val"][0], rf["alpha0.1/ndvi/mondrian"]["far_val"][0]
    assert abs(loc - 0.1) < 0.03 and mon > 0.2, (loc, mon)
    # пороги на блоках (CFAR, локалізований конформний) і поділ кільця на половини
    global MODES, LOCAL_SPLIT
    old_modes, old_split = MODES, LOCAL_SPLIT
    MODES = ("local", "cfar", "lcp")
    rc = evaluate(evf[:6], calib, alphas=(0.1,), buffer_km=0.5, B=20, use_month=False)
    LOCAL_SPLIT = "halves"
    rh = evaluate(evf[:6], calib, alphas=(0.1,), buffer_km=0.5, B=20, use_month=False)
    MODES, LOCAL_SPLIT = old_modes, old_split
    fcf, flc, fh = (rc["alpha0.1/ndvi/cfar"]["far_val"][0], rc["alpha0.1/ndvi/lcp"]["far_val"][0],
                    rh["alpha0.1/ndvi/local"]["far_val"][0])
    # CFAR не знає про смугу: сильна смуга в його кільці завищує поріг (маскування), тож лише ≤ α
    assert fcf < 0.14 and all(abs(x - 0.1) < 0.04 for x in (flc, fh)), (fcf, flc, fh)
    print(f"selftest ok: CFAR {fcf:.3f}, LCP {flc:.3f}, halves {fh:.3f}")
    print("selftest ok: control by group (Mondrian)", np.round(gm, 3), "| (marginal)", np.round(gma, 3),
          "| swath by MESH", [round(mo[f"mesh_{b}"][0], 3) for b in (25, 40, 60)], "| AUC", round(mo["auc"][0], 3),
          f"| shifted region: far-field alarms local {loc:.3f}, Mondrian {mon:.3f}")


def main():
    global DETS, MODES, LOCAL_RING, LOCAL_BLOCK_KM, LOCAL_SPLIT, LOCAL_GAP_KM, LCP_H_KM
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--events")
    ap.add_argument("--calib")
    ap.add_argument("--alphas", type=float, nargs="+", default=[0.1, 0.05])
    ap.add_argument("--buffer-km", type=float, default=3.0)
    ap.add_argument("--point-off-km", type=float, default=9.0)
    ap.add_argument("--no-month", action="store_true", help="групи без місяця (лише давність × Sentinel-1)")
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--years", type=int, nargs="+", default=None,
                    help="лише події цих років (за першими 4 цифрами назви файлу події)")
    ap.add_argument("--dets", nargs="+", default=None, help="лише ці оцінки")
    ap.add_argument("--modes", nargs="+", default=list(MODES), help="marginal mondrian local cfar lcp")
    ap.add_argument("--local-ring", type=float, nargs=2, default=list(LOCAL_RING))
    ap.add_argument("--local-block-km", type=float, default=LOCAL_BLOCK_KM)
    ap.add_argument("--local-split", choices=["checker", "halves"], default=LOCAL_SPLIT)
    ap.add_argument("--local-gap-km", type=float, default=LOCAL_GAP_KM)
    ap.add_argument("--lcp-h-km", type=float, default=LCP_H_KM)
    ap.add_argument("--out")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    DETS = tuple(a.dets) if a.dets else DETS
    MODES = tuple(a.modes)
    LOCAL_RING, LOCAL_BLOCK_KM, LOCAL_SPLIT = tuple(a.local_ring), a.local_block_km, a.local_split
    LOCAL_GAP_KM, LCP_H_KM = a.local_gap_km, a.lcp_h_km
    if a.selftest:
        return selftest()
    evs = load_events(a.events)
    if a.years:
        evs = [e for e in evs if str(e["_id"])[:4].isdigit() and int(str(e["_id"])[:4]) in a.years]
        print("подій за роками", a.years, ":", len(evs), flush=True)
    res = evaluate(evs, dict(np.load(a.calib)), a.alphas, a.buffer_km, a.boot,
                   a.point_off_km, not a.no_month)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    res["settings"] = {"modes": list(MODES), "dets": list(DETS), "local_ring": list(LOCAL_RING),
                       "local_block_km": LOCAL_BLOCK_KM, "local_split": LOCAL_SPLIT, "local_gap_km": LOCAL_GAP_KM,
                       "lcp_h_km": LCP_H_KM}
    json.dump(res, open(a.out, "w"), indent=1, default=float)
    print("збережено", a.out)


if __name__ == "__main__":
    sys.exit(main())
