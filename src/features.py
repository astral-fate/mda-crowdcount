"""Feature builders for the four hole kinds. All operate on a wide frame W
(index = minute_of_day, columns = cams) for a single recording."""
import numpy as np
import pandas as pd

from prayer import prayer_features

# recording -> (day 'YYYY-MM-DD', weekday); filled by train.py. Builders receive the recording id
# in their `weekday` argument and resolve it here.
DAYINFO = {}
PR_COLS = ["pr_since", "pr_until", "pr_near", "pr_id", "pr_jumuah",
           "pr_fajr", "pr_dhuhr", "pr_asr", "pr_maghrib", "pr_isha"]


def _wd(key):
    return DAYINFO[key][1] if key in DAYINFO else key


def add_prayer(df, key, col="tod", prefix=""):
    if len(df) == 0 or key not in DAYINFO:
        return df
    day, wd = DAYINFO[key]
    pf = prayer_features(day, df[col].values, wd)
    pf.columns = [prefix + c for c in pf.columns]
    for c in pf.columns:
        df[c] = pf[c].values
    return df


def _mean_window(a, lo, hi):
    """nanmean of a[lo:hi] (python slice), NaN if empty."""
    lo = max(lo, 0)
    if hi <= lo:
        return np.nan
    seg = a[lo:hi]
    if np.all(np.isnan(seg)):
        return np.nan
    return np.nanmean(seg)


def _last(a, i, back):
    lo = max(0, i - back)
    seg = a[lo : i + 1]
    ok = np.where(~np.isnan(seg))[0]
    if len(ok) == 0:
        return np.nan, np.nan
    return seg[ok[-1]], len(seg) - 1 - ok[-1]


def trailing_stats(a, i):
    """summary of series a up to and including index i (log1p space)."""
    L = np.log1p
    v0, age = _last(a, i, 5)
    vl, agel = _last(a, i, 60)
    d = {
        "v0": v0,
        "age": age if not np.isnan(age) else 6,
        "vlast": vl,
    }
    base = L(vl) if not np.isnan(vl) else np.nan
    for k in (3, 5, 10, 15, 30, 60):
        d[f"m{k}"] = L(_mean_window(a, i - k + 1, i + 1)) - base
    d["tr5"] = L(_mean_window(a, i - 2, i + 1)) - L(_mean_window(a, i - 7, i - 4))
    d["tr15"] = L(_mean_window(a, i - 2, i + 1)) - L(_mean_window(a, i - 17, i - 12))
    d["max60"] = L(np.nanmax(a[max(0, i - 59) : i + 1])) - base if not np.isnan(base) else np.nan
    d["min60"] = L(np.nanmin(a[max(0, i - 59) : i + 1])) - base if not np.isnan(base) else np.nan
    return d


def forecast_rows(W, nows, cams, prof, weekday, horizons=range(1, 16), with_target=True):
    """one row per (now, cam, h). ref = last released value within 5 min."""
    mins = W.index.values
    A = {c: W[c].values.astype(float) for c in W.columns}
    rows = []
    for t in nows:
        i = int(np.searchsorted(mins, t))
        if i >= len(mins) or mins[i] != t:
            continue
        stats = {c: trailing_stats(A[c], i) for c in W.columns}
        for c in cams:
            s = stats[c]
            if np.isnan(s["vlast"]):
                continue
            ref = s["v0"] if not np.isnan(s["v0"]) else s["vlast"]
            others = [stats[o] for o in W.columns if o != c and not np.isnan(stats[o]["vlast"])]
            o_tr5 = np.nanmedian([o["tr5"] for o in others]) if others else np.nan
            o_tr15 = np.nanmedian([o["tr15"] for o in others]) if others else np.nan
            o_m60 = np.nanmedian([o["m60"] for o in others]) if others else np.nan
            for h in horizons:
                j = i + h
                y = A[c][j] if (j < len(mins)) else np.nan
                if with_target and np.isnan(y):
                    continue
                r = dict(s)
                r.update(
                    now=t, cam=c, h=h, tod=t + h, ref=ref, lref=np.log1p(ref),
                    o_tr5=o_tr5, o_tr15=o_tr15, o_m60=o_m60, sat=int(_wd(weekday) == "Sat"),
                    p_now=prof.get(t, np.nan), p_tgt=prof.get(t + h, np.nan),
                    p_d=prof.get(t + h, np.nan) - prof.get(t, np.nan),
                    p_d10=prof.get(t + h, np.nan) - prof.get(t - 10, np.nan),
                    p_d30=prof.get(t + h + 15, np.nan) - prof.get(t, np.nan),
                    y=y,
                )
                rows.append(r)
    df = add_prayer(pd.DataFrame(rows), weekday, "tod")
    return add_prayer(df, weekday, "now", "n_") if len(df) else df


FC_FEATS = ["age", "m3", "m5", "m10", "m15", "m30", "m60", "tr5", "tr15", "max60", "min60",
            "h", "tod", "lref", "o_tr5", "o_tr15", "o_m60", "sat", "p_now", "p_tgt", "p_d", "p_d10", "p_d30"] + PR_COLS + ["n_pr_since", "n_pr_until"]


# ---------------------------------------------------------------- hidden
def hidden_rows(W, target, visible, prof, weekday, with_target=True):
    """estimate target cam at each minute from visible cams (whole table allowed)."""
    df = pd.DataFrame(index=W.index)
    for v in visible:
        s = W[v] if v in W.columns else pd.Series(np.nan, index=W.index)
        df[f"{v}_x"] = np.log1p(s)
        df[f"{v}_c5"] = np.log1p(s.rolling(5, center=True, min_periods=1).mean())
        df[f"{v}_c15"] = np.log1p(s.rolling(15, center=True, min_periods=1).mean())
    df["tod"] = W.index
    df["p_now"] = prof.reindex(W.index).values
    df["sat"] = int(_wd(weekday) == "Sat")
    df["y"] = W[target].values if (with_target and target in W.columns) else np.nan
    # lead/lag of each visible camera (people walk between views; hidden holes may use the whole table)
    for v in visible:
        for L in HID_LAGS:
            df[f"{v}_c5_s{L}"] = df[f"{v}_c5"].shift(L)
    X = df[[f"{v}_c5" for v in visible]]
    df["pl_mean"], df["pl_med"], df["pl_n"] = X.mean(1), X.median(1), X.notna().sum(1)
    df["pl_tr10"] = X.mean(1) - X.shift(10).mean(1)
    df["pl_tr_10"] = X.shift(-10).mean(1) - X.mean(1)
    R = X.rank(axis=1, pct=True)  # camera-agnostic plaza state (Traffic4cast-style); ranks won on cv2
    for v in visible:
        df[f"{v}_c5_rank"] = R[f"{v}_c5"]
    return add_prayer(df, weekday, "tod")


HID_LAGS = (-20, -10, -5, 5, 10, 20)


def hidden_feats(visible):
    f = []
    for v in visible:
        f += [f"{v}_x", f"{v}_c5", f"{v}_c15", f"{v}_c5_rank"] + [f"{v}_c5_s{L}" for L in HID_LAGS]
    return f + ["tod", "p_now", "sat", "pl_mean", "pl_med", "pl_n", "pl_tr10", "pl_tr_10"] + PR_COLS


def hidden_future_rows(W, target, visible, nows, prof, weekday, with_target=True):
    mins = W.index.values
    A = {v: (W[v].values.astype(float) if v in W.columns else np.full(len(mins), np.nan)) for v in visible}
    y_arr = W[target].values.astype(float) if (with_target and target in W.columns) else None
    rows = []
    for t in nows:
        i = int(np.searchsorted(mins, t))
        if i >= len(mins) or mins[i] != t:
            continue
        base = {}
        for v in visible:
            a = A[v]
            base[f"{v}_t3"] = np.log1p(_mean_window(a, i - 2, i + 1))
            base[f"{v}_t10"] = np.log1p(_mean_window(a, i - 9, i + 1))
            base[f"{v}_t30"] = np.log1p(_mean_window(a, i - 29, i + 1))
        for h in range(1, 16):
            j = i + h
            y = y_arr[j] if (y_arr is not None and j < len(mins)) else np.nan
            if with_target and np.isnan(y):
                continue
            r = dict(base)
            r.update(now=t, h=h, tod=t + h, sat=int(_wd(weekday) == "Sat"),
                     p_now=prof.get(t, np.nan), p_tgt=prof.get(t + h, np.nan),
                     p_d=prof.get(t + h, np.nan) - prof.get(t, np.nan), y=y)
            rows.append(r)
    df = add_prayer(pd.DataFrame(rows), weekday, "tod")
    return add_prayer(df, weekday, "now", "n_") if len(df) else df


def hidden_future_feats(visible):
    f = []
    for v in visible:
        f += [f"{v}_t3", f"{v}_t10", f"{v}_t30"]
    return f + ["h", "tod", "sat", "p_now", "p_tgt", "p_d"] + PR_COLS + ["n_pr_since", "n_pr_until"]


# ---------------------------------------------------------------- missing
def missing_rows(W, gaps, prof, weekday, truth=None, LR=None, DFM=None):
    """gaps: list of (cam, start_minute, end_minute) inclusive; W must have the gap blanked.
    truth: optional original W to take targets from."""
    mins = W.index.values
    rows = []
    LW = np.log1p(W)
    # same-day co-movement between cameras, from the (gap-blanked) table itself
    CD = LW.diff().corr(min_periods=60)   # minute-to-minute changes
    CL = LW.corr(min_periods=60)          # levels
    for c, s, e in gaps:
        a = W[c].values.astype(float)
        i0 = int(np.searchsorted(mins, s))
        i1 = int(np.searchsorted(mins, e))
        lv, lage = _last(a, i0 - 1, 60) if i0 > 0 else (np.nan, np.nan)
        # first valid after
        after = np.where(~np.isnan(a[i1 + 1 :]))[0]
        if len(after):
            rv, rage = a[i1 + 1 + after[0]], after[0]
        else:
            rv, rage = np.nan, np.nan
        li = i0 - 1 - (0 if np.isnan(lage) else lage)
        ri = i1 + 1 + (0 if np.isnan(rage) else rage)
        for i in range(i0, i1 + 1):
            if np.isnan(lv) and np.isnan(rv):
                interp = np.nan
            elif np.isnan(lv):
                interp = rv
            elif np.isnan(rv):
                interp = lv
            else:
                w = (i - li) / (ri - li)
                interp = lv + w * (rv - lv)
            # others' deviation from their own log-linear interpolation across same span
            devs, devd = [], {}
            for o in W.columns:
                if o == c:
                    continue
                lo_, hi_, mid = LW[o].values[int(li)] if 0 <= li < len(mins) else np.nan, \
                    LW[o].values[int(ri)] if 0 <= ri < len(mins) else np.nan, LW[o].values[i]
                if np.isnan(lo_) or np.isnan(hi_) or np.isnan(mid):
                    continue
                w = (i - li) / (ri - li)
                devs.append(mid - (lo_ + w * (hi_ - lo_)))
                devd[o] = devs[-1]
            pl = prof.get(mins[int(li)], np.nan) if 0 <= li < len(mins) else np.nan
            pr = prof.get(mins[int(ri)], np.nan) if 0 <= ri < len(mins) else np.nan
            w = (i - li) / (ri - li) if ri > li else 0.5
            r = dict(cam=c, minute_of_day=mins[i], ref=interp, lref=np.log1p(interp),
                     glen=ri - li, pos=w, dl=i - li, dr=ri - i,
                     ldiff=np.log1p(rv) - np.log1p(lv),
                     o_dev=np.median(devs) if devs else np.nan,
                     o_dev_mean=np.mean(devs) if devs else np.nan, n_o=len(devs),
                     p_dev=prof.get(mins[i], np.nan) - (pl + w * (pr - pl)), p_loo=_p_loo(LW, mins, c, i),
                     tod=mins[i], sat=int(_wd(weekday) == "Sat"),
                     **_lr_feats(LR, c, i, li, ri, interp),
                     **_corr_feats(devd, CD, CL, c),
                     **{k.replace("lr_", "dfm_"): v for k, v in _lr_feats(DFM, c, i, li, ri, interp).items()},
                     y=(truth[c].values[i] if truth is not None else np.nan))
            rows.append(r)
    return add_prayer(pd.DataFrame(rows), weekday, "tod")


def _corr_feats(devd, CD, CL, c):
    """others' in-gap deviations weighted by their same-day correlation with the gapped camera."""
    out = dict(o_dev_cw=np.nan, o_dev_cwl=np.nan, o_dev_top1=np.nan, o_dev_top3=np.nan, top1_corr=np.nan)
    if not devd or c not in CD.columns:
        return out
    os_ = list(devd)
    d = np.array([devd[o] for o in os_])
    for name, M in (("o_dev_cw", CD), ("o_dev_cwl", CL)):
        w = np.clip(np.nan_to_num(M.loc[c, os_].values.astype(float)), 0, None)
        if w.sum() > 0:
            out[name] = float((w * d).sum() / w.sum())
    r = np.nan_to_num(CD.loc[c, os_].values.astype(float), nan=-9)
    order = np.argsort(-r)
    out["o_dev_top1"], out["top1_corr"] = float(d[order[0]]), float(r[order[0]])
    out["o_dev_top3"] = float(d[order[:3]].mean())
    return out


def _lr_feats(LR, c, i, li, ri, interp):
    """low-rank completion signal: level vs interpolation and shape inside the gap (log space)."""
    if LR is None or c not in LR.columns:
        return dict(lr_dev=np.nan, lr_shape=np.nan)
    a = LR[c].values
    li, ri = int(li), int(ri)
    est = a[i]
    if not (0 <= li < len(a) and 0 <= ri < len(a)):
        return dict(lr_dev=est - np.log1p(interp), lr_shape=np.nan)
    w = (i - li) / (ri - li) if ri > li else 0.5
    return dict(lr_dev=est - np.log1p(interp), lr_shape=est - (a[li] + w * (a[ri] - a[li])))


MS_FEATS = ["lref", "glen", "pos", "dl", "dr", "ldiff", "o_dev", "o_dev_mean", "n_o", "p_dev", "tod", "sat"] + PR_COLS + ["lr_dev", "lr_shape"]
MS_CORR = ["o_dev_cw", "o_dev_cwl", "o_dev_top1", "o_dev_top3", "top1_corr"]
MS_FEATS_V2 = MS_FEATS + MS_CORR   # v1 list kept unchanged so saved v8/v9 models still load
MS_FEATS_V3 = MS_FEATS_V2 + ["p_loo"]  # + partner single-minute surprise (G33)
# camera pairs whose single-minute noise is shared (overlapping views; residual corr A-E .72, E-F .41, B-G .39)
PARTNER = {"cam_A": "cam_E", "cam_E": "cam_A", "cam_F": "cam_E", "cam_B": "cam_G", "cam_G": "cam_B"}


def _p_loo(LW, mins, c, i):
    """partner's log value at minute i minus the mean of its values at the adjacent minutes (NaN if unavailable)."""
    p = PARTNER.get(c)
    if p is None or p not in LW.columns or i < 1 or i + 1 >= len(mins):
        return np.nan
    if mins[i] - mins[i - 1] != 1 or mins[i + 1] - mins[i] != 1:
        return np.nan
    a = LW[p].values
    return a[i] - 0.5 * (a[i - 1] + a[i + 1])
MS_DFM = ["dfm_dev", "dfm_shape"]  # dynamic factor model + Kalman smoother (src/dfm.py)


# ---------------------------------------------------------------- causal hidden estimate (for hidden-future)
def causal_hidden_rows(W, target, visible, prof, weekday, with_target=True):
    """features at minute t use only rows <= t, so estimates are rule-safe for hidden-future holes."""
    df = pd.DataFrame(index=W.index)
    T3 = {}
    for v in visible:
        s = W[v] if v in W.columns else pd.Series(np.nan, index=W.index)
        df[f"{v}_x"] = np.log1p(s)
        T3[v] = np.log1p(s.rolling(3, min_periods=1).mean())
        df[f"{v}_t3"] = T3[v]
        df[f"{v}_t10"] = np.log1p(s.rolling(10, min_periods=1).mean())
        for L in (5, 10, 20):
            df[f"{v}_t3_l{L}"] = T3[v].shift(L)
    X = pd.DataFrame(T3)
    df["pl_mean"] = X.mean(1)
    df["pl_tr10"] = X.mean(1) - X.shift(10).mean(1)
    R = X.rank(axis=1, pct=True)
    for v in visible:
        df[f"{v}_t3_rank"] = R[v]
    df["tod"] = W.index
    df["p_now"] = prof.reindex(W.index).values
    df["sat"] = int(_wd(weekday) == "Sat")
    df["y"] = W[target].values if (with_target and target in W.columns) else np.nan
    return add_prayer(df, weekday, "tod")


def causal_hidden_feats(visible):
    f = []
    for v in visible:
        f += [f"{v}_x", f"{v}_t3", f"{v}_t10", f"{v}_t3_rank"] + [f"{v}_t3_l{L}" for L in (5, 10, 20)]
    return f + ["pl_mean", "pl_tr10", "tod", "p_now", "sat"] + PR_COLS


HEST_FEATS = ["hest0", "hest_m5", "hest_m15", "hest_tr"]


def hest_features(hf_df, est):
    """est: Series of log hidden estimates indexed by minute; adds hest_* at each row's `now`."""
    e = est.sort_index()
    m5 = e.rolling(5, min_periods=1).mean()
    m15 = e.rolling(15, min_periods=1).mean()
    tr = m5 - e.shift(10).rolling(5, min_periods=1).mean()
    hf_df = hf_df.copy()
    for name, s in (("hest0", e), ("hest_m5", m5), ("hest_m15", m15), ("hest_tr", tr)):
        hf_df[name] = s.reindex(hf_df.now.values).values
    return hf_df
