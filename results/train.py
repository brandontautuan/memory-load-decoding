#!/usr/bin/env python
"""ds004752: memory-load decoding (scalp EEG vs SEEG) + scalp->SEEG translator.

Run from anywhere; paths default to the dataset root that contains this results/ folder.
Use `python -I` so nothing in the dataset folder can shadow an import.
Needs Python 3.12 and the package versions in results/requirements.txt. scikit-learn must be 1.10: the C grid is passed as
alpha = 1/C, which older versions reject. Make the environment outside the dataset folder; otherwise the audit counts its
files as changes to the raw data.

  python -I results/train.py --subjects 01 --pilot      # pilot: Steps 0-5 on sub-01, writes results/PILOT.md
  python -I results/train.py --subjects all             # full run: Steps 0-5 per subject, Step 6, final self-audit
  python -I results/train.py --subjects all --report-only   # rebuild Step 6 outputs + audit from results/subjects/*.json
  python -I results/train.py --subjects all --audit         # re-run only the final self-audit on existing outputs
  python -I results/train.py --subjects all --timing-only   # re-run only the Step 2 timing check from the cache
  add --timing-gate strict to apply only the pre-specified timing gate (default: relaxed, see REPORT.md)
  python -I results/train.py --subjects all --posterr-check # matched post-error check only, then rebuild report + audit
  python -I results/train.py --subjects all --without-posterr # main analysis without post-error trials, then rebuild + audit

Raw data is read-only. Writes only to <root>/results/ and <root>/cache/.
"""
import argparse
import io
import json
import platform
import re
import shutil
import sys
import time
import traceback
import warnings
from fractions import Fraction
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import signal, stats

import mne
import sklearn
import joblib
import scipy
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from joblib import Parallel, delayed  # noqa: E402
from sklearn.exceptions import ConvergenceWarning  # noqa: E402
from sklearn.linear_model import LogisticRegression, RidgeCV  # noqa: E402
from sklearn.metrics import balanced_accuracy_score, confusion_matrix  # noqa: E402
from sklearn.model_selection import GridSearchCV, LeaveOneGroupOut, StratifiedKFold  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

# ----------------------------------------------------------------------------- fixed settings (chosen before any result)
SEED = 42
EPOCH_S = 8.0
WIN = (4.0, 6.0)  # INFERRED: last 2 s of maintenance (maintenance inferred as 3-6 s)
BANDS = {"delta": (1, 4), "theta": (4, 8), "alpha": (8, 13), "beta": (13, 30), "lowgamma": (30, 45)}
HG = (70, 150)  # optional SEEG-only high gamma, reported separately
C_GRID = [0.001, 0.01, 0.1, 1, 10]  # sklearn 1.10 deprecates C; we pass alpha = 1/C (exact equivalent)
RIDGE_ALPHAS = np.logspace(-2, 6, 17)
N_PERM = 200
N_MATCHED = 20
N_TRANS_SHUFFLE = 20
N_SIGNFLIP = 1000
TIMING_EVENTS = {"encoding onset (1 s)": 1.0, "encoding offset (3 s)": 3.0, "probe onset (6 s)": 6.0}  # INFERRED
TIMING_ALPHA = 0.01
TIMING_GATE = "relaxed"  # strict = pre-specified (scalp p<0.01 at all 3 events); relaxed adds >=2 of 3 events in scalp or in SEEG
TIMING_FS = 200
TIMING_REGIONS = ("Temporal Gyrus", "Occipital", "Fusiform", "Cuneus", "Lingual")  # SEEG contacts for the timing check
RED_FLAG_BA = 0.90
RED_FLAG_SCALP = 0.75
RED_FLAG_NULL = 0.05
RED_FLAG_POSTERR = 0.10
RED_FLAG_MINUTES = 20

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
CACHE = ROOT / "cache"
LOGF = None


def log(msg=""):
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    if LOGF is not None:
        LOGF.write(line + "\n")
        LOGF.flush()


class SubjectFailure(Exception):
    pass


def check(cond, msg):
    """Assertion that stops the current subject (not just a log line)."""
    if not cond:
        raise SubjectFailure(f"ASSERTION FAILED: {msg}")


# ============================================================================= Step 0: loading
def read_edf(path):
    """Read EDF with units in uV. If the header start time is invalid, fix it in a COPY under cache/fixed/."""
    try:
        return mne.io.read_raw_edf(path, preload=True, units="uV", verbose="error"), str(path), None
    except ValueError as e:
        if "second must be in" not in str(e):
            raise
        fixed = CACHE / "fixed" / path.name
        fixed.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, fixed)
        with open(fixed, "r+b") as fh:
            fh.seek(176)
            old = fh.read(8).decode("latin-1")
            hh, mm, _ = old.split(".")
            new = f"{hh}.{mm}.59"
            fh.seek(176)
            fh.write(new.encode("latin-1"))
        note = f"header start time '{old}' -> '{new}' in copy {fixed.relative_to(ROOT)} (original untouched)"
        return mne.io.read_raw_edf(fixed, preload=True, units="uV", verbose="error"), str(fixed), note


def split_contact(name):
    m = re.match(r"^(.*?)(\d+)$", name)
    return (m.group(1), int(m.group(2))) if m else (name, None)


def notch_sos(fs):
    secs = []
    f0 = 50.0
    while f0 < fs / 2:
        b, a = signal.iirnotch(f0, Q=f0 / 2.0, fs=fs)  # ~2 Hz wide notch at every harmonic
        secs.append(signal.tf2sos(b, a))
        f0 += 50.0
    return np.vstack(secs)


def bandpower(x, fs, bands):
    """x: (..., n_samples) window. Welch 1 s segments, 50% overlap. Returns log10 mean PSD per band (uV^2/Hz)."""
    nper = int(round(fs))
    f, p = signal.welch(x, fs=fs, nperseg=nper, noverlap=nper // 2, window="hann", detrend="constant", axis=-1)
    out = [np.log10(p[..., (f >= lo) & (f < hi)].mean(axis=-1)) for lo, hi in bands]
    return np.stack(out, axis=-1)


def to_timing_fs(x, fs):
    """1-30 Hz zero-phase band-pass per trial (even padding), then resample to TIMING_FS."""
    sos = signal.butter(4, [1, 30], btype="bandpass", fs=fs, output="sos")
    y = signal.sosfiltfilt(sos, x, axis=-1, padtype="even", padlen=x.shape[-1] - 1)
    if fs != TIMING_FS:
        fr = Fraction(TIMING_FS / fs).limit_denominator(10000)
        y = signal.resample_poly(y, fr.numerator, fr.denominator, axis=-1)
    return y.astype(np.float32)


def load_session(sub, ses):
    base = ROOT / f"sub-{sub}" / f"ses-{ses}"
    stem = f"sub-{sub}_ses-{ses}_task-verbalWM_run-01"
    ev = {dt: pd.read_csv(base / dt / f"{stem}_events.tsv", sep="\t", na_values=["n/a"]) for dt in ("eeg", "ieeg")}
    # ---- pair by nTrial, assert identical labels
    m = ev["eeg"].merge(ev["ieeg"], on="nTrial", suffixes=("_s", "_i"), how="outer", indicator=True)
    unpaired = int((m["_merge"] != "both").sum())
    m = m[m["_merge"] == "both"].sort_values("nTrial").reset_index(drop=True)
    for c in ("SetSize", "Match", "Correct"):
        # NA-aware: n/a on both sides counts as identical (pandas 3 keeps NaN through astype(str), so compare explicitly)
        same = (m[f"{c}_s"] == m[f"{c}_i"]) | (m[f"{c}_s"].isna() & m[f"{c}_i"].isna())
        check(same.all(), f"sub-{sub} ses-{ses}: paired trials differ in {c} at nTrial {list(m.nTrial[~same])}")
    # previous-trial correctness from the full event sequence (before any dropping)
    full = ev["eeg"].sort_values("nTrial").set_index("nTrial")
    m["prev_trial_correct"] = [full["Correct"].get(t - 1, np.nan) for t in m.nTrial]

    out = {"events": m, "unpaired": unpaired, "notes": []}
    for dt in ("eeg", "ieeg"):
        raw, used, note = read_edf(base / dt / f"{stem}_{dt}.edf")
        if note:
            out["notes"].append(f"ses-{ses} {dt}: {note}")
        fs = float(raw.info["sfreq"])
        data = raw.get_data() * 1e6  # MNE returns volts; work in uV
        names = list(raw.ch_names)
        chs = pd.read_csv(base / dt / f"{stem}_channels.tsv", sep="\t", keep_default_na=False)
        check(list(chs["name"]) == names, f"sub-{sub} ses-{ses} {dt}: channels.tsv names != EDF names")
        n_ep = int(round(EPOCH_S * fs))
        b = m[f"begSample_{'s' if dt == 'eeg' else 'i'}"].to_numpy().astype(int) - 1
        e = m[f"endSample_{'s' if dt == 'eeg' else 'i'}"].to_numpy().astype(int)
        check(np.all(e - b == n_ep), f"sub-{sub} ses-{ses} {dt}: some trial is not exactly 8 s x {fs} Hz")
        check(e.max() <= data.shape[1], f"sub-{sub} ses-{ses} {dt}: endSample beyond data")
        trials = np.stack([data[:, bb:ee] for bb, ee in zip(b, e)])  # (n, ch, n_ep)
        check(trials.shape[-1] == n_ep, "slice length")
        out[dt] = {"fs": fs, "names": names, "types": list(chs["type"]), "trials": trials, "file": used}
        del raw, data
    return out


def preprocess_session(sess, sub, ses):
    """Notch, re-reference, bipolar, window features, timing traces. Returns per-session dict."""
    r = {}
    # ------------------------------------------------------------------ scalp
    s = sess["eeg"]
    fs, X, names = s["fs"], s["trials"], list(s["names"])
    if "A1" in names and "A2" in names:
        ref = (X[:, names.index("A1")] + X[:, names.index("A2")]) / 2.0
        keep = [i for i, n in enumerate(names) if n not in ("A1", "A2")]
        X = X[:, keep] - ref[:, None, :]
        names = [names[i] for i in keep]
        r["scalp_ref"] = "linked ears (A1+A2)/2, A1/A2 dropped"
    else:
        X = X - X.mean(axis=1, keepdims=True)
        r["scalp_ref"] = "common average (A1 and/or A2 missing)"
    X = signal.sosfiltfilt(notch_sos(fs), X, axis=-1, padlen=int(fs))
    w = slice(int(WIN[0] * fs), int(WIN[1] * fs))
    r["P_scalp"] = bandpower(X[..., w], fs, BANDS.values())  # (n, ch, 5)
    r["scalp_names"] = names
    r["scalp_fs"] = fs
    occ = [i for i, n in enumerate(names) if n in ("O1", "O2")]
    r["timing_scalp"] = to_timing_fs(X[:, occ].mean(axis=1), fs) if occ else None
    r["timing_scalp_chs"] = [names[i] for i in occ]
    # ------------------------------------------------------------------ SEEG
    s = sess["ieeg"]
    fs = s["fs"]
    seeg_idx = [i for i, t in enumerate(s["types"]) if str(t).upper() == "SEEG"]
    r["n_ecog_excluded"] = sum(1 for t in s["types"] if str(t).upper() == "ECOG")
    r["n_other_excluded"] = len(s["types"]) - len(seeg_idx) - r["n_ecog_excluded"]
    mono = [s["names"][i] for i in seeg_idx]
    X = s["trials"][:, seeg_idx]
    X = signal.sosfiltfilt(notch_sos(fs), X, axis=-1, padlen=int(fs))
    parsed = {n: split_contact(n) for n in mono}
    pairs = []
    for i, a in enumerate(mono):
        sh, k = parsed[a]
        if k is None:
            continue
        b = f"{sh}{k + 1}"
        if b in parsed and parsed[b][0] == sh:
            pairs.append((i, mono.index(b), f"{a}-{b}"))
    Xb = np.stack([X[:, i] - X[:, j] for i, j, _ in pairs], axis=1)
    w = slice(int(WIN[0] * fs), int(WIN[1] * fs))
    r["P_seeg"] = bandpower(Xb[..., w], fs, BANDS.values())
    r["P_seeg_hg"] = bandpower(Xb[..., w], fs, [HG])[..., 0]
    r["seeg_names"] = [p[2] for p in pairs]
    r["seeg_mono_used"] = mono
    r["seeg_fs"] = fs
    r["seeg_unpaired_contacts"] = sorted(set(mono) - {n for p in pairs for n in p[2].split("-")})
    # timing traces: bipolar channels touching temporal/occipital contacts (by atlas label)
    el = pd.read_csv(ROOT / f"sub-{sub}" / f"ses-{ses}" / "ieeg" / f"sub-{sub}_ses-{ses}_task-verbalWM_run-01_electrodes.tsv",
                     sep="\t", keep_default_na=False)
    lab = dict(zip(el["name"], el["AnatomicalLocation"].astype(str)))
    sel = [k for k, (i, j, nm) in enumerate(pairs)
           if any(reg in lab.get(mono[i], "") or reg in lab.get(mono[j], "") for reg in TIMING_REGIONS)]
    r["timing_seeg_names"] = [pairs[k][2] for k in sel]
    r["timing_seeg"] = to_timing_fs(Xb[:, sel], fs) if sel else None
    return r


def build_subject_cache(sub):
    """Load every session once, compute features + timing traces, write cache/sub-XX.npz. Returns (npz_path, log dict)."""
    sessions = sorted(p.name[4:] for p in (ROOT / f"sub-{sub}").glob("ses-*"))
    per, notes, skipped = [], [], []
    for ses in sessions:
        t0 = time.time()
        try:
            sess = load_session(sub, ses)
            pre = preprocess_session(sess, sub, ses)
        except SubjectFailure:
            raise
        except Exception as e:  # session breaks -> log and continue
            skipped.append(f"ses-{ses}: {type(e).__name__}: {e}")
            log(f"  sub-{sub} ses-{ses} SKIPPED: {type(e).__name__}: {e}")
            continue
        notes += sess["notes"]
        ev = sess["events"]
        per.append((ses, ev, pre, sess["unpaired"]))
        log(f"  sub-{sub} ses-{ses}: {len(ev)} paired trials, scalp {len(pre['scalp_names'])} ch @ {pre['scalp_fs']:.0f} Hz, "
            f"SEEG {len(pre['seeg_mono_used'])} contacts -> {len(pre['seeg_names'])} bipolar @ {pre['seeg_fs']:.0f} Hz "
            f"(ECoG excluded {pre['n_ecog_excluded']}), {time.time() - t0:.1f} s")
        del sess
    check(len(per) > 0, f"sub-{sub}: no usable session")
    # ---- channel intersection across sessions
    sc = [n for n in per[0][2]["scalp_names"] if all(n in p[2]["scalp_names"] for p in per)]
    se = [n for n in per[0][2]["seeg_names"] if all(n in p[2]["seeg_names"] for p in per)]
    ts = [n for n in per[0][2]["timing_seeg_names"] if all(n in p[2]["timing_seeg_names"] for p in per)]
    dropped = {"scalp": sorted({n for p in per for n in p[2]["scalp_names"]} - set(sc)),
               "seeg": sorted({n for p in per for n in p[2]["seeg_names"]} - set(se))}
    rows, Ps, Pe, Ph, Ts, Te = [], [], [], [], [], []
    for ses, ev, pre, _ in per:
        isc = [pre["scalp_names"].index(n) for n in sc]
        ise = [pre["seeg_names"].index(n) for n in se]
        its = [pre["timing_seeg_names"].index(n) for n in ts]
        Ps.append(pre["P_scalp"][:, isc])
        Pe.append(pre["P_seeg"][:, ise])
        Ph.append(pre["P_seeg_hg"][:, ise])
        Ts.append(pre["timing_scalp"] if pre["timing_scalp"] is not None else np.full((len(ev), int(EPOCH_S * TIMING_FS)), np.nan, np.float32))
        Te.append(pre["timing_seeg"][:, its] if ts else np.zeros((len(ev), 0, int(EPOCH_S * TIMING_FS)), np.float32))
        d = pd.DataFrame({"session": f"ses-{ses}", "nTrial": ev.nTrial.astype(int), "SetSize": ev.SetSize_s,
                          "Match": ev.Match_s.astype(str), "Correct": ev.Correct_s, "Artifact": ev.Artifact_s,
                          "ResponseTime": ev.ResponseTime_s, "prev_trial_correct": ev.prev_trial_correct})
        rows.append(d)
    meta = pd.concat(rows, ignore_index=True)
    info = {
        "sessions": [p[0] for p in per], "skipped_sessions": skipped, "notes": notes,
        "scalp_ref": sorted({p[2]["scalp_ref"] for p in per}), "scalp_fs": sorted({p[2]["scalp_fs"] for p in per}),
        "seeg_fs": sorted({p[2]["seeg_fs"] for p in per}), "n_ecog_excluded": sorted({p[2]["n_ecog_excluded"] for p in per}),
        "n_other_excluded": sorted({p[2]["n_other_excluded"] for p in per}),
        "seeg_contacts": len(per[0][2]["seeg_mono_used"]), "seeg_unpaired_contacts": per[0][2]["seeg_unpaired_contacts"],
        "dropped_by_intersection": dropped, "unpaired_trials": int(sum(p[3] for p in per)),
        "timing_scalp_chs": per[0][2]["timing_scalp_chs"],
    }
    CACHE.mkdir(exist_ok=True)
    path = CACHE / f"sub-{sub}.npz"
    np.savez_compressed(
        path, P_scalp=np.concatenate(Ps), P_seeg=np.concatenate(Pe), P_seeg_hg=np.concatenate(Ph),
        timing_scalp=np.concatenate(Ts), timing_seeg=np.concatenate(Te),
        scalp_names=np.array(sc), seeg_names=np.array(se), timing_seeg_names=np.array(ts), bands=np.array(list(BANDS)),
        meta=meta.to_json(orient="split"), info=json.dumps(info))
    return path


def load_cache(sub):
    z = np.load(CACHE / f"sub-{sub}.npz", allow_pickle=False)
    meta = pd.read_json(__import__("io").StringIO(str(z["meta"])), orient="split")
    return z, meta, json.loads(str(z["info"]))


# ============================================================================= Step 1: trial selection
def select_trials(meta):
    valid = (meta.Artifact == 0) & meta.SetSize.isin([4, 6, 8])
    ss0 = ~meta.SetSize.isin([4, 6, 8])
    log_rows = {
        "all_paired": int(len(meta)),
        "artifact_flagged": int((meta.Artifact == 1).sum()),
        "setsize0": int(ss0.sum()),
        "setsize0_also_artifact_flagged": int((ss0 & (meta.Artifact == 1)).sum()),
        "dropped_total": int((~valid).sum()),
        "valid": int(valid.sum()),
        "dropped_incorrect_from_valid": int((valid & (meta.Correct != 1)).sum()),
    }
    main = valid & (meta.Correct == 1)
    log_rows["main_correct_only"] = int(main.sum())
    return valid.to_numpy(), main.to_numpy(), log_rows


# ============================================================================= Step 2: timing check
def timing_check(z, meta, sub, valid):
    T = int(EPOCH_S * TIMING_FS)
    pre_n = int(0.5 * TIMING_FS)
    ts = z["timing_scalp"]
    te = z["timing_seeg"]
    idx = np.where(valid)[0]
    # -0.5..0 s = last 0.5 s of the PRECEDING trial in the same file (file order; not necessarily contiguous in time)
    key = {(s, t): i for i, (s, t) in enumerate(zip(meta.session, meta.nTrial))}
    def with_prefix(arr):
        out = np.full((len(idx),) + arr.shape[1:-1] + (pre_n + T,), np.nan, np.float32)
        for k, i in enumerate(idx):
            out[k, ..., pre_n:] = arr[i]
            j = key.get((meta.session[i], meta.nTrial[i] - 1))
            if j is not None:
                out[k, ..., :pre_n] = arr[j][..., -pre_n:]
        return out
    times = np.arange(-pre_n, T) / TIMING_FS
    xs = with_prefix(ts)  # (n, time)
    xe = with_prefix(te) if te.shape[1] else None  # (n, ch, time)
    rng = np.random.default_rng(SEED)
    signs = rng.choice([-1.0, 1.0], size=(N_SIGNFLIP, len(idx))).astype(np.float32)
    res = {"scalp": {}, "seeg": {}}
    for name, t in TIMING_EVENTS.items():
        bmask = (times >= t - 0.2) & (times < t)
        wmask = (times >= t + 0.05) & (times <= t + 0.45)
        # scalp: |trial-average| after per-trial local baseline
        xb = xs - np.nanmean(xs[:, bmask], axis=1, keepdims=True)
        xw = xb[:, wmask]
        avg = xw.mean(axis=0)
        stat = np.abs(avg).max()
        null = np.abs(signs @ xw / len(idx)).max(axis=1)
        res["scalp"][name] = {"p": float((1 + (null >= stat).sum()) / (1 + N_SIGNFLIP)),
                              "peak_latency_s": float(times[wmask][np.abs(avg).argmax()]), "peak_uV": float(avg[np.abs(avg).argmax()])}
        if xe is not None:
            eb = xe - np.nanmean(xe[..., bmask], axis=-1, keepdims=True)
            ew = eb[..., wmask]  # (n, ch, tw)
            gfp = np.sqrt((ew.mean(axis=0) ** 2).mean(axis=0))
            stat = gfp.max()
            nul = np.empty(N_SIGNFLIP)
            for c0 in range(0, N_SIGNFLIP, 100):
                a = np.einsum("pn,nct->pct", signs[c0:c0 + 100], ew) / len(idx)
                nul[c0:c0 + 100] = np.sqrt((a ** 2).mean(axis=1)).max(axis=1)
            res["seeg"][name] = {"p": float((1 + (nul >= stat).sum()) / (1 + N_SIGNFLIP)),
                                 "peak_latency_s": float(times[wmask][gfp.argmax()])}
    # PASS = pre-specified gate: scalp p<0.01 at all three events. PASS (relaxed) = added after the full run, decided from the timing
    # checks alone: >= 2 of the 3 events confirmed at p<0.01 within one modality (two time-locked responses fix the trial layout).
    n_sc = int(sum(v["p"] < TIMING_ALPHA for v in res["scalp"].values()))
    n_se = int(sum(v["p"] < TIMING_ALPHA for v in res["seeg"].values()))
    res["events_confirmed"] = {"scalp": n_sc, "seeg": n_se}
    if n_sc == len(TIMING_EVENTS):
        res["verdict"] = "PASS"
    elif TIMING_GATE == "relaxed" and max(n_sc, n_se) >= 2:
        res["verdict"] = "PASS (relaxed)"
    else:
        res["verdict"] = "FAIL"
    res["gate"] = TIMING_GATE
    res["n_trials"] = int(len(idx))
    res["seeg_channels"] = [str(x) for x in z["timing_seeg_names"]]
    # ---- figure
    fig, axes = plt.subplots(2 if xe is not None else 1, 1, figsize=(11, 7 if xe is not None else 4), sharex=True)
    axes = np.atleast_1d(axes)
    def shade(ax):
        ax.axvspan(-0.5, 0, color="0.85", lw=0)
        for (a, b, c, lab) in [(0, 1, "0.93", "fixation"), (1, 3, "#dbe9f6", "encoding"), (3, 6, "#e3f1df", "maintenance"),
                               (6, 8, "#fbe5d6", "probe/response")]:
            ax.axvspan(a, b, color=c, lw=0)
            ax.text((a + b) / 2, 0.97, lab + " (inferred)", transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=8,
                    color="0.35")
        ax.axvspan(*WIN, ymin=0, ymax=0.04, color="k", lw=0)
        for t in TIMING_EVENTS.values():
            ax.axvline(t, color="k", ls="--", lw=0.8)
    a0 = axes[0]
    shade(a0)
    m_ = np.nanmean(xs, axis=0)
    se_ = np.nanstd(xs, axis=0) / np.sqrt(np.sum(~np.isnan(xs), axis=0))
    a0.plot(times, m_, color="C0", lw=1.2)
    a0.fill_between(times, m_ - se_, m_ + se_, color="C0", alpha=0.3, lw=0)
    a0.set_ylabel("µV")
    txt = ", ".join(f"{k.split(' (')[1][:-1]}: p={v['p']:.3f} @{v['peak_latency_s']:.2f}s" for k, v in res["scalp"].items())
    a0.set_title(f"sub-{sub} scalp mean({'/'.join(z_ for z_ in ['O1', 'O2'])}) 1-30 Hz, n={len(idx)} trials, mean±SEM — {txt}", fontsize=9)
    if xe is not None:
        a1 = axes[1]
        shade(a1)
        eb_all = xe - np.nanmean(xe[..., (times >= 0.0) & (times < 8.0)], axis=-1, keepdims=True)
        g = np.sqrt((np.nanmean(eb_all, axis=0) ** 2).mean(axis=0))
        a1.plot(times, g, color="C3", lw=1.2)
        a1.set_ylabel("GFP of trial average (µV)")
        txt = ", ".join(f"{k.split(' (')[1][:-1]}: p={v['p']:.3f} @{v['peak_latency_s']:.2f}s" for k, v in res["seeg"].items())
        a1.set_title(f"SEEG bipolar temporal/occipital contacts (n={xe.shape[1]}) — {txt}", fontsize=9)
    axes[-1].set_xlabel("time within 8 s trial (s); grey −0.5–0 s = end of the preceding trial in file order; black bar = feature window 4–6 s")
    fig.suptitle(f"Timing check sub-{sub}: {res['verdict']} — events at p<{TIMING_ALPHA}: scalp {n_sc}/3, SEEG {n_se}/3 "
                 f"(PASS = scalp 3/3; relaxed = at least 2/3 in scalp or in SEEG)", fontsize=11)
    fig.tight_layout()
    out = RES / f"fig_timing_check_sub-{sub}.png"
    fig.savefig(out, dpi=130)
    plt.close(fig)
    res["figure"] = out.name
    return res


# ============================================================================= Step 4/5 helpers
def outer_splits(y, groups, ids, n_sessions):
    if n_sessions >= 3:
        scheme = "LOSO"
        splits = list(LeaveOneGroupOut().split(np.zeros(len(y)), y, groups))
    else:
        scheme = "StratifiedKFold(5)"
        splits = list(StratifiedKFold(5, shuffle=True, random_state=SEED).split(np.zeros(len(y)), y))
    for tr, te in splits:
        check(len(set(ids[tr]) & set(ids[te])) == 0, "trial in both train and test of an outer fold")
    return scheme, splits


def inner_splits(y_tr, g_tr, scheme, k):
    if scheme == "LOSO":
        return list(LeaveOneGroupOut().split(np.zeros(len(y_tr)), y_tr, g_tr))
    return list(StratifiedKFold(5, shuffle=True, random_state=SEED + k).split(np.zeros(len(y_tr)), y_tr))


def fit_fold(X_tr, y_tr, g_tr, scheme, k):
    pipe = make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=5000, random_state=SEED))
    gs = GridSearchCV(pipe, {"logisticregression__alpha": [1.0 / c for c in C_GRID]}, cv=inner_splits(y_tr, g_tr, scheme, k),
                      scoring="balanced_accuracy", n_jobs=1, refit=True, error_score="raise")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        gs.fit(X_tr, y_tr)
    check(gs.best_estimator_.named_steps["standardscaler"].n_samples_seen_ == len(y_tr), "scaler not fit on training fold only")
    return gs.best_estimator_, 1.0 / gs.best_params_["logisticregression__alpha"]


def nested_cv(X, y, groups, splits, scheme, keep_models=False):
    pred = np.empty_like(y)
    Cs, models = [], []
    for k, (tr, te) in enumerate(splits):
        est, C = fit_fold(X[tr], y[tr], groups[tr], scheme, k)
        pred[te] = est.predict(X[te])
        Cs.append(C)
        if keep_models:
            models.append(est)
    return pred, Cs, models


def _perm_one(X, y, groups, splits, scheme, seed, mode="within"):
    rng = np.random.default_rng(seed)
    if mode == "global":
        yp = y[rng.permutation(len(y))]  # shuffle labels across all trials (ignores session composition)
    else:
        yp = y.copy()
        for g in np.unique(groups):
            ix = np.where(groups == g)[0]
            yp[ix] = y[ix][rng.permutation(len(ix))]  # shuffle labels within session (keeps each session's class mix)
    pred, _, _ = nested_cv(X, yp, groups, splits, scheme)
    return balanced_accuracy_score(yp, pred)


def perm_test(X, y, groups, splits, scheme, observed, tag, mode="within"):
    """Full nested pipeline on permuted labels, N_PERM times. mode 'within' (primary) or 'global' (reference)."""
    t0 = time.time()
    base = SEED * 1000 if mode == "within" else SEED * 1000 + 100000
    null = Parallel(n_jobs=-1)(delayed(_perm_one)(X, y, groups, splits, scheme, base + i, mode) for i in range(N_PERM))
    null = np.array(null)
    p = float((1 + (null >= observed).sum()) / (1 + N_PERM))
    log(f"    permutation {tag} [{mode}]: null mean {null.mean():.3f} (SD {null.std():.3f}), p = {p:.4f}  [{time.time() - t0:.0f} s]")
    return {"p": p, "null_mean": float(null.mean()), "null_sd": float(null.std()), "null_95": float(np.percentile(null, 95)),
            "mode": mode}


def _ba_nested(X, y, groups, splits, scheme):
    pred, _, _ = nested_cv(X, y, groups, splits, scheme)
    return float(balanced_accuracy_score(y, pred))


# ============================================================================= post-error check (added after the full run, approved)
PE_DIR = RES / "posterr_check"
N_PE_DRAWS = 100  # random removals per subject; the same removal sets are used for scalp, SEEG and combined
PE_SEED = SEED * 1000 + 200000  # + subject number (disjoint from the permutation seeds 42000+i and 142000+i)


def _ba_removed(X, y, groups, splits, scheme, drop):
    """Nested-CV balanced accuracy with the trials in `drop` removed and the outer folds held fixed (no redrawing)."""
    keep = np.ones(len(y), bool)
    keep[drop] = False
    new = np.cumsum(keep) - 1
    spl = [(new[tr[keep[tr]]], new[te[keep[te]]]) for tr, te in splits]
    return _ba_nested(X[keep], y[keep], groups[keep], spl, scheme)


def matched_draws(y, g, pe, n_draws, seed):
    """Random removal sets matched to the post-error trials: as many trials per (session, SetSize) as there are post-error trials,
    drawn from trials that are not post-error. Where a session has too few, the shortfall comes from the same SetSize in the
    subject's other sessions (returned as `shortfall`)."""
    rng = np.random.default_rng(seed)
    cells = sorted(set(zip(g[pe].tolist(), y[pe].tolist())))
    draws, shortfall = [], 0
    for _ in range(n_draws):
        chosen, short = [], {}
        for s, c in cells:
            need = int(((g == s) & (y == c) & pe).sum())
            pool = np.where((g == s) & (y == c) & ~pe)[0]
            take = min(need, len(pool))
            chosen.append(rng.choice(pool, take, replace=False))
            if need > take:
                short[c] = short.get(c, 0) + need - take
        for c, k in sorted(short.items()):
            pool = np.setdiff1d(np.where((y == c) & ~pe)[0], np.concatenate(chosen))
            check(len(pool) >= k, f"too few SetSize-{c} trials to match the post-error trials")
            chosen.append(rng.choice(pool, k, replace=False))
        d = np.sort(np.concatenate(chosen)).astype(int)
        check(len(d) == int(pe.sum()) and len(np.unique(d)) == len(d) and not pe[d].any(), "bad random removal set")
        check(all(int((y[d] == c).sum()) == int((y[pe] == c).sum()) for c in (4, 6, 8)), "random removal: SetSize mix not matched")
        draws.append(d)
        shortfall = int(sum(short.values()))
    return draws, shortfall


def posterr_check(sub):
    """Trial-count-matched post-error check for one trained subject. Added after the full run at the user's request: it re-uses
    the cached features, the main outer folds and the main pipeline, and changes no main result or red flag."""
    t0 = time.time()
    jp = SUBJ_DIR / f"sub-{sub}.json"
    o = json.loads(jp.read_text()) if jp.exists() else {}
    check("results" in o, "no main results for this subject")
    z, meta, info = load_cache(sub)
    _, main, _ = select_trials(meta)
    ix = np.where(main)[0]
    y = meta.SetSize.to_numpy().astype(int)[ix]
    g = meta.session.to_numpy()[ix]
    ids = (meta.session + "_" + meta.nTrial.astype(str)).to_numpy()[ix]
    pe = (meta.prev_trial_correct == 0).to_numpy()[ix]
    check(pe.any(), "no post-error trials in the main set")
    scheme, splits = outer_splits(y, g, ids, len(info["sessions"]))
    check(scheme == o["cv_scheme"], "CV scheme differs from the main run")
    Xs = z["P_scalp"].reshape(len(meta), -1)[ix]
    Xe = z["P_seeg"].reshape(len(meta), -1)[ix]
    feats = {"scalp": Xs, "seeg": Xe, "combined": np.hstack([Xs, Xe])}
    drop_pe = np.where(pe)[0]
    seed = PE_SEED + int(sub)
    draws, shortfall = matched_draws(y, g, pe, N_PE_DRAWS, seed)
    log(f"Post-error check sub-{sub}: {len(drop_pe)} post-error trials of {len(y)} (SetSize 4/6/8: "
        f"{'/'.join(str(int((y[pe] == c).sum())) for c in (4, 6, 8))}); outer CV {scheme}, folds held fixed; {N_PE_DRAWS} matched "
        f"random removals (seed {seed}); trials drawn from another session because a session had too few: {shortfall}")
    jobs = [(m, drop_pe) for m in PERM_MODS] + [(m, d) for m in PERM_MODS for d in draws]
    vals = Parallel(n_jobs=-1)(delayed(_ba_removed)(feats[m], y, g, splits, scheme, d) for m, d in jobs)
    preds = Parallel(n_jobs=-1)(delayed(nested_cv)(feats[m], y, g, splits, scheme) for m in PERM_MODS)
    sec = o["results"]["secondary"]["excluding post-error trials (correct only)"]
    out = {"subject": f"sub-{sub}", "cv_scheme": scheme, "n_main": int(len(y)), "n_removed": int(len(drop_pe)),
           "shortfall_other_sessions": shortfall, "n_draws": N_PE_DRAWS, "seed": seed, "ids": ids.tolist(),
           "session": g.tolist(), "y": y.tolist(), "pe": pe.astype(int).tolist(), "posterr_index": drop_pe.tolist(),
           "draws": [d.tolist() for d in draws], "models": {}}
    nm = len(PERM_MODS)
    for k, m in enumerate(PERM_MODS):
        base = float(o["results"][m]["ba"])
        obs = float(vals[k])
        null = np.array(vals[nm + k * N_PE_DRAWS: nm + (k + 1) * N_PE_DRAWS], float)
        pred = np.asarray(preds[k][0]).astype(int)
        check(abs(balanced_accuracy_score(y, pred) - base) < 1e-12, f"{m}: recomputed main predictions do not reproduce the main run")
        if scheme == "LOSO":  # session folds never change, so this must equal the earlier post-error rerun exactly
            check(abs(obs - sec[m]) < 1e-12, f"{m}: fixed-fold result differs from the earlier post-error rerun")
        p = float((1 + (null <= obs).sum()) / (1 + len(null)))
        lo, hi = np.percentile(null, [2.5, 97.5])
        out["models"][m] = {"ba_main": base, "ba_posterr_fixed": obs, "ba_posterr_redrawn": float(sec[m]), "null": null.tolist(),
                            "null_mean": float(null.mean()), "null_lo": float(lo), "null_hi": float(hi), "p_leak": p,
                            "pred": pred.tolist()}
        y4, hit = y == 4, pred == 4
        log(f"  {m:9s}: main {base:.3f}; post-error trials removed {obs:.3f} ({obs - base:+.3f}); random removal "
            f"{null.mean() - base:+.3f} [{lo - base:+.3f}, {hi - base:+.3f}]; p = {p:.4f}. SetSize 4 predicted 4: post-error "
            f"{int((hit & y4 & pe).sum())}/{int((y4 & pe).sum())}, other {int((hit & y4 & ~pe).sum())}/{int((y4 & ~pe).sum())}")
    out["runtime_s"] = time.time() - t0
    return out


def run_posterr(sub):
    """Run the post-error check for one subject and save it; a failure is logged and the run continues."""
    pj = PE_DIR / f"sub-{sub}.json"
    pj.unlink(missing_ok=True)  # never leave a stale result behind
    try:
        pc = posterr_check(sub)
    except SubjectFailure as e:
        log(f"post-error check sub-{sub} STOPPED: {e}")
        return
    except Exception as e:  # log and continue
        log(f"post-error check sub-{sub} FAILED: {type(e).__name__}: {e}\n{traceback.format_exc()}")
        return
    PE_DIR.mkdir(exist_ok=True)
    pj.write_text(json.dumps(pc, separators=(",", ":")))
    log(f"post-error check sub-{sub} done in {pc['runtime_s']:.0f} s")


# ============================================================================= main analysis without post-error trials (added, approved)
XPE_DIR = RES / "no_posterr"


def xpe_rerun(sub):
    """The main analysis (Model 1 incl. channel-matched SEEG and both permutation nulls; Model 2 Eval B) on the correct trials that
    do not follow an error, with the main outer folds held fixed (post-error trials taken out, nothing redrawn). Added after the
    full run at the user's request as a sensitivity analysis; the main results are unchanged."""
    t_sub = time.time()
    timings = {}
    jp = SUBJ_DIR / f"sub-{sub}.json"
    o = json.loads(jp.read_text()) if jp.exists() else {}
    check("results" in o, "no main results for this subject")
    z, meta, info = load_cache(sub)
    _, main, _ = select_trials(meta)
    ix = np.where(main)[0]
    y0 = meta.SetSize.to_numpy().astype(int)[ix]
    g0 = meta.session.to_numpy()[ix]
    ids0 = (meta.session + "_" + meta.nTrial.astype(str)).to_numpy()[ix]
    keep = (meta.prev_trial_correct != 0).to_numpy()[ix]  # same definition as the secondary rerun and the post-error check
    scheme, splits0 = outer_splits(y0, g0, ids0, len(info["sessions"]))
    check(scheme == o["cv_scheme"], "CV scheme differs from the main run")
    new = np.cumsum(keep) - 1
    splits = [(new[tr[keep[tr]]], new[te[keep[te]]]) for tr, te in splits0]  # main folds, post-error trials taken out
    y, g, ids = y0[keep], g0[keep], ids0[keep]
    for tr, te in splits:
        check(len(set(ids[tr]) & set(ids[te])) == 0, "trial in both train and test of an outer fold")
    check(np.array_equal(np.sort(np.concatenate([te for _, te in splits])), np.arange(len(y))), "a kept trial is not tested exactly once")
    out = {"subject": f"sub-{sub}", "cv_scheme": scheme, "folds": "main outer folds with the post-error trials taken out",
           "n": int(len(y)), "n_removed": int((~keep).sum()), "class_counts": {str(c): int((y == c).sum()) for c in (4, 6, 8)},
           "fold_sizes": [{"train": int(len(tr)), "test": int(len(te))} for tr, te in splits]}
    log(f"Without post-error trials sub-{sub}: {len(y)} of {len(y0)} trials (removed {int((~keep).sum())}); class counts "
        f"{out['class_counts']}; outer CV {scheme}, main folds held fixed (train/test): {[(f['train'], f['test']) for f in out['fold_sizes']]}")
    Ps, Pe = z["P_scalp"][ix][keep], z["P_seeg"][ix][keep]
    feats = {"scalp": Ps.reshape(len(y), -1), "seeg": Pe.reshape(len(y), -1)}
    feats["combined"] = np.hstack([feats["scalp"], feats["seeg"]])
    t0 = time.time()
    res, models = {}, {}
    for name, X in feats.items():
        pred, Cs, mdl = nested_cv(X, y, g, splits, scheme, keep_models=(name == "seeg"))
        res[name] = {"ba": float(balanced_accuracy_score(y, pred)), "n_features": int(X.shape[1]), "C_per_fold": Cs,
                     "confusion": confusion_matrix(y, pred, labels=[4, 6, 8]).tolist()}
        if name == "seeg":
            models["seeg"] = mdl
        log(f"  {name:9s}: balanced acc {res[name]['ba']:.3f} (main {o['results'][name]['ba']:.3f}), C per fold {Cs}")
    pj = PE_DIR / f"sub-{sub}.json"
    if pj.exists():  # the post-error check fitted the same models on the same trials and folds: must agree exactly
        pcm = json.loads(pj.read_text())["models"]
        for name in PERM_MODS:
            check(abs(res[name]["ba"] - pcm[name]["ba_posterr_fixed"]) < 1e-12, f"{name}: differs from the post-error check")
    k_sc, n_se = Ps.shape[1], Pe.shape[1]
    rng = np.random.default_rng(SEED)
    if n_se > k_sc:
        sels = [np.sort(rng.choice(n_se, k_sc, replace=False)) for _ in range(N_MATCHED)]  # the main run's channel draws
        draws = Parallel(n_jobs=-1)(delayed(_ba_nested)(Pe[:, sel].reshape(len(y), -1), y, g, splits, scheme) for sel in sels)
        res["seeg_matched"] = {"ba": float(np.mean(draws)), "sd": float(np.std(draws)), "draws": [float(v) for v in draws],
                               "k_channels": int(k_sc), "note": ""}
    else:
        res["seeg_matched"] = {"ba": res["seeg"]["ba"], "sd": 0.0, "draws": [], "k_channels": int(n_se),
                               "note": f"SEEG has {n_se} <= scalp {k_sc} channels: matched = all SEEG"}
    log(f"  seeg_matched ({k_sc} of {n_se} bipolar ch, {N_MATCHED} draws): mean {res['seeg_matched']['ba']:.3f} ± "
        f"{res['seeg_matched']['sd']:.3f} (main {o['results']['seeg_matched']['ba']:.3f})")
    timings["model1_main"] = time.time() - t0
    t0 = time.time()
    for name in PERM_MODS:
        res[name]["perm"] = perm_test(feats[name], y, g, splits, scheme, res[name]["ba"], name, "within")
        res[name]["perm_global"] = perm_test(feats[name], y, g, splits, scheme, res[name]["ba"], name, "global")
    timings["permutations"] = time.time() - t0
    t0 = time.time()
    Xs, Ye = feats["scalp"], feats["seeg"]
    pred_tr = np.empty_like(y)
    for k, (tr, te) in enumerate(splits):  # Model 2 Eval B, as in the main run
        sx = StandardScaler().fit(Xs[tr])
        sy = StandardScaler().fit(Ye[tr])
        check(sx.n_samples_seen_ == len(tr) and sy.n_samples_seen_ == len(tr), "translator scalers not fit on training fold only")
        rr = RidgeCV(alphas=RIDGE_ALPHAS).fit(sx.transform(Xs[tr]), sy.transform(Ye[tr]))
        pred_tr[te] = models["seeg"][k].predict(sy.inverse_transform(rr.predict(sx.transform(Xs[te]))))
    res["translator"] = {"evalB_translated_ba": float(balanced_accuracy_score(y, pred_tr)),
                         "evalB_confusion": confusion_matrix(y, pred_tr, labels=[4, 6, 8]).tolist()}
    log(f"  translated SEEG (Eval B): balanced acc {res['translator']['evalB_translated_ba']:.3f} "
        f"(main {o['results']['translator']['evalB_translated_ba']:.3f})")
    timings["model2"] = time.time() - t0
    timings["total"] = time.time() - t_sub
    out["results"], out["timings"] = res, timings
    flags = []  # the main run's red-flag rules applied to this rerun (the post-error rule does not apply)
    for name in ("scalp", "seeg", "combined", "seeg_matched"):
        if res[name]["ba"] > RED_FLAG_BA:
            flags.append(f"[accuracy] {name} balanced accuracy {res[name]['ba']:.3f} > {RED_FLAG_BA}")
    if res["scalp"]["ba"] > RED_FLAG_SCALP:
        flags.append(f"[accuracy] scalp-only {res['scalp']['ba']:.3f} > {RED_FLAG_SCALP}")
    for name in PERM_MODS:
        for key, lab in (("perm", "within-session"), ("perm_global", "global")):
            if abs(res[name][key]["null_mean"] - 1 / 3) > RED_FLAG_NULL:
                flags.append(f"[null] {name} {lab} permutation null mean {res[name][key]['null_mean']:.3f} is >5 points from chance")
    if timings["total"] / 60 > RED_FLAG_MINUTES:
        flags.append(f"[runtime] {timings['total'] / 60:.1f} min > {RED_FLAG_MINUTES} min")
    out["red_flags"] = flags
    out["runtime_s"] = timings["total"]
    log(f"  red flags: {flags if flags else 'none'}; timings (s): {json.dumps({k: round(v, 1) for k, v in timings.items()})}")
    return out


def run_xpe(sub):
    """Run the rerun without post-error trials for one subject and save it; a failure is logged and the run continues."""
    xj = XPE_DIR / f"sub-{sub}.json"
    xj.unlink(missing_ok=True)  # never leave a stale result behind
    try:
        xo = xpe_rerun(sub)
    except SubjectFailure as e:
        log(f"rerun without post-error trials sub-{sub} STOPPED: {e}")
        return
    except Exception as e:  # log and continue
        log(f"rerun without post-error trials sub-{sub} FAILED: {type(e).__name__}: {e}\n{traceback.format_exc()}")
        return
    XPE_DIR.mkdir(exist_ok=True)
    xj.write_text(json.dumps(xo, indent=1, default=str))
    log(f"rerun without post-error trials sub-{sub} done in {xo['runtime_s']:.0f} s")


def corr_cols(a, b):
    a = a - a.mean(0)
    b = b - b.mean(0)
    den = np.sqrt((a ** 2).sum(0) * (b ** 2).sum(0))
    with np.errstate(invalid="ignore", divide="ignore"):
        return (a * b).sum(0) / den


# ============================================================================= per-subject pipeline
def run_subject(sub, pilot):
    t_sub = time.time()
    timings = {}
    out = {"subject": f"sub-{sub}"}
    # ---------------- Step 0 + 3: load once, preprocess, cache
    t0 = time.time()
    cpath = CACHE / f"sub-{sub}.npz"
    if cpath.exists():
        log(f"Step 0/3: using existing cache {cpath.relative_to(ROOT)} (raw EDFs not re-read)")
    else:
        log("Step 0/3: loading EDFs, cutting trials, preprocessing, caching")
        build_subject_cache(sub)
    z, meta, info = load_cache(sub)
    timings["load+features"] = time.time() - t0
    out["info"] = info
    out["n_scalp_channels"] = int(len(z["scalp_names"]))
    out["n_seeg_bipolar"] = int(len(z["seeg_names"]))
    check(np.isfinite(z["P_scalp"]).all() and np.isfinite(z["P_seeg"]).all(), "non-finite band-power features")
    log(f"  scalp ref: {info['scalp_ref']}; scalp channels {len(z['scalp_names'])}: {' '.join(z['scalp_names'])}")
    log(f"  SEEG: {info['seeg_contacts']} SEEG contacts -> {len(z['seeg_names'])} bipolar; ECoG excluded {info['n_ecog_excluded']}; "
        f"unpaired contacts {info['seeg_unpaired_contacts']}; dropped by session intersection {info['dropped_by_intersection']}")
    for n in info["notes"]:
        log(f"  NOTE {n}")
    # ---------------- Step 1
    valid, main, cnt = select_trials(meta)
    out["trial_log"] = cnt
    for name, mask in [("valid (all)", valid), ("main (correct only)", main)]:
        cc = meta.SetSize[mask].value_counts().sort_index().to_dict()
        out.setdefault("class_counts", {})[name] = {int(k): int(v) for k, v in cc.items()}
        log(f"Step 1: {name}: {int(mask.sum())} trials, class counts {cc}")
    log(f"  drop log: {cnt}")
    # ---------------- Step 2: timing gate
    t0 = time.time()
    tc = timing_check(z, meta, sub, valid)
    timings["timing_check"] = time.time() - t0
    out["timing"] = tc
    log(f"Step 2: timing check verdict {tc['verdict']}: scalp {json.dumps(tc['scalp'])}")
    log(f"        SEEG ({len(tc['seeg_channels'])} ch): {json.dumps(tc['seeg'])}")
    if not tc["verdict"].startswith("PASS"):
        out["stopped"] = "timing gate failed"
        out["timings"] = timings
        return out
    # ---------------- feature matrices
    Ps, Pe, Ph = z["P_scalp"], z["P_seeg"], z["P_seeg_hg"]
    Xs_all = Ps.reshape(len(Ps), -1)
    Xe_all = Pe.reshape(len(Pe), -1)
    y_all = meta.SetSize.to_numpy().astype(int)
    g_all = meta.session.to_numpy()
    ids_all = (meta.session + "_" + meta.nTrial.astype(str)).to_numpy()
    n_sess = len(info["sessions"])

    def subset(mask):
        ix = np.where(mask)[0]
        scheme, splits = outer_splits(y_all[ix], g_all[ix], ids_all[ix], n_sess)
        return ix, scheme, splits

    # ---------------- Step 4: Model 1
    t0 = time.time()
    ix, scheme, splits = subset(main)
    out["cv_scheme"] = scheme
    out["fold_sizes"] = [{"train": int(len(tr)), "test": int(len(te)), "overlap": int(len(set(ids_all[ix][tr]) & set(ids_all[ix][te])))}
                         for tr, te in splits]
    log(f"Step 4: CV {scheme}; folds (train/test/overlap): {[(f['train'], f['test'], f['overlap']) for f in out['fold_sizes']]}")
    y, g = y_all[ix], g_all[ix]
    feats = {"scalp": Xs_all[ix], "seeg": Xe_all[ix], "combined": np.hstack([Xs_all[ix], Xe_all[ix]])}
    res, models = {}, {}
    for name, X in feats.items():
        pred, Cs, mdl = nested_cv(X, y, g, splits, scheme, keep_models=(name == "seeg"))
        ba = balanced_accuracy_score(y, pred)
        res[name] = {"ba": float(ba), "n_features": int(X.shape[1]), "C_per_fold": Cs,
                     "confusion": confusion_matrix(y, pred, labels=[4, 6, 8]).tolist()}
        if name == "seeg":
            models["seeg"] = mdl
        log(f"  {name:9s}: balanced acc {ba:.3f} ({X.shape[1]} features), C per fold {Cs}")
    # matched-channel SEEG
    k_sc = Ps.shape[1]
    n_se = Pe.shape[1]
    rng = np.random.default_rng(SEED)
    if n_se > k_sc:
        sels = [np.sort(rng.choice(n_se, k_sc, replace=False)) for _ in range(N_MATCHED)]  # same draws as sequential version
        draws = Parallel(n_jobs=-1)(delayed(_ba_nested)(Pe[ix][:, sel].reshape(len(ix), -1), y, g, splits, scheme) for sel in sels)
        res["seeg_matched"] = {"ba": float(np.mean(draws)), "sd": float(np.std(draws)), "draws": [float(v) for v in draws],
                               "k_channels": int(k_sc), "note": ""}
    else:
        res["seeg_matched"] = {"ba": res["seeg"]["ba"], "sd": 0.0, "draws": [], "k_channels": int(n_se),
                               "note": f"SEEG has {n_se} <= scalp {k_sc} channels: matched = all SEEG"}
    log(f"  seeg_matched ({k_sc} of {n_se} bipolar ch, {N_MATCHED} draws): mean {res['seeg_matched']['ba']:.3f} ± {res['seeg_matched']['sd']:.3f}")
    # high gamma (optional, separate)
    pred, Cs, _ = nested_cv(Ph[ix], y, g, splits, scheme)
    res["seeg_highgamma_only"] = {"ba": float(balanced_accuracy_score(y, pred)), "n_features": int(Ph.shape[1]), "C_per_fold": Cs}
    log(f"  SEEG high-gamma 70-150 Hz only (secondary): {res['seeg_highgamma_only']['ba']:.3f}")
    timings["model1_main"] = time.time() - t0
    # permutations
    t0 = time.time()
    for name in ("scalp", "seeg", "combined"):
        res[name]["perm"] = perm_test(feats[name], y, g, splits, scheme, res[name]["ba"], name, "within")
        res[name]["perm_global"] = perm_test(feats[name], y, g, splits, scheme, res[name]["ba"], name, "global")
    timings["permutations"] = time.time() - t0
    # secondary analyses (no permutations)
    t0 = time.time()
    sec, jobs = {}, []
    Xc_all = np.hstack([Xs_all, Xe_all])
    for tag, mask in [("4_vs_8 (correct only)", main & meta.SetSize.isin([4, 8]).to_numpy()),
                      ("all valid trials (incl. incorrect)", valid),
                      ("excluding post-error trials (correct only)", main & (meta.prev_trial_correct != 0).to_numpy())]:
        jx, sch, spl = subset(mask)
        sec[tag] = {"n": int(len(jx)), "class_counts": {int(k): int(v) for k, v in pd.Series(y_all[jx]).value_counts().sort_index().items()},
                    "cv": sch}
        for name, X in [("scalp", Xs_all), ("seeg", Xe_all), ("combined", Xc_all)]:
            jobs.append((tag, name, X[jx], y_all[jx], g_all[jx], spl, sch))
    out_sec = Parallel(n_jobs=-1)(delayed(_ba_nested)(X, yy, gg, spl, sch) for _, _, X, yy, gg, spl, sch in jobs)
    for (tag, name, *_), ba in zip(jobs, out_sec):
        sec[tag][name] = ba
    for tag in sec:
        log(f"  {tag}: n={sec[tag]['n']} {sec[tag]['class_counts']} -> scalp {sec[tag]['scalp']:.3f}, SEEG {sec[tag]['seeg']:.3f}, combined {sec[tag]['combined']:.3f}")
    res["secondary"] = sec
    timings["model1_secondary"] = time.time() - t0
    # ---------------- Step 5: Model 2 translator (same outer folds)
    t0 = time.time()
    Xs, Ye = feats["scalp"], feats["seeg"]
    r_real = np.full((len(splits), Ye.shape[1]), np.nan)
    r_shuf = np.full((len(splits), N_TRANS_SHUFFLE, Ye.shape[1]), np.nan)
    pred_tr = np.empty_like(y)
    alphas = []
    rng = np.random.default_rng(SEED + 7)
    for k, (tr, te) in enumerate(splits):
        sx = StandardScaler().fit(Xs[tr])
        sy = StandardScaler().fit(Ye[tr])
        check(sx.n_samples_seen_ == len(tr) and sy.n_samples_seen_ == len(tr), "translator scalers not fit on training fold only")
        rr = RidgeCV(alphas=RIDGE_ALPHAS).fit(sx.transform(Xs[tr]), sy.transform(Ye[tr]))
        alphas.append(float(rr.alpha_))
        Yhat = sy.inverse_transform(rr.predict(sx.transform(Xs[te])))
        r_real[k] = corr_cols(Yhat, Ye[te])
        pred_tr[te] = models["seeg"][k].predict(Yhat)  # classifier trained on REAL SEEG (training folds)
        for s_ in range(N_TRANS_SHUFFLE):  # baseline: translator trained on scalp/SEEG pairs shuffled within session
            Ysh = Ye[tr].copy()
            for gg in np.unique(g[tr]):
                gi = np.where(g[tr] == gg)[0]
                Ysh[gi] = Ysh[gi][rng.permutation(len(gi))]
            sy2 = StandardScaler().fit(Ysh)
            rr2 = RidgeCV(alphas=RIDGE_ALPHAS).fit(sx.transform(Xs[tr]), sy2.transform(Ysh))
            r_shuf[k, s_] = corr_cols(sy2.inverse_transform(rr2.predict(sx.transform(Xs[te]))), Ye[te])
    rt = np.nanmean(r_real, axis=0)
    rs = np.nanmean(r_shuf, axis=(0, 1))
    bands = list(BANDS)
    nb = len(bands)
    per_band = {b: {"median_r": float(np.nanmedian(rt[i::nb])), "median_r_shuffled": float(np.nanmedian(rs[i::nb])),
                    "frac_targets_r_gt_shuffled": float(np.nanmean(rt[i::nb] > rs[i::nb]))} for i, b in enumerate(bands)}
    res["translator"] = {"ridge_alpha_per_fold": alphas, "median_r_all": float(np.nanmedian(rt)),
                         "median_r_all_shuffled": float(np.nanmedian(rs)), "per_band": per_band,
                         "evalB_translated_ba": float(balanced_accuracy_score(y, pred_tr)),
                         "evalB_confusion": confusion_matrix(y, pred_tr, labels=[4, 6, 8]).tolist()}
    log(f"Step 5: translator alpha per fold {alphas}; median held-out r {rt.size} targets: {np.nanmedian(rt):.3f} "
        f"(shuffled-pair baseline {np.nanmedian(rs):.3f})")
    for b, v in per_band.items():
        log(f"    {b:9s}: median r {v['median_r']:.3f} vs shuffled {v['median_r_shuffled']:.3f}; frac targets above baseline {v['frac_targets_r_gt_shuffled']:.2f}")
    log(f"  Eval B: classifier trained on real SEEG, tested on translated SEEG: balanced acc {res['translator']['evalB_translated_ba']:.3f} "
        f"(scalp {res['scalp']['ba']:.3f}, real SEEG {res['seeg']['ba']:.3f})")
    timings["model2"] = time.time() - t0
    out["results"] = res
    timings["total"] = time.time() - t_sub
    out["timings"] = timings
    # ---------------- red flags
    flags = []  # each prefixed with its category: [accuracy] [null] [post-error] [runtime]
    for name in ("scalp", "seeg", "combined", "seeg_matched"):
        if res[name]["ba"] > RED_FLAG_BA:
            flags.append(f"[accuracy] {name} balanced accuracy {res[name]['ba']:.3f} > {RED_FLAG_BA}")
    if res["scalp"]["ba"] > RED_FLAG_SCALP:
        flags.append(f"[accuracy] scalp-only {res['scalp']['ba']:.3f} > {RED_FLAG_SCALP}")
    for name in ("scalp", "seeg", "combined"):
        for key, lab in (("perm", "within-session"), ("perm_global", "global")):
            if abs(res[name][key]["null_mean"] - 1 / 3) > RED_FLAG_NULL:
                flags.append(f"[null] {name} {lab} permutation null mean {res[name][key]['null_mean']:.3f} is >5 points from chance")
    pe = sec["excluding post-error trials (correct only)"]
    for name in ("scalp", "seeg", "combined"):
        if abs(pe[name] - res[name]["ba"]) > RED_FLAG_POSTERR:
            flags.append(f"[post-error] {name}: post-error-excluded rerun {pe[name]:.3f} vs main {res[name]['ba']:.3f} (>10 points)")
    if timings["total"] / 60 > RED_FLAG_MINUTES:
        flags.append(f"[runtime] {timings['total'] / 60:.1f} min > {RED_FLAG_MINUTES} min")
    out["red_flags"] = flags
    log(f"Red flags: {flags if flags else 'none'}")
    log(f"Timings (s): {json.dumps({k: round(v, 1) for k, v in timings.items()})}")
    return out


# ============================================================================= pilot report
def write_pilot_md(o, versions):
    L = []
    s = o["subject"]
    L.append(f"# PILOT: {s}\n")
    L.append(f"Generated by `results/train.py --subjects {s[4:]} --pilot` on {time.strftime('%Y-%m-%d %H:%M')}. Seed {SEED}. "
             f"Versions: {versions}.\n")
    tc = o["timing"]
    L.append("## Timing check (Step 2 gate)\n")
    L.append(f"![timing check]({tc['figure']})\n")
    L.append(f"**Verdict: {tc['verdict']}.** Test: per-trial local baseline (0.2 s before each event), statistic = peak |trial average| "
             f"in event+0.05…+0.45 s, null = {N_SIGNFLIP} random per-trial sign flips; pass requires p < {TIMING_ALPHA} at all three events "
             f"in scalp O1/O2. n = {tc['n_trials']} valid trials. Event times are **inferred**, not in the files.\n")
    L.append("| event (inferred) | scalp O1/O2 p | scalp peak latency (s) | SEEG temporal/occipital p | SEEG peak latency (s) |\n|---|---|---|---|---|")
    for k in TIMING_EVENTS:
        sc, se = tc["scalp"][k], tc["seeg"].get(k, {})
        L.append(f"| {k} | {sc['p']:.3f} | {sc['peak_latency_s']:.2f} | {se.get('p', float('nan')):.3f} | {se.get('peak_latency_s', float('nan')):.2f} |")
    L.append(f"\nSEEG channels used for the check ({len(tc['seeg_channels'])}, chosen by atlas label containing "
             f"{', '.join(TIMING_REGIONS)}): {', '.join(tc['seeg_channels'])}\n")
    if "results" not in o:
        L.append(f"**Stopped: {o.get('stopped')}.** No model was trained.\n")
        return "\n".join(L)
    r = o["results"]
    info = o["info"]
    L.append("## Trials kept (Step 1)\n")
    L.append("| set | n | SetSize 4 | 6 | 8 |\n|---|---|---|---|---|")
    for k, v in o["class_counts"].items():
        L.append(f"| {k} | {sum(v.values())} | {v.get(4, 0)} | {v.get(6, 0)} | {v.get(8, 0)} |")
    tl = o["trial_log"]
    L.append(f"\nDrop log: {tl['all_paired']} paired trials; Artifact==1: {tl['artifact_flagged']}; SetSize==0: {tl['setsize0']} "
             f"(of which also Artifact==1: {tl['setsize0_also_artifact_flagged']}); dropped {tl['dropped_total']} → {tl['valid']} valid "
             f"→ −{tl['dropped_incorrect_from_valid']} incorrect → **{tl['main_correct_only']} main**. "
             f"Unpaired scalp/SEEG trials: {info['unpaired_trials']}.\n")
    L.append("## Preprocessing\n")
    L.append(f"- Scalp: {info['scalp_fs']} Hz, re-reference {info['scalp_ref']}, notch 50 Hz harmonics below Nyquist; "
             f"{r['scalp']['n_features'] // 5} channels × 5 bands = {r['scalp']['n_features']} features.")
    L.append(f"- SEEG: {info['seeg_fs']} Hz, {info['seeg_contacts']} SEEG contacts (ECoG excluded: {info['n_ecog_excluded']}) → "
             f"{r['seeg']['n_features'] // 5} bipolar pairs (adjacent contacts on the same shaft) × 5 bands = {r['seeg']['n_features']} features. "
             f"Contacts without a neighbour: {info['seeg_unpaired_contacts'] or 'none'}. Dropped by session intersection: {info['dropped_by_intersection']}.")
    L.append(f"- Window {WIN[0]}–{WIN[1]} s of each trial (**inferred** last 2 s of maintenance); Welch 1 s Hann, 50% overlap; log10 band power.\n")
    L.append("## Results (Step 4–5)\n")
    L.append(f"CV: **{o['cv_scheme']}**; outer folds (train/test, overlap): "
             + ", ".join(f"{f['train']}/{f['test']} ({f['overlap']})" for f in o["fold_sizes"])
             + f". C tuned by inner {'leave-one-session-out' if o['cv_scheme'] == 'LOSO' else 'StratifiedKFold(5)'} on training folds only.\n")
    L.append("| model | balanced accuracy | permutation p | null mean (SD) | C chosen per fold |\n|---|---|---|---|---|")
    for name, lab in [("scalp", "scalp EEG"), ("seeg", "SEEG"), ("seeg_matched", f"SEEG matched ({r['seeg_matched']['k_channels']} ch, {N_MATCHED} draws)"),
                      ("combined", "scalp + SEEG")]:
        v = r[name]
        ba = f"{v['ba']:.3f}" + (f" ± {v['sd']:.3f}" if name == "seeg_matched" else "")
        pp = f"{v['perm']['p']:.4f}" if "perm" in v else "—"
        nm = f"{v['perm']['null_mean']:.3f} ({v['perm']['null_sd']:.3f})" if "perm" in v else "—"
        L.append(f"| {lab} | {ba} | {pp} | {nm} | {v.get('C_per_fold', '—')} |")
    tr = r["translator"]
    L.append(f"| translated SEEG (Eval B) | {tr['evalB_translated_ba']:.3f} | — | — | — |")
    L.append(f"\nChance = 0.333. SEEG − scalp gap: **{r['seeg']['ba'] - r['scalp']['ba']:+.3f}**; matched SEEG − scalp: "
             f"**{r['seeg_matched']['ba'] - r['scalp']['ba']:+.3f}**. Optional SEEG high-gamma (70–150 Hz) only: {r['seeg_highgamma_only']['ba']:.3f} (no permutation test).\n")
    L.append("Confusion matrices (rows = true 4/6/8, columns = predicted):\n")
    for name in ("scalp", "seeg", "combined"):
        L.append(f"- {name}: `{r[name]['confusion']}`")
    L.append(f"- translated: `{tr['evalB_confusion']}`\n")
    L.append("**Secondary analyses** (same pipeline, no permutations):\n")
    L.append("| analysis | n | classes | CV | scalp | SEEG | combined |\n|---|---|---|---|---|---|---|")
    for k, v in r["secondary"].items():
        L.append(f"| {k} | {v['n']} | {v['class_counts']} | {v['cv']} | {v['scalp']:.3f} | {v['seeg']:.3f} | {v['combined']:.3f} |")
    L.append("\n(4 vs 8 chance = 0.500.)\n")
    L.append("**Translator (Model 2)**: RidgeCV (efficient leave-one-out over alphas 1e-2…1e6 on the training fold), standardized with training-fold stats. "
             f"Alpha per fold: {tr['ridge_alpha_per_fold']}. Held-out Pearson r per SEEG feature, computed within each test fold and averaged over folds; "
             f"baseline = translator trained on scalp/SEEG trial pairs shuffled within session ({N_TRANS_SHUFFLE} shuffles).\n")
    L.append("| band | median r | median r (shuffled pairs) | fraction of targets above baseline |\n|---|---|---|---|")
    for b, v in tr["per_band"].items():
        L.append(f"| {b} | {v['median_r']:.3f} | {v['median_r_shuffled']:.3f} | {v['frac_targets_r_gt_shuffled']:.2f} |")
    L.append(f"| all | {tr['median_r_all']:.3f} | {tr['median_r_all_shuffled']:.3f} | |")
    L.append("\nA linear translator followed by a linear classifier cannot add information beyond the scalp signal; any gain over scalp-only "
             "would reflect structure or regularization learned from SEEG, not new information.\n")
    L.append("## Red flags\n")
    L.append("\n".join(f"- {f}" for f in o["red_flags"]) if o["red_flags"] else "None triggered.")
    L.append("\n## Runtime\n")
    L.append("| step | seconds |\n|---|---|")
    for k, v in o["timings"].items():
        L.append(f"| {k} | {v:.0f} |")
    L.append("\n---\n**Pilot complete. Stopped here, waiting for OK before the full run.**")
    return "\n".join(L)


# ============================================================================= Step 6: group summary (full run only)
INK, INK2, BLUE, ORANGE, GREY = "#191919", "#666666", "#257de0", "#f47230", "#9c9c9c"  # validated palette slots 1-2
SUBJ_DIR = RES / "subjects"
MODALITIES = [("scalp", "scalp EEG"), ("seeg", "SEEG"), ("seeg_matched", "SEEG, channel-matched"), ("combined", "scalp + SEEG"),
              ("translated", "translated SEEG")]
BA_COL = {"scalp": "ba_scalp", "seeg": "ba_seeg", "seeg_matched": "ba_seeg_matched", "combined": "ba_combined",
          "translated": "ba_translated"}
PERM_MODS = ("scalp", "seeg", "combined")
PE_LABS = [("scalp", "scalp EEG"), ("seeg", "SEEG"), ("combined", "scalp + SEEG")]
PE_TABLES = ("F", "G6", "G7")  # post-error check tables (present only when the check ran)
XPE_TABLES = ("H", "G8", "G9")  # rerun without post-error trials (present only when it ran)
SEC_KEYS = {"4v8": "4_vs_8 (correct only)", "allvalid": "all valid trials (incl. incorrect)",
            "noposterr": "excluding post-error trials (correct only)"}
WHITELIST = {"0.333", "0.500", "0.05", "0.01"} | {str(c) for c in C_GRID}  # constants, not data: chance, alpha levels, C grid


def _f(v, d=3):
    if v is None or (isinstance(v, str) and v == ""):
        return ""
    try:
        v = float(v)
    except (TypeError, ValueError):
        return str(v)
    return "" if np.isnan(v) else f"{v:.{d}f}"


def _fz(v, d=3):
    s = _f(v, d)
    return s[1:] if s.startswith("-") and float(s) == 0 else s  # no "-0.000"


def subject_row(o):
    """One per_subject.csv row (all values as the exact strings the report prints)."""
    info = o.get("info") or {}
    tl = o.get("trial_log") or {}
    cc = {str(k): v for k, v in ((o.get("class_counts") or {}).get("main (correct only)") or {}).items()}
    tc = o.get("timing") or {}
    r = o.get("results") or {}
    if "results" in o:
        status = "trained"
    elif o.get("stopped") == "timing gate failed":
        status = "timing gate failed"
    else:
        status = "stopped"
    row = {"subject": o["subject"], "status": status, "sessions": len(info.get("sessions", [])) if info else "",
           "cv_scheme": o.get("cv_scheme", ""), "timing_verdict": tc.get("verdict", "")}
    for ev, t in zip(TIMING_EVENTS, ("1s", "3s", "6s")):
        row[f"timing_scalp_p_{t}"] = _f((tc.get("scalp") or {}).get(ev, {}).get("p"))
    for ev, t in zip(TIMING_EVENTS, ("1s", "3s", "6s")):
        row[f"timing_seeg_p_{t}"] = _f((tc.get("seeg") or {}).get(ev, {}).get("p"))
    row.update(trials_paired=tl.get("all_paired", ""), artifact_flagged=tl.get("artifact_flagged", ""), setsize0=tl.get("setsize0", ""),
               trials_valid=tl.get("valid", ""), trials_main=tl.get("main_correct_only", ""))
    for c in ("4", "6", "8"):
        row[f"main_n{c}"] = cc.get(c, 0) if tl else ""
    row.update(scalp_channels=o.get("n_scalp_channels", ""), scalp_ref="; ".join(info.get("scalp_ref", [])),
               seeg_contacts=info.get("seeg_contacts", ""), seeg_bipolar=o.get("n_seeg_bipolar", ""),
               ecog_excluded="/".join(str(x) for x in info.get("n_ecog_excluded", [])))
    m = r.get("seeg_matched") or {}
    tr = r.get("translator") or {}
    row.update(matched_k=m.get("k_channels", ""), ba_scalp=_f((r.get("scalp") or {}).get("ba")), ba_seeg=_f((r.get("seeg") or {}).get("ba")),
               ba_seeg_matched=_f(m.get("ba")), sd_seeg_matched=_f(m.get("sd")), ba_combined=_f((r.get("combined") or {}).get("ba")),
               ba_translated=_f(tr.get("evalB_translated_ba")))
    for kind, key in (("within", "perm"), ("global", "perm_global")):
        for mod in PERM_MODS:
            row[f"p_{mod}_{kind}"] = _f(((r.get(mod) or {}).get(key) or {}).get("p"), 4)
        for mod in PERM_MODS:
            row[f"null_{mod}_{kind}"] = _f(((r.get(mod) or {}).get(key) or {}).get("null_mean"))
    sec = r.get("secondary") or {}
    for short, key in SEC_KEYS.items():
        s = sec.get(key) or {}
        row[f"n_{short}"] = s.get("n", "")
        for mod in PERM_MODS:
            row[f"ba_{short}_{mod}"] = _f(s.get(mod))
    row["ba_seeg_highgamma"] = _f((r.get("seeg_highgamma_only") or {}).get("ba"))
    row["translator_r"] = _f(tr.get("median_r_all"))
    row["translator_r_shuffled"] = _f(tr.get("median_r_all_shuffled"))
    for b in BANDS:
        row[f"r_{b}"] = _f(((tr.get("per_band") or {}).get(b) or {}).get("median_r"))
    for b in BANDS:
        row[f"rshuf_{b}"] = _f(((tr.get("per_band") or {}).get(b) or {}).get("median_r_shuffled"))
    row["runtime_s"] = _f((o.get("timings") or {}).get("total"), 0)
    row["red_flags"] = " ; ".join(o.get("red_flags", []))
    issues = []
    if str(o.get("cv_scheme", "")).startswith("Stratified"):
        issues.append("only 2 sessions: outer CV is StratifiedKFold(5) over trials, not leave-one-session-out")
    if m.get("note"):
        issues.append(m["note"])
    if info and max(info.get("n_ecog_excluded", [0]) or [0]) > 0:
        issues.append(f"ECoG excluded ({row['ecog_excluded']} ch)")
    issues += list(info.get("notes", []))
    issues += [f"skipped {s_}" for s_ in info.get("skipped_sessions", [])]
    d = info.get("dropped_by_intersection") or {}
    if d.get("scalp") or d.get("seeg"):
        issues.append(f"dropped by session intersection: scalp {d.get('scalp')}, SEEG {d.get('seeg')}")
    if info.get("unpaired_trials"):
        issues.append(f"{info['unpaired_trials']} unpaired trials dropped")
    if tc.get("seeg") and all(v["p"] >= 0.05 for v in tc["seeg"].values()):
        issues.append("SEEG timing check not significant at any event")
    if tc.get("verdict") == "PASS (relaxed)":
        ec = tc.get("events_confirmed") or {}
        issues.append(f"passed only the relaxed timing gate added after the full run (events confirmed: scalp {ec.get('scalp')}/3, "
                      f"SEEG {ec.get('seeg')}/3)")
    if status != "trained":
        issues.append(str(o.get("stopped", "")))
    row["issues"] = "; ".join(issues).replace("|", "/")
    # matched post-error check (added after the full run; empty when it did not run)
    pc = o.get("posterr_check") or {}
    pm = pc.get("models") or {}
    row["pe_n_removed"] = pc.get("n_removed", "")
    row["pe_shortfall"] = pc.get("shortfall_other_sessions", "")
    for mod in PERM_MODS:
        mm = pm.get(mod) or {}
        b = mm.get("ba_main")
        row[f"pe_fixed_{mod}"] = _f(mm.get("ba_posterr_fixed"))
        row[f"pe_change_{mod}"] = _fz(float(_f(mm["ba_posterr_fixed"])) - float(_f(b))) if mm else ""
        row[f"pe_rand_change_{mod}"] = _fz(mm["null_mean"] - b) if mm else ""
        row[f"pe_rand_lo_{mod}"] = _fz(mm["null_lo"] - b) if mm else ""
        row[f"pe_rand_hi_{mod}"] = _fz(mm["null_hi"] - b) if mm else ""
        row[f"pe_p_{mod}"] = _f(mm.get("p_leak"), 4)
    yv, pv = np.array(pc.get("y", []), int), np.array(pc.get("pe", []), bool)
    for key, cls in (("4", yv == 4), ("68", np.isin(yv, [6, 8]))):
        row[f"rc_n_pe{key}"] = int((cls & pv).sum()) if pm else ""
        row[f"rc_n_np{key}"] = int((cls & ~pv).sum()) if pm else ""
    for mod in PERM_MODS:
        hit = np.array((pm.get(mod) or {}).get("pred", []), int) == 4
        ok = len(hit) == len(yv) > 0
        row[f"rc_hits_pe4_{mod}"] = int((hit & (yv == 4) & pv).sum()) if ok else ""
        row[f"rc_hits_np4_{mod}"] = int((hit & (yv == 4) & ~pv).sum()) if ok else ""
        row[f"rc_pred4_pe68_{mod}"] = int((hit & np.isin(yv, [6, 8]) & pv).sum()) if ok else ""
        row[f"rc_pred4_np68_{mod}"] = int((hit & np.isin(yv, [6, 8]) & ~pv).sum()) if ok else ""
    row["pe_runtime_s"] = _f(pc.get("runtime_s"), 0)
    # main analysis without post-error trials (added after the full run; empty when it did not run)
    xo = o.get("no_posterr") or {}
    xr = xo.get("results") or {}
    xm, xt = xr.get("seeg_matched") or {}, xr.get("translator") or {}
    row["xpe_n"] = xo.get("n", "")
    for c in ("4", "6", "8"):
        row[f"xpe_n{c}"] = (xo.get("class_counts") or {}).get(c, "")
    row.update(xpe_ba_scalp=_f((xr.get("scalp") or {}).get("ba")), xpe_ba_seeg=_f((xr.get("seeg") or {}).get("ba")),
               xpe_ba_seeg_matched=_f(xm.get("ba")), xpe_sd_seeg_matched=_f(xm.get("sd")),
               xpe_ba_combined=_f((xr.get("combined") or {}).get("ba")), xpe_ba_translated=_f(xt.get("evalB_translated_ba")))
    for kind, key in (("within", "perm"), ("global", "perm_global")):
        for mod in PERM_MODS:
            row[f"xpe_p_{mod}_{kind}"] = _f(((xr.get(mod) or {}).get(key) or {}).get("p"), 4)
        for mod in PERM_MODS:
            row[f"xpe_null_{mod}_{kind}"] = _f(((xr.get(mod) or {}).get(key) or {}).get("null_mean"))
    row["xpe_red_flags"] = " ; ".join(xo.get("red_flags", []))
    row["xpe_runtime_s"] = _f(xo.get("runtime_s"), 0)
    return row


def _num(df, col):
    return pd.to_numeric(df[col], errors="coerce").to_numpy(float)


def group_stats(ps, subs):
    G = []

    def add(key, val, desc, d=3):
        G.append({"key": key, "value": val if isinstance(val, str) else _f(val, d), "description": desc})

    tr = ps[ps.status == "trained"]
    n = len(tr)
    add("n_subjects_requested", str(len(ps)), "subjects in this run")
    add("n_subjects_trained", str(n), "subjects with Model 1/2 results")
    nt = ps[ps.status != "trained"]
    add("subjects_not_trained", "; ".join(f"{s} ({st})" for s, st in zip(nt.subject, nt.status)) or "none", "excluded subjects")
    add("subjects_2_sessions", ", ".join(tr.subject[tr.cv_scheme.str.startswith("Stratified")]) or "none",
        "StratifiedKFold(5) over trials instead of leave-one-session-out")
    add("subjects_matched_all_seeg", ", ".join(tr.subject[tr.issues.str.contains("matched = all SEEG")]) or "none",
        "SEEG had <= scalp channels, so 'matched' = all SEEG channels")
    add("timing_pass", f"{int((ps.timing_verdict == 'PASS').sum())}/{len(ps)}", "subjects passing the pre-specified scalp timing gate")
    rl = ps.timing_verdict == "PASS (relaxed)"
    add("timing_pass_relaxed", f"{int(rl.sum())}/{len(ps)}", "subjects passing only the relaxed timing gate")
    add("timing_relaxed_subjects", ", ".join(ps.subject[rl]) or "none", "subjects passing only the relaxed timing gate")
    add("timing_fail_subjects", ", ".join(ps.subject[~ps.timing_verdict.str.startswith("PASS")]) or "none",
        "subjects failing / missing the timing gate")
    add("seeg_timing_any_sig", f"{int((~tr.issues.str.contains('SEEG timing check not significant')).sum())}/{n}",
        "trained subjects whose SEEG timing check is significant (p<0.05) at >=1 event")
    for mod, col in BA_COL.items():
        v = _num(tr, col)
        add(f"mean_{mod}", np.nanmean(v) if n else np.nan, f"mean balanced accuracy, {mod}")
        add(f"sd_{mod}", np.nanstd(v, ddof=1) if n > 1 else np.nan, f"SD across subjects, {mod}")
    for mod in PERM_MODS:
        for kind in ("within", "global"):
            p = _num(tr, f"p_{mod}_{kind}")
            nm = _num(tr, f"null_{mod}_{kind}")
            add(f"n_above_chance_{kind}_{mod}", f"{int((p < 0.05).sum())}/{n}", f"subjects with {kind} permutation p<0.05, {mod}")
            add(f"mean_null_{kind}_{mod}", np.nanmean(nm) if n else np.nan, f"mean {kind} null mean, {mod}")
            add(f"max_null_dev_{kind}_{mod}", np.nanmax(np.abs(nm - 1 / 3)) if n else np.nan, f"max |null mean - 1/3|, {kind}, {mod}")
    for a, b in [("seeg", "scalp"), ("seeg_matched", "scalp"), ("combined", "scalp"), ("translated", "scalp")]:
        x, y = _num(tr, BA_COL[a]), _num(tr, BA_COL[b])
        dd = x - y
        add(f"diff_{a}_vs_{b}", np.nanmean(dd) if n else np.nan, f"mean ({a} - {b}) balanced accuracy")
        add(f"higher_{a}_vs_{b}", f"{int((dd > 0).sum())}/{n}", f"subjects where {a} > {b}")
        if n >= 2 and np.any(dd != 0):
            w = stats.wilcoxon(x, y)
            add(f"wilcoxon_W_{a}_vs_{b}", float(w.statistic), "Wilcoxon signed-rank statistic", 1)
            add(f"wilcoxon_p_{a}_vs_{b}", float(w.pvalue), "two-sided Wilcoxon signed-rank p", 4)
        else:
            add(f"wilcoxon_W_{a}_vs_{b}", "", "not computable")
            add(f"wilcoxon_p_{a}_vs_{b}", "", "not computable")
    st = tr[tr.timing_verdict == "PASS"]  # sensitivity: subjects passing the pre-specified (strict) timing gate only
    ns = len(st)
    add("n_subjects_strict", str(ns), "trained subjects passing the pre-specified timing gate")
    for mod, col in BA_COL.items():
        v = _num(st, col)
        add(f"strict_mean_{mod}", np.nanmean(v) if ns else np.nan, f"pre-specified-gate subset: mean balanced accuracy, {mod}")
        add(f"strict_sd_{mod}", np.nanstd(v, ddof=1) if ns > 1 else np.nan, f"pre-specified-gate subset: SD, {mod}")
    for a in ("seeg", "seeg_matched", "combined", "translated"):
        x, y = _num(st, BA_COL[a]), _num(st, "ba_scalp")
        dd = x - y
        add(f"strict_diff_{a}_vs_scalp", np.nanmean(dd) if ns else np.nan, f"pre-specified-gate subset: mean ({a} - scalp)")
        add(f"strict_higher_{a}_vs_scalp", f"{int((dd > 0).sum())}/{ns}", f"pre-specified-gate subset: subjects where {a} > scalp")
        if ns >= 2 and np.any(dd != 0):
            w = stats.wilcoxon(x, y)
            add(f"strict_wilcoxon_W_{a}_vs_scalp", float(w.statistic), "pre-specified-gate subset: Wilcoxon statistic", 1)
            add(f"strict_wilcoxon_p_{a}_vs_scalp", float(w.pvalue), "pre-specified-gate subset: two-sided Wilcoxon p", 4)
        else:
            add(f"strict_wilcoxon_W_{a}_vs_scalp", "", "not computable")
            add(f"strict_wilcoxon_p_{a}_vs_scalp", "", "not computable")
    for short in SEC_KEYS:
        for mod in PERM_MODS:
            add(f"mean_{short}_{mod}", np.nanmean(_num(tr, f"ba_{short}_{mod}")) if n else np.nan, f"mean balanced accuracy, {short}, {mod}")
    for mod in PERM_MODS:
        dd = _num(tr, f"ba_noposterr_{mod}") - _num(tr, BA_COL[mod])
        add(f"posterr_diff_{mod}", np.nanmean(dd) if n else np.nan, f"mean (excluding post-error - main), {mod}")
        add(f"posterr_big_{mod}", f"{int((np.abs(dd) > RED_FLAG_POSTERR).sum())}/{n}", f"subjects with |change| > 10 points, {mod}")
    add("mean_highgamma", np.nanmean(_num(tr, "ba_seeg_highgamma")) if n else np.nan, "mean balanced accuracy, SEEG high gamma only")
    r, rb = _num(tr, "translator_r"), _num(tr, "translator_r_shuffled")
    add("mean_translator_r", np.nanmean(r) if n else np.nan, "mean over subjects of median held-out r")
    add("mean_translator_r_shuffled", np.nanmean(rb) if n else np.nan, "same, shuffled-pair baseline")
    add("translator_above_baseline", f"{int((r > rb).sum())}/{n}", "subjects with median r > shuffled baseline")
    for bnd in BANDS:
        r, rb = _num(tr, f"r_{bnd}"), _num(tr, f"rshuf_{bnd}")
        add(f"mean_r_{bnd}", np.nanmean(r) if n else np.nan, f"mean median r, {bnd}")
        add(f"mean_rshuf_{bnd}", np.nanmean(rb) if n else np.nan, f"mean median r shuffled, {bnd}")
        add(f"above_{bnd}", f"{int((r > rb).sum())}/{n}", f"subjects above baseline, {bnd}")
    # trial-count-matched post-error check (added after the full run at the user's request)
    pc = tr[tr.pe_n_removed != ""] if "pe_n_removed" in tr.columns else tr.iloc[0:0]
    npc = len(pc)
    add("pe_n_subjects", str(npc), "trained subjects with the matched post-error check")
    if npc:
        js = {s: json.loads((PE_DIR / f"{s}.json").read_text()) for s in pc.subject}
        add("pe_total_removed", str(int(_num(pc, "pe_n_removed").sum())), "post-error trials removed, summed over subjects")
        add("pe_n_draws", str(N_PE_DRAWS), "random removals per subject")
        add("pe_shortfall_subjects", ", ".join(f"{s} ({k} of {m_})" for s, k, m_ in zip(pc.subject, pc.pe_shortfall, pc.pe_n_removed)
                                              if int(k) > 0) or "none", "random removals partly drawn from another session")
        below = 0
        for mod in PERM_MODS:
            ch, rc = _num(pc, f"pe_change_{mod}"), _num(pc, f"pe_rand_change_{mod}")
            nb = int((ch < _num(pc, f"pe_rand_lo_{mod}")).sum())
            below += nb
            add(f"pe_mean_change_{mod}", np.mean(ch), f"mean change, post-error trials removed (folds fixed), {mod}")
            add(f"pe_mean_rand_change_{mod}", np.mean(rc), f"mean change, as many matched random trials removed, {mod}")
            add(f"pe_mean_excess_{mod}", np.mean(ch - rc), f"mean (post-error change - random change), {mod}")
            add(f"pe_n_below_{mod}", f"{nb}/{npc}", f"subjects whose change is below the random 2.5th percentile, {mod}")
            add(f"pe_n_sig_{mod}", f"{int((_num(pc, f'pe_p_{mod}') < 0.05).sum())}/{npc}", f"subjects with one-sided p < 0.05, {mod}")
            obs = sum(js[s]["models"][mod]["ba_posterr_fixed"] for s in pc.subject)
            nul = np.sum([js[s]["models"][mod]["null"] for s in pc.subject], axis=0)
            add(f"pe_pooled_p_{mod}", float((1 + (nul <= obs).sum()) / (1 + len(nul))),
                f"one-sided, sum over subjects vs the summed random removals, {mod}", 4)
        add("pe_cases_below", f"{below}/{npc * len(PERM_MODS)}", "subject-model cases below the random 2.5th percentile")
        cases = [f"{r_.subject} {lab}" for _, r_ in pc.iterrows() for m, lab in PE_LABS
                 if float(r_[f"pe_change_{m}"]) < float(r_[f"pe_rand_lo_{m}"])]
        add("pe_cases_below_list", ", ".join(cases) or "none", "subject-model cases below the random 2.5th percentile")
        for a in ("seeg", "combined"):
            add(f"pe_shift_{a}_vs_scalp", np.mean(_num(pc, f"pe_change_{a}") - _num(pc, "pe_change_scalp")),
                f"mean change of ({a} - scalp) when the post-error trials are removed")
        add("pe_cases_below_expected", npc * len(PERM_MODS) * 0.025, "number expected below by chance", 1)
        for mod in PERM_MODS:
            strata = []  # (SetSize-4 trials, predicted 4, post-error, post-error and predicted 4) per subject x session
            for s in pc.subject:
                o_ = js[s]
                yv, gv, pv = np.array(o_["y"]), np.array(o_["session"]), np.array(o_["pe"], bool)
                hv = np.array(o_["models"][mod]["pred"]) == 4
                for ses in np.unique(gv):
                    m4 = (gv == ses) & (yv == 4)
                    strata.append((int(m4.sum()), int(hv[m4].sum()), int(pv[m4].sum()), int((hv & pv)[m4].sum())))
            t_obs = sum(x for *_, x in strata)
            pmf = np.ones(1)
            for n_all, k_hit, n_pe, _ in strata:
                if n_pe:
                    pmf = np.convolve(pmf, stats.hypergeom.pmf(np.arange(n_pe + 1), n_all, k_hit, n_pe))
            for key, lab in (("pe4", "post-error SetSize-4"), ("np4", "other SetSize-4")):
                h, nn = int(_num(pc, f"rc_hits_{key}_{mod}").sum()), int(_num(pc, f"rc_n_{key}").sum())
                add(f"rc_hits_{key}_{mod}", f"{h}/{nn}", f"{lab} trials predicted 4, {mod}")
                add(f"rc_recall_{key}_{mod}", h / nn if nn else np.nan, f"share of {lab} trials predicted 4, {mod}")
            add(f"rc_expected_pe4_{mod}", sum(n_pe * k_hit / n_all for n_all, k_hit, n_pe, _ in strata if n_all),
                f"post-error SetSize-4 hits expected if post-error status did not matter, {mod}", 1)
            add(f"rc_p_{mod}", float(min(1.0, pmf[t_obs:].sum())), f"exact one-sided test stratified by subject x session, {mod}", 4)
            for key, lab in (("pe68", "post-error SetSize-6/8"), ("np68", "other SetSize-6/8")):
                h, nn = int(_num(pc, f"rc_pred4_{key}_{mod}").sum()), int(_num(pc, f"rc_n_{key}").sum())
                add(f"rc_pred4_{key}_{mod}", f"{h}/{nn}", f"{lab} trials predicted 4, {mod}")
            check(t_obs == int(_num(pc, f"rc_hits_pe4_{mod}").sum()), "recall check: strata do not add up to the per-subject counts")
        add("pe_runtime_min", float(_num(pc, "pe_runtime_s").sum() / 60), "total runtime of the post-error check", 1)
    # main analysis rerun without post-error trials (added after the full run at the user's request)
    xp = tr[tr.xpe_ba_scalp != ""] if "xpe_ba_scalp" in tr.columns else tr.iloc[0:0]
    nx = len(xp)
    add("xpe_n_subjects", str(nx), "trained subjects rerun without post-error trials")
    if nx:
        add("xpe_trials", f"{int(_num(xp, 'xpe_n').sum())} of {int(_num(xp, 'trials_main').sum())}",
            "trials left without post-error trials, of the main set")
        for mod, col in BA_COL.items():
            v = _num(xp, f"xpe_{col}")
            add(f"xpe_mean_{mod}", np.nanmean(v), f"without post-error trials: mean balanced accuracy, {mod}")
            add(f"xpe_sd_{mod}", np.nanstd(v, ddof=1) if nx > 1 else np.nan, f"without post-error trials: SD, {mod}")
            v0 = _num(xp, col)  # the main analysis on the same subjects (equals the main summary when every subject was rerun)
            add(f"xpe_ref_mean_{mod}", np.nanmean(v0), f"main analysis, same subjects as the rerun: mean balanced accuracy, {mod}")
            add(f"xpe_ref_sd_{mod}", np.nanstd(v0, ddof=1) if nx > 1 else np.nan, f"main analysis, same subjects as the rerun: SD, {mod}")
        for mod in PERM_MODS:
            for kind in ("within", "global"):
                p, nm = _num(xp, f"xpe_p_{mod}_{kind}"), _num(xp, f"xpe_null_{mod}_{kind}")
                add(f"xpe_n_above_chance_{kind}_{mod}", f"{int((p < 0.05).sum())}/{nx}",
                    f"without post-error trials: subjects with {kind} permutation p<0.05, {mod}")
                add(f"xpe_ref_n_above_chance_{kind}_{mod}", f"{int((_num(xp, f'p_{mod}_{kind}') < 0.05).sum())}/{nx}",
                    f"main analysis, same subjects as the rerun: subjects with {kind} permutation p<0.05, {mod}")
                add(f"xpe_mean_null_{kind}_{mod}", np.nanmean(nm), f"without post-error trials: mean {kind} null mean, {mod}")
            was, now = _num(xp, f"p_{mod}_within") < 0.05, _num(xp, f"xpe_p_{mod}_within") < 0.05
            add(f"xpe_lost_{mod}", ", ".join(xp.subject[was & ~now]) or "none",
                f"above chance (within-session test) in the main analysis but not without post-error trials, {mod}")
            add(f"xpe_gained_{mod}", ", ".join(xp.subject[~was & now]) or "none",
                f"above chance (within-session test) only without post-error trials, {mod}")
        for a in ("seeg", "seeg_matched", "combined", "translated"):
            x0, y0 = _num(xp, BA_COL[a]), _num(xp, "ba_scalp")
            add(f"xpe_ref_diff_{a}_vs_scalp", np.nanmean(x0 - y0), f"main analysis, same subjects as the rerun: mean ({a} - scalp)")
            add(f"xpe_ref_higher_{a}_vs_scalp", f"{int((x0 - y0 > 0).sum())}/{nx}",
                f"main analysis, same subjects as the rerun: subjects where {a} > scalp")
            if nx >= 2 and np.any(x0 != y0):
                add(f"xpe_ref_wilcoxon_p_{a}_vs_scalp", float(stats.wilcoxon(x0, y0).pvalue),
                    "main analysis, same subjects as the rerun: two-sided Wilcoxon p", 4)
            else:
                add(f"xpe_ref_wilcoxon_p_{a}_vs_scalp", "", "not computable")
            x, y = _num(xp, f"xpe_{BA_COL[a]}"), _num(xp, "xpe_ba_scalp")
            dd = x - y
            add(f"xpe_diff_{a}_vs_scalp", np.nanmean(dd), f"without post-error trials: mean ({a} - scalp)")
            add(f"xpe_higher_{a}_vs_scalp", f"{int((dd > 0).sum())}/{nx}", f"without post-error trials: subjects where {a} > scalp")
            if nx >= 2 and np.any(dd != 0):
                w = stats.wilcoxon(x, y)
                add(f"xpe_wilcoxon_W_{a}_vs_scalp", float(w.statistic), "without post-error trials: Wilcoxon statistic", 1)
                add(f"xpe_wilcoxon_p_{a}_vs_scalp", float(w.pvalue), "without post-error trials: two-sided Wilcoxon p", 4)
            else:
                add(f"xpe_wilcoxon_W_{a}_vs_scalp", "", "not computable")
                add(f"xpe_wilcoxon_p_{a}_vs_scalp", "", "not computable")
        fl = [f"{s} {f}" for s, fls in zip(xp.subject, xp.xpe_red_flags) for f in fls.split(" ; ") if f]
        add("xpe_red_flags_list", "; ".join(fl) or "none", "red flags in the rerun without post-error trials")
        add("xpe_runtime_min", float(_num(xp, "xpe_runtime_s").sum() / 60), "total runtime of the rerun", 1)
    # leak statistic from the cached events of every subject in this run
    k4 = tot = k4c = totc = 0
    for sub in subs:
        p = CACHE / f"sub-{sub}.npz"
        if not p.exists():
            continue
        _, meta, _ = load_cache(sub)
        ok = meta.SetSize.isin([4, 6, 8])
        pe = ok & (meta.prev_trial_correct == 0)
        pc = ok & (meta.prev_trial_correct == 1)
        k4 += int((meta.SetSize[pe] == 4).sum())
        tot += int(pe.sum())
        k4c += int((meta.SetSize[pc] == 4).sum())
        totc += int(pc.sum())
    add("leak_post_error_setsize4", f"{k4}/{tot}", "paired trials after an incorrect trial that are SetSize 4")
    add("leak_post_correct_setsize4", f"{k4c}/{totc}", "paired trials after a correct trial that are SetSize 4")
    flags = [f for fl in ps.red_flags for f in fl.split(" ; ") if f]
    for cat in ("accuracy", "null", "post-error", "runtime"):
        add(f"red_flags_{cat}", str(sum(f.startswith(f"[{cat}]") for f in flags)), f"number of [{cat}] red flags")
    return pd.DataFrame(G)


# ----------------------------------------------------------------------------- report tables (shared with the audit)
def _cell(v):
    v = v.strip()
    return v if v != "" else "—"


def _pmark(r, m):
    """Main-table p-value, marked † when it is below 0.05 here but not in the rerun without post-error trials."""
    p, x = r[f"p_{m}_within"], r.get(f"xpe_p_{m}_within", "")
    return f"{p} †" if p != "" and x != "" and float(p) < 0.05 <= float(x) else p


def table_rows(ps, which):
    rows = []
    for _, r in ps.iterrows():
        if which == "A":
            trials = f"{r.trials_main} ({r.main_n4}/{r.main_n6}/{r.main_n8})" if r.trials_main != "" else ""
            matched = f"{r.ba_seeg_matched} ± {r.sd_seeg_matched} ({r.matched_k} ch)" if r.ba_seeg_matched != "" else ""
            cv = {"LOSO": "LOSO", "StratifiedKFold(5)": "SKF(5) ⚑"}.get(r.cv_scheme, r.cv_scheme)
            rows.append([r.subject, r.status, r.sessions, cv, trials, r.ba_scalp, r.ba_seeg, matched, r.ba_combined, r.ba_translated,
                         _pmark(r, "scalp"), _pmark(r, "seeg"), _pmark(r, "combined")])
        elif which == "B":
            rows.append([r.subject, f"{r.null_scalp_within} / {r.null_seeg_within} / {r.null_combined_within}",
                         f"{r.p_scalp_global} / {r.p_seeg_global} / {r.p_combined_global}",
                         f"{r.null_scalp_global} / {r.null_seeg_global} / {r.null_combined_global}",
                         r.translator_r, r.translator_r_shuffled, r.issues])
        elif which == "C":
            rows.append([r.subject, f"{r.ba_4v8_scalp} / {r.ba_4v8_seeg} / {r.ba_4v8_combined}",
                         f"{r.n_allvalid}: {r.ba_allvalid_scalp} / {r.ba_allvalid_seeg} / {r.ba_allvalid_combined}",
                         f"{r.n_noposterr}: {r.ba_noposterr_scalp} / {r.ba_noposterr_seeg} / {r.ba_noposterr_combined}",
                         r.ba_seeg_highgamma])
        elif which == "D":
            rows.append([r.subject, r.timing_verdict, f"{r.timing_scalp_p_1s} / {r.timing_scalp_p_3s} / {r.timing_scalp_p_6s}",
                         f"{r.timing_seeg_p_1s} / {r.timing_seeg_p_3s} / {r.timing_seeg_p_6s}",
                         f"[fig](fig_timing_check_{r.subject}.png)" if r.timing_verdict else ""])
        elif which == "E":
            rows.append([r.subject, r.scalp_channels, r.scalp_ref, r.seeg_contacts, r.seeg_bipolar, r.ecog_excluded,
                         r.trials_paired, r.artifact_flagged, r.setsize0, r.trials_valid, r.runtime_s])
        elif which == "F":
            if r.get("pe_n_removed", "") == "":
                continue
            cv = {"LOSO": "LOSO", "StratifiedKFold(5)": "SKF(5) ⚑"}.get(r.cv_scheme, r.cv_scheme)
            row = [r.subject, cv, f"{r.pe_n_removed} of {r.trials_main}"]
            for mod in PERM_MODS:
                row += [r[f"pe_change_{mod}"], f"{r[f'pe_rand_change_{mod}']} [{r[f'pe_rand_lo_{mod}']}, {r[f'pe_rand_hi_{mod}']}]",
                        r[f"pe_p_{mod}"]]
            rows.append(row)
        elif which == "H":
            if r.get("xpe_ba_scalp", "") == "":
                continue
            cv = {"LOSO": "LOSO", "StratifiedKFold(5)": "SKF(5) ⚑"}.get(r.cv_scheme, r.cv_scheme)
            ch = [f"{lab} {'lost' if float(r[f'p_{m}_within']) < 0.05 else 'gained'}" for m, lab in PE_LABS
                  if (float(r[f"p_{m}_within"]) < 0.05) != (float(r[f"xpe_p_{m}_within"]) < 0.05)]
            rows.append([r.subject, cv, f"{r.trials_main} → {r.xpe_n}", f"{r.ba_scalp} → {r.xpe_ba_scalp}",
                         f"{r.ba_seeg} → {r.xpe_ba_seeg}", f"{r.ba_seeg_matched} → {r.xpe_ba_seeg_matched}",
                         f"{r.ba_combined} → {r.xpe_ba_combined}", f"{r.ba_translated} → {r.xpe_ba_translated}",
                         f"{r.p_scalp_within} → {r.xpe_p_scalp_within}", f"{r.p_seeg_within} → {r.xpe_p_seeg_within}",
                         f"{r.p_combined_within} → {r.xpe_p_combined_within}", "; ".join(ch)])
    return [[_cell(str(c)) for c in row] for row in rows]


def group_table_rows(g, which):
    if which == "G1":
        out = []
        for mod, lab in MODALITIES:
            perm = mod in PERM_MODS
            out.append([lab, f"{g[f'mean_{mod}']} ± {g[f'sd_{mod}']}",
                        g[f"n_above_chance_within_{mod}"] if perm else "", g[f"n_above_chance_global_{mod}"] if perm else "",
                        g[f"mean_null_within_{mod}"] if perm else "", g[f"mean_null_global_{mod}"] if perm else ""])
    elif which == "G2":
        out = []
        for a, lab in [("seeg", "SEEG − scalp"), ("seeg_matched", "matched SEEG − scalp"), ("combined", "scalp+SEEG − scalp"),
                       ("translated", "translated SEEG − scalp")]:
            out.append([lab, g[f"diff_{a}_vs_scalp"], g[f"higher_{a}_vs_scalp"], g[f"wilcoxon_W_{a}_vs_scalp"], g[f"wilcoxon_p_{a}_vs_scalp"]])
    elif which == "G3":
        out = [[b, g[f"mean_r_{b}"], g[f"mean_rshuf_{b}"], g[f"above_{b}"]] for b in BANDS]
        out.append(["all features", g["mean_translator_r"], g["mean_translator_r_shuffled"], g["translator_above_baseline"]])
    elif which == "G4":
        out = [[lab, g[f"mean_4v8_{m}"], g[f"mean_allvalid_{m}"], g[f"mean_noposterr_{m}"], g[f"posterr_diff_{m}"], g[f"posterr_big_{m}"]]
               for m, lab in [("scalp", "scalp EEG"), ("seeg", "SEEG"), ("combined", "scalp + SEEG")]]
    elif which == "G5":
        out = []
        for a, lab in [("seeg", "SEEG − scalp"), ("seeg_matched", "matched SEEG − scalp"), ("combined", "scalp+SEEG − scalp"),
                       ("translated", "translated SEEG − scalp")]:
            out.append([lab, g[f"diff_{a}_vs_scalp"], g[f"higher_{a}_vs_scalp"], g[f"wilcoxon_p_{a}_vs_scalp"],
                        g[f"strict_diff_{a}_vs_scalp"], g[f"strict_higher_{a}_vs_scalp"], g[f"strict_wilcoxon_p_{a}_vs_scalp"]])
    elif which == "G6":
        out = [[lab, g[f"pe_mean_change_{m}"], g[f"pe_mean_rand_change_{m}"], g[f"pe_mean_excess_{m}"], g[f"pe_n_below_{m}"],
                g[f"pe_n_sig_{m}"], g[f"pe_pooled_p_{m}"]] for m, lab in PE_LABS]
    elif which == "G7":
        out = [[lab, f"{g[f'rc_hits_pe4_{m}']} ({g[f'rc_recall_pe4_{m}']})", f"{g[f'rc_hits_np4_{m}']} ({g[f'rc_recall_np4_{m}']})",
                g[f"rc_expected_pe4_{m}"], g[f"rc_p_{m}"], g[f"rc_pred4_pe68_{m}"], g[f"rc_pred4_np68_{m}"]] for m, lab in PE_LABS]
    elif which == "G8":
        out = []
        for mod, lab in MODALITIES:
            perm = mod in PERM_MODS
            out.append([lab, f"{g[f'xpe_ref_mean_{mod}']} → {g[f'xpe_mean_{mod}']}", f"{g[f'xpe_ref_sd_{mod}']} → {g[f'xpe_sd_{mod}']}",
                        f"{g[f'xpe_ref_n_above_chance_within_{mod}']} → {g[f'xpe_n_above_chance_within_{mod}']}" if perm else "",
                        f"{g[f'xpe_ref_n_above_chance_global_{mod}']} → {g[f'xpe_n_above_chance_global_{mod}']}" if perm else "",
                        g[f"xpe_mean_null_within_{mod}"] if perm else "", g[f"xpe_mean_null_global_{mod}"] if perm else ""])
    elif which == "G9":
        out = [[lab, f"{g[f'xpe_ref_diff_{a}_vs_scalp']} → {g[f'xpe_diff_{a}_vs_scalp']}",
                f"{g[f'xpe_ref_higher_{a}_vs_scalp']} → {g[f'xpe_higher_{a}_vs_scalp']}",
                f"{g[f'xpe_ref_wilcoxon_p_{a}_vs_scalp'] or '—'} → {g[f'xpe_wilcoxon_p_{a}_vs_scalp'] or '—'}"]
               for a, lab in [("seeg", "SEEG − scalp"), ("seeg_matched", "matched SEEG − scalp"), ("combined", "scalp+SEEG − scalp"),
                              ("translated", "translated SEEG − scalp")]]
    return [[_cell(str(c)) for c in row] for row in out]


TABLE_HEADERS = {
    "A": ["subject", "status", "sessions", "outer CV", "trials (4/6/8)", "scalp", "SEEG", "SEEG matched ± SD (k ch)", "scalp+SEEG",
          "translated", "p scalp", "p SEEG", "p scalp+SEEG"],
    "B": ["subject", "within-session null mean (scalp / SEEG / comb.)", "global-shuffle p (scalp / SEEG / comb.)",
          "global null mean (scalp / SEEG / comb.)", "translator median r", "shuffled-pair r", "issues"],
    "C": ["subject", "4 vs 8 (scalp / SEEG / comb.)", "all valid trials — n: scalp / SEEG / comb.",
          "excl. post-error — n: scalp / SEEG / comb.", "SEEG high gamma only"],
    "D": ["subject", "verdict", "scalp O1/O2 p at 1 / 3 / 6 s", "SEEG temporal p at 1 / 3 / 6 s", "figure"],
    "E": ["subject", "scalp ch", "scalp reference", "SEEG contacts", "SEEG bipolar", "ECoG excluded", "paired trials",
          "Artifact==1", "SetSize==0", "valid trials", "runtime (s)"],
    "G1": ["model", "mean ± SD", "above chance, within-session test", "above chance, global test", "mean within-session null",
           "mean global null"],
    "G2": ["comparison", "mean difference", "subjects higher", "Wilcoxon W", "Wilcoxon p"],
    "G3": ["band", "mean of per-subject median r", "shuffled-pair baseline", "subjects above baseline"],
    "G4": ["model", "4 vs 8 (chance 0.500)", "all valid trials", "excluding post-error", "change vs main", "subjects changed > 10 points"],
    "G5": ["comparison", "all trained: mean difference", "subjects higher", "Wilcoxon p", "pre-specified gate only: mean difference",
           "subjects higher", "Wilcoxon p"],
    "F": ["subject", "outer CV", "post-error trials removed", "scalp: change", "scalp: random removal, mean [95% range]", "scalp: p",
          "SEEG: change", "SEEG: random removal", "SEEG: p", "scalp+SEEG: change", "scalp+SEEG: random removal", "scalp+SEEG: p"],
    "G6": ["model", "mean change, post-error trials removed", "mean change, random trials removed", "difference",
           "subjects below the random 95% range", "subjects with p < 0.05", "pooled p (one-sided)"],
    "G7": ["model", "post-error SetSize 4 predicted 4", "other SetSize 4 predicted 4", "expected post-error hits if no effect",
           "p (exact, one-sided)", "post-error SetSize 6/8 predicted 4", "other SetSize 6/8 predicted 4"],
    "H": ["subject", "outer CV", "trials", "scalp", "SEEG", "SEEG matched", "scalp+SEEG", "translated", "p scalp", "p SEEG",
          "p scalp+SEEG", "above-chance call"],
    "G8": ["model", "mean", "SD", "above chance, within-session test", "above chance, global test",
           "mean within-session null (without post-error)", "mean global null (without post-error)"],
    "G9": ["comparison", "mean difference", "subjects higher", "Wilcoxon p"],
}


def md_table(key, rows):
    h = TABLE_HEADERS[key]
    L = [f"<!-- table:{key} -->", "| " + " | ".join(h) + " |", "|" + "---|" * len(h)]
    L += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(L) + "\n"


def _same_conclusions(g, pre="strict_", base="as with all trained subjects", where="the sensitivity table", ref=""):
    ch = [lab for a, lab in [("seeg", "SEEG vs scalp"), ("seeg_matched", "matched SEEG vs scalp"), ("combined", "scalp+SEEG vs scalp"),
                             ("translated", "translated vs scalp")] if _verdict(g, a, "x", ref) != _verdict(g, a, "x", pre)]
    return (f"Same group-level conclusions {base}." if not ch else
            f"**The group-level conclusion changes for: {', '.join(ch)}** (see {where}).")


def _verdict(g, a, a_lab, pre=""):
    p, d = g[f"{pre}wilcoxon_p_{a}_vs_scalp"], g[f"{pre}diff_{a}_vs_scalp"]
    if p == "" or d == "":
        return f"cannot be tested ({a_lab} vs scalp)"
    if float(p) < 0.05:
        return f"**{a_lab} is {'better' if float(d) > 0 else 'worse'} than scalp at the group level**"
    return f"**no reliable group-level difference between {a_lab} and scalp**"


def _pe_summary(g):
    if g.get("pe_n_subjects", "0") == "0":
        return ""
    sig = [lab for m, lab in PE_LABS if float(g[f"pe_pooled_p_{m}"]) < 0.05]
    rsig = [lab for m, lab in PE_LABS if float(g[f"rc_p_{m}"]) < 0.05]
    s = (" **Matched check (added after the full run):** with the folds held fixed, removing the post-error trials changed accuracy by "
         f"{g['pe_mean_change_scalp']} / {g['pe_mean_change_seeg']} / {g['pe_mean_change_combined']} (scalp / SEEG / combined) on average, "
         f"vs {g['pe_mean_rand_change_scalp']} / {g['pe_mean_rand_change_seeg']} / {g['pe_mean_rand_change_combined']} when as many random "
         "trials of the same SetSize and session were removed. Pooled over subjects, the extra cost was "
         + (f"significant for {', '.join(sig)}" if sig else "not significant for any model")
         + f" (one-sided p = {g['pe_pooled_p_scalp']} / {g['pe_pooled_p_seeg']} / {g['pe_pooled_p_combined']}); {g['pe_cases_below']} "
         f"subject-model cases fell below the random 95% range (about {g['pe_cases_below_expected']} expected by chance). Share of "
         f"SetSize-4 trials predicted as 4, after an error vs otherwise: scalp {g['rc_recall_pe4_scalp']} vs {g['rc_recall_np4_scalp']} "
         f"(p = {g['rc_p_scalp']}), SEEG {g['rc_recall_pe4_seeg']} vs {g['rc_recall_np4_seeg']} (p = {g['rc_p_seeg']}), scalp + SEEG "
         f"{g['rc_recall_pe4_combined']} vs {g['rc_recall_np4_combined']} (p = {g['rc_p_combined']}). Removing the post-error trials "
         f"shifts SEEG − scalp by {g['pe_shift_seeg_vs_scalp']} and scalp+SEEG − scalp by {g['pe_shift_combined_vs_scalp']} on average. ")
    if sig:
        s += f"**Reading:** post-error trials carry part of the accuracy for {', '.join(sig)}; see the post-error section."
    elif rsig:
        s += (f"**Reading:** a small leak. The {', '.join(rsig)} classifiers treat post-error trials differently, but at the group level "
              "removing them costs no significantly more accuracy than removing random trials; see the post-error section.")
    else:
        s += "**Reading:** no sign of a post-error leak."
    return s


def _pe_verdict_text(g):
    sig = [lab for m, lab in PE_LABS if float(g[f"pe_pooled_p_{m}"]) < 0.05]
    head = (f"**Pooled over subjects, removing post-error trials lowered accuracy significantly more than removing random matched "
            f"trials for: {', '.join(sig)}** (one-sided p < 0.05)." if sig else
            "**Pooled over subjects, removing post-error trials did not lower accuracy significantly more than removing random matched "
            "trials for any model** (one-sided p ≥ 0.05).")
    return (f"{head} Subject-model cases below the random 95% range: {g['pe_cases_below']} (about {g['pe_cases_below_expected']} "
            f"expected by chance): {g['pe_cases_below_list']}. Removing the post-error trials shifts SEEG − scalp by "
            f"{g['pe_shift_seeg_vs_scalp']} and scalp+SEEG − scalp by {g['pe_shift_combined_vs_scalp']} on average.")


def _rc_verdict_text(g):
    rsig = [lab for m, lab in PE_LABS if float(g[f"rc_p_{m}"]) < 0.05]
    if rsig:
        return (f"**Post-error SetSize-4 trials were predicted as 4 more often than other SetSize-4 trials for: {', '.join(rsig)}** "
                "(p < 0.05): the classifier treats post-error trials differently, the signature a leak would leave.")
    return ("**Post-error SetSize-4 trials were not predicted as 4 more often than other SetSize-4 trials** (p ≥ 0.05 for every model), "
            "so the main predictions show no sign of the classifier using post-error status.")


def _pe_note(r, flag):
    m = re.match(r"\[post-error\] (\w+):", flag)
    if not m or r.get(f"pe_change_{m.group(1)}", "") == "":
        return flag
    k = m.group(1)
    return (f"{flag} → matched check, folds fixed: change {r[f'pe_change_{k}']} vs random removal {r[f'pe_rand_change_{k}']} "
            f"[{r[f'pe_rand_lo_{k}']}, {r[f'pe_rand_hi_{k}']}], p = {r[f'pe_p_{k}']}")


def _xpe_calls(g):
    return "; ".join(f"{lab} lost {g[f'xpe_lost_{m}']}, gained {g[f'xpe_gained_{m}']}" for m, lab in PE_LABS)


def _xpe_same(g):
    return _same_conclusions(g, "xpe_", "as the main analysis on the same subjects", "the section without post-error trials", "xpe_ref_")


def _xpe_clause(g, a):
    """' Without post-error trials: ...' for a headline comparison with scalp (empty when the rerun did not run)."""
    if g.get("xpe_n_subjects", "0") == "0":
        return ""
    p0, p1 = g[f"xpe_ref_wilcoxon_p_{a}_vs_scalp"] or "—", g[f"xpe_wilcoxon_p_{a}_vs_scalp"] or "—"
    if g["xpe_n_subjects"] == g["n_subjects_trained"]:
        return f" Without post-error trials: {g[f'xpe_diff_{a}_vs_scalp']}, higher in {g[f'xpe_higher_{a}_vs_scalp']} (p = {p1})."
    return (f" Without post-error trials ({g['xpe_n_subjects']} of {g['n_subjects_trained']} subjects): "
            f"{g[f'xpe_ref_diff_{a}_vs_scalp']} → {g[f'xpe_diff_{a}_vs_scalp']} (p = {p0} → {p1}).")


def _xpe_above(g):
    """Per-subject above-chance counts without post-error trials, and the results that depend on them."""
    if g.get("xpe_n_subjects", "0") == "0":
        return ""
    lost = "; ".join(f"{lab} {g[f'xpe_lost_{m}']}" for m, lab in PE_LABS if g[f"xpe_lost_{m}"] != "none")
    gained = "; ".join(f"{lab} {g[f'xpe_gained_{m}']}" for m, lab in PE_LABS if g[f"xpe_gained_{m}"] != "none")
    return (f" Without post-error trials (within-session test): scalp {g['xpe_n_above_chance_within_scalp']}, SEEG "
            f"{g['xpe_n_above_chance_within_seeg']}, combined {g['xpe_n_above_chance_within_combined']}"
            + (f"; above chance only with the post-error trials (marked † in the main table): {lost}" if lost else
               "; no per-subject result depends on the post-error trials")
            + (f"; above chance only without them: {gained}" if gained else "") + ".")


def _xpe_summary(g):
    means = "; ".join(f"{lab} {g[f'xpe_ref_mean_{m}']} → {g[f'xpe_mean_{m}']}" for m, lab in MODALITIES)
    return (f"- **Without post-error trials** (added after the full run: the main analysis rerun on {g['xpe_trials']} trials from "
            f"{g['xpe_n_subjects']} of {g['n_subjects_trained']} trained subjects, folds fixed): {_xpe_same(g)} Mean balanced accuracy, "
            f"main → without: {means}. The pre-specified analysis stays primary; its result without post-error trials is given next "
            "to each headline number above, and the section without post-error trials has the full comparison.")


def pooled_confusions(ps):
    tot = {k: np.zeros((3, 3), int) for k in ("scalp", "seeg", "combined", "translated")}
    for s in ps.subject[ps.status == "trained"]:
        o = json.loads((SUBJ_DIR / f"{s}.json").read_text())
        for k in ("scalp", "seeg", "combined"):
            tot[k] += np.array(o["results"][k]["confusion"])
        tot["translated"] += np.array(o["results"]["translator"]["evalB_confusion"])
    return tot


def make_figures(ps):
    tr = ps[ps.status == "trained"]
    if tr.empty:
        return
    from matplotlib.lines import Line2D
    labs = [s[4:] for s in tr.subject]
    x = np.arange(len(tr))

    def style(ax):
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        for s in ("left", "bottom"):
            ax.spines[s].set_color("#cccccc")
        ax.tick_params(colors=INK2, labelsize=8)
        ax.yaxis.grid(True, color="#eeeeee", lw=0.8)
        ax.set_axisbelow(True)

    # --- per-subject accuracies, one panel per model
    fig, axes = plt.subplots(1, 5, figsize=(17, 4.6), sharey=True)
    for ax, (mod, lab) in zip(axes, MODALITIES):
        v = _num(tr, BA_COL[mod])
        style(ax)
        ax.axhline(1 / 3, color=INK2, ls="--", lw=1, zorder=1)
        if mod in PERM_MODS:
            ax.scatter(x, _num(tr, f"null_{mod}_within"), marker="_", s=140, color=GREY, lw=2, zorder=2)
            sig = _num(tr, f"p_{mod}_within") < 0.05
            ax.scatter(x[sig], v[sig], s=48, color=BLUE, edgecolor="white", lw=1, zorder=3)
            ax.scatter(x[~sig], v[~sig], s=48, facecolor="white", edgecolor=BLUE, lw=1.6, zorder=3)
        else:
            if mod == "seeg_matched":
                ax.errorbar(x, v, yerr=_num(tr, "sd_seeg_matched"), fmt="none", ecolor=BLUE, elinewidth=1, zorder=2)
            ax.scatter(x, v, s=48, marker="D", color=BLUE, edgecolor="white", lw=1, zorder=3)
        ax.set_title(f"{lab}\nmean {np.nanmean(v):.3f}", fontsize=9, color=INK)
        ax.set_xticks(x, labs, fontsize=7)
        ax.set_xlabel("subject", fontsize=8, color=INK2)
    axes[0].set_ylabel("balanced accuracy, SetSize 4/6/8", color=INK2)
    hs = [Line2D([], [], ls="", marker="o", color=BLUE, mec="white", ms=7, label="within-session permutation p < 0.05"),
          Line2D([], [], ls="", marker="o", mfc="white", mec=BLUE, mew=1.6, ms=7, label="p ≥ 0.05"),
          Line2D([], [], ls="", marker="D", color=BLUE, mec="white", ms=6, label="no permutation test (matched: ± SD over 20 draws)"),
          Line2D([], [], ls="", marker="_", color=GREY, mew=2, ms=11, label="within-session null mean"),
          Line2D([], [], ls="--", color=INK2, label="chance (1/3)")]
    fig.legend(handles=hs, loc="lower center", ncol=5, frameon=False, fontsize=8, labelcolor=INK)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(RES / "fig_accuracy_per_subject.png", dpi=130)
    plt.close(fig)
    # --- SEEG vs scalp, per subject
    sc, se, sm = _num(tr, "ba_scalp"), _num(tr, "ba_seeg"), _num(tr, "ba_seeg_matched")
    lo = np.nanmin(np.r_[sc, se, sm, 1 / 3]) - 0.03
    hi = np.nanmax(np.r_[sc, se, sm]) + 0.03
    fig, ax = plt.subplots(figsize=(6, 5.6))
    style(ax)
    ax.xaxis.grid(True, color="#eeeeee", lw=0.8)
    ax.plot([lo, hi], [lo, hi], color=GREY, lw=1, zorder=1)
    ax.axhline(1 / 3, color=INK2, ls="--", lw=0.8)
    ax.axvline(1 / 3, color=INK2, ls="--", lw=0.8)
    for xi, a_, b_ in zip(sc, se, sm):
        ax.plot([xi, xi], [a_, b_], color="#dddddd", lw=1, zorder=1)
    ax.scatter(sc, se, s=52, color=BLUE, edgecolor="white", lw=1, zorder=3, label="SEEG, all bipolar channels")
    ax.scatter(sc, sm, s=44, marker="D", facecolor="white", edgecolor=ORANGE, lw=1.6, zorder=3,
               label="SEEG, matched to scalp channel count")
    for xi, yi, l in zip(sc, se, labs):  # put the label on the left if another point sits just to the right
        crowded = np.any((sc > xi) & (sc - xi < 0.015) & (np.abs(se - yi) < 0.012))
        ax.annotate(l, (xi, yi), xytext=(-13 if crowded else 4, 3), textcoords="offset points", fontsize=7, color=INK2)
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_xlabel("scalp EEG balanced accuracy", color=INK2)
    ax.set_ylabel("SEEG balanced accuracy", color=INK2)
    ax.text(0.03, 0.97, "above diagonal: SEEG better", transform=ax.transAxes, va="top", fontsize=8, color=INK2)
    ax.text(0.97, 0.03, "below: scalp better", transform=ax.transAxes, ha="right", fontsize=8, color=INK2)
    ax.legend(loc="lower right", bbox_to_anchor=(1, 0.06), frameon=False, fontsize=8, labelcolor=INK)
    ax.set_title("Per-subject SEEG vs scalp (dashed: chance)", fontsize=10, color=INK)
    fig.tight_layout()
    fig.savefig(RES / "fig_seeg_vs_scalp.png", dpi=130)
    plt.close(fig)
    # --- translator r by band
    fig, ax = plt.subplots(figsize=(8.5, 4.4))
    style(ax)
    for i, b in enumerate(BANDS):
        r, rb = _num(tr, f"r_{b}"), _num(tr, f"rshuf_{b}")
        for a_, b_ in zip(r, rb):
            ax.plot([i - 0.15, i + 0.15], [a_, b_], color="#dddddd", lw=0.8, zorder=1)
        ax.scatter(np.full(len(r), i - 0.15), r, s=30, color=BLUE, edgecolor="white", lw=0.8, zorder=3)
        ax.scatter(np.full(len(rb), i + 0.15), rb, s=30, color=GREY, edgecolor="white", lw=0.8, zorder=3)
        ax.hlines(np.nanmean(r), i - 0.32, i - 0.02, color=INK, lw=2, zorder=4)
        ax.hlines(np.nanmean(rb), i + 0.02, i + 0.32, color=INK2, lw=2, zorder=4)
    ax.axhline(0, color=INK2, lw=0.8)
    ax.set_xticks(range(len(BANDS)), [f"{b}\n{lo_}–{hi_} Hz" for b, (lo_, hi_) in BANDS.items()], fontsize=8)
    ax.set_ylabel("held-out r (per-subject median\nover SEEG channels)", color=INK2)
    hs = [Line2D([], [], ls="", marker="o", color=BLUE, mec="white", ms=7, label="translator, real scalp/SEEG pairs"),
          Line2D([], [], ls="", marker="o", color=GREY, mec="white", ms=7, label="baseline, pairs shuffled within session"),
          Line2D([], [], color=INK, lw=2, label="mean across subjects")]
    ax.legend(handles=hs, loc="upper right", frameon=False, fontsize=8, labelcolor=INK)
    ax.set_title("Model 2: how well scalp band power predicts held-out SEEG band power", fontsize=10, color=INK)
    fig.tight_layout()
    fig.savefig(RES / "fig_translator_r_by_band.png", dpi=130)
    plt.close(fig)
    # --- matched post-error check (added after the full run)
    if "pe_change_scalp" in tr.columns and (tr.pe_change_scalp != "").any():
        pc = tr[tr.pe_change_scalp != ""]
        xx = np.arange(len(pc))
        skf = pc.cv_scheme.str.startswith("Stratified").to_numpy()
        fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.8), sharey=True)
        for ax, (mod, lab) in zip(axes, PE_LABS):
            style(ax)
            ch, rc = _num(pc, f"pe_change_{mod}"), _num(pc, f"pe_rand_change_{mod}")
            sig = _num(pc, f"pe_p_{mod}") < 0.05
            ax.axhline(0, color=INK2, lw=0.8, zorder=1)
            for yl in (-RED_FLAG_POSTERR, RED_FLAG_POSTERR):
                ax.axhline(yl, color="#cccccc", ls="--", lw=0.8, zorder=1)
            ax.vlines(xx, _num(pc, f"pe_rand_lo_{mod}"), _num(pc, f"pe_rand_hi_{mod}"), color=GREY, lw=3.5, zorder=2)
            ax.scatter(xx, rc, marker="_", s=110, color=INK2, lw=1.5, zorder=3)
            redrawn = _num(pc, f"ba_noposterr_{mod}") - _num(pc, BA_COL[mod])
            ax.scatter(xx[skf], redrawn[skf], marker="D", s=40, facecolor="white", edgecolor=ORANGE, lw=1.6, zorder=4)
            ax.scatter(xx[sig], ch[sig], s=66, color=BLUE, edgecolor="white", lw=0.8, zorder=5)
            ax.scatter(xx[~sig], ch[~sig], s=50, facecolor="white", edgecolor=BLUE, lw=1.6, zorder=5)
            ax.set_title(f"{lab}\nmean change {np.mean(ch):.3f}; random removal {np.mean(rc):.3f}", fontsize=9, color=INK)
            ax.set_xticks(xx, [s_[4:] for s_ in pc.subject], fontsize=7)
            ax.set_xlabel("subject", fontsize=8, color=INK2)
        axes[0].set_ylabel("change in balanced accuracy\nvs the main analysis", color=INK2)
        hs = [Line2D([], [], ls="", marker="o", color=BLUE, mec="white", ms=8.5, label="post-error trials removed, folds fixed: p < 0.05"),
              Line2D([], [], ls="", marker="o", mfc="white", mec=BLUE, mew=1.6, ms=7, label="same, p ≥ 0.05"),
              Line2D([], [], color=GREY, lw=3.5, label="as many matched random trials removed: 95% range"),
              Line2D([], [], ls="", marker="_", color=INK2, mew=1.5, ms=10, label="random removal: mean"),
              Line2D([], [], ls="", marker="D", mfc="white", mec=ORANGE, mew=1.6, ms=6,
                     label="original rerun with folds redrawn (two-session subjects)"),
              Line2D([], [], ls="--", color="#cccccc", label="post-error red-flag line (±10 points)")]
        fig.legend(handles=hs, loc="lower center", ncol=3, frameon=False, fontsize=8, labelcolor=INK)
        fig.tight_layout(rect=(0, 0.11, 1, 1))
        fig.savefig(RES / "fig_posterr_check.png", dpi=130)
        plt.close(fig)
    # --- main analysis without post-error trials (added after the full run)
    if "xpe_ba_scalp" in tr.columns and (tr.xpe_ba_scalp != "").any():
        xp = tr[tr.xpe_ba_scalp != ""]
        fig, axes = plt.subplots(1, 5, figsize=(16, 4.9), sharey=True)
        for ax, (mod, lab) in zip(axes, MODALITIES):
            style(ax)
            a_, b_ = _num(xp, BA_COL[mod]), _num(xp, f"xpe_{BA_COL[mod]}")
            ax.axhline(1 / 3, color=INK2, ls="--", lw=1, zorder=1)
            perm = mod in PERM_MODS
            s0 = _num(xp, f"p_{mod}_within") < 0.05 if perm else None
            s1 = _num(xp, f"xpe_p_{mod}_within") < 0.05 if perm else None
            lab_y = []
            for i in range(len(xp)):
                changed = perm and s0[i] != s1[i]
                ax.plot([0, 1], [a_[i], b_[i]], color=ORANGE if changed else "#cfcfcf", lw=1.6 if changed else 1,
                        zorder=2 if changed else 1)
                if changed:
                    lab_y.append((b_[i], xp.subject.iloc[i][4:]))
            gap, prev = 0.011, -np.inf  # stack labels upwards so they never overlap
            for yv, txt in sorted(lab_y):
                prev = max(yv, prev + gap)
                ax.text(1.09, prev, txt, va="center", fontsize=7, color=INK2)
            for xpos, v, sg in ((0, a_, s0), (1, b_, s1)):
                if not perm:
                    ax.scatter(np.full(len(v), xpos), v, s=40, marker="D", color=BLUE, edgecolor="white", lw=0.8, zorder=3)
                else:
                    ax.scatter(np.full(int(sg.sum()), xpos), v[sg], s=46, color=BLUE, edgecolor="white", lw=0.8, zorder=3)
                    ax.scatter(np.full(int((~sg).sum()), xpos), v[~sg], s=46, facecolor="white", edgecolor=BLUE, lw=1.5, zorder=3)
            ax.set_xticks([0, 1], ["main", "without\npost-error"], fontsize=8)
            ax.set_xlim(-0.35, 1.45)
            ax.set_title(f"{lab}\nmean {np.nanmean(a_):.3f} → {np.nanmean(b_):.3f}", fontsize=9, color=INK)
        axes[0].set_ylabel("balanced accuracy, SetSize 4/6/8", color=INK2)
        hs = [Line2D([], [], ls="", marker="o", color=BLUE, mec="white", ms=7, label="within-session permutation p < 0.05"),
              Line2D([], [], ls="", marker="o", mfc="white", mec=BLUE, mew=1.5, ms=7, label="p ≥ 0.05"),
              Line2D([], [], ls="", marker="D", color=BLUE, mec="white", ms=6, label="no permutation test"),
              Line2D([], [], color=ORANGE, lw=1.6, label="above-chance call changes (subject labelled)"),
              Line2D([], [], color="#cfcfcf", lw=1, label="other subjects"),
              Line2D([], [], ls="--", color=INK2, label="chance (1/3)")]
        fig.legend(handles=hs, loc="lower center", ncol=6, frameon=False, fontsize=8, labelcolor=INK)
        fig.tight_layout(rect=(0, 0.07, 1, 1))
        fig.savefig(RES / "fig_accuracy_without_posterr.png", dpi=130)
        plt.close(fig)


def write_report(ps, gs, versions):
    g = dict(zip(gs.key, gs.value))
    n = g["n_subjects_trained"]
    pe_on = g.get("pe_n_subjects", "0") != "0"
    xpe_on = g.get("xpe_n_subjects", "0") != "0"
    L = ["# ds004752: memory-load decoding from scalp EEG vs SEEG, and a scalp→SEEG translator\n",
         f"Generated by `results/train.py --subjects ...` on {time.strftime('%Y-%m-%d %H:%M')}. Seed {SEED}. {versions}. "
         "Every number below is read back from `per_subject.csv` / `group_summary.csv` (checked in `AUDIT.md`).\n",
         "## Summary\n",
         f"- **Subjects:** {n} of {g['n_subjects_requested']} have results: {g['n_subjects_strict']} passed the pre-specified timing gate, "
         f"and {g['timing_relaxed_subjects']} passed only the relaxed gate added after the full run. Not trained: {g['subjects_not_trained']}. "
         f"Main analysis = correct trials only, classify SetSize 4/6/8 from 4–6 s band power, chance 0.333.",
         f"- **Does SEEG beat scalp?** {_verdict(g, 'seeg', 'SEEG')}. Mean balanced accuracy: scalp {g['mean_scalp']} ± {g['sd_scalp']}, "
         f"SEEG {g['mean_seeg']} ± {g['sd_seeg']}. SEEG − scalp = {g['diff_seeg_vs_scalp']} on average; SEEG was higher in "
         f"{g['higher_seeg_vs_scalp']} subjects (Wilcoxon p = {g['wilcoxon_p_seeg_vs_scalp'] or '—'})." + _xpe_clause(g, "seeg"),
         f"- **With channel counts matched:** {_verdict(g, 'seeg_matched', 'channel-matched SEEG')}. Matched SEEG "
         f"{g['mean_seeg_matched']} ± {g['sd_seeg_matched']}; minus scalp = {g['diff_seeg_matched_vs_scalp']}; higher in "
         f"{g['higher_seeg_matched_vs_scalp']} subjects (Wilcoxon p = {g['wilcoxon_p_seeg_matched_vs_scalp'] or '—'})."
         + _xpe_clause(g, "seeg_matched"),
         f"- **Scalp + SEEG together:** {g['mean_combined']} ± {g['sd_combined']}; minus scalp = {g['diff_combined_vs_scalp']}; higher in "
         f"{g['higher_combined_vs_scalp']} subjects (Wilcoxon p = {g['wilcoxon_p_combined_vs_scalp'] or '—'})."
         + _xpe_clause(g, "combined"),
         f"- **Above chance per subject** (permutation p < 0.05, uncorrected). Within-session shuffles (primary): scalp "
         f"{g['n_above_chance_within_scalp']}, SEEG {g['n_above_chance_within_seeg']}, combined {g['n_above_chance_within_combined']}. "
         f"Global shuffles (reference): scalp {g['n_above_chance_global_scalp']}, SEEG {g['n_above_chance_global_seeg']}, combined "
         f"{g['n_above_chance_global_combined']}." + _xpe_above(g),
         f"- **Does the translator help?** {_verdict(g, 'translated', 'translated SEEG')}. Translated SEEG {g['mean_translated']} ± "
         f"{g['sd_translated']} vs scalp {g['mean_scalp']}; translated − scalp = {g['diff_translated_vs_scalp']}; higher in "
         f"{g['higher_translated_vs_scalp']} subjects (Wilcoxon p = {g['wilcoxon_p_translated_vs_scalp'] or '—'})."
         f"{_xpe_clause(g, 'translated')} The translator's "
         f"held-out predictions correlate with real SEEG band power (mean of per-subject median r {g['mean_translator_r']} vs "
         f"{g['mean_translator_r_shuffled']} for the shuffled-pair baseline; above baseline in {g['translator_above_baseline']} subjects). "
         "A linear translator plus a linear classifier cannot add information beyond the scalp signal.",
         f"- **Pre-specified timing gate only ({g['n_subjects_strict']} subjects):** SEEG − scalp = {g['strict_diff_seeg_vs_scalp']} "
         f"(p = {g['strict_wilcoxon_p_seeg_vs_scalp'] or '—'}); matched SEEG − scalp = {g['strict_diff_seeg_matched_vs_scalp']} "
         f"(p = {g['strict_wilcoxon_p_seeg_matched_vs_scalp'] or '—'}); scalp+SEEG − scalp = {g['strict_diff_combined_vs_scalp']} "
         f"(p = {g['strict_wilcoxon_p_combined_vs_scalp'] or '—'}); translated − scalp = {g['strict_diff_translated_vs_scalp']} "
         f"(p = {g['strict_wilcoxon_p_translated_vs_scalp'] or '—'}). {_same_conclusions(g)}",
         f"- **Post-error leak check:** dropping trials that follow an error changed accuracy on average by {g['posterr_diff_scalp']} "
         f"(scalp), {g['posterr_diff_seeg']} (SEEG), {g['posterr_diff_combined']} (combined). Subjects changing by more than "
         f"10 points: scalp {g['posterr_big_scalp']}, SEEG {g['posterr_big_seeg']}, combined {g['posterr_big_combined']}." + _pe_summary(g),
         *([_xpe_summary(g)] if xpe_on else []),
         f"- **Read accuracies against the null, not just 0.333.** Mean within-session null: scalp {g['mean_null_within_scalp']}, "
         f"SEEG {g['mean_null_within_seeg']}, combined {g['mean_null_within_combined']}; global null: scalp "
         f"{g['mean_null_global_scalp']}, SEEG {g['mean_null_global_seeg']}, combined {g['mean_null_global_combined']}.",
         f"- **Red flags raised:** accuracy {g['red_flags_accuracy']}, null {g['red_flags_null']}, post-error "
         f"{g['red_flags_post-error']}, runtime {g['red_flags_runtime']} (details below). Timing gate: {g['timing_pass']} passed the pre-specified "
         f"gate, {g['timing_pass_relaxed']} only the relaxed one; failed: {g['timing_fail_subjects']}.\n"]
    # red flags
    L.append("## Red flags and stopped subjects\n")
    any_ = False
    for _, r in ps.iterrows():
        relaxed = "relaxed" in r.timing_verdict
        if r.red_flags or r.status != "trained" or relaxed:
            any_ = True
            fl = " ; ".join(_pe_note(r, f) for f in r.red_flags.split(" ; ")) if r.red_flags else ""
            txt = "; ".join(x for x in (fl, r.issues if (r.status != "trained" or relaxed) else "") if x)
            L.append(f"- **{r.subject}** ({r.status}, timing {r.timing_verdict or '—'}): {txt}")
    if not any_:
        L.append("None.")
    L.append("\nPolicy for this run: subjects with red flags are kept in the tables and the group summary and are listed here; nothing was "
             "re-tuned or rerun in response. Subjects that fail the timing gate are not trained; subjects passing only the relaxed gate are "
             "trained, flagged here, and left out of the pre-specified sensitivity analysis.\n")
    # per-subject tables
    L.append("## Per-subject results\n")
    L.append("**Main analysis** (correct trials, SetSize 4/6/8, balanced accuracy; p = within-session permutation test, 200 shuffles, "
             "smallest possible p = 1/201). ⚑ = only two sessions, so the outer CV mixes trials from both sessions."
             + (" † = above chance here, but not when the post-error trials are left out (see that section)." if xpe_on else "")
             + "\n")
    L.append(md_table("A", table_rows(ps, "A")))
    L.append("**Permutation nulls and translator** (the global-shuffle test ignores how each session's class mix differs; see caveats).\n")
    L.append(md_table("B", table_rows(ps, "B")))
    L.append("**Secondary analyses** (same pipeline, no permutation tests).\n")
    L.append(md_table("C", table_rows(ps, "C")))
    L.append("**Data used per subject.**\n")
    L.append(md_table("E", table_rows(ps, "E")))
    # group
    L.append("## Group summary\n")
    L.append(md_table("G1", group_table_rows(g, "G1")))
    L.append(md_table("G2", group_table_rows(g, "G2")))
    L.append("Wilcoxon signed-rank, two-sided, paired over subjects. Only the first two rows were pre-specified; the other two are extra.\n")
    L.append(f"**Sensitivity: pre-specified timing gate only** ({g['n_subjects_strict']} of {n} trained subjects; "
             f"{g['timing_relaxed_subjects']} left out).\n")
    L.append(md_table("G5", group_table_rows(g, "G5")))
    L.append(md_table("G4", group_table_rows(g, "G4")))
    L.append(f"Optional SEEG high gamma (70–150 Hz) only: mean {g['mean_highgamma']} (reported separately, never combined).\n")
    conf = pooled_confusions(ps)
    L.append("**Pooled confusion matrices** (sum over trained subjects; each cell lists how trials of that true SetSize were "
             "predicted, as predicted 4 / 6 / 8; per-subject matrices are in `subjects/sub-XX.json`):\n")
    L.append("| model | true 4 | true 6 | true 8 |\n|---|---|---|---|")
    for k, lab in (("scalp", "scalp EEG"), ("seeg", "SEEG"), ("combined", "scalp + SEEG"), ("translated", "translated SEEG")):
        L.append(f"| {lab} | " + " | ".join(" / ".join(str(v) for v in row) for row in conf[k]) + " |")
    L.append("")
    L.append("![accuracy per subject](fig_accuracy_per_subject.png)\n")
    L.append("![SEEG vs scalp](fig_seeg_vs_scalp.png)\n")
    if pe_on:
        L.append("## Post-error check with matched trial counts (added after the full run)\n")
        L.append(f"**Why.** A trial right after an error is almost always SetSize 4 ({g['leak_post_error_setsize4']}, vs "
                 f"{g['leak_post_correct_setsize4']} after a correct trial). If the state after an error shows up in 4–6 s band power, a "
                 "classifier could pick out SetSize 4 without decoding memory load. The first rerun simply dropped the post-error trials, "
                 "but that also leaves fewer trials, and for the two-session subjects it redraws the folds, so a change there can be "
                 "noise.\n")
        L.append(f"**How.** Each model is refitted without the post-error trials ({g['pe_total_removed']} trials over all subjects), with "
                 f"the outer folds held fixed. The change is compared with {g['pe_n_draws']} refits that each remove as many other trials "
                 "with the same SetSize from the same sessions. p = share of those random removals that lower accuracy at least as "
                 "much (one-sided: a leak predicts a larger drop); the pooled p does the same for the sum over subjects. Changes are "
                 "balanced accuracy minus the main analysis. Random removals partly drawn from another session because a session had "
                 f"too few trials: {g['pe_shortfall_subjects']}.\n")
        L.append(md_table("G6", group_table_rows(g, "G6")))
        L.append(_pe_verdict_text(g) + "\n")
        L.append(md_table("F", table_rows(ps, "F")))
        L.append("![post-error check](fig_posterr_check.png)\n")
        L.append("**Does the main classifier treat post-error trials differently?** From the main analysis's own out-of-fold predictions "
                 "(no refitting): how often SetSize-4 trials after an error are predicted as 4, against other SetSize-4 trials. Exact "
                 "one-sided test, stratified by subject and session. A leak predicts a higher share after errors. The SetSize 6/8 "
                 "columns are descriptive only (few post-error trials).\n")
        L.append(md_table("G7", group_table_rows(g, "G7")))
        L.append(_rc_verdict_text(g) + "\n")
    if xpe_on:
        L.append("## Main analysis without post-error trials (added after the full run)\n")
        L.append(f"The main analysis rerun on the correct trials that do not follow an error ({g['xpe_trials']} trials): the scalp, "
                 "SEEG, channel-matched SEEG and scalp + SEEG classifiers, both permutation nulls for the three tested models (200 "
                 "shuffles each), and the translator's decoding test (Eval B). Same features, C grid, seeds and matched-SEEG channel "
                 "draws as the main run; the high-gamma model, the translator correlations and the secondary analyses were not rerun. "
                 "The outer folds are the main folds with the post-error trials taken out, so nothing is redrawn and each subject's "
                 "numbers stay paired with the main ones. For leave-one-session-out subjects this is exactly what a fresh split gives "
                 "(the accuracies equal the secondary table's post-error column); the two-session subjects' redrawn-fold values are in "
                 f"the secondary table. The main analysis stays the primary result. Subjects: {g['xpe_n_subjects']} of {n} trained. "
                 "Each cell reads: main analysis on the same subjects → without post-error trials.\n")
        L.append(md_table("G8", group_table_rows(g, "G8")))
        L.append(md_table("G9", group_table_rows(g, "G9")))
        L.append(f"{_xpe_same(g)} Above-chance calls that change "
                 f"(within-session test): {_xpe_calls(g)}. Red flags in this rerun: {g['xpe_red_flags_list']}.\n")
        L.append(md_table("H", table_rows(ps, "H")))
        L.append("![accuracy without post-error trials](fig_accuracy_without_posterr.png)\n")
    L.append("## Translator (Model 2)\n")
    L.append(md_table("G3", group_table_rows(g, "G3")))
    L.append("![translator r by band](fig_translator_r_by_band.png)\n")
    L.append("Eval A: held-out Pearson r between predicted and real SEEG band power, per feature, computed inside each test fold, "
             "median per band per subject. Baseline: the same translator trained on scalp/SEEG pairs shuffled within session. Eval B: the "
             "fold's classifier trained on real SEEG predicts SetSize from the translated SEEG of the held-out fold (column 'translated' "
             "above). A linear translator followed by a linear classifier cannot add information beyond the scalp signal; any gain over "
             "scalp-only would reflect structure or regularization learned from SEEG.\n")
    # timing
    L.append("## Timing check (Step 2 gate)\n")
    L.append("Scalp O1/O2 (linked-ears reference, 1–30 Hz) and SEEG bipolar channels on temporal/occipital contacts. For each inferred "
             "event (1, 3, 6 s): per-trial baseline 200 ms before the event, peak |trial average| 50–450 ms after it, 1000 sign-flip "
             f"shuffles. Pre-specified gate: scalp p < 0.01 at all three events (passed: {g['timing_pass']}). Relaxed gate, added after the "
             f"full run on timing evidence only: at least two of the three events at p < 0.01 within scalp or within SEEG (passed only "
             f"this: {g['timing_relaxed_subjects']}). Failed both: {g['timing_fail_subjects']}. SEEG significant at one or "
             f"more events in {g['seeg_timing_any_sig']} trained subjects (not part of the gate).\n")
    L.append(md_table("D", table_rows(ps, "D")))
    # caveats
    L.append("## Methods, assumptions and caveats\n")
    L.append("\n".join([
        "- **Inferred, not in the files:** the trial layout (fixation 0–1 s, encoding 1–3 s, maintenance 3–6 s, probe at 6 s) and therefore "
        "the feature window (4–6 s, the last 2 s of maintenance). The timing check above is the evidence for it.",
        "- **Features:** per trial, 50 Hz notch and harmonics below Nyquist; scalp re-referenced to linked ears (A1+A2)/2 then A1/A2 "
        "dropped; SEEG = channels.tsv type SEEG only (ECoG excluded), bipolar between adjacent contacts on the same shaft; log10 Welch "
        "band power (1 s Hann segments, 50% overlap) in delta 1–4, theta 4–8, alpha 8–13, beta 13–30, low gamma 30–45 Hz.",
        "- **Model 1:** StandardScaler → multinomial L2 logistic regression with balanced class weights, C ∈ {0.001, 0.01, 0.1, 1, 10} "
        "tuned by inner CV on the training fold. The installed scikit-learn deprecates `C`, so it is passed as the exactly "
        "equivalent `alpha = 1/C`; values are reported as C.",
        f"- **Outer CV:** leave-one-session-out, except two-session subjects ({g['subjects_2_sessions']}) which use StratifiedKFold(5) "
        "over trials. There, train and test share sessions, so session-specific signal can help the classifier. Treat those "
        "subjects as optimistic.",
        "- **Two permutation nulls** (both 200 shuffles through the full nested pipeline). *Within-session* shuffles keep each session's "
        "SetSize mix; *global* shuffles don't. Sessions differ in their mix, so a classifier can partly predict a held-out session's "
        "majority class from session-level signal, which raises the within-session null above 0.333. The within-session test is the "
        "stricter one and is primary. The gap between the two nulls is roughly how much accuracy session composition alone can buy.",
        f"- **Post-error leak:** after an incorrect trial the next trial is SetSize 4 in {g['leak_post_error_setsize4']} cases (after a "
        f"correct trial: {g['leak_post_correct_setsize4']}). This is strong but not strictly forced, as the brief stated. "
        "Previous-trial information is never a feature. The rerun without post-error trials is in the secondary table"
        + ("; the matched post-error check has its own section" if pe_on else "")
        + ("; the main analysis rerun without post-error trials has its own section" if xpe_on else "") + ".",
        f"- **Channel-matched SEEG** draws as many bipolar SEEG channels as the subject has scalp channels after re-referencing "
        f"(20 random draws, mean reported). Where SEEG has no more channels than scalp ({g['subjects_matched_all_seeg']}), "
        "'matched' equals all SEEG.",
        "- **Per-subject p-values are uncorrected.** With 15 subjects the Wilcoxon tests have limited power, so a non-significant "
        "difference is not evidence of equality.",
        "- **Raw data untouched.** EDFs with an invalid header time were loaded from copies in `cache/fixed/` with only the 8-byte "
        "start-time field changed. `results/` and `cache/` sit inside the BIDS root: move them, or add them to `.bidsignore`, "
        "before running a BIDS validator.",
        "- **Run once as specified.** No window, band, channel, C or alpha was chosen after seeing test results. After the sub-01 pilot, "
        "the only analysis changes were adding the global-shuffle null and relaxing the timing gate (both approved by you; see below), "
        "plus cosmetic figure fixes" + (("; added afterwards at your request, without changing any main result: " + " and ".join(
            t for t, on in (("the matched post-error check", pe_on), ("a rerun of the main analysis without post-error trials", xpe_on))
            if on)) if (pe_on or xpe_on) else "") + ". sub-01 is re-run from its cache, and `AUDIT.md` checks that it reproduces "
        "the pilot.",
        "- **One bug fix during the full run.** The scalp/SEEG pairing assertion compared `Match` with pandas 3 string casting, so "
        "`n/a` on both sides counted as a mismatch, and sub-12 and sub-14 stopped before any training. The `n/a` values were only "
        "on the SetSize-0 placeholder rows, which Step 1 drops anyway. The comparison was made NA-aware and only sub-12 and sub-14 "
        "were rerun (`logs/run_12_14.log`; the first attempt is in `logs/run_all.log`). The other subjects passed the check "
        "unchanged, so their results don't depend on the fix.",
        "- **Placeholder rows and the post-error rerun:** the SetSize-0 placeholder rows (sub-12, sub-14) carry Correct = 0 in the "
        "events files. They are dropped as trials, but the trial right after one counts as 'post-error' in the rerun (file value "
        "taken literally).",
        "- **Timing gate (changed after the full run):** the pre-specified gate (scalp p < 0.01 at all three inferred events) was "
        "fixed in the pilot. After the full run, with your OK, a relaxed gate was added: at least two of the three events confirmed "
        "(p < 0.01) within scalp or within SEEG, because two time-locked responses fix the layout of a fixed-length trial. It was "
        f"decided from the timing checks alone, before the newly admitted subjects ({g['timing_relaxed_subjects']}) were trained; "
        f"{g['timing_fail_subjects']} still fail. Subjects that passed the pre-specified gate are unaffected, since nothing downstream "
        "of the gate changed. They were not retrained; `AUDIT.md` re-fits their main models from the cache to show the numbers "
        "reproduce. Group results under the pre-specified gate are in the sensitivity table.",
        *([f"- **Post-error check (added after the full run, at your request):** a diagnostic only. It re-uses the cached features, "
           "the main outer folds and the main pipeline, and changes no main result or red flag. The main predictions it uses are "
           "recomputed from the cache and must reproduce the main balanced accuracy exactly (asserted). For leave-one-session-out "
           "subjects the fixed-fold result must equal the original rerun (asserted); for the two-session subjects it differs because "
           f"the original rerun redrew the folds. Random removals use seed {PE_SEED} + subject number. Runtime "
           f"{g['pe_runtime_min']} min in total."] if pe_on else []),
        *([f"- **Main analysis without post-error trials (added after the full run, at your request):** a sensitivity analysis; "
           "the main analysis stays primary and is unchanged. The main folds are held fixed so the comparison is paired (see that "
           "section). The main run's red-flag rules were applied, except the post-error rule, which does not apply; flags: "
           f"{g['xpe_red_flags_list']}. Runtime {g['xpe_runtime_min']} min in total."] if xpe_on else []),
    ]))
    L.append("\n## Files\n")
    L.append("`per_subject.csv`, `group_summary.csv`, `subjects/sub-XX.json` (full per-subject output incl. C per fold, confusion "
             "matrices, permutation details), `fig_*.png`, `logs/` (run log, Step 1 trial log), `AUDIT.md` (final self-audit), "
             "`train.py`, `PILOT.md`" + (", `requirements.txt` (the package versions this run used)"
                                         if (RES / "requirements.txt").exists() else "") + (", `posterr_check/sub-XX.json` (post-error check: removal sets, refits, main-analysis "
             "predictions)" if pe_on else "") + (", `no_posterr/sub-XX.json` (main analysis without post-error trials)"
             if xpe_on else "") + (", `REVIEWER_NOTES.md` (hand-written notes, copied in below)"
             if (RES / "REVIEWER_NOTES.md").exists() else "") + ".")
    notes = RES / "REVIEWER_NOTES.md"  # hand-written; kept in its own file so a rebuild never drops it
    if notes.exists():
        L.append("\n## Reviewer notes\n")
        L.append(notes.read_text().strip() + "\n")
    return "\n".join(L) + "\n"


def step6(subs, versions):
    rows = []
    for sub in subs:
        p = SUBJ_DIR / f"sub-{sub}.json"
        o = json.loads(p.read_text()) if p.exists() else {"subject": f"sub-{sub}", "stopped": "no output (not run)"}
        pj = PE_DIR / f"sub-{sub}.json"
        if "results" in o and pj.exists():
            o["posterr_check"] = json.loads(pj.read_text())
        xj = XPE_DIR / f"sub-{sub}.json"
        if "results" in o and xj.exists():
            o["no_posterr"] = json.loads(xj.read_text())
        rows.append(subject_row(o))
    pd.DataFrame(rows).to_csv(RES / "per_subject.csv", index=False)
    ps = pd.read_csv(RES / "per_subject.csv", dtype=str, keep_default_na=False)  # everything downstream reads the file back
    group_stats(ps, subs).to_csv(RES / "group_summary.csv", index=False)
    gs = pd.read_csv(RES / "group_summary.csv", dtype=str, keep_default_na=False)
    make_figures(ps)
    (RES / "REPORT.md").write_text(write_report(ps, gs, versions))
    log(f"Step 6: wrote per_subject.csv ({len(ps)} rows), group_summary.csv, fig_accuracy_per_subject.png, fig_seeg_vs_scalp.png, "
        "fig_translator_r_by_band.png, fig_posterr_check.png and fig_accuracy_without_posterr.png (if those ran), REPORT.md")


# ============================================================================= final self-audit
DEC_RE = re.compile(r"(?<![\w.])\d+(?:\.\d+)+")


def _decimals(text):
    return [t for t in DEC_RE.findall(text) if t.count(".") == 1]


def audit(subs):
    A, fails, susp = [], [], []
    P = A.append
    ps = pd.read_csv(RES / "per_subject.csv", dtype=str, keep_default_na=False)
    gs = pd.read_csv(RES / "group_summary.csv", dtype=str, keep_default_na=False)
    g = dict(zip(gs.key, gs.value))
    rep = (RES / "REPORT.md").read_text()
    s1p = RES / "logs" / "step1_trials.csv"
    s1 = pd.read_csv(s1p, dtype=str, keep_default_na=False) if s1p.exists() else pd.DataFrame()
    P(f"# Final self-audit\n\nRun {time.strftime('%Y-%m-%d %H:%M')} by `train.py --audit`, re-opening the files on disk.\n")
    # ---- a) trial counts
    P("## a) per_subject.csv trial counts vs the Step 1 log, plus an independent recount from events.tsv\n")
    P("| subject | per_subject.csv (paired/art/SS0/valid/main/4/6/8) | Step 1 log | recount from events.tsv | match |\n|---|---|---|---|---|")
    cols = ["trials_paired", "artifact_flagged", "setsize0", "trials_valid", "trials_main", "main_n4", "main_n6", "main_n8"]
    lcols = ["all_paired", "artifact_flagged", "setsize0", "valid", "main_correct_only", "main_n4", "main_n6", "main_n8"]
    for _, r in ps.iterrows():
        sub = r.subject[4:]
        a = "/".join(r[c] for c in cols)
        lr = s1[s1.subject == r.subject] if len(s1) else s1
        b = "/".join(lr.iloc[0][c] for c in lcols) if len(lr) else "missing"
        jp = SUBJ_DIR / f"{r.subject}.json"
        sess = (json.loads(jp.read_text()).get("info") or {}).get("sessions") if jp.exists() else None
        sess = sess or sorted(p.name[4:] for p in (ROOT / r.subject).glob("ses-*"))
        cnt = np.zeros(8, int)
        for ses in sess:
            base = ROOT / r.subject / f"ses-{ses}"
            stem = f"{r.subject}_ses-{ses}_task-verbalWM_run-01"
            e = pd.read_csv(base / "eeg" / f"{stem}_events.tsv", sep="\t")
            i = pd.read_csv(base / "ieeg" / f"{stem}_events.tsv", sep="\t")
            m = e.merge(i[["nTrial"]], on="nTrial")
            ok = (m.Artifact == 0) & m.SetSize.isin([4, 6, 8])
            mm = m[ok & (m.Correct == 1)]
            cnt += [len(m), int((m.Artifact == 1).sum()), int((~m.SetSize.isin([4, 6, 8])).sum()), int(ok.sum()), len(mm),
                    int((mm.SetSize == 4).sum()), int((mm.SetSize == 6).sum()), int((mm.SetSize == 8).sum())]
        c = "/".join(str(v) for v in cnt)
        okk = a == b == c
        if not okk:
            fails.append(f"a) {r.subject}: trial counts differ (csv {a}, log {b}, recount {c})")
        P(f"| {r.subject} | {a} | {b} | {c} | {'OK' if okk else 'MISMATCH'} |")
    # ---- b) fold overlap
    P("\n## b) Outer-fold overlap (from the run, and recomputed independently from the cache)\n")
    P("| subject | scheme | fold sizes test (train) from run | overlap in run | recomputed sizes | recomputed overlap | every trial tested once |\n"
      "|---|---|---|---|---|---|---|")
    for _, r in ps.iterrows():
        if r.status != "trained":
            P(f"| {r.subject} | — | not trained | | | | |")
            continue
        o = json.loads((SUBJ_DIR / f"{r.subject}.json").read_text())
        fs = o["fold_sizes"]
        _, meta, _ = load_cache(r.subject[4:])
        mk = ((meta.Artifact == 0) & meta.SetSize.isin([4, 6, 8]) & (meta.Correct == 1)).to_numpy()
        ids = (meta.session + "_" + meta.nTrial.astype(str)).to_numpy()[mk]
        yy = meta.SetSize.to_numpy()[mk]
        gg = meta.session.to_numpy()[mk]
        if o["cv_scheme"] == "LOSO":
            spl = [(np.where(gg != s)[0], np.where(gg == s)[0]) for s in np.unique(gg)]
        else:
            spl = list(StratifiedKFold(5, shuffle=True, random_state=SEED).split(np.zeros(len(yy)), yy))
        ov = [len(set(ids[a_]) & set(ids[b_])) for a_, b_ in spl]
        tested = np.concatenate([b_ for _, b_ in spl])
        once = len(tested) == len(ids) == len(set(tested))
        run_sz = ", ".join(f"{f['test']} ({f['train']})" for f in fs)
        re_sz = ", ".join(f"{len(b_)} ({len(a_)})" for a_, b_ in spl)
        run_ov = sum(f["overlap"] for f in fs)
        if run_ov or any(ov) or not once or run_sz != re_sz:
            fails.append(f"b) {r.subject}: fold problem (run overlap {run_ov}, recomputed {ov}, sizes {run_sz} vs {re_sz}, once={once})")
        P(f"| {r.subject} | {o['cv_scheme']} | {run_sz} | {run_ov} | {re_sz} | {sum(ov)} | {'yes' if once else 'NO'} |")
    # ---- c) nulls
    P("\n## c) Permutation null means (chance = 1/3; red-flag line = 5 points)\n")
    P("| subject | within: scalp / SEEG / comb. | global: scalp / SEEG / comb. | flag |\n|---|---|---|---|")
    for _, r in ps[ps.status == "trained"].iterrows():
        w = [float(r[f"null_{m}_within"]) for m in PERM_MODS]
        gl = [float(r[f"null_{m}_global"]) for m in PERM_MODS]
        fl = []
        if max(abs(v - 1 / 3) for v in gl) > RED_FLAG_NULL:
            fl.append("GLOBAL null off chance")
            fails.append(f"c) {r.subject}: global null mean off chance by > 5 points {gl}")
        if max(abs(v - 1 / 3) for v in w) > RED_FLAG_NULL:
            fl.append("within-session null > 5 points (session class mix)")
            susp.append(f"c) {r.subject}: within-session null mean > 5 points from chance {w} (expected direction; see report caveats)")
        P(f"| {r.subject} | {' / '.join(r[f'null_{m}_within'] for m in PERM_MODS)} | "
          f"{' / '.join(r[f'null_{m}_global'] for m in PERM_MODS)} | {', '.join(fl) or 'ok'} |")
    P(f"\nMean over subjects, within-session: scalp {g['mean_null_within_scalp']}, SEEG {g['mean_null_within_seeg']}, combined "
      f"{g['mean_null_within_combined']}; global: scalp {g['mean_null_global_scalp']}, SEEG {g['mean_null_global_seeg']}, combined "
      f"{g['mean_null_global_combined']}.")
    # ---- d) timing
    P("\n## d) Timing check per subject\n")
    P("| subject | verdict | scalp p 1/3/6 s | SEEG p 1/3/6 s | figure exists |\n|---|---|---|---|---|")
    for _, r in ps.iterrows():
        ex = (RES / f"fig_timing_check_{r.subject}.png").exists()
        if not r.timing_verdict.startswith("PASS"):
            fails.append(f"d) {r.subject}: timing check {r.timing_verdict or 'missing'}")
        elif r.timing_verdict != "PASS":
            susp.append(f"d) {r.subject}: passed only the relaxed timing gate (added after the full run)")
        if not ex:
            fails.append(f"d) {r.subject}: timing figure missing")
        P(f"| {r.subject} | {r.timing_verdict or '—'} | {r.timing_scalp_p_1s} / {r.timing_scalp_p_3s} / {r.timing_scalp_p_6s} | "
          f"{r.timing_seeg_p_1s} / {r.timing_seeg_p_3s} / {r.timing_seeg_p_6s} | {ex} |")
    # ---- e) report vs csv
    P("\n## e) REPORT.md vs per_subject.csv / group_summary.csv\n")
    lines = rep.splitlines()
    n_cells = 0
    pe_on = g.get("pe_n_subjects", "0") != "0"
    xpe_on = g.get("xpe_n_subjects", "0") != "0"
    for key in TABLE_HEADERS:
        if (key in PE_TABLES and not pe_on) or (key in XPE_TABLES and not xpe_on):
            continue
        exp = table_rows(ps, key) if len(key) == 1 else group_table_rows(g, key)
        try:
            k = lines.index(f"<!-- table:{key} -->")
        except ValueError:
            fails.append(f"e) table {key} missing from REPORT.md")
            continue
        got = []
        for ln in lines[k + 3:]:
            if not ln.startswith("|"):
                break
            got.append([c.strip() for c in ln.strip().strip("|").split("|")])
        n_cells += sum(len(x) for x in got)
        if got != exp:
            bad = [(i, a_, b_) for i, (a_, b_) in enumerate(zip(got, exp)) if a_ != b_]
            fails.append(f"e) table {key}: {len(bad)} row(s) differ from CSV, first {bad[:1]}; rows {len(got)} vs {len(exp)}")
        P(f"- table {key}: {len(got)} rows compared cell by cell with the CSVs: {'match' if got == exp else 'MISMATCH'}")
    allowed = set(WHITELIST)
    for df in (ps, gs[["key", "value"]]):  # data values only (not the free-text description column)
        for v in df.astype(str).to_numpy().ravel():
            allowed.update(_decimals(v))
    toks = _decimals(rep)
    bad = sorted({t for t in toks if t not in allowed})
    P(f"- all {len(toks)} decimal numbers in REPORT.md (prose and tables; version strings excluded) looked up in the CSVs "
      f"(whitelisted constants: {sorted(WHITELIST)}): {len(bad)} not found {bad if bad else ''}")
    for t in bad:
        fails.append(f"e) number {t} in REPORT.md not found in per_subject.csv/group_summary.csv")
    # group statistics recomputed from per_subject.csv with independent code
    tr = ps[ps.status == "trained"]
    chk = []
    for mod, col in BA_COL.items():
        v = tr[col].astype(float)
        chk += [(f"mean_{mod}", f"{v.mean():.3f}"), (f"sd_{mod}", f"{v.std(ddof=1):.3f}" if len(v) > 1 else "")]
    for a in ("seeg", "seeg_matched", "combined", "translated"):
        x, y = tr[BA_COL[a]].astype(float).to_numpy(), tr["ba_scalp"].astype(float).to_numpy()
        if len(x) >= 2 and np.any(x != y):
            chk.append((f"wilcoxon_p_{a}_vs_scalp", f"{stats.wilcoxon(x - y).pvalue:.4f}"))
        chk.append((f"higher_{a}_vs_scalp", f"{int((x > y).sum())}/{len(x)}"))
    st = tr[tr.timing_verdict == "PASS"]
    for a in ("seeg", "seeg_matched", "combined", "translated"):
        x, y = st[BA_COL[a]].astype(float).to_numpy(), st["ba_scalp"].astype(float).to_numpy()
        if len(x) >= 2 and np.any(x != y):
            chk.append((f"strict_wilcoxon_p_{a}_vs_scalp", f"{stats.wilcoxon(x - y).pvalue:.4f}"))
        chk.append((f"strict_higher_{a}_vs_scalp", f"{int((x > y).sum())}/{len(x)}"))
    if pe_on:
        pcx = tr[tr.pe_n_removed != ""]
        for mod in PERM_MODS:
            ch, rc = pcx[f"pe_change_{mod}"].astype(float), pcx[f"pe_rand_change_{mod}"].astype(float)
            chk += [(f"pe_mean_change_{mod}", f"{ch.mean():.3f}"), (f"pe_mean_rand_change_{mod}", f"{rc.mean():.3f}"),
                    (f"pe_mean_excess_{mod}", f"{(ch - rc).mean():.3f}"),
                    (f"pe_n_sig_{mod}", f"{int((pcx[f'pe_p_{mod}'].astype(float) < 0.05).sum())}/{len(pcx)}"),
                    (f"pe_n_below_{mod}", f"{int((ch < pcx[f'pe_rand_lo_{mod}'].astype(float)).sum())}/{len(pcx)}"),
                    (f"rc_hits_pe4_{mod}", f"{pcx[f'rc_hits_pe4_{mod}'].astype(int).sum()}/{pcx.rc_n_pe4.astype(int).sum()}"),
                    (f"rc_hits_np4_{mod}", f"{pcx[f'rc_hits_np4_{mod}'].astype(int).sum()}/{pcx.rc_n_np4.astype(int).sum()}")]
        for a in ("seeg", "combined"):
            chk.append((f"pe_shift_{a}_vs_scalp",
                        f"{(pcx[f'pe_change_{a}'].astype(float) - pcx['pe_change_scalp'].astype(float)).mean():.3f}"))
    if xpe_on:
        xpx = tr[tr.xpe_ba_scalp != ""]
        for mod, col in BA_COL.items():
            v = xpx[f"xpe_{col}"].astype(float)
            chk += [(f"xpe_mean_{mod}", f"{v.mean():.3f}"), (f"xpe_sd_{mod}", f"{v.std(ddof=1):.3f}" if len(v) > 1 else "")]
        for a in ("seeg", "seeg_matched", "combined", "translated"):
            x, y = xpx[f"xpe_{BA_COL[a]}"].astype(float).to_numpy(), xpx["xpe_ba_scalp"].astype(float).to_numpy()
            if len(x) >= 2 and np.any(x != y):
                chk.append((f"xpe_wilcoxon_p_{a}_vs_scalp", f"{stats.wilcoxon(x - y).pvalue:.4f}"))
            chk.append((f"xpe_higher_{a}_vs_scalp", f"{int((x > y).sum())}/{len(x)}"))
        for mod in PERM_MODS:
            for kind in ("within", "global"):
                chk.append((f"xpe_n_above_chance_{kind}_{mod}",
                            f"{int((xpx[f'xpe_p_{mod}_{kind}'].astype(float) < 0.05).sum())}/{len(xpx)}"))
                chk.append((f"xpe_ref_n_above_chance_{kind}_{mod}",
                            f"{int((xpx[f'p_{mod}_{kind}'].astype(float) < 0.05).sum())}/{len(xpx)}"))
        for mod, col in BA_COL.items():
            v = xpx[col].astype(float)
            chk += [(f"xpe_ref_mean_{mod}", f"{v.mean():.3f}"), (f"xpe_ref_sd_{mod}", f"{v.std(ddof=1):.3f}" if len(v) > 1 else "")]
        for a in ("seeg", "seeg_matched", "combined", "translated"):
            x, y = xpx[BA_COL[a]].astype(float).to_numpy(), xpx["ba_scalp"].astype(float).to_numpy()
            if len(x) >= 2 and np.any(x != y):
                chk.append((f"xpe_ref_wilcoxon_p_{a}_vs_scalp", f"{stats.wilcoxon(x - y).pvalue:.4f}"))
            chk.append((f"xpe_ref_higher_{a}_vs_scalp", f"{int((x > y).sum())}/{len(x)}"))
    badg = [(k, g.get(k), v) for k, v in chk if g.get(k) != v]
    P(f"- {len(chk)} group statistics recomputed from per_subject.csv: {len(badg)} differ {badg if badg else ''}")
    for k, a_, b_ in badg:
        fails.append(f"e) group stat {k}: group_summary.csv {a_} vs recomputed {b_}")
    # ---- extra: pilot reproducibility
    P("\n## Extra checks\n")
    pj = RES / "pilot_sub-01.json"
    if pj.exists() and (SUBJ_DIR / "sub-01.json").exists():
        po = json.loads(pj.read_text())["results"]
        fo = json.loads((SUBJ_DIR / "sub-01.json").read_text())["results"]
        pairs = [(k, po[k]["ba"], fo[k]["ba"]) for k in ("scalp", "seeg", "seeg_matched", "combined")]
        pairs += [("translated", po["translator"]["evalB_translated_ba"], fo["translator"]["evalB_translated_ba"])]
        pairs += [(f"{k} within null", po[k]["perm"]["null_mean"], fo[k]["perm"]["null_mean"]) for k in PERM_MODS]
        diff = [p_ for p_ in pairs if abs(p_[1] - p_[2]) > 1e-12]
        P(f"- sub-01 full run vs pilot (same cache, same seeds): {len(pairs) - len(diff)}/{len(pairs)} numbers identical "
          f"{diff if diff else ''}")
        if diff:
            fails.append(f"sub-01 does not reproduce the pilot: {diff}")
    t0 = time.time()  # re-fit every trained subject's main models from the cache with the current code
    refit_bad, n_refit = [], 0
    for _, r in ps[ps.status == "trained"].iterrows():
        z, meta, info = load_cache(r.subject[4:])
        _, mk, _ = select_trials(meta)
        ix = np.where(mk)[0]
        yy = meta.SetSize.to_numpy().astype(int)[ix]
        gg = meta.session.to_numpy()[ix]
        ids = (meta.session + "_" + meta.nTrial.astype(str)).to_numpy()[ix]
        sch, spl = outer_splits(yy, gg, ids, len(info["sessions"]))
        Xs = z["P_scalp"].reshape(len(meta), -1)[ix]
        Xe = z["P_seeg"].reshape(len(meta), -1)[ix]
        got = Parallel(n_jobs=-1)(delayed(_ba_nested)(X, yy, gg, spl, sch) for X in (Xs, Xe, np.hstack([Xs, Xe])))
        got = [f"{v:.3f}" for v in got]
        exp = [r.ba_scalp, r.ba_seeg, r.ba_combined]
        n_refit += 1
        if got != exp:
            refit_bad.append((r.subject, exp, got))
    P(f"- main models (scalp / SEEG / scalp+SEEG) re-fitted from the cache with the current train.py: {n_refit - len(refit_bad)}"
      f"/{n_refit} trained subjects reproduce per_subject.csv exactly {refit_bad if refit_bad else ''} [{time.time() - t0:.0f} s]")
    for b in refit_bad:
        fails.append(f"re-fit does not reproduce {b[0]}: csv {b[1]} vs re-fit {b[2]}")
    if pe_on:  # matched post-error check: stored inputs, removal sets, summaries, pooled tests, reproducibility
        t0 = time.time()
        pc = tr[tr.pe_n_removed != ""]
        js = {s_: json.loads((PE_DIR / f"{s_}.json").read_text()) for s_ in pc.subject}

        def fmt(v, d=3):
            s_ = f"{v:.{d}f}"
            return s_[1:] if s_.startswith("-") and float(s_) == 0 else s_

        bad_pe, n_draws_ok, n_draws, jobs = [], 0, 0, []
        for _, r in pc.iterrows():
            o_ = js[r.subject]
            z, meta, info = load_cache(r.subject[4:])
            mk = ((meta.Artifact == 0) & meta.SetSize.isin([4, 6, 8]) & (meta.Correct == 1)).to_numpy()
            ids = (meta.session + "_" + meta.nTrial.astype(str)).to_numpy()[mk]
            yy = meta.SetSize.to_numpy().astype(int)[mk]
            gg = meta.session.to_numpy()[mk]
            pe_ = (meta.prev_trial_correct == 0).to_numpy()[mk]
            pidx = np.array(o_["posterr_index"], int)
            if (list(ids) != o_["ids"] or yy.tolist() != o_["y"] or pe_.astype(int).tolist() != o_["pe"]
                    or not np.array_equal(pidx, np.where(pe_)[0])):
                bad_pe.append(f"{r.subject}: stored trials / SetSize / post-error flags differ from the cache")
            for d in o_["draws"]:
                d = np.array(d, int)
                n_draws += 1
                n_draws_ok += bool(len(d) == len(pidx) == len(set(d.tolist())) and not pe_[d].any()
                                   and all((yy[d] == c).sum() == (yy[pidx] == c).sum() for c in (4, 6, 8))
                                   and sum(abs(int((gg[d] == s_).sum()) - int((gg[pidx] == s_).sum())) for s_ in set(gg.tolist()))
                                   <= 2 * o_["shortfall_other_sessions"])
            for mod in PERM_MODS:
                mm = o_["models"][mod]
                nul, b, ob = list(mm["null"]), mm["ba_main"], mm["ba_posterr_fixed"]
                lo_, hi_ = np.quantile(nul, [0.025, 0.975])
                expv = {f"pe_fixed_{mod}": fmt(ob), f"pe_change_{mod}": fmt(float(f"{ob:.3f}") - float(f"{b:.3f}")),
                        f"pe_rand_change_{mod}": fmt(sum(nul) / len(nul) - b), f"pe_rand_lo_{mod}": fmt(lo_ - b),
                        f"pe_rand_hi_{mod}": fmt(hi_ - b), f"pe_p_{mod}": fmt((1 + sum(v <= ob for v in nul)) / (1 + len(nul)), 4),
                        BA_COL[mod]: fmt(balanced_accuracy_score(yy, np.array(mm["pred"])))}
                for k_, v_ in expv.items():
                    if r[k_] != v_:
                        bad_pe.append(f"{r.subject} {k_}: csv {r[k_]} vs recomputed {v_}")
            sch, spl = outer_splits(yy, gg, ids, len(info["sessions"]))
            Xs = z["P_scalp"].reshape(len(meta), -1)[mk]
            Xe = z["P_seeg"].reshape(len(meta), -1)[mk]
            for mod, X in (("scalp", Xs), ("seeg", Xe), ("combined", np.hstack([Xs, Xe]))):
                jobs.append((r.subject, mod, X, yy, gg, spl, sch, pidx))
        got = Parallel(n_jobs=-1)(delayed(_ba_removed)(X, yy, gg, spl, sch, d) for _, _, X, yy, gg, spl, sch, d in jobs)
        pcs = pc.set_index("subject")
        for (s_, mod, *_), v in zip(jobs, got):
            if fmt(v) != pcs.loc[s_, f"pe_fixed_{mod}"]:
                bad_pe.append(f"{s_} {mod}: re-fit {fmt(v)} vs csv {pcs.loc[s_, f'pe_fixed_{mod}']}")
        loso = pc[pc.cv_scheme == "LOSO"]
        n_same = sum(all(rr[f"pe_fixed_{m}"] == rr[f"ba_noposterr_{m}"] for m in PERM_MODS) for _, rr in loso.iterrows())
        if n_same != len(loso):
            bad_pe.append(f"{len(loso) - n_same} LOSO subjects whose fixed-fold result differs from the original rerun")
        for mod in PERM_MODS:  # pooled p, recomputed with plain loops
            ob, nul = 0.0, [0.0] * int(g["pe_n_draws"])
            for s_ in pc.subject:
                ob += js[s_]["models"][mod]["ba_posterr_fixed"]
                for i_, v in enumerate(js[s_]["models"][mod]["null"]):
                    nul[i_] += v
            pp = fmt((1 + sum(v <= ob for v in nul)) / (1 + len(nul)), 4)
            if pp != g[f"pe_pooled_p_{mod}"]:
                bad_pe.append(f"pooled p {mod}: group_summary {g[f'pe_pooled_p_{mod}']} vs recomputed {pp}")
        rng = np.random.default_rng(SEED)  # exact recall-test p cross-checked by shuffles within subject x session
        n_mc, mc = 20000, {}
        for mod in PERM_MODS:
            t_obs, sims = 0, np.zeros(n_mc)
            for s_ in pc.subject:
                o_ = js[s_]
                yv, gv, pv = np.array(o_["y"]), np.array(o_["session"]), np.array(o_["pe"], bool)
                hv = np.array(o_["models"][mod]["pred"]) == 4
                for ses in sorted(set(gv.tolist())):
                    w = np.where((gv == ses) & (yv == 4))[0]
                    k_ = int(pv[w].sum())
                    t_obs += int((hv[w] & pv[w]).sum())
                    if k_:
                        sims += hv[w][rng.random((n_mc, len(w))).argsort(1)[:, :k_]].sum(1)
            p_mc = float((1 + (sims >= t_obs).sum()) / (1 + n_mc))
            p_ex = float(g[f"rc_p_{mod}"])
            tol = max(0.005, 4 * np.sqrt(max(p_ex * (1 - p_ex), 1e-9) / n_mc))
            mc[mod] = f"exact {g[f'rc_p_{mod}']} vs shuffles {p_mc:.4f}"
            if abs(p_mc - p_ex) > tol:
                bad_pe.append(f"recall test {mod}: exact p {p_ex} vs shuffle p {p_mc:.4f} (tolerance {tol:.4f})")
            if g[f"rc_hits_pe4_{mod}"].split("/")[0] != str(t_obs):
                bad_pe.append(f"recall test {mod}: post-error hits {t_obs} vs group_summary {g[f'rc_hits_pe4_{mod}']}")
        P(f"- matched post-error check ({len(pc)} subjects): stored trial lists and post-error flags checked against the cache; "
          f"{n_draws_ok}/{n_draws} random removals have the same size as the post-error set, no post-error trial, the same SetSize "
          f"mix and the same per-session counts (apart from the logged shortfall: {g['pe_shortfall_subjects']}); null summaries, "
          f"p-values, pooled p and main-prediction accuracies recomputed from the stored values; post-error-removed models re-fitted "
          f"from the cache with the folds fixed; LOSO subjects equal the original rerun ({n_same}/{len(loso)}); recall test "
          f"{'; '.join(f'{k} {v}' for k, v in mc.items())} ({n_mc} within-session shuffles): {len(bad_pe)} problems "
          f"{bad_pe[:3] if bad_pe else ''} [{time.time() - t0:.0f} s]")
        fails += [f"post-error check: {b_}" for b_ in bad_pe]
        if n_draws_ok != n_draws:
            fails.append(f"post-error check: {n_draws - n_draws_ok} random removals not matched")
    if xpe_on:  # rerun without post-error trials: nulls, consistency with the post-error check, reproducibility
        t0 = time.time()
        xpx = tr[tr.xpe_ba_scalp != ""]
        bad_x, jobs = [], []
        for _, r in xpx.iterrows():
            for m in PERM_MODS:
                if abs(float(r[f"xpe_null_{m}_global"]) - 1 / 3) > RED_FLAG_NULL:
                    fails.append(f"rerun without post-error trials {r.subject} {m}: global null mean {r[f'xpe_null_{m}_global']} off chance")
                if abs(float(r[f"xpe_null_{m}_within"]) - 1 / 3) > RED_FLAG_NULL:
                    susp.append(f"rerun without post-error trials {r.subject} {m}: within-session null {r[f'xpe_null_{m}_within']} "
                                "> 5 points from chance")
                if r.get(f"pe_fixed_{m}", "") not in ("", r[f"xpe_ba_{m}"]):
                    bad_x.append(f"{r.subject} {m}: {r[f'xpe_ba_{m}']} vs post-error check {r[f'pe_fixed_{m}']}")
                if r.cv_scheme == "LOSO" and r[f"xpe_ba_{m}"] != r[f"ba_noposterr_{m}"]:
                    bad_x.append(f"{r.subject} {m}: {r[f'xpe_ba_{m}']} vs secondary rerun {r[f'ba_noposterr_{m}']}")
            z, meta, info = load_cache(r.subject[4:])
            mk = ((meta.Artifact == 0) & meta.SetSize.isin([4, 6, 8]) & (meta.Correct == 1)).to_numpy()
            ids = (meta.session + "_" + meta.nTrial.astype(str)).to_numpy()[mk]
            yy = meta.SetSize.to_numpy().astype(int)[mk]
            gg = meta.session.to_numpy()[mk]
            drop = np.where((meta.prev_trial_correct == 0).to_numpy()[mk])[0]
            if len(yy) - len(drop) != int(r.xpe_n):
                bad_x.append(f"{r.subject}: {len(yy) - len(drop)} trials without post-error trials vs csv {r.xpe_n}")
            sch, spl = outer_splits(yy, gg, ids, len(info["sessions"]))
            Xs = z["P_scalp"].reshape(len(meta), -1)[mk]
            Xe = z["P_seeg"].reshape(len(meta), -1)[mk]
            for m, X in (("scalp", Xs), ("seeg", Xe), ("combined", np.hstack([Xs, Xe]))):
                jobs.append((r.subject, m, X, yy, gg, spl, sch, drop))
        got = Parallel(n_jobs=-1)(delayed(_ba_removed)(X, yy, gg, spl, sch, d) for _, _, X, yy, gg, spl, sch, d in jobs)
        xs_ = xpx.set_index("subject")
        for (s_, m, *_), v in zip(jobs, got):
            if f"{v:.3f}" != xs_.loc[s_, f"xpe_ba_{m}"]:
                bad_x.append(f"{s_} {m}: re-fit {v:.3f} vs csv {xs_.loc[s_, f'xpe_ba_{m}']}")
        P(f"- rerun without post-error trials ({len(xpx)} subjects): trial counts recounted from the cache; scalp / SEEG / "
          "scalp+SEEG re-fitted from the cache with the main folds minus the post-error trials; equal to the post-error check's "
          "fixed-fold results and, for leave-one-session-out subjects, to the secondary rerun; null means checked: "
          f"{len(bad_x)} problems {bad_x[:3] if bad_x else ''} [{time.time() - t0:.0f} s]")
        fails += [f"rerun without post-error trials: {b_}" for b_ in bad_x]
    t_first = min(p.stat().st_mtime for p in CACHE.glob("sub-*.npz"))  # first file this pipeline wrote
    raw = [p for p in ROOT.rglob("*") if p.is_file() and p.name != ".DS_Store"
           and not any(p.is_relative_to(ROOT / d) for d in ("results", "cache", "inspection", ".git"))]
    # in a downloaded copy every file is newer than the cache, so dates can't show edits or which log came last
    fresh_copy = min(p.stat().st_mtime for p in raw) >= t_first
    run_logs = [] if fresh_copy else sorted((RES / "logs").glob("*.log"), key=lambda q: q.stat().st_mtime)
    if fresh_copy:
        P("- downloaded copy (every dataset file is newer than the cache): which log each result comes from is not checked")
    prov = {}  # provenance: the last run log in which each subject finished
    for lp in [q for q in run_logs if q.name.startswith("run_")]:
        for m_ in re.finditer(r"(sub-\d+) finished in", lp.read_text()):
            prov[m_.group(1)] = lp.name
    if prov:
        P("- results per subject come from: " + "; ".join(f"{k} {v}" for k, v in sorted(prov.items())))
    pprov = {}
    for lp in [q for q in run_logs if q.name.startswith(("posterr_", "run_"))]:
        for m_ in re.finditer(r"post-error check (sub-\d+) done in", lp.read_text()):
            pprov[m_.group(1)] = lp.name
    if pprov:
        P("- post-error check per subject comes from: " + "; ".join(f"{k} {v}" for k, v in sorted(pprov.items())))
    xprov = {}
    for lp in [q for q in run_logs if q.name.startswith(("xpe_", "run_"))]:
        for m_ in re.finditer(r"rerun without post-error trials (sub-\d+) done in", lp.read_text()):
            xprov[m_.group(1)] = lp.name
    if xprov:
        P("- rerun without post-error trials per subject comes from: " + "; ".join(f"{k} {v}" for k, v in sorted(xprov.items())))
    for _, r in ps.iterrows():
        if r.red_flags:
            susp.append(f"red flag {r.subject}: {r.red_flags}")
        if "StratifiedKFold" in r.issues:
            susp.append(f"{r.subject}: two sessions, trials from the same session in train and test (optimistic)")
        if "SEEG timing check not significant" in r.issues:
            susp.append(f"{r.subject}: SEEG timing check not significant at any event (scalp gate passed)")
    if pe_on:
        for _, r in ps[ps.pe_n_removed != ""].iterrows():
            for mod in PERM_MODS:
                if float(r[f"pe_p_{mod}"]) < 0.05:
                    susp.append(f"post-error check {r.subject} {mod}: removing the post-error trials lowered accuracy more than random "
                                f"removals (change {r[f'pe_change_{mod}']}, random {r[f'pe_rand_change_{mod}']}, p = {r[f'pe_p_{mod}']})")
        for mod in PERM_MODS:
            if float(g[f"pe_pooled_p_{mod}"]) < 0.05:
                susp.append(f"post-error check pooled over subjects, {mod}: p = {g[f'pe_pooled_p_{mod}']}")
            if float(g[f"rc_p_{mod}"]) < 0.05:
                susp.append(f"recall check {mod}: post-error SetSize-4 trials predicted 4 more often (p = {g[f'rc_p_{mod}']})")
    if xpe_on:
        for _, r in ps[ps.xpe_ba_scalp != ""].iterrows():
            if r.xpe_red_flags:
                susp.append(f"rerun without post-error trials, red flag {r.subject}: {r.xpe_red_flags}")
        for m, lab in PE_LABS:
            if g[f"xpe_lost_{m}"] != "none":
                susp.append(f"rerun without post-error trials, {lab}: above chance only with the post-error trials: {g[f'xpe_lost_{m}']}")
    raw_new = [] if fresh_copy else [p for p in raw if p.stat().st_mtime >= t_first]
    P(f"- dataset files outside results/, cache/, inspection/: {len(raw)}; " + ("not checked for edits, since this is a "
      "downloaded copy (use `git status`)" if fresh_copy else f"modified since the pipeline's first cache file: "
      f"{len(raw_new)} {[str(p) for p in raw_new[:5]]}"))
    if raw_new:
        fails.append(f"raw files modified: {[str(p) for p in raw_new[:5]]}")
    P("\n## Failed\n")
    P("\n".join(f"- {f}" for f in fails) if fails else "Nothing failed.")
    P("\n## Suspicious (not failures, but read before trusting the numbers)\n")
    P("\n".join(f"- {s}" for s in susp) if susp else "Nothing.")
    text = "\n".join(A) + "\n"
    (RES / "AUDIT.md").write_text(text)
    print(text)
    log(f"Audit: {len(fails)} failed, {len(susp)} suspicious -> results/AUDIT.md")
    return fails, susp


# ============================================================================= main
def main():
    global LOGF, TIMING_GATE
    ap = argparse.ArgumentParser()
    ap.add_argument("--subjects", default="01", help="comma list like 01,02 or 'all'")
    ap.add_argument("--pilot", action="store_true", help="write results/PILOT.md and stop")
    ap.add_argument("--report-only", action="store_true", help="rebuild Step 6 outputs + audit from results/subjects/*.json")
    ap.add_argument("--audit", action="store_true", help="only re-run the final self-audit on existing outputs")
    ap.add_argument("--timing-only", action="store_true",
                    help="re-run only the Step 2 timing check from the cache (figures + p-values vs stored results); no training")
    ap.add_argument("--timing-gate", choices=["strict", "relaxed"], default=TIMING_GATE,
                    help="strict = pre-specified gate only; relaxed (default) = also >=2 of 3 events in scalp or in SEEG")
    ap.add_argument("--posterr-check", action="store_true",
                    help="run only the matched post-error check for trained subjects, then rebuild Step 6 outputs + audit")
    ap.add_argument("--without-posterr", action="store_true",
                    help="rerun only the main analysis without post-error trials (main folds fixed), then rebuild Step 6 outputs + audit")
    a = ap.parse_args()
    TIMING_GATE = a.timing_gate
    subs = sorted(p.name[4:] for p in ROOT.glob("sub-*")) if a.subjects == "all" else [s.strip().zfill(2) for s in a.subjects.split(",")]
    RES.mkdir(exist_ok=True)
    (RES / "logs").mkdir(exist_ok=True)
    CACHE.mkdir(exist_ok=True)
    tag = "_".join(subs) if len(subs) < 4 else "all"
    mode = "pilot" if a.pilot else ("audit" if a.audit else ("report" if a.report_only else ("timing" if a.timing_only else
                                    ("posterr" if a.posterr_check else ("xpe" if a.without_posterr else "run")))))
    LOGF = open(RES / "logs" / f"{mode}_{tag}.log", "w")
    versions = (f"python {platform.python_version()}, mne {mne.__version__}, scikit-learn {sklearn.__version__}, numpy {np.__version__}, "
                f"scipy {scipy.__version__}, pandas {pd.__version__}, joblib {joblib.__version__}, matplotlib {matplotlib.__version__}")
    log(f"root {ROOT}; subjects {subs}; mode={mode}; timing gate={TIMING_GATE}")
    log(versions)
    if not a.pilot:
        if mode == "timing":
            for sub in subs:
                z, meta, info = load_cache(sub)
                valid, _, _ = select_trials(meta)
                tc = timing_check(z, meta, sub, valid)
                jp = SUBJ_DIR / f"sub-{sub}.json"
                st_ = (json.loads(jp.read_text()).get("timing") or {}) if jp.exists() else {}
                same = bool(st_) and all(abs(tc[m][e]["p"] - (((st_.get(m) or {}).get(e) or {}).get("p", np.nan))) < 1e-12
                                         for m in ("scalp", "seeg") for e in tc[m])
                log(f"sub-{sub}: timing {tc['verdict']} (events at p<{TIMING_ALPHA}: scalp {tc['events_confirmed']['scalp']}/3, "
                    f"SEEG {tc['events_confirmed']['seeg']}/3); stored verdict {st_.get('verdict')}; p-values identical to the "
                    f"stored run: {same}")
            LOGF.close()
            return
        if mode == "run":
            SUBJ_DIR.mkdir(exist_ok=True)
            s1rows = []
            t_all = time.time()
            for sub in subs:
                t0 = time.time()
                log(f"===== sub-{sub} =====")
                try:
                    o = run_subject(sub, False)
                except SubjectFailure as e:
                    log(f"sub-{sub} STOPPED: {e}")
                    o = {"subject": f"sub-{sub}", "stopped": str(e)}
                except Exception as e:  # a subject breaks -> log and continue
                    log(f"sub-{sub} FAILED: {type(e).__name__}: {e}\n{traceback.format_exc()}")
                    o = {"subject": f"sub-{sub}", "stopped": f"{type(e).__name__}: {e}"}
                with open(SUBJ_DIR / f"sub-{sub}.json", "w") as fh:
                    json.dump(o, fh, indent=1, default=str)
                tl = o.get("trial_log") or {}
                cc = {str(k): v for k, v in ((o.get("class_counts") or {}).get("main (correct only)") or {}).items()}
                s1rows.append({"subject": f"sub-{sub}", **{k: tl.get(k, "") for k in
                               ("all_paired", "artifact_flagged", "setsize0", "valid", "main_correct_only")},
                               **{f"main_n{c}": (cc.get(c, 0) if tl else "") for c in ("4", "6", "8")}})
                s1p = RES / "logs" / "step1_trials.csv"  # merge: a partial rerun replaces only its own subjects' rows
                old = pd.read_csv(s1p, dtype=str, keep_default_na=False) if s1p.exists() else pd.DataFrame(columns=["subject"])
                new = pd.DataFrame(s1rows).astype(str)
                pd.concat([old[~old.subject.isin(new.subject)], new]).sort_values("subject").to_csv(s1p, index=False)
                if "results" in o:
                    run_posterr(sub)
                    run_xpe(sub)
                log(f"sub-{sub} finished in {time.time() - t0:.0f} s")
            log(f"all subjects finished in {(time.time() - t_all) / 60:.1f} min")
        if mode == "posterr":
            for sub in subs:
                jp = SUBJ_DIR / f"sub-{sub}.json"
                if jp.exists() and "results" in json.loads(jp.read_text()):
                    run_posterr(sub)
                else:
                    log(f"sub-{sub}: no main results, post-error check skipped")
        if mode == "xpe":
            for sub in subs:
                jp = SUBJ_DIR / f"sub-{sub}.json"
                if jp.exists() and "results" in json.loads(jp.read_text()):
                    run_xpe(sub)
                else:
                    log(f"sub-{sub}: no main results, rerun without post-error trials skipped")
        if mode in ("run", "report", "posterr", "xpe"):
            step6(subs, versions)
        audit(subs)
        LOGF.close()
        return
    allout = []
    for sub in subs:
        log(f"===== sub-{sub} =====")
        try:
            o = run_subject(sub, a.pilot)
        except SubjectFailure as e:
            log(f"sub-{sub} STOPPED: {e}")
            o = {"subject": f"sub-{sub}", "stopped": str(e)}
        allout.append(o)
        with open(RES / f"pilot_sub-{sub}.json", "w") as fh:
            json.dump(o, fh, indent=1, default=str)
        if a.pilot and "timing" in o:
            (RES / "PILOT.md").write_text(write_pilot_md(o, versions) + "\n")
            log(f"wrote {RES / 'PILOT.md'}")
    LOGF.close()


if __name__ == "__main__":
    main()
