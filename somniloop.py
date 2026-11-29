#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
SomniLoop: Real Time Sleep State Detection and Rule Based Cueing Engine (local script version)

Run from a VS Code terminal (Windows), inside the activated venv:
    python somniloop.py                  # full run, opens ONE dashboard window (first test night)
    python somniloop.py --rec SC4011     # open the dashboard of a chosen test night
    python somniloop.py --no-show        # only save figures (no windows)
    python somniloop.py --live           # also play the live streaming replay at the end
    python somniloop.py --live --sound   # live replay with real pink noise bursts on the speakers
  after one training run, test the trained agent on any night (no retraining):
    python somniloop.py --random                          # random night NOT used for training + accuracy
    python somniloop.py --psg "C:\\path\\SC4xxxE0-PSG.edf"   # a chosen file (hypnogram found automatically)
All figures (dashboards, confusion matrix, threshold plots, zooms) are saved as PNG in OUT_DIR/plots.

Edit DATA_DIR, OUT_DIR, N_TRAIN_NIGHTS and N_TEST_NIGHTS in the YOUR PATHS block below.
"""
import argparse, os, sys
_ap = argparse.ArgumentParser(description="SomniLoop sleep staging + causal cueing engine")
_ap.add_argument("--no-show", action="store_true", help="do not open figure windows (figures are still saved)")
_ap.add_argument("--live", action="store_true", help="play the live streaming replay at the end")
_ap.add_argument("--rec", default=None, help="test night whose dashboard opens, e.g. SC4011 (default: first test night)")
_ap.add_argument("--live-windows", type=int, default=36, help="number of 5 s windows in the live replay")
_ap.add_argument("--sound", action="store_true", help="play the pink noise bursts through the speakers during --live (needs sounddevice)")
_ap.add_argument("--psg", default=None, help="PREDICT MODE: analyse this PSG .edf with the already trained model")
_ap.add_argument("--hyp", default=None, help="PREDICT MODE: hypnogram for --psg (found automatically if omitted)")
_ap.add_argument("--random", action="store_true", help="PREDICT MODE: pick a random night from DATA_DIR that was not used for training")
_ap.add_argument("--seed", type=int, default=None, help="seed for --random (to repeat the same pick)")
_ap.add_argument("--model", default=None, help="PREDICT MODE: YASA+XGBoost | RandomForest | LightGBM | YASA pretrained")
LIBRARY = os.environ.get("SOMNI_LIBRARY") == "1"   # set by app.py: import the functions only, no training, no windows
ARGS = _ap.parse_args([] if LIBRARY else None)
SHOW, LIVE = (not ARGS.no_show) and not LIBRARY, ARGS.live and not LIBRARY
PREDICT = bool(ARGS.psg or ARGS.random) or LIBRARY   # True = use the saved model, no training
import matplotlib
if not SHOW: matplotlib.use("Agg")



# ==============================================================================
# # SomniLoop: Real Time Sleep State Detection and Rule Based Cueing Engine
#
# This script is the full SomniLoop agent. Give it a PSG recording in .edf format and it will:
#
# 1. Read the raw PSG (EEG Fpz-Cz, EEG Pz-Oz, EOG horizontal, EMG submental) and show the raw signals.
# 2. Split the night into 30 s epochs and classify each one as Wake, N1, N2, N3 or REM using a YASA + XGBoost hybrid model (Random Forest, LightGBM and the plain YASA model are trained alongside for comparison).
# 3. Stream the EEG in causal 5 s windows (no future look ahead), bandpass filter it and compute Delta (0.5 to 4 Hz) and Sigma (11 to 16 Hz) band power.
# 4. Apply thresholds learned from the labelled training nights and drop visual markers for deep sleep (N3 slow wave windows) and sleep spindles (N2 and N3 sigma windows).
# 5. Plot raw signals, the band power output wave with threshold lines and markers, and the true vs predicted hypnogram, then export a timestamped cue log (CSV).
#
# | Challenge stage | Where it is in this notebook |
# |---|---|
# | S1 Streaming epoch simulator | Section 5 (causal streamer) and Section 11 (live demo) |
# | S2 Band power filtering pipeline | Section 5 and Section 8 (validation against annotations) |
# | S3 Rule based cueing engine | Section 9 (thresholds, markers, cue log) |
# | S4 Dashboard | Section 10 (timeline plots per test night) |
#
# Your folder paths are in the YOUR PATHS cell (the block below); signal processing settings are in the CONFIG cell.
# ==============================================================================


# ==============================================================================
# ## 0. Setup: see README.md (python -m venv .venv, pip install -r requirements.txt)
#
# File naming in Sleep-EDF Expanded: SC4ssNE0-PSG.edf is the signal file and SC4ssNEx-Hypnogram.edf holds the expert labels, where ss is the subject number and N is the night (1 or 2). The notebook pairs them automatically using the first 6 characters (for example SC4001).
# ==============================================================================

# 2. Imports
import os, glob, json, time, re, warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import mne, yasa, joblib
from scipy import signal
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, f1_score, cohen_kappa_score, confusion_matrix,
                             classification_report, roc_curve, roc_auc_score, ConfusionMatrixDisplay)
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier

warnings.filterwarnings("ignore")
mne.set_log_level("ERROR")
print("mne", mne.__version__, "| yasa", yasa.__version__)

KEEP_FIGS = set()   # figure numbers that stay open for the final window (the chosen dashboard)

def show_fig():
    # every figure is saved to OUT_DIR/plots before this call; only the chosen night dashboard stays open
    for n in plt.get_fignums():
        if n not in KEEP_FIGS: plt.close(n)



# ==============================================================================
# ## 0b. Your folders and how many nights to use (edit here)
#
# * DATA_DIR: your Sleep Cassette folder. It can hold all 153 recordings; only the nights selected below are read.
# * N_TRAIN_NIGHTS = 6: nights used for training (and for learning the Delta and Sigma thresholds). Whole subjects are taken, both nights together, so 6 nights = 3 subjects.
# * N_TEST_NIGHTS = 6: nights from other subjects used for testing. Raise it (for example to 22) when you want a stronger evaluation; each extra night adds roughly 20 to 40 s of feature extraction the first time.
# * OUT_DIR: models, plots, CSV logs and the feature cache are written here. Cached nights are not recomputed on the next run.
# ==============================================================================

# ======================= YOUR PATHS =======================
DATA_DIR       = r"C:\temp\neuro\sleep-edf-database-expanded-1.0.0\sleep-cassette"
OUT_DIR        = r"C:\temp\neuro\somniloop_outputs"
N_TRAIN_NIGHTS = 6     # training nights (whole subjects, both nights)
N_TEST_NIGHTS  = 6     # test nights from different subjects
# ==========================================================
# env overrides, only used for offline testing of this notebook
DATA_DIR = os.environ.get("SOMNI_DATA_DIR", DATA_DIR); OUT_DIR = os.environ.get("SOMNI_OUT_DIR", OUT_DIR)

for sub in ["features", "models", "plots", "logs"]:
    os.makedirs(os.path.join(OUT_DIR, sub), exist_ok=True)
print("DATA_DIR exists:", os.path.isdir(DATA_DIR), "|", DATA_DIR)
print("EDF files found:", len(glob.glob(os.path.join(DATA_DIR, "*.edf"))))
print("Outputs go to  :", OUT_DIR)


# ==============================================================================
# ## 1. CONFIG: signal processing specification
#
# This cell is the signal processing configuration specification asked for in the deliverables (filter cutoffs, filter order, spectral estimation method and threshold logic). It is also saved as config.json next to the results.
#
# Why two window sizes (30 s and 5 s)?
#
# * 30 s epochs for staging. Sleep experts (AASM rules) score sleep in 30 s pages, and the hypnogram labels in Sleep-EDF are given every 30 s. To train and test the classifier against the true labels, the classifier must look at the same 30 s chunks.
# * 5 s windows for real time cueing. A cue (sound or visual marker) has to land while a slow wave or spindle is actually happening. Waiting 30 s is too slow, and spindles last only 0.5 to 2 s. So the streaming engine looks at the most recent 5 s of EEG, updates every 5 s, and never uses samples from the future. Each 5 s window simply inherits the label of the 30 s epoch it falls in, which is how the 5 s thresholds are calibrated from the labelled data.
#
# Filters. All streaming filters are Butterworth IIR filters in second order sections form, applied with scipy.signal.sosfilt and a carried filter state. That is a causal filter: the output at time t depends only on samples up to t (zero phase filtfilt is avoided because it looks into the future).
#
# Spectral estimation. Welch periodogram on each 5 s window: Hann taper, 2 s segments, 50 % overlap, giving 0.5 Hz frequency resolution. Band power is the integral of the PSD across the band (trapezoid rule). Relative power = band power divided by a reference band power, which removes differences in electrode impedance and amplitude between subjects:
#
# * relative Delta = Delta power / power in 0.5 to 30 Hz
# * relative Sigma = Sigma power / power in 4 to 30 Hz. Delta is left out of this denominator on purpose: in N3 the huge slow waves would otherwise push relative Sigma towards zero and hide the spindles riding on top of them.
# ==============================================================================

# ======================= CONFIG (signal processing) =======================

# Channels (Sleep-EDF Expanded, sleep cassette). Resp, Temp and Event marker are ignored.
CH_EEG  = "EEG Fpz-Cz"     # main EEG: staging + Delta/Sigma streaming + spindles
CH_EEG2 = "EEG Pz-Oz"      # second EEG: extra staging features (helps Wake vs N1)
CH_EOG  = "EOG horizontal" # eye movements: key for REM
CH_EMG  = "EMG submental"  # chin muscle tone: drops in REM
CHANNELS = [CH_EEG, CH_EEG2, CH_EOG, CH_EMG]

# Labels
STAGES = ["W", "N1", "N2", "N3", "REM"]            # integer codes 0..4 (same convention as YASA)
LABEL_MAP = {"Sleep stage W": 0, "Sleep stage 1": 1, "Sleep stage 2": 2,
             "Sleep stage 3": 3, "Sleep stage 4": 3,   # R&K stage 3 + 4 merged into AASM N3
             "Sleep stage R": 4}                       # 'Sleep stage ?' and 'Movement time' -> -1 (dropped)
EPOCH_SEC  = 30            # staging epoch length (matches hypnogram)
TRIM_WAKE_MIN = 30         # keep only 30 min of wake before first / after last sleep epoch

# Train / test split (subject wise: both nights of one person stay on the same side)
MAX_TRAIN_FRACTION = 0.5   # at most half of the recordings are used for training
RANDOM_SEED = 42

# Streaming band power engine (S1 + S2)
STREAM_WIN_SEC  = 5.0      # causal analysis window
STREAM_STEP_SEC = 5.0      # hop between decisions (set 1.0 for a smoother curve)
PREFILTER  = dict(kind="bandpass", low=0.3, high=35.0, order=4)   # broadband cleanup, causal
DELTA_BAND = (0.5, 4.0)    # N3 slow wave band
SIGMA_BAND = (11.0, 16.0)  # sleep spindle band
TOTAL_BAND = (0.5, 30.0)   # denominator for relative Delta power
SIGMA_REF_BAND = (4.0, 30.0)  # denominator for relative Sigma power (Delta excluded, see note above)
BANDPASS_ORDER = 4         # Butterworth order for the Delta and Sigma output waves
WELCH = dict(window="hann", nperseg_sec=2.0, overlap=0.5)

# Rule based cueing engine (S3)
THRESHOLD_METHOD = "youden"   # ROC Youden J on TRAINING windows (labelled data)
N3_MIN_CONSEC    = 2          # deep sleep marker needs >= 2 consecutive windows over the Delta threshold
GATE_LAG_EPOCHS  = 1          # stage gate uses the last COMPLETED 30 s epoch (1 = causal, 0 = current epoch)
N3_GATE_STAGES     = [3]      # deep sleep markers only when the stager says N3
SPINDLE_GATE_STAGES = [2, 3]  # spindle markers only when the stager says N2 or N3

# Model used for the final plots / cue gate:
#   "YASA+XGBoost" | "RandomForest" | "LightGBM" | "YASA pretrained"
FINAL_MODEL = "YASA+XGBoost"


# ==============================================================================
# ## 2. Find PSG and hypnogram pairs, pick the training and test nights
#
# Sleep cassette has two nights per subject (for example SC4001 and SC4002 are subject 00, nights 1 and 2). If night 1 of a person is in training and night 2 is in testing, the model has already "met" that person and the test score looks better than it really is. So whole subjects are assigned to one side: subjects are shuffled with a fixed seed, the first ones fill the N_TRAIN_NIGHTS training nights and the next ones fill the N_TEST_NIGHTS test nights. Subjects with only one usable night are also allowed.
# ==============================================================================

def find_pairs(data_dir):
    psgs = sorted(glob.glob(os.path.join(data_dir, "*PSG.edf")))
    hyps = sorted(glob.glob(os.path.join(data_dir, "*Hypnogram.edf")))
    hyp_by_key = {os.path.basename(h)[:6]: h for h in hyps}
    rows = []
    for p in psgs:
        key = os.path.basename(p)[:6]               # e.g. SC4001
        if key in hyp_by_key:
            rows.append(dict(rec=key, subject=key[3:5], night=key[5], psg=p, hyp=hyp_by_key[key]))
        else:
            print("No hypnogram for", p)
    return pd.DataFrame(rows)

if not PREDICT:   # training run only: choose train/test nights
    all_pairs = find_pairs(DATA_DIR)
    print(len(all_pairs), "PSG/hypnogram pairs found from", all_pairs.subject.nunique(), "subjects")

    rng = np.random.default_rng(RANDOM_SEED)
    subjects = np.array(sorted(all_pairs.subject.unique())); rng.shuffle(subjects)
    train_subj, test_subj, n_tr, n_te = [], [], 0, 0
    for s in subjects:
        k = (all_pairs.subject == s).sum()
        if n_tr + k <= N_TRAIN_NIGHTS:   train_subj.append(s); n_tr += k
        elif n_te + k <= N_TEST_NIGHTS:  test_subj.append(s); n_te += k
        if n_tr >= N_TRAIN_NIGHTS and n_te >= N_TEST_NIGHTS: break
    pairs = all_pairs[all_pairs.subject.isin(train_subj + test_subj)].reset_index(drop=True)
    pairs["split"] = np.where(pairs.subject.isin(train_subj), "train", "test")
    print(pairs.split.value_counts().to_dict())
    pairs.to_csv(os.path.join(OUT_DIR, "split.csv"), index=False)
    print(pairs[["rec", "subject", "night", "split"]].to_string(index=False))


# ==============================================================================
# ## 3. Load one night: raw PSG plus 30 s labels
#
# Steps inside load_recording:
#
# 1. Read only the 4 useful channels from the PSG file (MNE).
# 2. Read the expert hypnogram and turn it into one label per 30 s epoch. Stage 3 and stage 4 (old Rechtschaffen and Kales scoring) are merged into N3. Movement time and ? become -1 and are ignored in training and scoring.
# 3. Sleep cassette files are about 20 hours long, mostly daytime wake. We keep 30 minutes of wake before the first sleep epoch and after the last one, which is the standard practice for this dataset.
# ==============================================================================

def hypnogram_to_epochs(annot, n_epochs):
    labels = np.full(n_epochs, -1, dtype=int)
    for onset, dur, desc in zip(annot.onset, annot.duration, annot.description):
        code = LABEL_MAP.get(desc, -1)
        i0 = int(round(onset / EPOCH_SEC)); i1 = int(round((onset + dur) / EPOCH_SEC))
        labels[max(i0, 0):min(i1, n_epochs)] = code
    return labels

MAIN_SLEEP_GAP_MIN = 60    # wake gaps longer than this split the night from naps / daytime sleep

def main_sleep_period(stages):
    # epochs [start, end) of the main sleep period: the largest block of sleep whose wake gaps are < MAIN_SLEEP_GAP_MIN,
    # plus TRIM_WAKE_MIN of wake on each side (daytime naps at the ends of the ~20 h Sleep-EDF files are dropped)
    st = np.asarray(stages); n = len(st); idx = np.where(st > 0)[0]
    if len(idx) == 0: return 0, n
    gap = int(MAIN_SLEEP_GAP_MIN * 60 / EPOCH_SEC)
    cuts = np.where(np.diff(idx) > gap)[0]
    blocks = np.split(idx, cuts + 1)
    best = max(blocks, key=len)
    pad = int(TRIM_WAKE_MIN * 60 / EPOCH_SEC)
    return max(0, best[0] - pad), min(n, best[-1] + pad + 1)

def load_recording(psg_path, hyp_path=None, trim=True):
    raw = mne.io.read_raw_edf(psg_path, include=CHANNELS, preload=True, verbose=False)
    missing = [c for c in CHANNELS if c not in raw.ch_names]
    if missing: raise ValueError(f"Missing channels {missing} in {psg_path}")
    raw.reorder_channels(CHANNELS)
    raw.set_channel_types({CH_EOG: "eog", CH_EMG: "emg"})
    sf = raw.info["sfreq"]
    n_epochs = int(raw.n_times // (EPOCH_SEC * sf))
    labels = None
    if hyp_path is not None:
        labels = hypnogram_to_epochs(mne.read_annotations(hyp_path), n_epochs)
    start_ep, end_ep = 0, n_epochs
    if trim and labels is not None:
        start_ep, end_ep = main_sleep_period(labels)
    raw.crop(tmin=start_ep * EPOCH_SEC, tmax=end_ep * EPOCH_SEC - 1 / sf, include_tmax=True)
    if labels is not None: labels = labels[start_ep:end_ep]
    return dict(raw=raw, labels=labels, sf=sf, offset_sec=start_ep * EPOCH_SEC,
                n_epochs=end_ep - start_ep, rec=os.path.basename(psg_path)[:6])

if not PREDICT:   # training run only
    demo = load_recording(pairs.psg.iloc[0], pairs.hyp.iloc[0])
    print(demo["rec"], "| sfreq", demo["sf"], "Hz | epochs:", demo["n_epochs"],
          "| hours:", round(demo["n_epochs"] * EPOCH_SEC / 3600, 2))
    print(pd.Series(demo["labels"]).map({-1: "excluded", **dict(enumerate(STAGES))}).value_counts())


# ==============================================================================
# ### Look at the raw data, cut into 30 s epochs
#
# Below are 3 minutes (six 30 s epochs) of the four raw channels. Dashed lines are epoch boundaries and the expert label of each epoch is printed on top. Note: in sleep cassette the EMG channel is stored as a 1 Hz amplitude envelope, so it looks smooth.
# ==============================================================================

def plot_raw_epochs(rec, t0_sec=None, n_ep=6, title=None):
    raw, labels, sf = rec["raw"], rec["labels"], rec["sf"]
    if t0_sec is None:   # start at the first N2 epoch so the picture is interesting
        cand = np.where(labels == 2)[0] if labels is not None else [0]
        t0_sec = (cand[0] if len(cand) else 0) * EPOCH_SEC
    i0, i1 = int(t0_sec * sf), int((t0_sec + n_ep * EPOCH_SEC) * sf)
    data = raw.get_data(start=i0, stop=i1) * 1e6
    t = (np.arange(i0, i1) / sf)
    fig, axes = plt.subplots(len(CHANNELS), 1, figsize=(15, 7), sharex=True)
    for ax, ch, x in zip(axes, CHANNELS, data):
        ax.plot(t, x, lw=0.6, color="#257de0"); ax.set_ylabel(f"{ch}\n(µV)", fontsize=8)
        for k in range(n_ep + 1): ax.axvline(t0_sec + k * EPOCH_SEC, ls="--", lw=0.8, color="#666666")
        ax.grid(alpha=0.2)
    if labels is not None:
        e0 = int(t0_sec // EPOCH_SEC)
        for k in range(n_ep):
            lab = labels[e0 + k]
            axes[0].text(t0_sec + (k + 0.5) * EPOCH_SEC, 1.02, STAGES[lab] if lab >= 0 else "?",
                         transform=axes[0].get_xaxis_transform(), ha="center", fontsize=11, weight="bold")
    axes[-1].set_xlabel("time since start of trimmed recording (s)")
    fig.suptitle(title or f"{rec['rec']}: raw PSG split into 30 s epochs", y=1.0)
    plt.tight_layout(); fig.savefig(os.path.join(OUT_DIR, "plots", f"{rec['rec']}_raw_epochs.png"), dpi=130); show_fig()

if not PREDICT:   # training run only
    plot_raw_epochs(demo)


# ==============================================================================
# ## 4. Staging features: YASA
#
# [YASA](https://raphaelvallat.com/yasa/) computes about 100 well known sleep features for every 30 s epoch, for example relative Delta, Theta, Alpha, Sigma and Beta power, spectral ratios, Hjorth parameters, permutation entropy, EOG and EMG power, plus smoothed versions over neighbouring epochs (sleep stages depend on context).
#
# We use YASA in two ways:
#
# * YASA features (from Fpz-Cz with EOG and EMG, plus a second set from Pz-Oz).
# * YASA pretrained probabilities: YASA ships a LightGBM model trained on thousands of nights. Its 5 stage probabilities are added as 5 extra features. Our XGBoost then learns how to correct YASA for this dataset and electrode montage. That stacking is the YASA + XGBoost hybrid.
#
# Features are cached to OUT_DIR/features, so the slow part only runs once.
# ==============================================================================

def yasa_proba(ss):
    # predicted stage probabilities from YASA's pretrained LightGBM, robust to YASA versions
    hyp = ss.predict()
    proba = getattr(hyp, "proba", None)
    if proba is None: proba = ss.predict_proba()
    proba = proba.copy()
    proba.columns = [{"WAKE": "W", "W": "W", "R": "REM", "REM": "REM"}.get(str(c), str(c)) for c in proba.columns]
    return proba[STAGES].reset_index(drop=True).add_prefix("yasa_p_")

def staging_features(rec):
    raw = rec["raw"]
    ss = yasa.SleepStaging(raw, eeg_name=CH_EEG, eog_name=CH_EOG, emg_name=CH_EMG)
    feat = ss.get_features().reset_index(drop=True)
    proba = yasa_proba(ss)
    ss2 = yasa.SleepStaging(raw, eeg_name=CH_EEG2)
    f2 = ss2.get_features().reset_index(drop=True)
    f2 = f2[[c for c in f2.columns if c.startswith("eeg_")]]
    f2.columns = ["pzoz_" + c[4:] for c in f2.columns]
    X = pd.concat([feat, f2, proba], axis=1)
    X.insert(0, "epoch", np.arange(len(X)))
    return X


# ==============================================================================
# ## 5. Causal streaming engine (S1 + S2)
#
# CausalBandPowerStreamer is fed the EEG chunk by chunk exactly as a live amplifier would deliver it. For each chunk it:
#
# 1. Applies the causal 0.3 to 35 Hz Butterworth prefilter (filter state is carried between chunks, so there are no edge artefacts and no look ahead).
# 2. Keeps a ring buffer of the last STREAM_WIN_SEC seconds.
# 3. Every STREAM_STEP_SEC seconds computes the Welch PSD of that buffer and returns absolute and relative Delta and Sigma power, stamped with the time the decision becomes available (the window end).
# 4. Also produces the causal Delta band wave and Sigma band wave (Butterworth order 4) that are drawn as the "output wave" in the plots, and a 0.5 s trailing RMS envelope of the Sigma wave.
#
# A check below proves causality: running the streamer in small chunks gives exactly the same numbers as running it on the whole night at once.
# ==============================================================================

class CausalBandPowerStreamer:
    def __init__(self, sf):
        self.sf = sf
        self.win = int(round(STREAM_WIN_SEC * sf)); self.step = int(round(STREAM_STEP_SEC * sf))
        self.nper = int(round(WELCH["nperseg_sec"] * sf)); self.nover = int(self.nper * WELCH["overlap"])
        self.sos_pre = signal.butter(PREFILTER["order"], [PREFILTER["low"], PREFILTER["high"]], "bandpass", fs=sf, output="sos")
        self.sos_d = signal.butter(BANDPASS_ORDER, DELTA_BAND, "bandpass", fs=sf, output="sos")
        self.sos_s = signal.butter(BANDPASS_ORDER, SIGMA_BAND, "bandpass", fs=sf, output="sos")
        self.zi_pre = np.zeros((self.sos_pre.shape[0], 2)); self.zi_d = np.zeros((self.sos_d.shape[0], 2))
        self.zi_s = np.zeros((self.sos_s.shape[0], 2))
        self.buf = np.zeros(0); self.n_seen = 0; self.next_emit = self.win

    def _bandpower(self, f, pxx, band):
        m = (f >= band[0]) & (f <= band[1])
        return np.trapezoid(pxx[..., m], f[m], axis=-1) if hasattr(np, "trapezoid") else np.trapz(pxx[..., m], f[m], axis=-1)

    def push(self, chunk_uv):
        # Feed new samples (µV). Returns (list of window results, delta wave, sigma wave) for this chunk.
        x, self.zi_pre = signal.sosfilt(self.sos_pre, chunk_uv, zi=self.zi_pre)
        d, self.zi_d = signal.sosfilt(self.sos_d, x, zi=self.zi_d)
        s, self.zi_s = signal.sosfilt(self.sos_s, x, zi=self.zi_s)
        out = []
        start_abs = self.n_seen
        self.buf = np.concatenate([self.buf, x]); self.n_seen += len(x)
        while self.n_seen >= self.next_emit:
            end_in_buf = len(self.buf) - (self.n_seen - self.next_emit)
            w = self.buf[end_in_buf - self.win:end_in_buf]
            t0 = time.perf_counter()
            f, pxx = signal.welch(w, fs=self.sf, window=WELCH["window"], nperseg=self.nper, noverlap=self.nover)
            dp, sp, tp, rp = (self._bandpower(f, pxx, b) for b in (DELTA_BAND, SIGMA_BAND, TOTAL_BAND, SIGMA_REF_BAND))
            out.append(dict(t_end=self.next_emit / self.sf, t_start=(self.next_emit - self.win) / self.sf,
                            delta_abs=dp, sigma_abs=sp, total_abs=tp, rel_delta=dp / tp, rel_sigma=sp / rp,
                            latency_ms=(time.perf_counter() - t0) * 1e3))
            self.next_emit += self.step
        self.buf = self.buf[-self.win:]          # keep only what the next window can need
        return out, d, s

def run_stream(eeg_uv, sf, chunk_sec=STREAM_STEP_SEC):
    st = CausalBandPowerStreamer(sf); rows, dw, sw = [], [], []
    n = int(round(chunk_sec * sf))
    for i in range(0, len(eeg_uv), n):
        r, d, s = st.push(eeg_uv[i:i + n]); rows += r; dw.append(d); sw.append(s)
    df = pd.DataFrame(rows)
    return df, np.concatenate(dw), np.concatenate(sw)

def sigma_rms(sigma_wave, sf, win_sec=0.5):
    # trailing (causal) moving RMS envelope
    k = int(win_sec * sf); c = np.cumsum(np.r_[0, sigma_wave ** 2])
    out = np.sqrt((c[k:] - c[:-k]) / k); return np.r_[np.full(k - 1, np.nan), out]

# Causality / chunking check on the demo night (first hour)
if not PREDICT:   # training run only: causality check
    eeg_demo = demo["raw"].get_data(picks=CH_EEG)[0][: int(3600 * demo["sf"])] * 1e6
    a, da, sa = run_stream(eeg_demo, demo["sf"], chunk_sec=0.25)    # tiny 0.25 s chunks, like a live feed
    b, db, sb = run_stream(eeg_demo, demo["sf"], chunk_sec=3600)    # one big chunk
    print("max |difference| rel_delta:", float(np.abs(a.rel_delta - b.rel_delta).max()),
          "| sigma wave:", float(np.abs(sa - sb).max()))
    print(f"mean compute time per 5 s window: {a.latency_ms.mean():.3f} ms")

def stream_table(rec):
    eeg = rec["raw"].get_data(picks=CH_EEG)[0] * 1e6
    df, dwave, swave = run_stream(eeg, rec["sf"])
    ep = np.minimum((df.t_end.values - 1e-6) // EPOCH_SEC, rec["n_epochs"] - 1).astype(int)
    df["epoch"] = ep                                       # 30 s epoch each window ends in
    if rec["labels"] is not None: df["stage_true"] = rec["labels"][ep]
    return df, dwave, swave


# ==============================================================================
# ## 8b. Pink noise cue at the spindle peak (acoustic stimulation logic)
#
# Closed loop rule, fully causal:
#   1. The system is ARMED for the next 5 s when the last 5 s window passed the spindle rule (Sigma >= threshold, stage N2/N3).
#   2. While armed, the 11 to 16 Hz envelope (0.5 s trailing RMS) is followed sample by sample.
#      A candidate spindle starts when the envelope rises above PINK_ARM_FACTOR x its trailing 60 s mean.
#   3. The peak is confirmed as soon as the envelope falls PINK_CONFIRM_DROP below its running maximum,
#      and a 50 ms pink noise burst (1/f spectrum, 5 ms ramps) is played at that moment (a few tens of ms after the peak).
#   4. At most one burst per armed window and at least PINK_MIN_GAP_SEC between bursts.
# ==============================================================================
from scipy.io import wavfile

PINK_ARM_FACTOR   = 2.0    # envelope must exceed 2 x its trailing 60 s mean
PINK_CONFIRM_DROP = 0.9    # peak confirmed when the envelope drops 10% below its running maximum
PINK_MIN_GAP_SEC  = 2.0    # refractory gap between bursts
PINK_BURST_SEC    = 0.05   # 50 ms burst
PINK_FS           = 44100

def pink_noise_burst(dur=PINK_BURST_SEC, fs=PINK_FS, ramp=0.005, seed=0):
    n = int(dur * fs); rng = np.random.default_rng(seed)
    spec = np.fft.rfft(rng.standard_normal(n)); f = np.fft.rfftfreq(n, 1 / fs)
    spec[1:] /= np.sqrt(f[1:]); spec[0] = 0                     # 1/f power = pink
    x = np.fft.irfft(spec, n); x /= np.max(np.abs(x))
    r = int(ramp * fs); w = np.ones(n); w[:r] = np.linspace(0, 1, r); w[-r:] = np.linspace(1, 0, r)
    return (0.5 * x * w).astype(np.float32)

PINK_BURST = pink_noise_burst()
wavfile.write(os.path.join(OUT_DIR, "pinknoise.wav"), PINK_FS, PINK_BURST)
_SOUND_WARNED = [False]

def play_pink():
    try:
        import sounddevice as sd
        sd.play(PINK_BURST, PINK_FS)
    except Exception as e:
        if not _SOUND_WARNED[0]:
            print(f"  (sound not played: {e}. Install it with 'pip install sounddevice'. Visual markers still work.)")
            _SOUND_WARNED[0] = True

def pink_noise_cues(S, sigma_env, sf):
    env = np.nan_to_num(sigma_env); n = len(env)
    k = int(60 * sf); c = np.cumsum(np.r_[0, env]); idx = np.arange(n); lo = np.maximum(0, idx - k)
    base = (c[idx] - c[lo]) / np.maximum(idx - lo, 1)              # trailing 60 s mean, past samples only
    marks, gates = S.spindle_marker.values, S.stage_gate.values
    rows, last = [], -1e9
    for w in range(1, len(S)):
        if not (marks[w - 1] and gates[w] in SPINDLE_GATE_STAGES): continue      # armed by the previous window
        i0, i1 = int(round(S.t_end.iat[w - 1] * sf)), min(n, int(round(S.t_end.iat[w] * sf)))
        m, km = -1.0, -1
        for j in range(i0, i1):
            if env[j] > PINK_ARM_FACTOR * base[j] and env[j] > m: m, km = env[j], j
            elif km >= 0 and env[j] < PINK_CONFIRM_DROP * m:
                if j / sf - last >= PINK_MIN_GAP_SEC:
                    rows.append(dict(peak_t=km / sf, cue_t=j / sf, peak_uv=m, latency_ms=1000 * (j - km) / sf,
                                     stage_gate=int(gates[w]), rel_sigma=float(S.rel_sigma.iat[w - 1])))
                    last = j / sf
                break
    return pd.DataFrame(rows, columns=["peak_t", "cue_t", "peak_uv", "latency_ms", "stage_gate", "rel_sigma"])


# ==============================================================================
# ## 8c. Accuracy in simple words
# ==============================================================================
STAGE_NAMES = {0: "Awake", 1: "Light sleep (N1)", 2: "Light sleep (N2)", 3: "Deep sleep (N3)", 4: "Dream sleep (REM)"}

def accuracy_rating(kappa):
    return ("Excellent" if kappa >= 0.8 else "Very good" if kappa >= 0.6 else "Good" if kappa >= 0.4
            else "Fair" if kappa >= 0.2 else "Poor")

MIN_STAGE_EPOCHS = 10       # a stage needs >= 10 expert epochs (5 min) before its % found is meaningful

def simple_accuracy(y, p):
    y, p = np.asarray(y), np.asarray(p); m = y >= 0; y, p = y[m], p[m]
    kap = cohen_kappa_score(y, p)
    counts = {k: int((y == k).sum()) for k in range(5)}
    per = {k: (100 * float((p[y == k] == k).mean()) if counts[k] >= MIN_STAGE_EPOCHS else None) for k in range(5)}
    return dict(agree=100 * float((y == p).mean()), kappa=kap, rating=accuracy_rating(kap), per_stage=per,
                counts=counts, n=int(len(y)))

def stage_note(a, k):
    c = a["counts"][k]
    return "not in this night" if c == 0 else f"only {c * EPOCH_SEC / 60:.0f} min, too little to judge"

def print_simple_accuracy(title, y, p):
    a = simple_accuracy(y, p)
    print("\n" + "-" * 70); print(title); print("-" * 70)
    print(f"  SomniLoop agreed with the sleep expert on {a['agree']:.0f} of every 100 thirty second pieces of the night.")
    print(f"  Overall rating: {a['rating']}  (kappa {a['kappa']:.2f}; two human sleep experts usually agree at about 0.75)")
    for k, v in a["per_stage"].items():
        if v is None:
            print(f"  {STAGE_NAMES[k]:<18}: the expert scored {'none' if a['counts'][k] == 0 else 'only ' + str(round(a['counts'][k] * EPOCH_SEC / 60)) + ' min'} "
                  f"of it this night, so it cannot be checked")
        else:
            print(f"  It spotted {STAGE_NAMES[k]:<18} correctly {v:3.0f}% of the time")
    return a


# ==============================================================================
# ## 8d. TP, TN, FP, FN (one stage against the rest)
#
# For each stage, every 30 s epoch falls in one box:
#   TP (true positive)  = SomniLoop said this stage and the expert said this stage
#   FP (false positive) = SomniLoop said this stage but the expert said something else (false alarm)
#   FN (false negative) = the expert said this stage but SomniLoop said something else (missed)
#   TN (true negative)  = neither said this stage
# Sensitivity (recall) = TP / (TP + FN): how much of the real stage was found
# Specificity          = TN / (TN + FP): how well the other stages were kept out
# Precision            = TP / (TP + FP): when SomniLoop says it, how often it is right
# F1                   = balance of sensitivity and precision; Accuracy = (TP + TN) / all
# ==============================================================================
def _rates(tp, fp, fn, tn):
    d = lambda a, b: (100.0 * a / b) if b else np.nan
    sens, prec = d(tp, tp + fn), d(tp, tp + fp)
    f1 = (2 * sens * prec / (sens + prec)) if (sens == sens and prec == prec and sens + prec) else np.nan
    return dict(TP=int(tp), FP=int(fp), FN=int(fn), TN=int(tn), sensitivity=sens, specificity=d(tn, tn + fp),
                precision=prec, NPV=d(tn, tn + fn), F1=f1, accuracy=d(tp + tn, tp + tn + fp + fn))

def overall_metrics(y, p):
    # whole night summary for the 5 class staging (expert y vs SomniLoop p), all in %, kappa 0 to 1
    from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, cohen_kappa_score, matthews_corrcoef
    y, p = np.asarray(y), np.asarray(p); m = y >= 0; y, p = y[m], p[m]
    present = sorted(set(y.tolist()))
    return dict(epochs=int(len(y)), accuracy=100 * accuracy_score(y, p), balanced_accuracy=100 * balanced_accuracy_score(y, p),
                macro_F1=100 * f1_score(y, p, labels=present, average="macro", zero_division=0),
                weighted_F1=100 * f1_score(y, p, labels=present, average="weighted", zero_division=0),
                kappa=cohen_kappa_score(y, p), MCC=matthews_corrcoef(y, p))

def confusion_counts(y, p):
    # per stage TP/FP/FN/TN table for 30 s epochs (expert y vs SomniLoop p)
    y, p = np.asarray(y), np.asarray(p); m = y >= 0; y, p = y[m], p[m]
    rows = []
    for k in range(5):
        tp = ((p == k) & (y == k)).sum(); fp = ((p == k) & (y != k)).sum()
        fn = ((p != k) & (y == k)).sum(); tn = ((p != k) & (y != k)).sum()
        rows.append(dict(stage=STAGE_NAMES[k], **_rates(tp, fp, fn, tn)))
    return pd.DataFrame(rows)

def marker_counts(S, pink=None):
    # TP/FP/FN/TN for the cue markers, counted per 5 s window
    rows = []
    def add(name, pred, truth, truth_name):
        pred, truth = np.asarray(pred, bool), np.asarray(truth, bool)
        rows.append(dict(marker=name, compared_with=truth_name,
                         **_rates((pred & truth).sum(), (pred & ~truth).sum(), (~pred & truth).sum(), (~pred & ~truth).sum())))
    if "stage_true" in S.columns:
        ok = S.stage_true.values >= 0; Sv = S[ok]
        add("Deep sleep marker", Sv.n3_marker, Sv.stage_true == 3, "expert says N3")
        add("Spindle marker", Sv.spindle_marker, Sv.stage_true.isin([2, 3]), "expert says N2 or N3")
    if "yasa_spindles_in_window" in S.columns:
        has_sp = S.yasa_spindles_in_window.values > 0
        add("Spindle marker", S.spindle_marker, has_sp, "YASA found a spindle")
        if pink is not None:
            win_pink = np.zeros(len(S), bool)
            if len(pink):
                idx = np.searchsorted(S.t_end.values, pink.cue_t.values)      # window that contains each cue
                win_pink[np.clip(idx, 0, len(S) - 1)] = True
            add("Pink noise cue", win_pink, has_sp, "YASA found a spindle")
    return pd.DataFrame(rows)

def print_counts(df, key):
    cols = [key] + (["compared_with"] if "compared_with" in df.columns else []) + ["TP", "FP", "FN", "TN", "sensitivity", "specificity", "precision", "NPV", "F1", "accuracy"]
    print(df[cols].round(1).to_string(index=False))


# ==============================================================================
# ## 6. Extract features for all recordings
#
# This loops over the selected nights (local copies), computes YASA staging features and the causal 5 s band power table, and caches both. On a laptop it takes roughly 20 to 40 s per night the first time; later runs reuse the cache.
# ==============================================================================

def get_cached(row, force=False):
    fx = os.path.join(OUT_DIR, "features", f"{row.rec}_staging.pkl")
    fs = os.path.join(OUT_DIR, "features", f"{row.rec}_stream.pkl")
    if os.path.exists(fx) and os.path.exists(fs) and not force:
        return pd.read_pickle(fx), pd.read_pickle(fs)
    rec = load_recording(row.psg, row.hyp)
    X = staging_features(rec); X["label"] = rec["labels"][: len(X)]; X["rec"] = row.rec
    S, _, _ = stream_table(rec); S["rec"] = row.rec
    X.to_pickle(fx); S.to_pickle(fs)
    return X, S

if not PREDICT:   # training run only: feature extraction
    all_X, all_S = [], []
    t0 = time.time()
    for i, row in enumerate(pairs.itertuples()):
        X, S = get_cached(row)
        X["split"] = row.split; S["split"] = row.split
        all_X.append(X); all_S.append(S)
        print(f"[{i+1}/{len(pairs)}] {row.rec} ({row.split}) epochs={len(X)}  windows={len(S)}  t={time.time()-t0:.0f}s")
    FEAT = pd.concat(all_X, ignore_index=True)
    STREAM = pd.concat(all_S, ignore_index=True)
    FEAT = FEAT[FEAT.label >= 0].reset_index(drop=True)      # drop Movement / unknown epochs
    print(FEAT.shape, STREAM.shape)


# ==============================================================================
# ## 7. Train and compare staging models
#
# | Model | How it works, in simple words | Why include it |
# |---|---|---|
# | YASA pretrained | A LightGBM model already trained by the YASA authors on thousands of nights. No training here. | Baseline: what you get for free. |
# | Random Forest | 300 independent decision trees, each trained on a random subset of epochs and features, then they vote. | Robust, easy to explain, gives feature importances. |
# | LightGBM | Gradient boosting: trees are added one by one, each fixing the errors of the previous ones. | Fast, strong on tabular features. |
# | YASA + XGBoost (main) | Gradient boosted trees that receive the YASA features and YASA's own stage probabilities, so it learns to correct YASA for Fpz-Cz recordings. | Usually the best score; this is the SomniLoop stager. |
#
# All trained models use balanced class weights, because N1 is rare (about 5 % of epochs) and would otherwise be ignored.
#
# Metrics: accuracy, macro F1 (average F1 over the 5 stages, so rare N1 counts as much as N2) and Cohen's kappa (agreement corrected for chance; above 0.6 is substantial, above 0.8 is almost perfect, human scorers agree at roughly 0.75).
# ==============================================================================

proba_cols = [f"yasa_p_{s}" for s in STAGES]
if not PREDICT:   # training run only: train, compare and save models
    meta_cols = ["epoch", "label", "rec", "split"]
    feat_cols = [c for c in FEAT.columns if c not in meta_cols]
    base_cols = [c for c in feat_cols if c not in proba_cols]

    tr, te = FEAT[FEAT.split == "train"], FEAT[FEAT.split == "test"]
    y_tr, y_te = tr.label.values, te.label.values
    w_tr = compute_sample_weight("balanced", y_tr)
    medians = tr[feat_cols].median()

    MODELS = {
        "RandomForest": (RandomForestClassifier(n_estimators=300, min_samples_leaf=3, max_features="sqrt",
                                                class_weight="balanced_subsample", n_jobs=-1, random_state=RANDOM_SEED), base_cols),
        "LightGBM": (LGBMClassifier(n_estimators=400, learning_rate=0.05, num_leaves=31, subsample=0.8, subsample_freq=1,
                                    colsample_bytree=0.8, class_weight="balanced", random_state=RANDOM_SEED, verbose=-1), base_cols),
        "YASA+XGBoost": (XGBClassifier(n_estimators=500, max_depth=5, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
                                       objective="multi:softprob", eval_metric="mlogloss", tree_method="hist",
                                       n_jobs=-1, random_state=RANDOM_SEED), feat_cols),
    }

    results, PRED = [], {}
    for name, (clf, cols) in MODELS.items():
        t0 = time.time()
        Xtr, Xte = tr[cols].fillna(medians[cols]), te[cols].fillna(medians[cols])
        if name == "RandomForest": clf.fit(Xtr, y_tr)
        else: clf.fit(Xtr, y_tr, sample_weight=w_tr)
        PRED[name] = clf.predict(Xte)
        joblib.dump(dict(model=clf, columns=cols, medians=medians[cols]), os.path.join(OUT_DIR, "models", f"{name}.joblib"))
        print(f"{name} trained in {time.time()-t0:.0f}s")
    PRED["YASA pretrained"] = te[proba_cols].values.argmax(1)

    for name, p in PRED.items():
        results.append(dict(model=name, accuracy=accuracy_score(y_te, p), macro_F1=f1_score(y_te, p, average="macro"),
                            kappa=cohen_kappa_score(y_te, p)))
    RESULTS = pd.DataFrame(results).sort_values("kappa", ascending=False).round(3)
    RESULTS.to_csv(os.path.join(OUT_DIR, "logs", "model_comparison.csv"), index=False)
    print("\nModel comparison on test nights:\n", RESULTS.to_string(index=False))
    print_simple_accuracy(f"HOW ACCURATE IS SOMNILOOP? ({FINAL_MODEL}, all {te.rec.nunique()} test nights together)", y_te, PRED[FINAL_MODEL])
    print("\nTP / FP / FN / TN per stage (30 s epochs, all test nights). TP = both said the stage, FP = false alarm, FN = missed, TN = both said another stage:")
    print_counts(confusion_counts(y_te, PRED[FINAL_MODEL]), "stage")
    CM_MODELS = pd.concat([confusion_counts(y_te, pr).assign(model=nm) for nm, pr in PRED.items()], ignore_index=True)
    CM_MODELS = CM_MODELS[["model", "stage", "TP", "FP", "FN", "TN", "sensitivity", "specificity", "precision", "F1", "accuracy"]].round(2)
    CM_MODELS.to_csv(os.path.join(OUT_DIR, "logs", "model_confusion_counts.csv"), index=False)
    print("\nSensitivity per stage and model (%):")
    print(CM_MODELS.pivot(index="stage", columns="model", values="sensitivity").round(1).to_string())
    print("saved logs/model_confusion_counts.csv")

    p = PRED[FINAL_MODEL]
    print(f"Per stage report, {FINAL_MODEL}, {te.rec.nunique()} test nights, {len(te)} epochs\n")
    print(classification_report(y_te, p, target_names=STAGES, digits=3))
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    ConfusionMatrixDisplay(confusion_matrix(y_te, p), display_labels=STAGES).plot(ax=axes[0], cmap="Blues", colorbar=False, values_format="d")
    axes[0].set_title("Confusion matrix (counts)")
    ConfusionMatrixDisplay(confusion_matrix(y_te, p, normalize="true"), display_labels=STAGES).plot(ax=axes[1], cmap="Blues", colorbar=False, values_format=".2f")
    axes[1].set_title("Confusion matrix (row normalised = recall)")
    plt.tight_layout(); fig.savefig(os.path.join(OUT_DIR, "plots", "confusion_matrix.png"), dpi=150); show_fig()

    # per night scores
    te_eval = te.assign(pred=p)
    per_night = te_eval.groupby("rec").apply(lambda d: pd.Series(dict(
        accuracy=accuracy_score(d.label, d.pred), kappa=cohen_kappa_score(d.label, d.pred)))).round(3)
    per_night.to_csv(os.path.join(OUT_DIR, "logs", "per_night_scores.csv"))
    print(per_night.describe().loc[["mean", "std", "min", "max"]])

    # top features (if the model exposes importances)
    clf, cols = MODELS[FINAL_MODEL] if FINAL_MODEL in MODELS else (None, None)
    if clf is not None:
        imp = pd.Series(clf.feature_importances_, index=cols).sort_values(ascending=False)[:15]
        imp[::-1].plot.barh(figsize=(7, 5), color="#257de0", title=f"Top 15 features, {FINAL_MODEL}"); plt.tight_layout(); plt.savefig(os.path.join(OUT_DIR, "plots", "feature_importance.png"), dpi=130); show_fig()


# ==============================================================================
# ## 8. Threshold calibration from the labelled training nights (S2 validation)
#
# The thresholds are learned from the training data, not guessed and not tuned per night:
#
# * Delta threshold (deep sleep). Every 5 s training window carries the expert label of its 30 s epoch. We draw an ROC curve of relative Delta power for *N3 windows vs all other windows* and pick the point with the largest Youden J = sensitivity + specificity - 1. That is the best single cut that separates N3 from the rest.
# * Sigma threshold (spindles). Same method with relative Sigma power for *N2 and N3 windows (where spindles occur) vs W, N1 and REM windows*.
#
# The box plots validate the band power pipeline against the sleep stage annotations: Delta should be highest in N3 and Sigma should rise in N2 and N3.
# ==============================================================================

def youden_threshold(score, positive):
    fpr, tpr, thr = roc_curve(positive, score)
    j = tpr - fpr; k = int(np.argmax(j))
    return dict(threshold=float(thr[k]), sensitivity=float(tpr[k]), specificity=float(1 - fpr[k]),
                auc=float(roc_auc_score(positive, score)), youden_j=float(j[k])), (fpr, tpr, k)
    # (if AUC < 0.5 the feature is LOWER in the positive class; check the box plots below)

if not PREDICT:   # training run only: learn thresholds, save config.json
    S_tr = STREAM[(STREAM.split == "train") & (STREAM.stage_true >= 0)]
    S_te = STREAM[(STREAM.split == "test") & (STREAM.stage_true >= 0)]
    TH_DELTA, roc_d = youden_threshold(S_tr.rel_delta, S_tr.stage_true == 3)
    TH_SIGMA, roc_s = youden_threshold(S_tr.rel_sigma, S_tr.stage_true.isin([2, 3]))
    THRESHOLDS = dict(rel_delta=TH_DELTA, rel_sigma=TH_SIGMA)

    # how the same thresholds generalise to the unseen test windows
    for name, col, pos in [("Delta (N3)", "rel_delta", S_te.stage_true == 3),
                           ("Sigma (N2+N3)", "rel_sigma", S_te.stage_true.isin([2, 3]))]:
        thr = THRESHOLDS[col]["threshold"]; hit = S_te[col] >= thr
        print(f"{name:14s} threshold={thr:.3f}  TRAIN sens={THRESHOLDS[col]['sensitivity']:.2f} spec={THRESHOLDS[col]['specificity']:.2f} "
              f"AUC={THRESHOLDS[col]['auc']:.2f} | TEST sens={(hit & pos).sum()/pos.sum():.2f} spec={(~hit & ~pos).sum()/(~pos).sum():.2f} "
              f"AUC={roc_auc_score(pos, S_te[col]):.2f}")

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
    for ax, col, ttl in [(axes[0], "rel_delta", "Relative Delta power (0.5 to 4 Hz)"), (axes[1], "rel_sigma", "Relative Sigma power (11 to 16 Hz)")]:
        ax.boxplot([S_tr.loc[S_tr.stage_true == k, col] for k in range(5)], showfliers=False)
        ax.set_xticks(range(1, 6)); ax.set_xticklabels(STAGES)
        ax.axhline(THRESHOLDS[col]["threshold"], color="#f47230", ls="--", lw=2, label=f"threshold {THRESHOLDS[col]['threshold']:.3f}")
        ax.set_title(ttl + "\n5 s windows, training nights"); ax.legend(); ax.grid(alpha=0.2)
    for (fpr, tpr, k), lab, c in [(roc_d, "Delta: N3 vs rest", "#257de0"), (roc_s, "Sigma: N2+N3 vs rest", "#00b894")]:
        axes[2].plot(fpr, tpr, color=c, lw=2, label=lab); axes[2].plot(fpr[k], tpr[k], "o", color=c, ms=8)
    axes[2].plot([0, 1], [0, 1], color="#9c9c9c", lw=1); axes[2].set_xlabel("false positive rate"); axes[2].set_ylabel("true positive rate")
    axes[2].set_title("ROC on training windows (dot = Youden threshold)"); axes[2].legend(); axes[2].grid(alpha=0.2)
    plt.tight_layout(); fig.savefig(os.path.join(OUT_DIR, "plots", "threshold_calibration.png"), dpi=150); show_fig()

    CONFIG = dict(channels=CHANNELS, epoch_sec=EPOCH_SEC, stream_win_sec=STREAM_WIN_SEC, stream_step_sec=STREAM_STEP_SEC,
                  prefilter=PREFILTER, delta_band=DELTA_BAND, sigma_band=SIGMA_BAND, total_band=TOTAL_BAND, sigma_ref_band=SIGMA_REF_BAND,
                  bandpass="Butterworth, second order sections, scipy.signal.sosfilt (causal, state carried)",
                  bandpass_order=BANDPASS_ORDER, spectral_estimator="Welch", welch=WELCH,
                  threshold_method=THRESHOLD_METHOD, thresholds=THRESHOLDS, n3_min_consec=N3_MIN_CONSEC,
                  gate_lag_epochs=GATE_LAG_EPOCHS, n3_gate_stages=N3_GATE_STAGES, spindle_gate_stages=SPINDLE_GATE_STAGES,
                  final_model=FINAL_MODEL, train_recordings=pairs.rec[pairs.split == "train"].tolist(),
                  test_recordings=pairs.rec[pairs.split == "test"].tolist())
    with open(os.path.join(OUT_DIR, "config.json"), "w") as f: json.dump(CONFIG, f, indent=2)
    print("saved config.json")


# ==============================================================================
# ## 9. The SomniLoop agent: stage, stream, threshold, mark, log (S3)
#
# somniloop_agent(psg_path, hyp_path=None) runs the whole pipeline on any Sleep-EDF style PSG file. The hypnogram is optional; it is only used to score the result.
#
# Marker rules (evaluated every 5 s, using only the past):
#
# * Deep sleep marker (N3): relative Delta ≥ Delta threshold for at least N3_MIN_CONSEC consecutive windows and the stage gate says N3.
# * Spindle marker: relative Sigma ≥ Sigma threshold and the stage gate says N2 or N3.
# * Stage gate: the stager's output for the last *completed* 30 s epoch (GATE_LAG_EPOCHS = 1), so a decision at time t never uses an epoch that has not finished yet.
#
# On top of the streaming markers, YASA's spindle detector (yasa.spindles_detect, N2 and N3 only) is run on the same night as an independent check of the spindle markers. It uses zero phase filters, so it is an offline reference and not part of the live engine.
#
# Outputs per night, saved in OUT_DIR/logs: <rec>_windows.csv (every 5 s window with time, band powers, stage, marker flags) and <rec>_cues.csv (only the windows where a marker fired, i.e. the cue log).
# ==============================================================================

def load_model(name):
    if name == "YASA pretrained": return None
    return joblib.load(os.path.join(OUT_DIR, "models", f"{name}.joblib"))

def predict_stages(X, model_name=FINAL_MODEL):
    if model_name == "YASA pretrained":
        return X[proba_cols].values.argmax(1)
    m = load_model(model_name)
    return m["model"].predict(X[m["columns"]].fillna(m["medians"]))

def cue_engine(S, epoch_pred):
    # Causal rule based marker engine on the 5 s window table S
    S = S.copy()
    gate_ep = np.floor((S.t_end.values - 1e-6) / EPOCH_SEC).astype(int) - GATE_LAG_EPOCHS
    valid = gate_ep >= 0
    gate = np.full(len(S), -1); gate[valid] = epoch_pred[np.clip(gate_ep[valid], 0, len(epoch_pred) - 1)]
    S["stage_gate"] = gate
    S["stage_pred"] = epoch_pred[np.clip(S.epoch.values, 0, len(epoch_pred) - 1)]
    over_d = (S.rel_delta >= THRESHOLDS["rel_delta"]["threshold"]).values
    run = np.zeros(len(S), int)
    for i in range(len(S)): run[i] = run[i - 1] + 1 if (over_d[i] and i > 0) else int(over_d[i])
    S["n3_marker"] = (run >= N3_MIN_CONSEC) & np.isin(gate, N3_GATE_STAGES)
    S["spindle_marker"] = (S.rel_sigma >= THRESHOLDS["rel_sigma"]["threshold"]).values & np.isin(gate, SPINDLE_GATE_STAGES)
    return S

def detect_spindles(eeg_uv, sf, epoch_pred):
    hyp_up = np.repeat(epoch_pred, int(EPOCH_SEC * sf))
    hyp_up = np.r_[hyp_up, np.full(max(0, len(eeg_uv) - len(hyp_up)), -1)][: len(eeg_uv)]
    sp = yasa.spindles_detect(eeg_uv, sf, hypno=hyp_up, include=(2, 3), freq_sp=(12, 15))
    return sp.summary() if sp is not None else pd.DataFrame(columns=["Start", "End", "Stage"])

def somniloop_agent(psg_path, hyp_path=None, model_name=FINAL_MODEL, save=True, show=True, open_dashboard=False):
    rec = load_recording(psg_path, hyp_path, trim=hyp_path is not None)
    if rec["labels"] is None:
        # no hypnogram: Sleep-EDF files are ~20 h, so keep 30 min around the PREDICTED sleep period
        p0 = predict_stages(staging_features(rec), model_name); sl = np.where(p0 > 0)[0]
        if len(sl):
            s0, e0 = main_sleep_period(p0)
            rec["raw"].crop(tmin=s0 * EPOCH_SEC, tmax=e0 * EPOCH_SEC - 1 / rec["sf"], include_tmax=True)
            rec["offset_sec"] = s0 * EPOCH_SEC; rec["n_epochs"] = e0 - s0
    X = staging_features(rec)
    epoch_pred = predict_stages(X, model_name)
    S, dwave, swave = stream_table(rec)
    S = cue_engine(S, epoch_pred)
    eeg = rec["raw"].get_data(picks=CH_EEG)[0] * 1e6
    spind = detect_spindles(eeg, rec["sf"], epoch_pred)
    meas = rec["raw"].info["meas_date"]
    if meas is not None:
        S.insert(0, "clock_time", pd.to_datetime(meas) + pd.to_timedelta(rec["offset_sec"] + S.t_end, unit="s"))
    S["stage_pred_name"] = [STAGES[k] for k in S.stage_pred]
    out = dict(rec=rec, X=X, epoch_pred=epoch_pred, S=S, delta_wave=dwave, sigma_wave=swave,
               sigma_env=sigma_rms(swave, rec["sf"]), spindles=spind, model=model_name)
    out["pink"] = pink_noise_cues(S, out["sigma_env"], rec["sf"])
    if meas is not None and len(out["pink"]):
        out["pink"].insert(0, "clock_time", pd.to_datetime(meas) + pd.to_timedelta(rec["offset_sec"] + out["pink"].cue_t, unit="s"))
    # scores
    if rec["labels"] is not None:
        y = rec["labels"][: len(epoch_pred)]; m = y >= 0
        out["scores"] = dict(accuracy=accuracy_score(y[m], epoch_pred[m]), kappa=cohen_kappa_score(y[m], epoch_pred[m]),
                             macro_F1=f1_score(y[m], epoch_pred[m], average="macro"))
        lab = S.stage_true.values
        n3 = S.n3_marker.values; spm = S.spindle_marker.values
        out["scores"]["n3_marker_precision"] = float((lab[n3] == 3).mean()) if n3.any() else np.nan
        out["scores"]["n3_marker_recall"] = float(n3[lab == 3].mean()) if (lab == 3).any() else np.nan
        out["scores"]["spindle_marker_in_true_N2N3"] = float(np.isin(lab[spm], [2, 3]).mean()) if spm.any() else np.nan
    # agreement of streaming spindle markers with YASA spindle events
    if len(spind):
        ev_mid = ((spind.Start + spind.End) / 2).values
        win_has_sp = np.array([((ev_mid >= a) & (ev_mid < b)).any() for a, b in zip(S.t_start, S.t_end)])
        S["yasa_spindles_in_window"] = [int(((ev_mid >= a) & (ev_mid < b)).sum()) for a, b in zip(S.t_start, S.t_end)]
        out.setdefault("scores", {})
        out["scores"]["spindle_marker_precision_vs_yasa"] = float(win_has_sp[S.spindle_marker].mean()) if S.spindle_marker.any() else np.nan
        out["scores"]["yasa_spindle_windows_marked"] = float(S.spindle_marker[win_has_sp].mean()) if win_has_sp.any() else np.nan
    if save:
        S.to_csv(os.path.join(OUT_DIR, "logs", f"{rec['rec']}_windows.csv"), index=False)
        cues = S[S.n3_marker | S.spindle_marker].copy()
        cues["cue_type"] = np.where(cues.n3_marker & cues.spindle_marker, "N3+spindle", np.where(cues.n3_marker, "N3 deep sleep", "spindle"))
        keep = [c for c in ["clock_time", "t_start", "t_end", "cue_type", "stage_gate", "stage_pred_name", "stage_true",
                            "rel_delta", "rel_sigma", "delta_abs", "sigma_abs", "latency_ms"] if c in cues.columns]
        cues[keep].to_csv(os.path.join(OUT_DIR, "logs", f"{rec['rec']}_cues.csv"), index=False)
        spind.to_csv(os.path.join(OUT_DIR, "logs", f"{rec['rec']}_yasa_spindles.csv"), index=False)
        out["pink"].assign(cue_type="pink_noise").round(4).to_csv(os.path.join(OUT_DIR, "logs", f"{rec['rec']}_pink_noise_cues.csv"), index=False)
    if show:   # detailed technical plots, saved only
        plot_overview(out); plot_zoom(out, kind="N3"); plot_zoom(out, kind="N2")
    out["dashboard"] = plot_dashboard(out, keep_open=open_dashboard)
    return out


# ==============================================================================
# ## 10. Output plots (S4 timeline dashboard)
#
# Overview (whole night), top to bottom:
#
# 1. Raw EEG Fpz-Cz for the whole night.
# 2. Hypnogram: expert labels vs model prediction.
# 3. Relative Delta power output wave (5 s windows) with the calibrated threshold line and ▼ deep sleep markers.
# 4. Relative Sigma power output wave with its threshold line, ● spindle markers, and | ticks for YASA detected spindles.
#
# Zoom (2 minutes): all four raw PSG channels, then the causal Delta and Sigma band waves with markers, then the band power steps with thresholds. One zoom is centred on a deep sleep marker and one on a spindle marker in N2.
# ==============================================================================

C_PRED, C_TRUE, C_THR, C_N3, C_SP, C_RAW = "#257de0", "#666666", "#f47230", "#6a4ce2", "#00b894", "#191919"
C_PINK = "#e24d8b"

def _stage_y(stg):  # draw hypnogram with REM between W and N1 (clinical convention)
    m = {0: 0, 4: 1, 1: 2, 2: 3, 3: 4}
    return np.array([m.get(int(s), np.nan) for s in stg], float)

def plot_overview(out):
    rec, S = out["rec"], out["S"]; sf = rec["sf"]
    eeg = rec["raw"].get_data(picks=CH_EEG)[0] * 1e6
    th = np.arange(len(eeg)) / sf / 3600; dec = max(1, int(sf // 10))
    tw = S.t_end.values / 3600; te_ = (np.arange(len(out["epoch_pred"])) * EPOCH_SEC) / 3600
    fig, ax = plt.subplots(4, 1, figsize=(16, 11), sharex=True, gridspec_kw=dict(height_ratios=[1.2, 1, 1.3, 1.3]))
    ax[0].plot(th[::dec], eeg[::dec], lw=0.3, color=C_RAW); ax[0].set_ylabel(f"{CH_EEG}\n(µV)")
    ax[0].set_ylim(np.nanpercentile(eeg, 0.5) * 1.5, np.nanpercentile(eeg, 99.5) * 1.5)
    if rec["labels"] is not None:
        yt = _stage_y(rec["labels"][: len(te_)]); yt[rec["labels"][: len(te_)] < 0] = np.nan
        ax[1].step(te_, yt, where="post", color=C_TRUE, lw=2.5, alpha=0.6, label="expert")
    ax[1].step(te_, _stage_y(out["epoch_pred"]), where="post", color=C_PRED, lw=1.2, label=f"predicted ({out['model']})")
    ax[1].set_yticks(range(5)); ax[1].set_yticklabels(["W", "REM", "N1", "N2", "N3"]); ax[1].invert_yaxis()
    ax[1].legend(loc="upper right", ncol=2, fontsize=8); ax[1].set_ylabel("stage")
    for a in ax[1:]:  # shade predicted N3
        for k in np.where(out["epoch_pred"] == 3)[0]: a.axvspan(te_[k], te_[k] + EPOCH_SEC / 3600, color=C_N3, alpha=0.08, lw=0)
    thd, ths = THRESHOLDS["rel_delta"]["threshold"], THRESHOLDS["rel_sigma"]["threshold"]
    ax[2].plot(tw, S.rel_delta, lw=0.6, color=C_PRED, label="relative Delta power")
    ax[2].axhline(thd, color=C_THR, ls="--", lw=1.8, label=f"Delta threshold {thd:.3f}")
    ax[2].plot(tw[S.n3_marker], np.full(S.n3_marker.sum(), 1.02), "v", color=C_N3, ms=7, label="deep sleep marker", clip_on=False)
    ax[2].set_ylim(0, 1.06); ax[2].set_ylabel("rel. Delta\n(0.5 to 4 Hz)"); ax[2].legend(loc="lower right", ncol=3, fontsize=8)
    ax[3].plot(tw, S.rel_sigma, lw=0.6, color=C_PRED, label="relative Sigma power")
    ax[3].axhline(ths, color=C_THR, ls="--", lw=1.8, label=f"Sigma threshold {ths:.3f}")
    top = max(S.rel_sigma.quantile(0.995) * 1.25, ths * 1.6)
    ax[3].plot(tw[S.spindle_marker], np.full(S.spindle_marker.sum(), top * 0.97), "o", color=C_SP, ms=5, label="spindle marker")
    if len(out["spindles"]):
        ax[3].plot(out["spindles"].Start.values / 3600, np.full(len(out["spindles"]), top * 0.9), "|", color=C_RAW, ms=8, label="YASA spindle")
    ax[3].set_ylim(0, top); ax[3].set_ylabel("rel. Sigma\n(11 to 16 Hz)"); ax[3].legend(loc="center right", ncol=2, fontsize=8, framealpha=0.9)
    ax[3].set_xlabel("hours since start of trimmed recording")
    for a in ax: a.grid(alpha=0.2)
    sc = out.get("scores", {})
    ttl = f"SomniLoop: {rec['rec']}"
    if "kappa" in sc: ttl += f"   accuracy {sc['accuracy']:.2f}, kappa {sc['kappa']:.2f}, macro F1 {sc['macro_F1']:.2f}"
    ttl += f"   |  {int(S.n3_marker.sum())} deep sleep markers, {int(S.spindle_marker.sum())} spindle markers"
    fig.suptitle(ttl, fontsize=12, y=0.995); plt.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "plots", f"{rec['rec']}_overview.png"), dpi=130); show_fig()

def plot_zoom(out, kind="N3", dur=120):
    rec, S = out["rec"], out["S"]; sf = rec["sf"]
    col = "n3_marker" if kind == "N3" else "spindle_marker"
    cand = S[S[col] & (S.stage_gate == (3 if kind == "N3" else 2))]
    if cand.empty: cand = S[S[col]]
    if cand.empty: print(f"No {kind} markers in {rec['rec']}"); return
    tc = cand.t_end.iloc[len(cand) // 2]
    t0 = max(0, np.floor((tc - dur / 2) / EPOCH_SEC) * EPOCH_SEC); t1 = t0 + dur
    i0, i1 = int(t0 * sf), int(t1 * sf); t = np.arange(i0, i1) / sf
    data = rec["raw"].get_data(start=i0, stop=i1) * 1e6
    w = S[(S.t_end > t0) & (S.t_start < t1)]
    fig, ax = plt.subplots(7, 1, figsize=(16, 13), sharex=True, gridspec_kw=dict(height_ratios=[1, 1, 1, 0.7, 1.1, 1.1, 1]))
    for k, (ch, x) in enumerate(zip(CHANNELS, data)):
        ax[k].plot(t, x, lw=0.5, color=C_RAW); ax[k].set_ylabel(f"{ch}\n(µV)", fontsize=8)
    ax[4].plot(t, out["delta_wave"][i0:i1], lw=0.7, color=C_PRED); ax[4].set_ylabel("Delta wave\n0.5 to 4 Hz (µV)", fontsize=8)
    ax[5].plot(t, out["sigma_wave"][i0:i1], lw=0.5, color=C_PRED, label="Sigma wave")
    ax[5].plot(t, out["sigma_env"][i0:i1], lw=1.2, color=C_SP, label="RMS envelope")
    ax[5].set_ylabel("Sigma wave\n11 to 16 Hz (µV)", fontsize=8); ax[5].legend(loc="upper right", fontsize=8)
    sp = out["spindles"]
    if len(sp):
        for _, r in sp[(sp.End > t0) & (sp.Start < t1)].iterrows():
            for a in (ax[0], ax[5]): a.axvspan(r.Start, r.End, color=C_SP, alpha=0.25, lw=0)
    for _, r in w[w.n3_marker].iterrows(): ax[4].axvspan(r.t_start, r.t_end, color=C_N3, alpha=0.12, lw=0); ax[4].plot(r.t_end, ax[4].get_ylim()[1] * 0.9, "v", color=C_N3, ms=9)
    for _, r in w[w.spindle_marker].iterrows(): ax[5].plot(r.t_end, ax[5].get_ylim()[1] * 0.85, "o", color=C_SP, ms=8)
    a6 = ax[6]
    a6.step(w.t_end, w.rel_delta, where="pre", color=C_N3, lw=1.6, label="rel. Delta")
    a6.step(w.t_end, w.rel_sigma, where="pre", color=C_SP, lw=1.6, label="rel. Sigma")
    a6.axhline(THRESHOLDS["rel_delta"]["threshold"], color=C_N3, ls="--", lw=1, label="Delta threshold")
    a6.axhline(THRESHOLDS["rel_sigma"]["threshold"], color=C_SP, ls="--", lw=1, label="Sigma threshold")
    a6.set_ylabel("relative power\n(5 s windows)", fontsize=8); a6.legend(loc="upper right", ncol=4, fontsize=8); a6.set_ylim(0, 1)
    for a in ax:
        for k in range(int(dur / EPOCH_SEC) + 1): a.axvline(t0 + k * EPOCH_SEC, ls="--", lw=0.7, color="#9c9c9c")
        a.grid(alpha=0.15)
    for k in range(int(dur / EPOCH_SEC)):
        e = int(t0 // EPOCH_SEC) + k
        if e >= len(out["epoch_pred"]): break
        tl = rec["labels"][e] if rec["labels"] is not None else -1
        txt = f"pred {STAGES[out['epoch_pred'][e]]}" + (f" | true {STAGES[tl]}" if tl >= 0 else "")
        ax[0].text(t0 + (k + 0.5) * EPOCH_SEC, 1.04, txt, transform=ax[0].get_xaxis_transform(), ha="center", fontsize=9, weight="bold")
    ax[-1].set_xlabel("time since start of trimmed recording (s)")
    handles = [Line2D([], [], marker="v", color=C_N3, ls="", label="deep sleep marker"),
               Line2D([], [], marker="o", color=C_SP, ls="", label="spindle marker"),
               plt.Rectangle((0, 0), 1, 1, color=C_SP, alpha=0.25, label="YASA spindle")]
    fig.legend(handles=handles, loc="upper right", ncol=3, fontsize=9)
    fig.suptitle(f"SomniLoop zoom ({kind}): {rec['rec']}, raw PSG, causal band waves, markers and thresholds", x=0.4, y=1.0)
    plt.tight_layout(); fig.savefig(os.path.join(OUT_DIR, "plots", f"{rec['rec']}_zoom_{kind}.png"), dpi=130); show_fig()


# ==============================================================================
# ## 10b. One page night dashboard (easy to read)
#
# One figure per test night that a non expert can read:
#   1. Raw signals: 30 seconds of brain (EEG), eye (EOG) and chin muscle (EMG) signals at a deep sleep moment.
#   2. Sleep timeline: the sleep stage over clock time, from the sleep expert (hypnogram file) and from SomniLoop.
#   3. Deep sleep wave: share of slow wave (Delta) power with its threshold line and deep sleep markers.
#   4. Spindle wave: share of spindle band (Sigma) power with its threshold line and spindle markers.
#   5. Night summary in plain words, and 6. the cue log (also saved as <rec>_cue_events.csv).
# ==============================================================================
import matplotlib.dates as mdates
from matplotlib.patches import Patch

STAGE_NAMES  = {0: "Awake", 1: "Light sleep (N1)", 2: "Light sleep (N2)", 3: "Deep sleep (N3)", 4: "Dream sleep (REM)"}
STAGE_COLORS = {0: "#f2a600", 1: "#9dc8f7", 2: "#257de0", 3: "#0e3d7e", 4: "#ee7fac"}
DASH_TABLE_ROWS = 14

def _fmt_dur(minutes):
    h, m = divmod(int(round(minutes)), 60)
    return f"{h} h {m:02d} min" if h else f"{m} min"

def cue_events(out):
    # merge consecutive marked 5 s windows into readable events
    S = out["S"]; rows = []
    for col, name in [("n3_marker", "Deep sleep"), ("spindle_marker", "Spindle")]:
        m = S[col].values.astype(int)
        starts = np.where(np.diff(np.r_[0, m]) == 1)[0]; ends = np.where(np.diff(np.r_[m, 0]) == -1)[0]
        for a, b in zip(starts, ends):
            seg = S.iloc[a:b + 1]
            rows.append(dict(t_start=seg.t_start.iloc[0], t_end=seg.t_end.iloc[-1], cue=name,
                             stage=STAGE_NAMES.get(int(seg.stage_gate.iloc[-1]), "?"),
                             duration_s=seg.t_end.iloc[-1] - seg.t_start.iloc[0],
                             delta_pct=100 * seg.rel_delta.mean(), sigma_pct=100 * seg.rel_sigma.mean()))
    for r in out["pink"].itertuples():
        rows.append(dict(t_start=r.cue_t, t_end=r.cue_t + PINK_BURST_SEC, cue="Pink noise", stage=STAGE_NAMES.get(int(r.stage_gate), "?"),
                         duration_s=PINK_BURST_SEC, delta_pct=np.nan, sigma_pct=100 * r.rel_sigma, peak_uv=r.peak_uv))
    ev = pd.DataFrame(rows, columns=["t_start", "t_end", "cue", "stage", "duration_s", "delta_pct", "sigma_pct", "peak_uv"])
    return ev.sort_values("t_start").reset_index(drop=True)

def plot_dashboard(out, keep_open=False):
    rec, S, pred = out["rec"], out["S"], out["epoch_pred"]; sf = rec["sf"]
    meas = rec["raw"].info["meas_date"]
    base = (pd.Timestamp(meas).tz_localize(None) if meas is not None else pd.Timestamp("2000-01-01 22:00")) \
           + pd.Timedelta(seconds=rec["offset_sec"])
    x0 = mdates.date2num(base.to_pydatetime())
    X = lambda t_sec: x0 + np.asarray(t_sec, float) / 86400.0          # seconds -> matplotlib date
    clock = lambda t_sec: (base + pd.Timedelta(seconds=float(t_sec))).strftime("%H:%M:%S")
    thd, ths = THRESHOLDS["rel_delta"]["threshold"], THRESHOLDS["rel_sigma"]["threshold"]
    labels = rec["labels"][: len(pred)] if rec["labels"] is not None else None

    fig = plt.figure(figsize=(19, 10))   # fits a 1920 x 1080 screen without shrinking the text
    gs = fig.add_gridspec(4, 3, width_ratios=[2.4, 1, 1], height_ratios=[1.15, 0.75, 1, 1], hspace=0.5, wspace=0.28, top=0.93, bottom=0.05)
    ax_raw = fig.add_subplot(gs[0, 0]); ax_tl = fig.add_subplot(gs[1, 0])
    ax_d = fig.add_subplot(gs[2, 0], sharex=ax_tl); ax_s = fig.add_subplot(gs[3, 0], sharex=ax_tl)
    ax_sum = fig.add_subplot(gs[0:2, 1]); ax_log = fig.add_subplot(gs[2:4, 1])
    gsa = gs[0:2, 2].subgridspec(2, 1, height_ratios=[0.3, 1], hspace=0.15); ax_acc_t = fig.add_subplot(gsa[0]); ax_acc = fig.add_subplot(gsa[1]); ax_acc_t.axis("off")
    ax_c1 = fig.add_subplot(gs[2, 2]); ax_c2 = fig.add_subplot(gs[3, 2], sharex=ax_c1)

    # 1. raw signals: 30 s at the middle deep sleep cue (else the first N2 epoch)
    cand = S[S.n3_marker]
    if len(cand): t_mid = cand.t_end.iloc[len(cand) // 2]
    else:
        n2 = np.where(pred == 2)[0]; t_mid = (n2[0] if len(n2) else 0) * EPOCH_SEC + 15
    t0 = max(0, np.floor(t_mid / EPOCH_SEC) * EPOCH_SEC); i0, i1 = int(t0 * sf), int((t0 + EPOCH_SEC) * sf)
    data = rec["raw"].get_data(picks=[CH_EEG, CH_EOG, CH_EMG], start=i0, stop=i1) * 1e6
    tt = np.arange(i0, i1) / sf - t0
    for k, (x, c) in enumerate(zip(data, [C_RAW, "#6a4ce2", "#008a17"])):
        sc = np.nanpercentile(np.abs(x - np.nanmedian(x)), 99) or 1
        ax_raw.plot(tt, (x - np.nanmedian(x)) / sc * 0.45 - k, lw=0.6, color=c)
    ax_raw.set_yticks([0, -1, -2]); ax_raw.set_yticklabels(["Brain (EEG)", "Eyes (EOG)", "Chin muscle tone\n(EMG, 1 Hz)"])
    ax_raw.set_xlim(0, EPOCH_SEC); ax_raw.set_xlabel("seconds")
    ep = min(int(t0 // EPOCH_SEC), len(pred) - 1)
    ax_raw.set_title(f"Raw signals: 30 seconds starting {clock(t0)}   |   SomniLoop says: {STAGE_NAMES[int(pred[ep])]}", loc="left", fontsize=9.4)
    ax_raw.grid(alpha=0.2)

    # 2. timeline strips
    def strip(stages, y):
        st = np.asarray(stages); k = 0
        while k < len(st):
            j = k
            while j + 1 < len(st) and st[j + 1] == st[k]: j += 1
            if st[k] >= 0:
                ax_tl.broken_barh([(X(k * EPOCH_SEC), (j - k + 1) * EPOCH_SEC / 86400)], (y - 0.4, 0.8),
                                  facecolors=STAGE_COLORS[int(st[k])], edgecolor="none")
            k = j + 1
    rows_tl = [("SomniLoop", pred)] + ([("Sleep expert\n(hypnogram file)", labels)] if labels is not None else [])
    for y, (_, st) in enumerate(rows_tl): strip(st, y)
    ax_tl.set_yticks(range(len(rows_tl))); ax_tl.set_yticklabels([r[0] for r in rows_tl]); ax_tl.set_ylim(-0.6, len(rows_tl) - 0.4)
    ax_tl.set_title("Sleep timeline (what stage the person was in, through the night)", loc="left", fontsize=9.4)
    ax_tl.legend(handles=[Patch(color=STAGE_COLORS[k], label=STAGE_NAMES[k]) for k in [0, 4, 1, 2, 3]],
                 loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=5, frameon=False, fontsize=7.8)

    # 3. deep sleep wave
    xs = X(S.t_end.values)
    ax_d.plot(xs, 100 * S.rel_delta, lw=0.5, color="#84b9f3", label="slow wave (Delta) power, % of total")
    ax_d.axhline(100 * thd, color="#dc3c3d", ls="--", lw=1.8, label=f"deep sleep threshold ({100*thd:.0f}%)")
    ax_d.plot(xs[S.n3_marker.values], np.full(int(S.n3_marker.sum()), 103), "v", color="#0e3d7e", ms=6, label="deep sleep marker", clip_on=False)
    ax_d.set_ylim(0, 106); ax_d.set_ylabel("%")
    ax_d.set_title("Deep sleep detector (updated every 5 s, uses only past data)", loc="left", fontsize=9.4, pad=12)
    ax_d.legend(loc="lower left", ncol=3, fontsize=7.0, framealpha=0.9)

    # 4. spindle wave
    top = max(100 * S.rel_sigma.quantile(0.995) * 1.2, 100 * ths * 1.6)
    ax_s.plot(xs, 100 * S.rel_sigma, lw=0.5, color="#00b894", alpha=0.7, label="spindle band (Sigma) power, % of 4 to 30 Hz")
    ax_s.axhline(100 * ths, color="#dc3c3d", ls="--", lw=1.8, label=f"spindle threshold ({100*ths:.0f}%)")
    ax_s.plot(xs[S.spindle_marker.values], np.full(int(S.spindle_marker.sum()), top * 1.03), "o", color="#007a62", ms=4, label="spindle marker", clip_on=False)
    pk = out["pink"]
    if len(pk):
        ax_s.plot(X(pk.cue_t.values), np.full(len(pk), top * 1.10), marker="$\u266a$", ls="", color=C_PINK, ms=7, label="pink noise played", clip_on=False)
    ax_s.set_ylim(0, top); ax_s.set_ylabel("%")
    ax_s.set_title("Sleep spindle detector (only during light sleep N2 and deep sleep N3)", loc="left", fontsize=9.4, pad=24)
    ax_s.legend(loc="upper right", ncol=4, fontsize=7.0, framealpha=0.9)
    ax_s.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M")); ax_s.set_xlabel("clock time")
    for a in (ax_tl, ax_d): plt.setp(a.get_xticklabels(), visible=False)
    for a in (ax_tl, ax_d, ax_s): a.grid(alpha=0.2, axis="x"); a.set_xlim(X(0), X(len(pred) * EPOCH_SEC))
    ax_d.grid(alpha=0.2); ax_s.grid(alpha=0.2)

    # 5. summary in plain words
    in_bed = len(pred) * EPOCH_SEC / 60; sleep_ep = np.where(pred > 0)[0]
    tst = len(sleep_ep) * EPOCH_SEC / 60
    lines = [("Recording", f"{clock(0)[:5]} to {clock(len(pred) * EPOCH_SEC)[:5]}"),
             ("Time in bed", _fmt_dur(in_bed)),
             ("Total sleep time", _fmt_dur(tst)),
             ("Sleep efficiency", f"{100 * tst / in_bed:.0f}%  (asleep / in bed)"),
             ("Fell asleep after", _fmt_dur(sleep_ep[0] * EPOCH_SEC / 60) if len(sleep_ep) else "never")]
    for k in [0, 1, 2, 3, 4]:
        mins = (pred == k).sum() * EPOCH_SEC / 60
        exp = f"   expert {_fmt_dur((labels == k).sum() * EPOCH_SEC / 60)}" if labels is not None else ""
        lines.append((STAGE_NAMES[k], f"{_fmt_dur(mins)}{exp}"))
    sc = out.get("scores", {})
    if "accuracy" in sc:
        lines.append(("Agreement with expert", f"{100 * sc['accuracy']:.0f}%  (kappa {sc['kappa']:.2f})"))
    lines += [("Deep sleep markers", f"{int(S.n3_marker.sum())}  ({int(S.n3_marker.sum()) * STREAM_STEP_SEC / 60:.0f} min marked)"),
              ("Spindle markers", f"{int(S.spindle_marker.sum())}"),
              ("Pink noise cues", f"{len(out['pink'])}  (50 ms bursts)"),
              ("Deep sleep rule", f"Delta >= {100*thd:.0f}%, {N3_MIN_CONSEC} windows, N3"),
              ("Spindle rule", f"Sigma >= {100*ths:.0f}%, N2 or N3"),
              ("Model", out["model"])]
    ax_sum.axis("off")
    ax_sum.set_title(f"Night summary  ({rec['rec']})", loc="left", fontsize=10.1, weight="bold")
    for k, (a, b) in enumerate(lines):
        y = 0.98 - k * (0.98 / len(lines))
        ax_sum.text(0.0, y, a, fontsize=8.2, color="#666666", va="top", transform=ax_sum.transAxes)
        ax_sum.text(0.47, y, b, fontsize=8.2, color="#191919", va="top", transform=ax_sum.transAxes,
                    weight="bold" if a in ("Total sleep time", "Agreement with expert") else "normal")

    # 7. accuracy panel
    ax_acc_t.set_title("How accurate is SomniLoop?", loc="left", fontsize=10.1, weight="bold")
    SHORT = {0: "Awake", 1: "Light N1", 2: "Light N2", 3: "Deep N3", 4: "REM"}
    if labels is not None:
        a = simple_accuracy(labels, pred)
        ks = [0, 1, 2, 3, 4]
        vals = [a["per_stage"][k] or 0 for k in ks]
        ax_acc.barh(range(len(ks)), vals, color=[STAGE_COLORS[k] for k in ks], height=0.6)
        for i, k in enumerate(ks):
            if a["per_stage"][k] is None:
                ax_acc.text(1.5, i, stage_note(a, k), va="center", fontsize=7, color="#666666", style="italic")
            else:
                ax_acc.text(a["per_stage"][k] + 1.5, i, f"{a['per_stage'][k]:.0f}%", va="center", fontsize=7)
        ax_acc.set_yticks(range(len(ks))); ax_acc.set_yticklabels([SHORT[k] for k in ks], fontsize=7.8)
        ax_acc.invert_yaxis(); ax_acc.set_xlim(0, 112); ax_acc.set_xticks([0, 25, 50, 75, 100])
        ax_acc.set_xlabel("% found", fontsize=7.0)
        for sp_ in ("top", "right"): ax_acc.spines[sp_].set_visible(False)
        ax_acc_t.text(0, 0.95, f"Agreed with the sleep expert on {a['agree']:.0f} of every 100\nthirty second pieces of the night.",
                      transform=ax_acc_t.transAxes, fontsize=8.6, va="top")
        ax_acc_t.text(0, 0.05, f"Rating: {a['rating']}   (kappa {a['kappa']:.2f})", transform=ax_acc_t.transAxes,
                      fontsize=9.4, weight="bold", color="#0e3d7e", va="bottom")
        ax_acc.set_title("Each stage: how much of it SomniLoop found", loc="left", fontsize=7.8, color="#666666")
        ax_acc.grid(alpha=0.2, axis="x")
    else:
        ax_acc.axis("off")
        ax_acc_t.text(0, 0.5, "No expert hypnogram for this night,\nso accuracy cannot be measured.", transform=ax_acc_t.transAxes, fontsize=8.6)

    # 8. spindle close up with the pink noise cue
    pk = out["pink"]
    ax_c1.set_title("Spindle close up: pink noise after the peak", loc="left", fontsize=9.4)
    if len(pk):
        pk2 = pk[pk.stage_gate == 2] if (pk.stage_gate == 2).any() else pk
        r = pk2.loc[pk2.peak_uv.idxmax()]
        c0 = max(0.0, r.peak_t - 3); c1 = c0 + 6; j0, j1 = int(c0 * sf), int(c1 * sf)
        tt2 = np.arange(j0, j1) / sf - r.cue_t
        eeg_c = rec["raw"].get_data(picks=CH_EEG, start=j0, stop=j1)[0] * 1e6
        ax_c1.plot(tt2, eeg_c, lw=0.7, color=C_RAW); ax_c1.set_ylabel("Brain\n(EEG, µV)")
        ax_c2.plot(tt2, out["sigma_wave"][j0:j1], lw=0.6, color="#84b9f3", label="spindle band 11 to 16 Hz")
        ax_c2.plot(tt2, out["sigma_env"][j0:j1], lw=1.8, color="#00b894", label="spindle strength (envelope)")
        ax_c2.plot(r.peak_t - r.cue_t, r.peak_uv, "o", color="#00b894", ms=8, label="spindle peak")
        for a_ in (ax_c1, ax_c2):
            a_.axvline(0, color=C_PINK, lw=2.2)
            a_.grid(alpha=0.2)
        ax_c1.text(0.02, 0.97, "♪ pink noise played", color=C_PINK, weight="bold", fontsize=8.6,
                   transform=ax_c1.get_xaxis_transform(), va="top")
        ax_c2.legend(loc="lower left", fontsize=6.6, framealpha=0.9)
        ax_c2.set_ylabel("µV"); ax_c2.set_xlabel(f"seconds around the cue at {clock(r.cue_t)}  "
                                                 f"(played {r.latency_ms:.0f} ms after the peak)")
    else:
        ax_c1.axis("off"); ax_c2.axis("off")
        ax_c1.text(0, 0.5, "No pink noise cue this night", transform=ax_c1.transAxes, fontsize=8.6)

    # 6. cue log
    ev = cue_events(out)
    ev_out = ev.assign(start=[clock(t) for t in ev.t_start], end=[clock(t) for t in ev.t_end])
    ev_out[["start", "end", "cue", "stage", "duration_s", "delta_pct", "sigma_pct", "peak_uv"]].round(2).to_csv(
        os.path.join(OUT_DIR, "logs", f"{rec['rec']}_cue_events.csv"), index=False)
    ax_log.axis("off")
    shown = ev_out.tail(DASH_TABLE_ROWS)
    ax_log.set_title(f"Cue log (last {len(shown)} of {len(ev_out)} cues)", loc="left", fontsize=9.4)
    ax_log.text(0, -0.02, f"full list: logs/{rec['rec']}_cue_events.csv", transform=ax_log.transAxes, fontsize=6.6, color="#666666", va="top")
    if len(shown):
        cell = [[r.start, "\u266a Pink" if r.cue == "Pink noise" else r.cue,
                 r.stage.split("(")[-1].rstrip(")") if "(" in r.stage else r.stage,
                 f"{1000 * r.duration_s:.0f} ms" if r.duration_s < 1 else f"{r.duration_s:.0f} s",
                 "" if np.isnan(r.delta_pct) else f"{r.delta_pct:.0f}%", f"{r.sigma_pct:.0f}%"] for r in shown.itertuples()]
        tb = ax_log.table(cellText=cell, colLabels=["Time", "Cue", "Stage", "Length", "Delta", "Sigma"],
                          loc="upper center", cellLoc="center", colLoc="center", colWidths=[0.21, 0.25, 0.12, 0.16, 0.13, 0.13])
        tb.auto_set_font_size(False); tb.set_fontsize(7.5); tb.scale(1, 1.25)
        for (r_, c_), cl in tb.get_celld().items():
            cl.set_edgecolor("#dddddd")
            if r_ == 0: cl.set_facecolor("#efefef"); cl.set_text_props(weight="bold")
    else:
        ax_log.text(0.5, 0.5, "No cues this night", ha="center", transform=ax_log.transAxes)

    fig.suptitle("SomniLoop night dashboard", fontsize=12.5, weight="bold", x=0.06, ha="left", y=0.985)
    path = os.path.join(OUT_DIR, "plots", f"{rec['rec']}_dashboard.png")
    for a_ in fig.axes:
        a_.tick_params(labelsize=7.5); a_.xaxis.label.set_size(8); a_.yaxis.label.set_size(8)
    fig.savefig(path, dpi=160, bbox_inches="tight")
    if keep_open and SHOW:
        try: plt.get_current_fig_manager().window.state("zoomed")    # maximise the window (TkAgg on Windows)
        except Exception: pass
    print("  dashboard saved:", path)
    if keep_open and SHOW: KEEP_FIGS.add(fig.number)
    else: plt.close(fig)
    return fig


# ==============================================================================
# ### Run the agent on the test nights
#
# N_PLOT controls how many test nights get the full set of plots (all of them still get CSV logs and scores). Set it to None to plot every test night.
# ==============================================================================

if not PREDICT:   # training run only: evaluate all test nights
    N_PLOT = 3
    test_rows = pairs[pairs.split == "test"].reset_index(drop=True)
    DASH_REC = ARGS.rec or test_rows.rec.iloc[0]
    if DASH_REC not in set(test_rows.rec): print(f"--rec {DASH_REC} is not a test night; using {test_rows.rec.iloc[0]}"); DASH_REC = test_rows.rec.iloc[0]
    summary = []
    for i, row in test_rows.iterrows():
        show = N_PLOT is None or i < N_PLOT
        out = somniloop_agent(row.psg, row.hyp, show=show, open_dashboard=(row.rec == DASH_REC))
        summary.append(dict(rec=row.rec, **out.get("scores", {}), n3_markers=int(out["S"].n3_marker.sum()),
                            spindle_markers=int(out["S"].spindle_marker.sum()), yasa_spindles=len(out["spindles"]),
                            mean_latency_ms=out["S"].latency_ms.mean()))
        print(row.rec, {k: round(v, 3) for k, v in summary[-1].items() if isinstance(v, float)})
        _a = simple_accuracy(out["rec"]["labels"][: len(out["epoch_pred"])], out["epoch_pred"])
        print(f"   {row.rec}: agreed with the expert on {_a['agree']:.0f} of every 100 pieces, rating {_a['rating']}, {len(out['pink'])} pink noise cues")
    SUMMARY = pd.DataFrame(summary).round(3)
    SUMMARY.to_csv(os.path.join(OUT_DIR, "logs", "test_summary.csv"), index=False)
    print("\nTest summary (mean, std):\n", SUMMARY.describe().loc[["mean", "std"]].to_string())

    # Show the cue log of the last processed night (first 15 cues)
    print("\nFirst cues of", out["rec"]["rec"], ":\n", pd.read_csv(os.path.join(OUT_DIR, "logs", f"{out['rec']['rec']}_cues.csv")).head(15).to_string(index=False))


# ==============================================================================
# ## 13. Prediction mode: test the trained agent on any night (no retraining)
#
#   python somniloop.py --random                       pick a random night NOT used for training
#   python somniloop.py --psg "C:\path\SC4xxxE0-PSG.edf"  analyse one file (hypnogram found automatically)
#   python somniloop.py --psg file.edf --hyp hyp.edf    give the hypnogram explicitly
#
# It loads the model and thresholds saved by the training run (OUT_DIR/models and OUT_DIR/config.json),
# shows the night dashboard and, when a hypnogram is available, reports how accurate the agent was.
# ==============================================================================

def find_hypnogram(psg_path):
    key = os.path.basename(psg_path)[:6]
    hits = sorted(glob.glob(os.path.join(os.path.dirname(psg_path), key + "*Hypnogram.edf")))
    return hits[0] if hits else None

def accuracy_report(out):
    rec = out["rec"]; y = rec["labels"][: len(out["epoch_pred"])]; p = out["epoch_pred"]; m = y >= 0
    y, p = y[m], p[m]
    acc, kap, f1 = accuracy_score(y, p), cohen_kappa_score(y, p), f1_score(y, p, average="macro", labels=range(5))
    verdict = "excellent" if kap > 0.8 else "good" if kap > 0.6 else "moderate" if kap > 0.4 else "weak"
    print_simple_accuracy(f"HOW ACCURATE WAS SOMNILOOP ON {rec['rec']}? (in simple words)", y, p)
    cc = confusion_counts(y, p); mc = marker_counts(out["S"], out.get("pink"))
    print("\n  TP / FP / FN / TN per stage (30 s epochs). TP = both said the stage, FP = false alarm, FN = missed, TN = both said another stage:")
    print_counts(cc, "stage")
    print("\n  Cue markers (per 5 s window):")
    print_counts(mc, "marker")
    cc.round(2).to_csv(os.path.join(OUT_DIR, "logs", f"{rec['rec']}_stage_tp_fp_fn_tn.csv"), index=False)
    mc.round(2).to_csv(os.path.join(OUT_DIR, "logs", f"{rec['rec']}_marker_tp_fp_fn_tn.csv"), index=False)
    print("\n" + "=" * 70)
    print(f"TECHNICAL DETAILS FOR {rec['rec']}  (compared with the expert hypnogram)")
    print("=" * 70)
    print(f"  Epochs compared       : {len(y)} x 30 s  ({len(y) * EPOCH_SEC / 3600:.1f} h)")
    print(f"  Accuracy              : {100 * acc:.1f}%  of 30 s epochs got the same stage as the expert")
    print(f"  Cohen's kappa         : {kap:.2f}  ({verdict} agreement; two human experts usually reach about 0.75)")
    print(f"  Macro F1              : {f1:.2f}  (average over the 5 stages, rare N1 counts as much as N2)")
    print("\n  Per stage (recall = how much of the expert's stage SomniLoop found):")
    print(classification_report(y, p, labels=range(5), target_names=[STAGE_NAMES[k] for k in range(5)], digits=2, zero_division=0))
    cm = confusion_matrix(y, p, labels=range(5))
    print("  Confusion matrix in plain words:")
    for k in range(5):
        tot = cm[k].sum()
        if tot == 0: continue
        parts = [f"{100 * cm[k, j] / tot:.0f}% {STAGE_NAMES[j]}" for j in np.argsort(-cm[k]) if cm[k, j] > 0][:3]
        print(f"    When the expert said {STAGE_NAMES[k]:<18} ({tot * EPOCH_SEC / 60:5.0f} min), SomniLoop said: " + ", ".join(parts))
    fig, ax = plt.subplots(1, 2, figsize=(14, 5.5))
    names = ["Awake", "N1", "N2", "Deep N3", "REM"]
    ConfusionMatrixDisplay(cm, display_labels=names).plot(ax=ax[0], cmap="Blues", colorbar=False, values_format="d")
    ax[0].set_title("Number of 30 s epochs"); ax[0].set_xlabel("SomniLoop said"); ax[0].set_ylabel("Expert said")
    cmn = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    ConfusionMatrixDisplay(cmn, display_labels=names).plot(ax=ax[1], cmap="Blues", colorbar=False, values_format=".0%")
    ax[1].set_title("Share of each expert stage"); ax[1].set_xlabel("SomniLoop said"); ax[1].set_ylabel("Expert said")
    fig.suptitle(f"{rec['rec']}: accuracy {100*acc:.0f}%, kappa {kap:.2f}, macro F1 {f1:.2f}", weight="bold")
    plt.tight_layout(); path = os.path.join(OUT_DIR, "plots", f"{rec['rec']}_confusion.png"); fig.savefig(path, dpi=130); plt.close(fig)
    rep = dict(rec=rec["rec"], accuracy=acc, kappa=kap, macro_F1=f1, epochs=int(len(y)), model=out["model"])
    pd.DataFrame([rep]).round(4).to_csv(os.path.join(OUT_DIR, "logs", f"{rec['rec']}_accuracy.csv"), index=False)
    print(f"  Confusion matrix saved: {path}")
    return rep

def run_predict():
    global THRESHOLDS
    cfg_path = os.path.join(OUT_DIR, "config.json")
    if not os.path.exists(cfg_path):
        sys.exit(f"No trained SomniLoop found in {OUT_DIR}. Run 'python somniloop.py' once (training run) first.")
    with open(cfg_path) as f: cfg = json.load(f)
    THRESHOLDS = cfg["thresholds"]
    model = ARGS.model or cfg.get("final_model", FINAL_MODEL)
    if model != "YASA pretrained" and not os.path.exists(os.path.join(OUT_DIR, "models", f"{model}.joblib")):
        sys.exit(f"Model file {model}.joblib not found in {os.path.join(OUT_DIR, 'models')}. Run the training run first.")
    train_subj = {r[3:5] for r in cfg.get("train_recordings", [])}
    if ARGS.random:
        allp = find_pairs(DATA_DIR)
        cand = allp[~allp.subject.isin(train_subj)]
        if cand.empty: sys.exit("Every night in DATA_DIR belongs to a training subject; nothing fair to test.")
        row = cand.sample(1, random_state=ARGS.seed).iloc[0]
        psg, hyp = row.psg, row.hyp
        print(f"\nRandom pick: {row.rec} (subject {row.subject}, night {row.night}); "
              f"{len(cand)} of {len(allp)} nights are eligible (training subjects {sorted(train_subj)} excluded)")
    else:
        psg = ARGS.psg
        if not os.path.exists(psg): sys.exit(f"File not found: {psg}")
        hyp = ARGS.hyp or find_hypnogram(psg)
        if hyp is None: print("No hypnogram found next to the PSG: showing predictions only (no accuracy check).")
        if hyp is not None and os.path.basename(psg)[3:5] in train_subj:
            print(f"WARNING: subject {os.path.basename(psg)[3:5]} was used for TRAINING, so this accuracy will look better than it really is.")
    print(f"Model: {model} | thresholds: Delta {THRESHOLDS['rel_delta']['threshold']:.3f}, Sigma {THRESHOLDS['rel_sigma']['threshold']:.3f}")
    print("PSG:", psg); print("Hypnogram:", hyp)
    t0 = time.time()
    out = somniloop_agent(psg, hyp, model_name=model, show=False, open_dashboard=True)
    print(f"Analysed in {time.time() - t0:.0f} s")
    if hyp is not None:
        accuracy_report(out)
    else:
        p = out["epoch_pred"]
        print("\nPredicted time in each stage:")
        for k in range(5): print(f"    {STAGE_NAMES[k]:<18} {_fmt_dur((p == k).sum() * EPOCH_SEC / 60)}")
    print(f"\nCue log: {os.path.join(OUT_DIR, 'logs', out['rec']['rec'] + '_cue_events.csv')}")
    return out

if PREDICT and not LIBRARY:
    out = run_predict(); DASH_REC = out["rec"]["rec"]


# ==============================================================================
# ## 11. Live streaming demo (S1)
#
# This replays a test night as if it were arriving live from the amplifier. Every 5 s of EEG is pushed into the same causal streamer, the stage gate is taken from the last completed 30 s epoch, and the display refreshes with the latest 30 s of raw EEG, the Delta and Sigma output waves, the threshold lines and any marker that fires. SPEED sets how many times faster than real time the replay runs. Start the replay at a point that contains N2/N3 so markers appear quickly.
# ==============================================================================

def live_demo(out, start_min=None, n_windows=36, speed=20.0):
    # Replays a test night as if it were arriving live: one Matplotlib window updated every 5 s window
    rec = out["rec"]; sf = rec["sf"]; eeg = rec["raw"].get_data(picks=CH_EEG)[0] * 1e6
    if start_min is None:   # start 1 minute before the first deep sleep marker
        first = out["S"][out["S"].n3_marker]
        start_min = max(0, (first.t_end.iloc[0] / 60 - 1)) if len(first) else 0
    i_start = int(start_min * 60 * sf); step = int(STREAM_STEP_SEC * sf)
    st = CausalBandPowerStreamer(sf)
    st.push(eeg[max(0, i_start - int(60 * sf)):i_start])   # warm up filter state with the previous 60 s
    hist, run, pink_hist = [], 0, []
    thd, ths = THRESHOLDS["rel_delta"]["threshold"], THRESHOLDS["rel_sigma"]["threshold"]
    if SHOW: plt.ion()
    fig, ax = plt.subplots(3, 1, figsize=(14, 7.5))
    for n in range(n_windows):
        a = i_start + n * step
        if a + step > len(eeg): break
        res, _, _ = st.push(eeg[a:a + step])
        for r in res:
            gate_ep = int((a + step) / sf // EPOCH_SEC) - GATE_LAG_EPOCHS
            gate = out["epoch_pred"][min(gate_ep, len(out["epoch_pred"]) - 1)] if gate_ep >= 0 else -1
            run = run + 1 if r["rel_delta"] >= thd else 0
            r.update(t=(a + step) / sf, gate=gate, n3=(run >= N3_MIN_CONSEC) and gate in N3_GATE_STAGES,
                     sp=(r["rel_sigma"] >= ths) and gate in SPINDLE_GATE_STAGES)
            hist.append(r)
            cue = ("DEEP SLEEP CUE " if r["n3"] else "") + ("SPINDLE CUE" if r["sp"] else "")
            pk_now = out["pink"][(out["pink"].cue_t > a / sf) & (out["pink"].cue_t <= (a + step) / sf)]
            for _ in range(len(pk_now)):
                cue += "  \u266a PINK NOISE"
                if ARGS.sound: play_pink()
            pink_hist.extend(pk_now.cue_t.tolist())
            print(f"  live t={r['t']/60:7.2f} min  gate={STAGES[gate] if gate >= 0 else '-':>3}  "
                  f"relDelta={r['rel_delta']:.3f}  relSigma={r['rel_sigma']:.3f}  {cue}")
        H = pd.DataFrame(hist); tnow = (a + step) / sf
        lo = max(0, int((tnow - 30) * sf)); seg_t = np.arange(lo, a + step) / sf
        for x in ax: x.cla()
        ax[0].plot(seg_t, eeg[lo:a + step], lw=0.5, color=C_RAW); ax[0].set_title(
            f"LIVE {CH_EEG}  t = {tnow/60:.1f} min  |  stage gate: {STAGES[H.gate.iloc[-1]] if H.gate.iloc[-1] >= 0 else '-'}"
            + ("   DEEP SLEEP CUE" if H.n3.iloc[-1] else "") + ("   SPINDLE CUE" if H.sp.iloc[-1] else ""))
        ax[0].set_ylabel("µV")
        for tp in pink_hist:
            if tp >= seg_t[0]: ax[0].axvline(tp, color=C_PINK, lw=2); ax[0].text(tp, 0.95, " \u266a pink noise", color=C_PINK, transform=ax[0].get_xaxis_transform(), va="top")
        ax[1].plot(H.t / 60, H.rel_delta, "-o", ms=3, color=C_N3); ax[1].axhline(thd, color=C_THR, ls="--")
        ax[1].plot(H.t[H.n3] / 60, H.rel_delta[H.n3], "v", color=C_N3, ms=11); ax[1].set_ylabel("rel. Delta"); ax[1].set_ylim(0, 1)
        ax[2].plot(H.t / 60, H.rel_sigma, "-o", ms=3, color=C_SP); ax[2].axhline(ths, color=C_THR, ls="--")
        ax[2].plot(H.t[H.sp] / 60, H.rel_sigma[H.sp], "o", color=C_SP, ms=11, mfc="none", mew=2); ax[2].set_ylabel("rel. Sigma")
        ax[2].set_xlabel("minutes"); [x.grid(alpha=0.2) for x in ax]
        fig.tight_layout()
        if SHOW: plt.pause(STREAM_STEP_SEC / speed)
    fig.savefig(os.path.join(OUT_DIR, "plots", f"{rec['rec']}_live_last_frame.png"), dpi=120)
    if SHOW: plt.ioff()
    log = pd.DataFrame(hist); log.to_csv(os.path.join(OUT_DIR, "logs", f"{rec['rec']}_live_replay.csv"), index=False)
    return log

if LIVE:
    live_log = live_demo(out, n_windows=ARGS.live_windows, speed=20)
    print("live replay log saved:", os.path.join(OUT_DIR, "logs", f"{out['rec']['rec']}_live_replay.csv"))


# ==============================================================================
# ## 12. Use the trained agent on a new file
#
# After the cells above have run once (models and thresholds are saved in OUT_DIR), any new PSG can be analysed with one line. The hypnogram is optional.
#
# python
# res = somniloop_agent(r"C:\temp\neuro\new_night\SC4xxxE0-PSG.edf")          # no labels
# res = somniloop_agent(psg_path, hyp_path, model_name="RandomForest")             # compare another model
#
#
# Everything written to OUT_DIR:
#
# | File | Content |
# |---|---|
# | config.json | full signal processing specification and learned thresholds |
# | split.csv | which nights were train / test |
# | models/*.joblib | trained Random Forest, LightGBM, YASA+XGBoost |
# | logs/model_comparison.csv, per_night_scores.csv, test_summary.csv | evaluation metrics |
# | logs/<rec>_windows.csv | every 5 s window: time, band powers, stage, markers |
# | logs/<rec>_cues.csv | timestamped cue log (only windows where a marker fired) |
# | plots/*.png | confusion matrix, threshold calibration, overview and zoom timelines |
#
# Known limitations (worth stating to the judges): the YASA features use smoothing over neighbouring epochs and whole night normalisation, so the 30 s stager is near real time rather than strictly causal; the 5 s band power and marker engine itself is strictly causal. Sleep-EDF has no expert spindle annotations, so spindle markers are validated against YASA's detector and against the N2/N3 labels rather than against hand marked spindles.
# ==============================================================================


if not LIBRARY: print("\nDone. All outputs are in", OUT_DIR)
if SHOW:
    print(f"Showing the dashboard of {DASH_REC}. Close the window to exit.")
    plt.show()
