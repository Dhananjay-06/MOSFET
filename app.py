# SomniLoop web dashboard (Streamlit)
#
# Run from the folder that holds somniloop.py, after one training run (python somniloop.py):
#     streamlit run app.py
# The browser opens at http://localhost:8501
#
# It reuses somniloop.py (same features, model, thresholds, cue rules) and never retrains.

import os, sys, time, tempfile, glob, json
os.environ["SOMNI_LIBRARY"] = "1"          # import somniloop.py as a library (no training, no windows)
import matplotlib; matplotlib.use("Agg")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
from plotly.subplots import make_subplots

st.set_page_config(page_title="SomniLoop dashboard", page_icon="🌙", layout="wide")
APP_VERSION = "v12 (2026-11-29, timestamped event log)"

# ------------------------------------------------------------------ version check (before importing!)
HERE = os.path.dirname(os.path.abspath(__file__))
_sl_path = os.path.join(HERE, "somniloop.py")
_needed = ["SOMNI_LIBRARY", "def pink_noise_cues", "def simple_accuracy", "def stage_note", "def main_sleep_period",
           "def find_hypnogram", "def cue_events", "def confusion_counts", "def marker_counts", "def overall_metrics"]
if not os.path.exists(_sl_path):
    st.error("somniloop.py was not found next to app.py. Put both files in the same folder.")
    st.stop()
_txt = open(_sl_path, encoding="utf-8", errors="ignore").read()
_missing = [n.replace("def ", "") for n in _needed if n not in _txt]
if _missing:
    st.error("Your somniloop.py is an older version that does not match this app "
             f"(missing: {', '.join(_missing)}). Replace it with the latest somniloop.py from the project folder, "
             "keep it next to app.py, then reload this page. Your trained model and outputs do not need to change.")
    st.stop()


@st.cache_resource(show_spinner="Loading the SomniLoop engine ...")
def load_engine():
    import somniloop as sl
    return sl

sl = load_engine()
STAGE_ORDER = [0, 4, 1, 2, 3]                     # Awake, REM, N1, N2, N3 (top to bottom)
SHORT = {0: "Awake", 1: "Light N1", 2: "Light N2", 3: "Deep N3", 4: "REM"}
PINK, N3C, SPC, THR = "#e24d8b", "#4f7fe0", "#00b894", "#dc3c3d"
# mid tone colors that stay visible on both the light and the dark Streamlit theme (no black or very dark traces)
EEG_C, EOG_C, EMG_C = "#3d9bff", "#9b7bff", "#3cc35a"
SC = {0: "#f2a600", 1: "#9dc8f7", 2: "#257de0", 3: "#4f6fe0", 4: "#ee7fac"}

# ------------------------------------------------------------------ trained model
cfg_path = os.path.join(sl.OUT_DIR, "config.json")
if not os.path.exists(cfg_path):
    st.error(f"No trained SomniLoop found in {sl.OUT_DIR}. Run `python somniloop.py` once (training run), then reload this page.")
    st.stop()
CFG = json.load(open(cfg_path))
TRAIN_SUBJ = {r[3:5] for r in CFG.get("train_recordings", [])}
models = [m for m in ["YASA+XGBoost", "RandomForest", "LightGBM"] if os.path.exists(os.path.join(sl.OUT_DIR, "models", f"{m}.joblib"))]
models.append("YASA pretrained")

# ------------------------------------------------------------------ sidebar: choose a night
st.sidebar.title("🌙 SomniLoop")
st.sidebar.caption(f"App version {APP_VERSION}")
st.sidebar.caption("Sleep stage detection and closed loop cueing")
src = st.sidebar.radio("Recording", ["From my data folder", "Upload EDF files"])
psg_path = hyp_path = None
if src == "From my data folder":
    data_dir = st.sidebar.text_input("Data folder", sl.DATA_DIR)
    pairs = sl.find_pairs(data_dir) if os.path.isdir(data_dir) else pd.DataFrame()
    psgs = sorted(glob.glob(os.path.join(data_dir, "*PSG.edf"))) if os.path.isdir(data_dir) else []
    if not psgs:
        st.sidebar.warning("No *-PSG.edf files in this folder.")
    else:
        def label(p):
            k = os.path.basename(p)[:6]
            tag = "  (training person)" if k[3:5] in TRAIN_SUBJ else ""
            return f"{k}{tag}"
        psg_path = st.sidebar.selectbox("Night", psgs, format_func=label)
        hyp_path = sl.find_hypnogram(psg_path)
        st.sidebar.caption("Hypnogram: " + (os.path.basename(hyp_path) if hyp_path else "none found (predictions only)"))
else:
    up_psg = st.sidebar.file_uploader("PSG file (*-PSG.edf)", type=["edf"])
    up_hyp = st.sidebar.file_uploader("Hypnogram (optional, *-Hypnogram.edf)", type=["edf"])
    if up_psg is not None:
        tmp = os.path.join(tempfile.gettempdir(), "somniloop_uploads"); os.makedirs(tmp, exist_ok=True)
        psg_path = os.path.join(tmp, up_psg.name); open(psg_path, "wb").write(up_psg.getbuffer())
        if up_hyp is not None:
            hyp_path = os.path.join(tmp, up_hyp.name); open(hyp_path, "wb").write(up_hyp.getbuffer())
model = "YASA+XGBoost" if "YASA+XGBoost" in models else models[0]      # one model only: YASA features + XGBoost
st.sidebar.caption(f"Model: {model}")
go_btn = st.sidebar.button("Analyse night", type="primary", use_container_width=True, disabled=psg_path is None)

if psg_path and os.path.basename(psg_path)[3:5] in TRAIN_SUBJ and hyp_path:
    st.sidebar.warning("This person was used for training, so the accuracy will look better than it really is.")

# ------------------------------------------------------------------ session log (what the user and the app did, with wall clock time)
if "session_log" not in st.session_state:
    st.session_state["session_log"] = []
def slog(event, details=""):
    st.session_state["session_log"].append(dict(wall_clock=time.strftime("%Y-%m-%d %H:%M:%S"), event=event, details=details))
if not st.session_state["session_log"]:
    slog("App started", f"version {APP_VERSION}, output folder {sl.OUT_DIR}")
    slog("Model loaded", f"{'YASA+XGBoost' if 'YASA+XGBoost' in models else models[0]} with thresholds from config.json: "
         f"Delta {100 * CFG['thresholds']['rel_delta']['threshold']:.1f}%, Sigma {100 * CFG['thresholds']['rel_sigma']['threshold']:.1f}%")

# ------------------------------------------------------------------ analysis (cached)
@st.cache_resource(show_spinner=False, max_entries=4)
def analyse(psg, hyp, model_name, version=APP_VERSION):   # version in the cache key: a new app.py never reuses old results
    sl.THRESHOLDS = CFG["thresholds"]
    return sl.somniloop_agent(psg, hyp, model_name=model_name, save=True, show=False, open_dashboard=False)

if go_btn:
    st.session_state["job"] = (psg_path, hyp_path, model)
    slog("Analyse night pressed", f"PSG {os.path.basename(psg_path)}, hypnogram {os.path.basename(hyp_path) if hyp_path else 'none'}, model {model}")
if "job" not in st.session_state:
    st.title("SomniLoop sleep dashboard")
    st.info("Pick a night in the sidebar and press **Analyse night**. It takes about 20 to 60 seconds per night.")
    st.markdown("""
**What you will see**
1. Key numbers for the night: sleep time, efficiency, time in each stage, cues, accuracy.
2. An interactive sleep timeline (zoom with the mouse), the deep sleep and spindle detectors with their thresholds and markers.
3. A raw signal viewer, a filterable cue log, the accuracy in simple words and a live replay.
""")
    st.stop()

job = st.session_state["job"]
with st.spinner(f"Analysing {os.path.basename(job[0])[:6]} with {job[2]} ..."):
    try:
        _t0 = time.time()
        out = analyse(*job)
        if go_btn:
            _r = out["rec"]
            slog("EDF loaded", f"{os.path.basename(job[0])}: channels {', '.join(_r['raw'].ch_names)}, {_r['sf']:.0f} Hz, "
                 f"{_r['n_epochs']} epochs of 30 s ({_r['n_epochs'] * sl.EPOCH_SEC / 3600:.2f} h after trimming daytime wake)")
            slog("Analysis finished", f"{time.time() - _t0:.1f} s: staging, 5 s band power stream, cue engine, pink noise timing")
    except Exception as e:
        st.error(f"Could not analyse {os.path.basename(job[0])}: {type(e).__name__}: {e}")
        st.info("Check that the PSG file is a Sleep-EDF *-PSG.edf with the channels "
                f"{sl.CH_EEG}, {sl.CH_EOG} and {sl.CH_EMG}, and that the hypnogram belongs to the same night.")
        st.stop()
rec, pred, sf = out["rec"], out["epoch_pred"], out["rec"]["sf"]
labels = rec["labels"][: len(pred)] if rec["labels"] is not None else None
meas = rec["raw"].info["meas_date"]
BASE = (pd.Timestamp(meas).tz_localize(None) if meas is not None else pd.Timestamp("2000-01-01 22:00")) + pd.Timedelta(seconds=rec["offset_sec"])
T = lambda sec: BASE + pd.to_timedelta(np.asarray(sec, float), unit="s")

# ------------------------------------------------------------------ threshold sliders (recompute markers)
st.sidebar.divider()
st.sidebar.subheader("Cue thresholds")
st.sidebar.caption("Learned from the training nights. Move them to see how the markers change.")
d0, s0 = CFG["thresholds"]["rel_delta"]["threshold"], CFG["thresholds"]["rel_sigma"]["threshold"]
def _reset():
    st.session_state["d_thr"] = int(round(100 * d0)); st.session_state["s_thr"] = int(round(100 * s0))
if "d_thr" not in st.session_state: _reset()
d_thr = st.sidebar.slider("Deep sleep: slow wave (Delta) power ≥ %", 10, 100, step=1, key="d_thr") / 100
s_thr = st.sidebar.slider("Spindle: Sigma power ≥ %", 1, 80, step=1, key="s_thr") / 100
st.sidebar.button("Reset to learned thresholds", on_click=_reset)

@st.cache_data(show_spinner=False, max_entries=16)
def recompute(key, d_thr, s_thr):
    th = json.loads(json.dumps(CFG["thresholds"])); th["rel_delta"]["threshold"] = d_thr; th["rel_sigma"]["threshold"] = s_thr
    sl.THRESHOLDS = th
    base_cols = [c for c in ["t_start", "t_end", "delta_abs", "sigma_abs", "total_abs", "rel_delta", "rel_sigma",
                             "latency_ms", "epoch", "stage_true", "yasa_spindles_in_window"] if c in out["S"].columns]
    S = sl.cue_engine(out["S"][base_cols], pred)
    pk = sl.pink_noise_cues(S, out["sigma_env"], sf)
    sl.THRESHOLDS = CFG["thresholds"]
    return S, pk

S, PK = recompute(job, d_thr, s_thr)
if st.session_state.get("_thr_logged") != (job, d_thr, s_thr):
    if st.session_state.get("_thr_logged") is not None:
        slog("Thresholds changed", f"Delta {100 * d_thr:.0f}%, Sigma {100 * s_thr:.0f}%: {int(S.n3_marker.sum())} deep sleep windows, "
             f"{int(S.spindle_marker.sum())} spindle windows, {len(PK)} pink noise bursts")
    st.session_state["_thr_logged"] = (job, d_thr, s_thr)

# ------------------------------------------------------------------ night event log (every event of the night with its timestamp)
@st.cache_data(show_spinner=False, max_entries=8)
def night_events(key, d_thr, s_thr, _S, _PK, _pred, _labels):
    rows = []
    def add(t, event, details="", stage=None, w=None):
        ep = min(int(max(t - 1e-6, 0) // sl.EPOCH_SEC), len(_pred) - 1)
        rows.append(dict(t_sec=float(t), epoch=ep + 1, event=event,
                         stage=sl.STAGE_NAMES.get(int(_pred[ep] if stage is None else stage), "?"),
                         expert=(sl.STAGE_NAMES.get(int(_labels[ep]), "n/a") if _labels is not None and _labels[ep] >= 0 else "n/a"),
                         delta_pct=(100 * w.rel_delta if w is not None else np.nan), sigma_pct=(100 * w.rel_sigma if w is not None else np.nan),
                         details=details))
    add(0, "Recording start", f"{len(_pred)} epochs of 30 s, {len(_S)} windows of {sl.STREAM_STEP_SEC:.0f} s")
    for e in range(1, len(_pred)):
        if _pred[e] != _pred[e - 1]:
            add(e * sl.EPOCH_SEC, "Stage change", f"{sl.STAGE_NAMES[int(_pred[e - 1])]} to {sl.STAGE_NAMES[int(_pred[e])]}", stage=_pred[e])
    above = (_S.rel_delta.values >= d_thr)
    for name, m in [("Delta above threshold", above)]:
        on = np.where(np.diff(np.r_[0, m.astype(int)]) == 1)[0]; off = np.where(np.diff(np.r_[m.astype(int), 0]) == -1)[0]
        for a, b in zip(on, off):
            add(_S.t_start.iloc[a], name, f"for {(b - a + 1) * sl.STREAM_STEP_SEC:.0f} s", w=_S.iloc[a])
    for col, name in [("n3_marker", "Deep sleep cue"), ("spindle_marker", "Spindle cue")]:
        m = _S[col].values.astype(int)
        on = np.where(np.diff(np.r_[0, m]) == 1)[0]; off = np.where(np.diff(np.r_[m, 0]) == -1)[0]
        for a, b in zip(on, off):
            add(_S.t_start.iloc[a], name + " start", f"lasted {(b - a + 1) * sl.STREAM_STEP_SEC:.0f} s", w=_S.iloc[a])
            add(_S.t_end.iloc[b], name + " end", "", w=_S.iloc[b])
    for r in _PK.itertuples():
        wi = min(int(np.searchsorted(_S.t_end.values, r.cue_t)), len(_S) - 1)
        add(r.cue_t, "Pink noise burst", f"50 ms burst, spindle peak {r.peak_uv:.1f} µV, {r.latency_ms:.0f} ms after the peak", w=_S.iloc[wi])
    add(len(_pred) * sl.EPOCH_SEC, "Recording end", "")
    ev = pd.DataFrame(rows).sort_values(["t_sec", "event"], kind="stable").reset_index(drop=True)
    return ev

NEV = night_events(job, d_thr, s_thr, S, PK, pred, labels)
NEV.insert(0, "night_time", [T(t).strftime("%H:%M:%S") for t in NEV.t_sec])
NEV.insert(2, "elapsed", [f"{int(t // 3600)}:{int(t % 3600 // 60):02d}:{t % 60:04.1f}" for t in NEV.t_sec])

# ------------------------------------------------------------------ header + KPI tiles
st.title(f"SomniLoop night dashboard: {rec['rec']}")
st.caption(f"App version {APP_VERSION}")
st.caption(f"Model {job[2]}  ·  recording {T(0).strftime('%H:%M')} to {T(len(pred) * sl.EPOCH_SEC).strftime('%H:%M')}  ·  "
           + ("compared with the expert hypnogram" if labels is not None else "no hypnogram, predictions only"))

in_bed = len(pred) * sl.EPOCH_SEC / 60; tst = (pred > 0).sum() * sl.EPOCH_SEC / 60
sleep_ep = np.where(pred > 0)[0]
c = st.columns(6)
c[0].metric("Total sleep time", sl._fmt_dur(tst))
c[1].metric("Sleep efficiency", f"{100 * tst / in_bed:.0f}%", help="time asleep divided by time in bed")
c[2].metric("Fell asleep after", sl._fmt_dur(sleep_ep[0] * sl.EPOCH_SEC / 60) if len(sleep_ep) else "never")
c[3].metric("Deep sleep markers", int(S.n3_marker.sum()))
c[4].metric("Spindle markers", int(S.spindle_marker.sum()))
c[5].metric("Pink noise cues", len(PK))

acc = sl.simple_accuracy(labels, pred) if labels is not None else None
c = st.columns(6)
for i, k in enumerate([0, 1, 2, 3, 4]):
    mins = (pred == k).sum() * sl.EPOCH_SEC / 60
    c[i].metric(sl.STAGE_NAMES[k], sl._fmt_dur(mins))
    if labels is not None:
        c[i].caption(f"sleep expert: {sl._fmt_dur((labels == k).sum() * sl.EPOCH_SEC / 60)}")
if acc:
    c[5].metric("Agreement with expert", f"{acc['agree']:.0f} / 100", help=f"Cohen's kappa {acc['kappa']:.2f}")
    c[5].caption(f"rating: **{acc['rating']}**")
else:
    c[5].metric("Agreement with expert", "n/a"); c[5].caption("no hypnogram")

# ------------------------------------------------------------------ figures
def timeline_fig():
    rows = [("SomniLoop", pred)] + ([("Sleep expert", labels)] if labels is not None else [])
    fig = go.Figure(); shown = set()
    for name, st_ in rows:
        k = 0
        while k < len(st_):
            j = k
            while j + 1 < len(st_) and st_[j + 1] == st_[k]: j += 1
            if st_[k] >= 0:
                s_ = int(st_[k])
                fig.add_trace(go.Bar(y=[name], x=[(j - k + 1) * sl.EPOCH_SEC * 1000], base=[T(k * sl.EPOCH_SEC)],
                                     orientation="h", marker_color=SC[s_], name=sl.STAGE_NAMES[s_],
                                     legendgroup=str(s_), showlegend=s_ not in shown,
                                     hovertemplate=f"{name}: {sl.STAGE_NAMES[s_]}<br>%{{base|%H:%M}} for {(j - k + 1) * sl.EPOCH_SEC / 60:.1f} min<extra></extra>"))
                shown.add(s_)
            k = j + 1
    fig.update_layout(barmode="overlay", height=210, margin=dict(l=10, r=10, t=30, b=10), bargap=0.25,
                      title="Sleep timeline (what stage the person was in)", xaxis_type="date",
                      legend=dict(orientation="h", y=-0.25, traceorder="normal"))
    return fig

def detectors_fig():
    t = T(S.t_end.values); top_s = max(100 * S.rel_sigma.quantile(0.995) * 1.25, 100 * s_thr * 1.6)
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.12,
                        subplot_titles=("Deep sleep detector: slow wave (Delta) power, % of total",
                                        "Spindle detector: spindle band (Sigma) power, % of 4 to 30 Hz"))
    fig.add_trace(go.Scatter(x=t, y=100 * S.rel_delta, mode="lines", line=dict(width=1, color="#84b9f3"), name="Delta power"), 1, 1)
    fig.add_hline(y=100 * d_thr, line=dict(color=THR, dash="dash"), annotation_text=f"threshold {100*d_thr:.0f}%", row=1, col=1)
    m = S.n3_marker.values
    fig.add_trace(go.Scatter(x=t[m], y=np.full(m.sum(), 103), mode="markers", marker=dict(symbol="triangle-down", size=8, color=N3C),
                               name="deep sleep marker"), 1, 1)
    fig.add_trace(go.Scatter(x=t, y=100 * S.rel_sigma, mode="lines", line=dict(width=1, color=SPC), name="Sigma power"), 2, 1)
    fig.add_hline(y=100 * s_thr, line=dict(color=THR, dash="dash"), annotation_text=f"threshold {100*s_thr:.0f}%", row=2, col=1)
    m = S.spindle_marker.values
    fig.add_trace(go.Scatter(x=t[m], y=np.full(m.sum(), top_s * 0.97), mode="markers", marker=dict(size=5, color=SPC),
                               name="spindle marker"), 2, 1)
    if len(PK):
        fig.add_trace(go.Scatter(x=T(PK.cue_t.values), y=np.full(len(PK), top_s * 0.9), mode="markers",
                                   marker=dict(symbol="star", size=8, color=PINK), name="♪ pink noise played",
                                   customdata=np.c_[PK.peak_uv, PK.latency_ms],
                                   hovertemplate="pink noise %{x|%H:%M:%S}<br>peak %{customdata[0]:.1f} µV, %{customdata[1]:.0f} ms after peak<extra></extra>"), 2, 1)
    fig.update_yaxes(range=[0, 106], title="%", row=1, col=1); fig.update_yaxes(range=[0, top_s], title="%", row=2, col=1)
    fig.update_layout(height=520, margin=dict(l=10, r=10, t=40, b=10), legend=dict(orientation="h", y=-0.12), hovermode="x unified")
    return fig

# ------------------------------------------------------------------ tabs
tab5, tab2, tab1, tab3, tab7, tab4, tab6 = st.tabs(["⏱️ Real time", "〰️ Raw signals", "📈 Band power and markers",
                                                    "📋 Cue log", "🧾 Event log", "✅ Accuracy", "📄 Sleep report"])

def badge(txt):
    st.markdown(f"<div style='padding:6px 12px;border-radius:8px;background:rgba(61,155,255,0.15);border:1px solid rgba(61,155,255,0.5);"
                f"margin-bottom:10px'>{txt}</div>", unsafe_allow_html=True)

# per 5 s window: the expert stage of its epoch (for the band power check and the report)
win_ep = np.minimum(((S.t_end.values - 1e-6) // sl.EPOCH_SEC).astype(int), len(pred) - 1)
win_true = labels[win_ep] if labels is not None else None

with tab1:
    badge("Delta and Sigma band power on every 5 s window, the learned thresholds, and the deep sleep, spindle and ♪ pink noise markers.")
    st.plotly_chart(timeline_fig(), use_container_width=True)
    st.plotly_chart(detectors_fig(), use_container_width=True)
    st.caption("Tip: drag to zoom, double click to reset. Deep sleep markers need the Delta power above its threshold for "
               f"{sl.N3_MIN_CONSEC} windows in a row while SomniLoop says N3. Spindle markers need the Sigma power above its "
               "threshold during N2 or N3. Pink noise is played right after a spindle peak in the following 5 s.")
    st.markdown("**Band power per sleep stage**" + (" (expert labels)" if win_true is not None else " (SomniLoop labels, no hypnogram)"))
    ref = win_true if win_true is not None else pred[win_ep]
    vv = pd.DataFrame({"stage": ref, "Delta": 100 * S.rel_delta.values, "Sigma": 100 * S.rel_sigma.values})
    vv = vv[vv.stage >= 0].groupby("stage")[["Delta", "Sigma"]].mean().reindex(range(5))
    vf = make_subplots(rows=1, cols=2, subplot_titles=("Mean Delta power % (should be highest in N3)", "Mean Sigma power % (should be high in N2/N3)"))
    names_ = [SHORT[k] for k in range(5)]
    vf.add_trace(go.Bar(x=names_, y=vv.Delta, marker_color=[SC[k] for k in range(5)], showlegend=False), 1, 1)
    vf.add_trace(go.Bar(x=names_, y=vv.Sigma, marker_color=[SC[k] for k in range(5)], showlegend=False), 1, 2)
    vf.add_hline(y=100 * d_thr, line=dict(color=THR, dash="dash"), row=1, col=1)
    vf.add_hline(y=100 * s_thr, line=dict(color=THR, dash="dash"), row=1, col=2)
    vf.update_layout(height=320, margin=dict(l=10, r=10, t=40, b=10))
    st.plotly_chart(vf, use_container_width=True)
    st.caption("Dashed red line = threshold learned from the training nights. Delta should clear its threshold mainly in N3, "
               "which shows the filter pipeline tracks the real sleep stages.")

with tab2:
    badge("Raw EDF data: brain (EEG), eyes (EOG) and chin tone (EMG), cut into 30 s epochs.")
    total_min = len(pred) * sl.EPOCH_SEC / 60
    cc = st.columns([3, 1, 1])
    # default window: middle of the night's spindle cues, else middle of the first N2 block, else the middle of the night
    n2 = np.where(pred == 2)[0]
    default = (float(PK.cue_t.iloc[len(PK) // 2] / 60 - 0.25) if len(PK)
               else (n2[len(n2) // 2] * sl.EPOCH_SEC / 60 if len(n2) else total_min / 2))
    default = float(np.clip(default, 0.0, max(0.0, total_min - 0.5)))
    start_min = cc[0].slider("Start (minutes into the recording)", 0.0, max(0.0, total_min - 0.5), default, 0.25)
    win = cc[1].selectbox("Window", [10, 30, 60, 120, 300], index=1, format_func=lambda s: f"{s} s")
    style = cc[2].radio("Display", ["Interactive", "Simple image"], index=0,
                        help="Interactive lets you zoom and hover. Simple image is a static picture with a white background.")
    n_tot = rec["raw"].n_times
    i0 = int(np.clip(start_min * 60 * sf, 0, max(0, n_tot - 1)))
    i1 = int(np.clip(i0 + win * sf, i0 + 1, n_tot))
    want = [sl.CH_EEG, sl.CH_EOG, sl.CH_EMG]
    nice = {sl.CH_EEG: "Brain (EEG Fpz-Cz)", sl.CH_EOG: "Eyes (EOG horizontal)", sl.CH_EMG: "Chin muscle tone (EMG, 1 Hz envelope)"}
    have = [c_ for c_ in want if c_ in rec["raw"].ch_names]
    miss = [c_ for c_ in want if c_ not in have]
    if miss:
        st.error(f"Channel(s) not found in this file: {', '.join(miss)}. Channels in the file: {', '.join(rec['raw'].ch_names)}")
    if not have:
        st.error("None of the needed channels is in this file, so there is no raw signal to show.")
    else:
        raw_ = rec["raw"].get_data(picks=have, start=i0, stop=i1)
        if np.nanmax(np.abs(raw_)) < 1:          # MNE gives volts: convert to microvolts
            raw_ = raw_ * 1e6
        step = max(1, (i1 - i0) // 6000)        # at most about 6000 points per trace keeps the browser fast
        raw_, secs = raw_[:, ::step], np.arange(i0, i1, step)[: raw_[:, ::step].shape[1]] / sf
        tt = T(secs)
        sw = np.asarray(out["sigma_wave"][i0:i1:step], float)[: len(secs)]
        se = np.asarray(out["sigma_env"][i0:i1:step], float)[: len(secs)]
        rows = [(nice[c_], x, col) for c_, x, col in zip(have, raw_, [EEG_C, EOG_C, EMG_C])]
        def yr(x):                               # auto scale each channel (robust to single spikes)
            x = x[np.isfinite(x)]
            if not len(x): return [-1, 1]
            lo, hi = np.percentile(x, [0.5, 99.5]); pad = max(1e-3, 0.15 * (hi - lo))
            return [lo - pad, hi + pad]
        pk_in = PK[(PK.cue_t >= i0 / sf) & (PK.cue_t <= i1 / sf)]
        ep0, ep1 = int(i0 / sf // sl.EPOCH_SEC), int(np.ceil(i1 / sf / sl.EPOCH_SEC))
        eps = list(range(ep0, min(ep1, len(pred))))
        lab = lambda e: f"SomniLoop: {SHORT[int(pred[e])]}" + (f" · expert: {SHORT[int(labels[e])]}" if labels is not None and labels[e] >= 0 else "")
        for c_, x in zip(have, raw_):
            if not np.isfinite(x).any() or np.nanstd(x) == 0:
                st.warning(f"{c_} is flat or empty in this window.")
        if style == "Interactive":
            fig = make_subplots(rows=len(rows) + 1, cols=1, shared_xaxes=True, vertical_spacing=0.04,
                                subplot_titles=[r[0] for r in rows] + ["Spindle band 11 to 16 Hz and its strength"])
            for r_, (name, x, col) in enumerate(rows, start=1):
                fig.add_trace(go.Scatter(x=tt, y=x, mode="lines", line=dict(width=1, color=col), showlegend=False), r_, 1)
                fig.update_yaxes(range=yr(x), title_text="µV", row=r_, col=1)
            fig.add_trace(go.Scatter(x=tt, y=sw, mode="lines", line=dict(width=1, color="#84b9f3"), name="spindle band"), len(rows) + 1, 1)
            fig.add_trace(go.Scatter(x=tt, y=se, mode="lines", line=dict(width=2, color=SPC), name="spindle strength"), len(rows) + 1, 1)
            fig.update_yaxes(range=yr(np.r_[sw, se]), title_text="µV", row=len(rows) + 1, col=1)
            for tc in pk_in.cue_t:
                fig.add_vline(x=T(tc), line=dict(color=PINK, width=2))
            for e in eps:
                fig.add_vline(x=T(e * sl.EPOCH_SEC), line=dict(color="#9c9c9c", width=1, dash="dot"))
                if win >= 30 and i0 / sf <= e * sl.EPOCH_SEC + sl.EPOCH_SEC / 2 <= i1 / sf:
                    fig.add_annotation(x=T(e * sl.EPOCH_SEC + sl.EPOCH_SEC / 2), y=1.07, yref="paper", text=lab(e), showarrow=False, font=dict(size=11))
            fig.update_xaxes(range=[tt[0], tt[-1]])
            fig.update_layout(height=720, margin=dict(l=10, r=10, t=60, b=10), legend=dict(orientation="h", y=-0.05))
            st.plotly_chart(fig, use_container_width=True)
        else:
            import matplotlib.pyplot as plt
            fig, axes = plt.subplots(len(rows) + 1, 1, figsize=(16, 2.1 * (len(rows) + 1)), sharex=True)
            xs = secs / 60
            for ax, (name, x, col) in zip(axes, rows):
                ax.plot(xs, x, lw=0.6, color=col); ax.set_ylim(yr(x)); ax.set_ylabel("µV"); ax.set_title(name, fontsize=10, loc="left")
            ax = axes[-1]
            ax.plot(xs, sw, lw=0.6, color="#84b9f3", label="spindle band"); ax.plot(xs, se, lw=1.5, color=SPC, label="spindle strength")
            ax.set_ylim(yr(np.r_[sw, se])); ax.set_ylabel("µV"); ax.set_title("Spindle band 11 to 16 Hz and its strength", fontsize=10, loc="left")
            ax.legend(loc="upper right", fontsize=8)
            for a_ in axes:
                for tc in pk_in.cue_t: a_.axvline(tc / 60, color=PINK, lw=1.5)
                for e in eps: a_.axvline(e * sl.EPOCH_SEC / 60, color="#9c9c9c", lw=0.8, ls=":")
                a_.grid(alpha=0.2)
            if win >= 30:
                for e in eps:
                    mid = e * sl.EPOCH_SEC + sl.EPOCH_SEC / 2
                    if i0 / sf <= mid <= i1 / sf:
                        axes[0].text(mid / 60, 1.18, lab(e), transform=axes[0].get_xaxis_transform(), ha="center", fontsize=9)
            axes[-1].set_xlim(xs[0], xs[-1])
            ticks = axes[-1].get_xticks()
            axes[-1].set_xticks(ticks); axes[-1].set_xticklabels([T(t_ * 60).strftime("%H:%M:%S") for t_ in ticks])
            axes[-1].set_xlim(xs[0], xs[-1]); axes[-1].set_xlabel("clock time")
            fig.tight_layout()
            st.pyplot(fig, clear_figure=True); plt.close(fig)
        st.caption(f"{len(pk_in)} pink noise cue(s) in this window (pink lines). Dotted lines are the 30 s epoch borders.")
        st.caption("Check: " + "; ".join(f"{c_}: {np.isfinite(x).sum()} points, min {np.nanmin(x):.1f} µV, max {np.nanmax(x):.1f} µV"
                                         for c_, x in zip(have, raw_))
                   + f"; sampling {sf:.0f} Hz; window {T(i0 / sf).strftime('%H:%M:%S')} to {T(i1 / sf).strftime('%H:%M:%S')}")

with tab3:
    badge("Timestamped cue log: every deep sleep marker, spindle marker and pink noise burst, with its 30 s epoch and band power.")
    out_view = dict(out); out_view["S"] = S; out_view["pink"] = PK
    ev = sl.cue_events(out_view)
    ev.insert(0, "time", [T(t).strftime("%H:%M:%S") for t in ev.t_start])
    ev.insert(1, "epoch", (ev.t_start // sl.EPOCH_SEC).astype(int) + 1)
    ev["length"] = [f"{1000 * d:.0f} ms" if d < 1 else f"{d:.0f} s" for d in ev.duration_s]
    show_cols = ["time", "epoch", "cue", "stage", "length", "delta_pct", "sigma_pct", "peak_uv"]
    types = st.multiselect("Cue types", ["Deep sleep", "Spindle", "Pink noise"], default=["Deep sleep", "Spindle", "Pink noise"])
    view = ev[ev.cue.isin(types)][show_cols].rename(columns={"delta_pct": "Delta %", "sigma_pct": "Sigma %", "peak_uv": "spindle peak µV"})
    st.dataframe(view.round(1), use_container_width=True, height=480, hide_index=True)
    st.download_button("Download cue log (CSV)", view.to_csv(index=False).encode(), f"{rec['rec']}_cue_log.csv", "text/csv")
    try:
        st.audio(os.path.join(sl.OUT_DIR, "pinknoise.wav"))
        st.caption("This is the 50 ms pink noise burst that is played at each pink noise cue.")
    except Exception:
        pass

with tab4:
    badge("SomniLoop compared with the sleep expert's labels.")
    if acc is None:
        st.info("This night has no expert hypnogram, so accuracy cannot be measured. Pick a night with a *-Hypnogram.edf file.")
    else:
        st.subheader(f"Rating: {acc['rating']}")
        st.markdown(f"SomniLoop agreed with the sleep expert on **{acc['agree']:.0f} of every 100** thirty second pieces of the night "
                    f"(Cohen's kappa {acc['kappa']:.2f}; two human sleep experts usually agree at about 0.75).")
        for k in [0, 1, 2, 3, 4]:
            v = acc["per_stage"][k]
            st.markdown(f"- {sl.STAGE_NAMES[k]}: " + (f"spotted correctly **{v:.0f}%** of the time" if v is not None else f"*{sl.stage_note(acc, k)}*"))
        cc = st.columns(2)
        ks = [k for k in [0, 1, 2, 3, 4] if acc["per_stage"][k] is not None]
        bar = go.Figure(go.Bar(x=[acc["per_stage"][k] for k in ks], y=[SHORT[k] for k in ks], orientation="h",
                               marker_color=[SC[k] for k in ks], text=[f"{acc['per_stage'][k]:.0f}%" for k in ks],
                               textposition="outside"))
        bar.update_layout(title="How much of each expert stage SomniLoop found", xaxis=dict(range=[0, 110], title="% found"),
                          yaxis=dict(autorange="reversed"), height=360, margin=dict(l=10, r=10, t=40, b=10))
        cc[0].plotly_chart(bar, use_container_width=True)
        y_, p_ = labels[labels >= 0], pred[labels >= 0]
        cm = sl.confusion_matrix(y_, p_, labels=range(5)); cmn = cm / np.maximum(cm.sum(1, keepdims=True), 1)
        names = [SHORT[k] for k in range(5)]
        hm = go.Figure(go.Heatmap(z=100 * cmn, x=names, y=names, colorscale="Blues", zmin=0, zmax=100,
                                  text=[[f"{100*v:.0f}%<br>({n})" for v, n in zip(rv, rn)] for rv, rn in zip(cmn, cm)],
                                  texttemplate="%{text}", hovertemplate="expert %{y}, SomniLoop %{x}: %{z:.0f}%<extra></extra>"))
        hm.update_layout(title="Expert said (rows) vs SomniLoop said (columns)", yaxis=dict(autorange="reversed"),
                         height=360, margin=dict(l=10, r=10, t=40, b=10))
        cc[1].plotly_chart(hm, use_container_width=True)

    # ---- full accuracy metrics (single model)
    st.divider()
    st.subheader("All accuracy parameters")
    if labels is None:
        st.info("Needs a night with an expert hypnogram.")
    else:
        y_, p_ = labels[labels >= 0], pred[labels >= 0]
        om = sl.overall_metrics(y_, p_)
        st.markdown(f"**Whole night** ({om['epochs']} thirty second epochs compared with the expert hypnogram)")
        mc = st.columns(6)
        mc[0].metric("Accuracy", f"{om['accuracy']:.1f}%"); mc[0].caption("Share of epochs with the same stage as the expert.")
        mc[1].metric("Balanced accuracy", f"{om['balanced_accuracy']:.1f}%"); mc[1].caption("Average sensitivity over the stages, so rare N1 counts as much as N2.")
        mc[2].metric("Macro F1", f"{om['macro_F1']:.1f}%"); mc[2].caption("Average F1 over the stages, each stage weighted equally.")
        mc[3].metric("Weighted F1", f"{om['weighted_F1']:.1f}%"); mc[3].caption("F1 weighted by how long each stage lasted.")
        mc[4].metric("Cohen's kappa", f"{om['kappa']:.2f}"); mc[4].caption("Agreement corrected for chance. 0.6 to 0.8 very good, above 0.8 excellent.")
        mc[5].metric("MCC", f"{om['MCC']:.2f}"); mc[5].caption("Matthews correlation, 1 perfect, 0 no better than chance.")

        st.markdown("**Per stage** (one stage against all others, counted in 30 s epochs)")
        cc_ = sl.confusion_counts(y_, p_)
        fmt = {c_: "{:.1f}%" for c_ in ["sensitivity", "specificity", "precision", "NPV", "F1", "accuracy"]}
        st.dataframe(cc_.style.format(fmt, na_rep="n/a"), use_container_width=True, hide_index=True)

        S_m = S.copy()
        if "yasa_spindles_in_window" not in S_m.columns and "yasa_spindles_in_window" in out["S"].columns:
            S_m["yasa_spindles_in_window"] = out["S"]["yasa_spindles_in_window"].values
        mc_ = sl.marker_counts(S_m, PK)
        st.markdown("**Deep sleep, spindle and pink noise markers** (counted in 5 s windows, with the thresholds set in the sidebar)")
        st.dataframe(mc_.style.format(fmt, na_rep="n/a"), use_container_width=True, hide_index=True)
        st.caption("Sleep-EDF has no hand marked spindles, so spindle and pink noise cues are also checked against YASA's spindle detector.")

        with st.expander("What each parameter means", expanded=True):
            st.table(pd.DataFrame([
                ("TP, true positive", "SomniLoop said this stage (or marker) and the expert agrees.", "count"),
                ("TN, true negative", "SomniLoop said not this stage and the expert agrees.", "count"),
                ("FP, false positive", "False alarm: SomniLoop said this stage, the expert said something else.", "count"),
                ("FN, false negative", "Miss: the expert said this stage, SomniLoop said something else.", "count"),
                ("Sensitivity (recall)", "How much of the real stage was found.", "TP / (TP + FN)"),
                ("Specificity", "How well the other stages were kept out.", "TN / (TN + FP)"),
                ("Precision (PPV)", "When SomniLoop says this stage, how often it is right.", "TP / (TP + FP)"),
                ("NPV", "When SomniLoop says not this stage, how often it is right.", "TN / (TN + FN)"),
                ("F1 score", "Balance of precision and sensitivity in one number.", "2 x P x S / (P + S)"),
                ("Accuracy (per row)", "Share of all epochs put in the right box for this stage.", "(TP + TN) / all"),
                ("Balanced accuracy", "Mean sensitivity over the stages present in the night.", "mean of sensitivities"),
                ("Cohen's kappa", "Agreement beyond what chance would give.", "(po - pe) / (1 - pe)"),
                ("MCC", "Correlation between expert and SomniLoop using all four boxes.", "from TP, TN, FP, FN"),
            ], columns=["Parameter", "Plain meaning", "Formula"]).set_index("Parameter"))

        csv_all = pd.concat([cc_.assign(table="stages"), mc_.assign(table="markers"),
                             pd.DataFrame([om]).assign(table="whole night")], ignore_index=True)
        st.download_button("Download all accuracy parameters (CSV)", csv_all.round(3).to_csv(index=False).encode(),
                           f"{rec['rec']}_accuracy_parameters.csv", "text/csv")

with tab6:
    badge("Post session sleep report: sleep architecture, stage distribution, cueing summary, hypnogram and an epoch by epoch map. Download it as HTML, PDF or CSV.")
    import io, base64, html as _html
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages
    E = sl.EPOCH_SEC / 60
    sl_ep = np.where(pred > 0)[0]
    onset = sl_ep[0] if len(sl_ep) else None
    rem_ep = np.where(pred == 4)[0]
    spt = (sl_ep[-1] - sl_ep[0] + 1) * E if len(sl_ep) else 0.0
    waso = ((pred[sl_ep[0]:sl_ep[-1] + 1] == 0).sum() * E) if len(sl_ep) else 0.0
    arch = [("Time in bed (TIB)", sl._fmt_dur(in_bed)),
            ("Total sleep time (TST)", sl._fmt_dur(tst)),
            ("Sleep efficiency (TST / TIB)", f"{100 * tst / in_bed:.1f}%"),
            ("Sleep onset latency (SOL)", sl._fmt_dur(onset * E) if onset is not None else "no sleep"),
            ("REM latency (from sleep onset)", sl._fmt_dur((rem_ep[0] - onset) * E) if len(rem_ep) and onset is not None else "no REM"),
            ("Sleep period time (SPT)", sl._fmt_dur(spt)),
            ("Wake after sleep onset (WASO)", sl._fmt_dur(waso)),
            ("Stage shifts", int((np.diff(pred) != 0).sum()))]
    stage_rows = []
    for k in range(5):
        m_ = (pred == k).sum() * E
        r_ = dict(Stage=sl.STAGE_NAMES[k], **{"SomniLoop min": round(m_, 1), "SomniLoop % of TST": round(100 * m_ / tst, 1) if (tst and k) else None})
        if labels is not None:
            r_["Expert min"] = round((labels == k).sum() * E, 1)
        stage_rows.append(r_)
    stage_df = pd.DataFrame(stage_rows)
    out_rep = dict(out); out_rep["S"] = S; out_rep["pink"] = PK
    ev_r = sl.cue_events(out_rep)
    ev_r.insert(0, "clock_time", [T(t).strftime("%H:%M:%S") for t in ev_r.t_start])
    ev_r.insert(1, "epoch", (ev_r.t_start // sl.EPOCH_SEC).astype(int) + 1)
    cue_sum = ev_r.groupby(["cue", "stage"]).size().unstack(fill_value=0)
    cues = [("Deep sleep (N3) marker windows", int(S.n3_marker.sum())), ("Spindle marker windows", int(S.spindle_marker.sum())),
            ("Pink noise bursts", len(PK)),
            ("Pink noise bursts per hour of sleep", f"{len(PK) / max(tst / 60, 1e-9):.1f}"),
            ("Median delay after spindle peak", f"{PK.latency_ms.median():.0f} ms" if len(PK) else "n/a"),
            ("Delta threshold (learned)", f"{100 * d_thr:.1f}%"), ("Sigma threshold (learned)", f"{100 * s_thr:.1f}%")]
    om_r = sl.overall_metrics(labels, pred) if labels is not None else None
    # per epoch table: stage, expert, band power, cues (maps every cue to its epoch and band power)
    ep_tab = pd.DataFrame({"epoch": np.arange(1, len(pred) + 1), "clock_time": [T(e * sl.EPOCH_SEC).strftime("%H:%M:%S") for e in range(len(pred))],
                           "somniloop_stage": [SHORT[int(k)] for k in pred]})
    if labels is not None:
        ep_tab["expert_stage"] = [SHORT[int(k)] if k >= 0 else "n/a" for k in labels]
    g_ = pd.DataFrame({"ep": win_ep, "d": 100 * S.rel_delta.values, "s": 100 * S.rel_sigma.values,
                       "n3": S.n3_marker.values.astype(int), "sp": S.spindle_marker.values.astype(int)}).groupby("ep")
    agg = g_.agg(delta_pct=("d", "mean"), sigma_pct=("s", "mean"), n3_marker_windows=("n3", "sum"), spindle_marker_windows=("sp", "sum"))
    ep_tab = ep_tab.join(agg, on=ep_tab.epoch - 1)
    ep_tab["pink_noise_bursts"] = np.bincount((PK.cue_t.values // sl.EPOCH_SEC).astype(int), minlength=len(pred))[: len(pred)] if len(PK) else 0
    ep_tab = ep_tab.drop(columns=[c_ for c_ in ep_tab.columns if c_ == "key_0"], errors="ignore")

    def report_fig():
        fig, ax = plt.subplots(3, 1, figsize=(11, 7.5), sharex=True, gridspec_kw=dict(height_ratios=[1.1, 1, 1]))
        hrs = np.arange(len(pred)) * E / 60
        ylev = {0: 4, 4: 3, 1: 2, 2: 1, 3: 0}
        ax[0].step(hrs, [ylev[int(k)] for k in pred], where="post", color="#257de0", lw=1.2, label="SomniLoop")
        if labels is not None:
            ax[0].step(hrs, [ylev[int(k)] if k >= 0 else np.nan for k in labels], where="post", color="#999999", lw=0.8, alpha=0.8, label="Expert")
        ax[0].set_yticks([4, 3, 2, 1, 0]); ax[0].set_yticklabels(["Wake", "REM", "N1", "N2", "N3"])
        ax[0].set_title("Hypnogram", loc="left", fontsize=10); ax[0].legend(fontsize=8, loc="upper right")
        th = S.t_end.values / 3600
        ax[1].plot(th, 100 * S.rel_delta, lw=0.5, color="#4f7fe0"); ax[1].axhline(100 * d_thr, color=THR, ls="--", lw=1)
        m = S.n3_marker.values; ax[1].plot(th[m], np.full(m.sum(), 102), "v", ms=3, color="#0e3d7e")
        ax[1].set_ylabel("Delta %"); ax[1].set_title("Delta power with threshold and deep sleep markers", loc="left", fontsize=10)
        ax[2].plot(th, 100 * S.rel_sigma, lw=0.5, color=SPC); ax[2].axhline(100 * s_thr, color=THR, ls="--", lw=1)
        if len(PK):
            ax[2].plot(PK.cue_t.values / 3600, np.full(len(PK), 100 * S.rel_sigma.quantile(0.99)), "*", ms=4, color=PINK, label="pink noise")
            ax[2].legend(fontsize=8, loc="upper right")
        ax[2].set_ylabel("Sigma %"); ax[2].set_xlabel("hours from start of recording")
        ax[2].set_title("Sigma power with threshold and pink noise cues", loc="left", fontsize=10)
        for a_ in ax: a_.grid(alpha=0.25)
        fig.tight_layout()
        return fig

    st.subheader(f"Post session sleep report: {rec['rec']}")
    st.caption(f"Recording {T(0).strftime('%Y-%m-%d %H:%M')} to {T(len(pred) * sl.EPOCH_SEC).strftime('%H:%M')} · model {job[2]} · app {APP_VERSION}")
    c1, c2, c3 = st.columns(3)
    c1.markdown("**Sleep architecture**"); c1.table(pd.DataFrame(arch, columns=["Metric", "Value"]).set_index("Metric").astype(str))
    c2.markdown("**Stage distribution**"); c2.dataframe(stage_df.style.format(precision=1, na_rep=""), use_container_width=True, hide_index=True)
    c3.markdown("**Cueing summary**"); c3.table(pd.DataFrame(cues, columns=["Metric", "Value"]).set_index("Metric").astype(str))
    if om_r:
        st.markdown(f"**Staging accuracy vs expert:** accuracy {om_r['accuracy']:.1f}%, balanced accuracy {om_r['balanced_accuracy']:.1f}%, "
                    f"macro F1 {om_r['macro_F1']:.1f}%, Cohen's kappa {om_r['kappa']:.2f} ({sl.accuracy_rating(om_r['kappa'])})")
    figr = report_fig(); st.pyplot(figr)
    st.markdown("**Cues per stage**"); st.dataframe(cue_sum, use_container_width=True)
    st.markdown("**Epoch map** (every 30 s epoch with its stage, mean band power and the cues that fell in it)")
    st.dataframe(ep_tab.round(1), use_container_width=True, height=300, hide_index=True)

    # ---- exports
    buf = io.BytesIO(); figr.savefig(buf, format="png", dpi=130); img64 = base64.b64encode(buf.getvalue()).decode()
    tbl = lambda df, idx=False: df.to_html(index=idx, border=0, float_format=lambda v: f"{v:.1f}", na_rep="")
    html_rep = f"""<!doctype html><html><head><meta charset="utf-8"><title>SomniLoop sleep report {rec['rec']}</title>
<style>body{{font-family:Segoe UI,Arial,sans-serif;max-width:1000px;margin:24px auto;color:#222;padding:0 16px}}
h1{{margin-bottom:0}} .sub{{color:#666;margin-top:4px}} table{{border-collapse:collapse;margin:8px 0 18px}}
td,th{{border-bottom:1px solid #ddd;padding:4px 10px;text-align:left}} th{{background:#f2f5fa}} .grid{{display:flex;gap:28px;flex-wrap:wrap}}
img{{max-width:100%}}</style></head><body>
<h1>SomniLoop post session sleep report</h1>
<p class="sub">Recording {_html.escape(rec['rec'])} · {T(0).strftime('%Y-%m-%d %H:%M')} to {T(len(pred) * sl.EPOCH_SEC).strftime('%H:%M')} · model {_html.escape(job[2])} · {APP_VERSION}</p>
<div class="grid"><div><h3>Sleep architecture</h3>{tbl(pd.DataFrame(arch, columns=['Metric', 'Value']))}</div>
<div><h3>Cueing summary</h3>{tbl(pd.DataFrame(cues, columns=['Metric', 'Value']))}</div></div>
<h3>Stage distribution</h3>{tbl(stage_df)}
{f"<h3>Staging accuracy vs expert</h3>{tbl(pd.DataFrame([om_r]).round(3))}" if om_r else ""}
<h3>Hypnogram, band power and cues</h3><img src="data:image/png;base64,{img64}">
<h3>Cues per stage</h3>{tbl(cue_sum, True)}
<h3>Pink noise cue log</h3>{tbl(ev_r[ev_r.cue == 'Pink noise'][['clock_time', 'epoch', 'stage', 'sigma_pct', 'peak_uv']].head(300))}
<p class="sub">Generated by SomniLoop. Full epoch map and cue log are in the CSV exports.</p></body></html>"""
    pdf_buf = io.BytesIO()
    with PdfPages(pdf_buf) as pdf:
        f1 = plt.figure(figsize=(8.27, 11.69)); f1.text(0.06, 0.96, f"SomniLoop sleep report: {rec['rec']}", fontsize=16, weight="bold")
        f1.text(0.06, 0.935, f"{T(0).strftime('%Y-%m-%d %H:%M')} to {T(len(pred) * sl.EPOCH_SEC).strftime('%H:%M')}  ·  model {job[2]}", fontsize=9, color="#555")
        y = 0.89
        for title, rows_ in [("Sleep architecture", arch), ("Cueing summary", cues),
                             ("Stage distribution", [(r_["Stage"], f"{r_['SomniLoop min']} min" + (f"  (expert {r_['Expert min']} min)" if "Expert min" in r_ else "")) for r_ in stage_rows])]:
            f1.text(0.06, y, title, fontsize=12, weight="bold"); y -= 0.025
            for k_, v_ in rows_:
                f1.text(0.08, y, str(k_), fontsize=9.5); f1.text(0.58, y, str(v_), fontsize=9.5); y -= 0.02
            y -= 0.015
        if om_r:
            f1.text(0.06, y, "Staging accuracy vs expert", fontsize=12, weight="bold"); y -= 0.025
            for k_ in ["accuracy", "balanced_accuracy", "macro_F1", "kappa", "MCC"]:
                v_ = om_r[k_]; f1.text(0.08, y, k_.replace("_", " "), fontsize=9.5)
                f1.text(0.58, y, f"{v_:.1f}%" if k_ not in ("kappa", "MCC") else f"{v_:.2f}", fontsize=9.5); y -= 0.02
        pdf.savefig(f1); plt.close(f1)
        pdf.savefig(figr)
    plt.close(figr)
    d1, d2, d3, d4 = st.columns(4)
    d1.download_button("⬇️ Sleep report (HTML)", html_rep.encode(), f"{rec['rec']}_sleep_report.html", "text/html", use_container_width=True)
    d2.download_button("⬇️ Sleep report (PDF)", pdf_buf.getvalue(), f"{rec['rec']}_sleep_report.pdf", "application/pdf", use_container_width=True)
    d3.download_button("⬇️ Epoch map (CSV)", ep_tab.round(3).to_csv(index=False).encode(), f"{rec['rec']}_epoch_map.csv", "text/csv", use_container_width=True)
    d4.download_button("⬇️ Cue log (CSV)", ev_r.round(3).to_csv(index=False).encode(), f"{rec['rec']}_cue_log.csv", "text/csv", use_container_width=True)
    st.caption("The HTML report opens in any browser and can be printed to PDF. The PDF has the summary page and the hypnogram page.")

with tab7:
    badge("Timestamped event log. <b>Night events</b> are everything SomniLoop detected during the night, with the night clock time, the time "
          "since the start, the 30 s epoch and the band power. <b>Session events</b> are what happened in this app, with your computer's clock time.")
    st.markdown("**Night events**")
    kinds = sorted(NEV.event.unique())
    pick = st.multiselect("Event types", kinds, default=[k_ for k_ in kinds if k_ != "Delta above threshold"], key="ev_pick")
    ev_view = NEV[NEV.event.isin(pick)].drop(columns=["t_sec"])
    cnt = NEV.event.value_counts()
    st.caption("  ·  ".join(f"{k_}: {cnt[k_]}" for k_ in kinds))
    st.dataframe(ev_view.round(1), use_container_width=True, height=460, hide_index=True,
                 column_config={"delta_pct": st.column_config.NumberColumn("Delta %", format="%.1f"),
                                "sigma_pct": st.column_config.NumberColumn("Sigma %", format="%.1f")})
    st.download_button("⬇️ Night event log (CSV)", NEV.round(3).to_csv(index=False).encode(), f"{rec['rec']}_event_log.csv", "text/csv")
    st.markdown("**Session events** (this app session)")
    sess_ph = st.empty()
    def show_session_log(n):
        with sess_ph.container():
            sess = pd.DataFrame(st.session_state["session_log"])
            st.dataframe(sess, use_container_width=True, hide_index=True)
            st.download_button("⬇️ Session log (CSV)", sess.to_csv(index=False).encode(), f"{rec['rec']}_session_log.csv", "text/csv",
                               key=f"sess_dl{n}")
    show_session_log(0)

with tab5:
    badge("Live replay of the night, 5 s at a time: live brain wave, Delta and Sigma gauges, and cue lights.")
    st.markdown("**Real time view.** The night is replayed as if the EEG were arriving now. Every 5 s window is processed using only "
                "the past, exactly like a live device: the stage shown is from the last completed 30 s epoch, and the expert label is only "
                "used to keep score.")
    total_win = len(S)
    if "rt_pos" not in st.session_state or st.session_state.get("rt_job") != job:
        first = np.where(S.n3_marker.values)[0]
        st.session_state.rt_pos = int(max(0, first[0] - 12)) if len(first) else 0
        st.session_state.rt_job = job; st.session_state.rt_play = False
    cc = st.columns([1.2, 1, 1, 1, 1])
    speed = cc[0].select_slider("Speed", options=[1, 5, 10, 30, 60, 120, 300], value=10, format_func=lambda v: f"{v}x")
    _tw = lambda: T(float(S.t_end.iloc[min(st.session_state.rt_pos, total_win - 1)])).strftime("%H:%M:%S")
    if cc[1].button("▶ Play", type="primary", use_container_width=True):
        st.session_state.rt_play = True; slog("Real time play", f"from night time {_tw()} at {speed}x")
    if cc[2].button("⏸ Pause", use_container_width=True):
        st.session_state.rt_play = False; slog("Real time pause", f"at night time {_tw()}")
    if cc[3].button("⏮ Restart", use_container_width=True):
        st.session_state.rt_pos = 0; st.session_state.rt_play = False; slog("Real time restart", "back to the start of the night")
    jump = cc[4].number_input("Jump to minute", 0, int(total_win * sl.STREAM_STEP_SEC / 60), int(st.session_state.rt_pos * sl.STREAM_STEP_SEC / 60))
    if jump != int(st.session_state.rt_pos * sl.STREAM_STEP_SEC / 60):
        st.session_state.rt_pos = int(jump * 60 / sl.STREAM_STEP_SEC)
    show_session_log(1)       # the buttons above may have added session events
    progress = st.progress(0.0)
    ph_metrics, ph_cue, ph_chart, ph_log, ph_counts = st.empty(), st.empty(), st.empty(), st.empty(), st.empty()
    NEV_rt = NEV[NEV.event != "Delta above threshold"]
    eeg_rt = rec["raw"].get_data(picks=sl.CH_EEG)[0] * 1e6

    def gauge(val, thr, title, color):
        return go.Indicator(mode="gauge+number", value=100 * val, number=dict(suffix="%", font=dict(size=26)),
                            title=dict(text=title, font=dict(size=13)),
                            gauge=dict(axis=dict(range=[0, 100]), bar=dict(color=color),
                                       threshold=dict(line=dict(color=THR, width=4), thickness=0.85, value=100 * thr)))

    def render(i):
        w = S.iloc[i]; tnow = float(w.t_end)
        g = int(w.stage_gate)
        ep_now = min(int((tnow - 1e-6) // sl.EPOCH_SEC), len(pred) - 1)
        exp_txt = "n/a"
        if labels is not None and ep_now - sl.GATE_LAG_EPOCHS >= 0 and labels[ep_now - sl.GATE_LAG_EPOCHS] >= 0:
            exp_txt = sl.STAGE_NAMES[int(labels[ep_now - sl.GATE_LAG_EPOCHS])]
        progress.progress((i + 1) / total_win, text=f"{T(tnow).strftime('%H:%M:%S')}  ·  window {i + 1} of {total_win}")
        with ph_metrics.container():
            m = st.columns(4)
            m[0].metric("Clock time", T(tnow).strftime("%H:%M:%S"))
            m[1].metric("SomniLoop stage (last 30 s)", sl.STAGE_NAMES.get(g, "starting"))
            m[2].metric("Sleep expert said", exp_txt)
            match = "✅ same" if exp_txt == sl.STAGE_NAMES.get(g) else ("–" if exp_txt == "n/a" else "❌ different")
            m[3].metric("Match", match)
        pk_now = PK[(PK.cue_t > tnow - sl.STREAM_STEP_SEC) & (PK.cue_t <= tnow)]
        badges = []
        badges.append("🔵 **DEEP SLEEP CUE**" if w.n3_marker else "⚪ deep sleep: no")
        badges.append("🟢 **SPINDLE CUE**" if w.spindle_marker else "⚪ spindle: no")
        badges.append(f"🎵 **PINK NOISE PLAYED** ({len(pk_now)})" if len(pk_now) else "⚪ pink noise: no")
        ph_cue.markdown("   ·   ".join(badges) + f"   ·   processing time {w.latency_ms:.2f} ms")
        lo_w = max(0, i - 35); H = S.iloc[lo_w: i + 1]
        lo = max(0, int((tnow - 30) * sf)); hi = int(tnow * sf)
        f = make_subplots(rows=2, cols=3, specs=[[{"type": "indicator"}, {"type": "indicator"}, {"type": "xy", "rowspan": 1}],
                                                 [{"type": "xy", "colspan": 3}, None, None]],
                          column_widths=[0.2, 0.2, 0.6], row_heights=[0.45, 0.55], vertical_spacing=0.12,
                          subplot_titles=("", "", "Brain signal, last 30 s (pink = pink noise)", "Delta and Sigma power, last 3 minutes"))
        f.add_trace(gauge(w.rel_delta, d_thr, "Delta (deep sleep)", N3C), 1, 1)
        f.add_trace(gauge(w.rel_sigma, s_thr, "Sigma (spindles)", SPC), 1, 2)
        f.add_trace(go.Scatter(x=np.arange(lo, hi) / sf - tnow, y=eeg_rt[lo:hi], mode="lines", line=dict(width=1, color=EEG_C),
                               showlegend=False), 1, 3)
        for tc in PK[(PK.cue_t > tnow - 30) & (PK.cue_t <= tnow)].cue_t:
            f.add_vline(x=tc - tnow, line=dict(color=PINK, width=2), row=1, col=3)
        tx = T(H.t_end.values)
        f.add_trace(go.Scatter(x=tx, y=100 * H.rel_delta, mode="lines+markers", name="Delta %", line=dict(color=N3C)), 2, 1)
        f.add_trace(go.Scatter(x=tx, y=100 * H.rel_sigma, mode="lines+markers", name="Sigma %", line=dict(color=SPC)), 2, 1)
        f.add_hline(y=100 * d_thr, line=dict(color=N3C, dash="dash"), row=2, col=1)
        f.add_hline(y=100 * s_thr, line=dict(color=SPC, dash="dash"), row=2, col=1)
        hm = H.n3_marker.values; hs = H.spindle_marker.values
        f.add_trace(go.Scatter(x=tx[hm], y=np.full(hm.sum(), 104), mode="markers", marker=dict(symbol="triangle-down", size=9, color=N3C), name="deep sleep cue"), 2, 1)
        f.add_trace(go.Scatter(x=tx[hs], y=np.full(hs.sum(), 98), mode="markers", marker=dict(size=7, color=SPC), name="spindle cue"), 2, 1)
        f.update_yaxes(range=[0, 108], row=2, col=1)
        f.update_layout(height=560, margin=dict(l=10, r=10, t=40, b=10), legend=dict(orientation="h", y=-0.08))
        ph_chart.plotly_chart(f, use_container_width=True, key=f"rt{i}")
        with ph_log.container():
            last = NEV_rt[NEV_rt.t_sec <= tnow].tail(8).iloc[::-1]
            st.markdown("**Live event log** (newest first)")
            st.dataframe(last[["night_time", "epoch", "event", "stage", "details"]], use_container_width=True, hide_index=True, height=320)
        with ph_counts.container():
            if labels is not None and ep_now >= 1:
                yy, pp = labels[:ep_now], pred[:ep_now]          # completed epochs so far
                ok = yy >= 0
                if ok.any():
                    run_acc = 100 * (yy[ok] == pp[ok]).mean()
                    st.markdown(f"**Running score so far** ({ok.sum()} completed 30 s pieces): agreed with the expert on "
                                f"**{run_acc:.0f} of every 100**")
                    cr = sl.confusion_counts(yy[ok], pp[ok])[["stage", "TP", "FP", "FN", "TN", "sensitivity", "precision"]]
                    st.dataframe(cr.style.format({"sensitivity": "{:.0f}%", "precision": "{:.0f}%"}, na_rep="n/a"),
                                 use_container_width=True, hide_index=True)
            else:
                st.caption("Running TP / FP / FN / TN appears here when the night has an expert hypnogram.")

    # frames are rendered at most ~4 times a second; at high speed several 5 s windows are processed per frame
    per_frame = max(1, int(round(speed * 0.25 / sl.STREAM_STEP_SEC)))
    i = min(st.session_state.rt_pos, total_win - 1)
    render(i)
    if st.session_state.rt_play:
        while i < total_win - 1:
            t_frame = time.time()
            i = min(total_win - 1, i + per_frame)
            st.session_state.rt_pos = i
            render(i)
            time.sleep(max(0.0, per_frame * sl.STREAM_STEP_SEC / speed - (time.time() - t_frame)))
        st.session_state.rt_play = False
        st.success("End of the night reached.")
