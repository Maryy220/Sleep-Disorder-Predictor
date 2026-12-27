"""Sleep Disorder Risk Predictor - Logistic Regression vs Random Forest.

Built for ML Project.ipynb. Both saved models are full sklearn Pipelines
(ColumnTransformer + classifier), so the app passes them a raw one-row DataFrame.

Run:  streamlit run app.py
"""
import math
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

BASE = Path(__file__).parent
ART = BASE / "artifacts"

C1, C2, C3, C4 = "#FBEFEF", "#FFE2E2", "#F5CBCB", "#C5B3D3"
INK = "#3D2F4A"

st.set_page_config(page_title="Sleep Disorder Predictor", layout="wide")

# ----------------------------------------------------- schema from notebook --
# Notebook drops person_id, daytime_fatigue_score, alcohol_drinks_week and replaces
# bedtime_hour with bedtime_sin / bedtime_cos, so the models never see alcohol.
# key: (label, min, max, step, high-risk preset)
NUMERIC = {
    "age": ("Age", 18, 80, 1, 55),
    "work_hours_week": ("Work hours / week", 0, 100, 1, 60),
    "stress_level": ("Stress level (1-10)", 1, 10, 1, 9),
    "bmi": ("BMI", 12.0, 50.0, 0.1, 34.0),
    "caffeine_mg_day": ("Caffeine (mg/day)", 0, 800, 10, 500),
    "screen_min_before_bed": ("Screen time before bed (min)", 0, 240, 5, 200),
    "exercise_min_week": ("Exercise (min/week)", 0, 600, 10, 10),
    "steps_per_day": ("Steps per day", 0, 30000, 100, 2500),
    "resting_heart_rate": ("Resting heart rate (bpm)", 35, 130, 1, 88),
    "sleep_hours": ("Sleep hours", 0.0, 14.0, 0.1, 4.5),
    "sleep_quality": ("Sleep quality (1-10)", 1, 10, 1, 2),
}
BEDTIME = ("Bedtime hour (0-25, e.g. 23 = 11 pm, 25 = 1 am)", 0.0, 25.0, 0.5, 25.0)
MODEL_COLS = [  # notebook numeric_features order
    "age", "work_hours_week", "stress_level", "bmi", "caffeine_mg_day", "screen_min_before_bed",
    "exercise_min_week", "steps_per_day", "resting_heart_rate", "bedtime_sin", "bedtime_cos",
    "sleep_hours", "sleep_quality", "gender", "occupation", "shift_work", "smoker",
]

# From ML Project.ipynb outputs (test-set / CV results)
LR_TEST = {"Accuracy": 0.7330, "Precision": 0.4789, "Recall": 0.7700, "F1-score": 0.5905}
CV_AUC = {"Logistic Regression": 0.8064, "Random Forest": 0.7912}
BEST_PARAMS = {
    "Logistic Regression": "C = 0.1, penalty = l1",
    "Random Forest": "n_estimators = 300, max_depth = 10, min_samples_split = 10, min_samples_leaf = 4",
}


@st.cache_resource
def load_models():
    def find(name):
        for d in (ART, BASE):
            if (d / name).exists():
                return d / name
        raise FileNotFoundError(f"{name} not found in artifacts/")
    return joblib.load(find("lr_model.pkl")), joblib.load(find("rf_model.pkl"))


def model_info(model):
    """Read categories and numeric means straight from the fitted pipeline."""
    pre = model.named_steps["preprocessor"]
    cats = pre.named_transformers_["cat"].categories_
    scaler = pre.named_transformers_["num"]
    num_names = list(pre.transformers_[0][2])
    means = dict(zip(num_names, scaler.mean_))
    return {"gender": list(cats[0]), "occupation": list(cats[1])}, means


def default_for(key, spec, means):
    lo, hi, step = spec[1], spec[2], spec[3]
    v = means.get(key)
    if v is None or not np.isfinite(v):
        v = (lo + hi) / 2
    v = round(v / step) * step
    v = min(max(v, lo), hi)
    return int(v) if isinstance(step, int) else round(float(v), 1)


def apply_preset(high_risk, defaults, cats):
    for k, spec in NUMERIC.items():
        st.session_state[k] = spec[4] if high_risk else defaults[k]
    st.session_state["bedtime_hour"] = BEDTIME[4] if high_risk else 23.0
    st.session_state["shift_work"] = 1 if high_risk else 0
    st.session_state["smoker"] = 1 if high_risk else 0
    st.session_state["gender"] = cats["gender"][0]
    st.session_state["occupation"] = cats["occupation"][0]


# ------------------------------------------------------------------- style ----
st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Montagu+Slab:opsz,wght@16..144,100..700&display=swap');
html, body, [class*="css"], .stApp, button, input, select, textarea {{
  font-family: 'Montagu Slab', Georgia, serif !important; font-variation-settings: 'opsz' 16;}}
h1, h2, h3, .card .pct {{font-family: 'Montagu Slab', Georgia, serif !important; font-variation-settings: 'opsz' 144; font-weight: 300 !important;}}
.block-container {{padding-top: 1rem; max-width: 1200px;}}
header[data-testid="stHeader"] {{background: transparent;}}
.card {{border-radius: 18px; padding: 22px 24px; color: {INK}; box-shadow: 0 2px 10px rgba(61,47,74,.08);}}
.card h3 {{margin: 0 0 6px 0; font-size: 1.2rem;}}
.card .pct {{font-size: 3.2rem; line-height: 1.1;}}
.card .lbl {{opacity: .8; margin-top: 4px;}}
.pill {{display:inline-block; padding: 3px 12px; border-radius: 999px; background: rgba(255,255,255,.65);
        font-weight: 600; font-size: .85rem; margin-top: 10px;}}
.note {{background:{C2}; border-left: 5px solid {C4}; border-radius: 10px; padding: 12px 16px; color:{INK};}}
.stTabs [data-baseweb="tab"] {{font-weight: 600;}}
</style>
""", unsafe_allow_html=True)

html = (BASE / "bloom.html").read_text(encoding="utf-8")
html = html.replace("__BG__", C1).replace("__BASE__", C3).replace("__ACCENT__", C4)
if hasattr(st, "iframe"):          # newer Streamlit
    st.iframe(html, height=260)
else:                              # older Streamlit
    components.html(html, height=260)

try:
    lr_model, rf_model = load_models()
    CATS, MEANS = model_info(lr_model)
except Exception as e:  # noqa: BLE001
    st.error(f"Could not load the models: {e}\n\nPut `lr_model.pkl` and `rf_model.pkl` (saved in the notebook) in `artifacts/`.")
    st.stop()

DEFAULTS = {k: default_for(k, v, MEANS) for k, v in NUMERIC.items()}
for k, v in DEFAULTS.items():
    st.session_state.setdefault(k, v)
st.session_state.setdefault("bedtime_hour", 23.0)
st.session_state.setdefault("shift_work", 0)
st.session_state.setdefault("smoker", 0)
st.session_state.setdefault("gender", CATS["gender"][0])
st.session_state.setdefault("occupation", CATS["occupation"][0])

tab_demo, tab_eval = st.tabs(["Prediction demo", "Model evaluation"])

with tab_demo:
    b1, b2, _ = st.columns([1, 1, 4])
    b1.button("Reset to defaults", on_click=apply_preset, args=(False, DEFAULTS, CATS), use_container_width=True)
    b2.button("Load high-risk profile", on_click=apply_preset, args=(True, DEFAULTS, CATS), use_container_width=True)

    left, right = st.columns([1, 1.15], gap="large")

    with left:
        st.subheader("Your inputs")
        with st.expander("Profile", expanded=True):
            c1, c2 = st.columns(2)
            c1.selectbox("Gender", CATS["gender"], key="gender")
            c2.selectbox("Occupation", CATS["occupation"], key="occupation")
            c3, c4 = st.columns(2)
            c3.selectbox("Shift work", [0, 1], key="shift_work", format_func=lambda x: "Yes" if x else "No")
            c4.selectbox("Smoker", [0, 1], key="smoker", format_func=lambda x: "Yes" if x else "No")
            lab, lo, hi, step, _ = NUMERIC["age"]
            st.slider(lab, lo, hi, step=step, key="age")
        groups = {
            "Work & lifestyle": ["work_hours_week", "stress_level", "bmi", "caffeine_mg_day",
                                 "exercise_min_week", "steps_per_day"],
            "Sleep & body": ["screen_min_before_bed", "resting_heart_rate", "sleep_hours", "sleep_quality"],
        }
        for title, keys in groups.items():
            with st.expander(title, expanded=True):
                for k in keys:
                    lab, lo, hi, step, _ = NUMERIC[k]
                    st.slider(lab, lo, hi, step=step, key=k)
                if title == "Sleep & body":
                    lab, lo, hi, step, _ = BEDTIME
                    st.slider(lab, lo, hi, step=step, key="bedtime_hour")

    # ---- build the exact row the pipeline was trained on ----
    row = {k: st.session_state[k] for k in NUMERIC}
    ang = 2 * math.pi * st.session_state["bedtime_hour"] / 24
    row["bedtime_sin"], row["bedtime_cos"] = math.sin(ang), math.cos(ang)
    for k in ("gender", "occupation", "shift_work", "smoker"):
        row[k] = st.session_state[k]

    try:
        X = pd.DataFrame([row])[MODEL_COLS]
        p_lr = float(lr_model.predict_proba(X)[0][1])
        p_rf = float(rf_model.predict_proba(X)[0][1])
        ok = True
    except Exception as e:  # noqa: BLE001
        ok, err = False, e

    with right:
        st.subheader("Model comparison")
        if not ok:
            st.error(f"Prediction failed: `{err}`")
        else:
            def card(col, bg, name, p):
                cls = "Disorder (1)" if p >= 0.5 else "No disorder (0)"
                col.markdown(
                    f"""<div class="card" style="background:{bg}">
                    <h3>{name} says</h3><div class="pct">{p*100:.1f}%</div>
                    <div class="lbl">risk of sleep disorder</div>
                    <span class="pill">Predicted class: {cls}</span></div>""",
                    unsafe_allow_html=True)

            k1, k2 = st.columns(2)
            card(k1, C3, "Logistic Regression", p_lr)
            card(k2, C4, "Random Forest", p_rf)

            fig, ax = plt.subplots(figsize=(6, 2.4))
            fig.patch.set_facecolor(C1); ax.set_facecolor(C1)
            bars = ax.barh(["Random Forest", "Logistic Regression"], [p_rf * 100, p_lr * 100],
                           color=[C4, C3], height=0.55)
            ax.axvline(50, color=INK, ls="--", lw=1, alpha=.5)
            ax.set_xlim(0, 100)
            ax.set_xlabel("Probability of disorder (%)", color=INK)
            ax.tick_params(colors=INK)
            for s in ("top", "right"):
                ax.spines[s].set_visible(False)
            for s in ("left", "bottom"):
                ax.spines[s].set_color(INK)
            for b, v in zip(bars, [p_rf, p_lr]):
                ax.text(min(v * 100 + 1.5, 88), b.get_y() + b.get_height() / 2, f"{v*100:.1f}%",
                        va="center", color=INK, fontweight="bold")
            fig.tight_layout()
            st.pyplot(fig); plt.close(fig)

            gap = abs(p_lr - p_rf) * 100
            agree = (p_lr >= .5) == (p_rf >= .5)
            msg = "Both models agree on the predicted class." if agree else "The models disagree on the predicted class for this profile."
            st.markdown(f'<div class="note">{msg} Probability gap: <b>{gap:.1f}</b> percentage points.</div>',
                        unsafe_allow_html=True)

    

# ----------------------------------------------------------- evaluation tab --
def top_importances(model, kind, n=8):
    pre = model.named_steps["preprocessor"]
    names = [x.split("__", 1)[1] for x in pre.get_feature_names_out()]
    clf = model.named_steps["clf"]
    vals = clf.coef_[0] if kind == "lr" else clf.feature_importances_
    df = pd.DataFrame({"feature": names, "value": vals})
    return df.reindex(df["value"].abs().sort_values(ascending=False).index).head(n).iloc[::-1]


with tab_eval:
    st.subheader("Model evaluation")
    m1, m2 = st.columns(2)
    with m1:
        st.markdown("**Cross-validated ROC AUC (5-fold, from the notebook)**")
        st.table(pd.DataFrame({"ROC AUC": CV_AUC, "Best parameters": BEST_PARAMS}))
    with m2:
        st.markdown("**Logistic Regression: test-set metrics (threshold 0.5)**")
        st.table(pd.DataFrame({"Score": LR_TEST}).round(4))

    st.markdown("**What each model relies on most**")
    f1, f2 = st.columns(2)
    for col, model, kind, color, title in (
        (f1, lr_model, "lr", C3, "Logistic Regression: coefficients"),
        (f2, rf_model, "rf", C4, "Random Forest: importances"),
    ):
        d = top_importances(model, kind)
        fig, ax = plt.subplots(figsize=(5.2, 3.6))
        fig.patch.set_facecolor(C1); ax.set_facecolor(C1)
        ax.barh(d["feature"], d["value"], color=color)
        ax.set_title(title, color=INK)
        ax.tick_params(colors=INK, labelsize=8)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        for s in ("left", "bottom"):
            ax.spines[s].set_color(INK)
        fig.tight_layout()
        col.pyplot(fig); plt.close(fig)

    imgs = sorted(p for ext in ("*.png", "*.jpg", "*.jpeg") for p in (ART / "plots").glob(ext)) if (ART / "plots").exists() else []
    if imgs:
        st.markdown("**Plots from the evaluation notebook**")
        for i in range(0, len(imgs), 2):
            for c, p in zip(st.columns(2), imgs[i:i + 2]):
                c.image(str(p), caption=p.stem.replace("_", " ").title(), use_container_width=True)
    else:
        st.caption("Tip: save `evaluation_dashboard.png` and `metrics_comparison.png` from the notebook into `artifacts/plots/` and they appear here.")
