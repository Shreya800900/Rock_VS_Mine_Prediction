import streamlit as st
import numpy as np
import pandas as pd
import joblib
import os
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="SONAR · Rock vs Mine",
    page_icon="🔊",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@400;500;600;700&family=Space+Mono:wght@400;700&display=swap');

html, body, [class*="css"] {
    font-family: 'Space Grotesk', sans-serif;
}

/* Background */
.stApp {
    background: #0a0e1a;
    color: #e2e8f0;
}

/* Hide Streamlit chrome */
#MainMenu, footer, header { visibility: hidden; }

/* Hero */
.hero {
    background: linear-gradient(135deg, #0d1b3e 0%, #0a0e1a 60%);
    border: 1px solid #1e3a5f;
    border-radius: 16px;
    padding: 2.5rem 3rem;
    margin-bottom: 2rem;
    position: relative;
    overflow: hidden;
}
.hero::before {
    content: '';
    position: absolute;
    top: -60px; right: -60px;
    width: 240px; height: 240px;
    border-radius: 50%;
    background: radial-gradient(circle, rgba(0,180,255,0.12) 0%, transparent 70%);
    pointer-events: none;
}
.hero-eyebrow {
    font-family: 'Space Mono', monospace;
    font-size: 0.7rem;
    letter-spacing: 0.2em;
    color: #00b4ff;
    text-transform: uppercase;
    margin-bottom: 0.5rem;
}
.hero-title {
    font-size: 2.4rem;
    font-weight: 700;
    color: #f0f6ff;
    line-height: 1.15;
    margin-bottom: 0.6rem;
}
.hero-title span { color: #00b4ff; }
.hero-sub {
    color: #7fa8cc;
    font-size: 1rem;
    max-width: 520px;
    line-height: 1.6;
}

/* Stat cards */
.stat-row { display: flex; gap: 1rem; margin-bottom: 2rem; flex-wrap: wrap; }
.stat-card {
    flex: 1; min-width: 130px;
    background: #0d1b2e;
    border: 1px solid #1e3a5f;
    border-radius: 12px;
    padding: 1.1rem 1.4rem;
}
.stat-value {
    font-family: 'Space Mono', monospace;
    font-size: 1.8rem;
    font-weight: 700;
    color: #00b4ff;
    line-height: 1;
}
.stat-label {
    font-size: 0.75rem;
    color: #5a7fa0;
    margin-top: 0.3rem;
    text-transform: uppercase;
    letter-spacing: 0.1em;
}

/* Section headers */
.section-title {
    font-family: 'Space Mono', monospace;
    font-size: 0.7rem;
    letter-spacing: 0.2em;
    color: #00b4ff;
    text-transform: uppercase;
    margin-bottom: 0.8rem;
}

/* Input card */
.input-card {
    background: #0d1b2e;
    border: 1px solid #1e3a5f;
    border-radius: 14px;
    padding: 1.8rem 2rem;
    margin-bottom: 1.5rem;
}

/* Stacked label override */
label { color: #7fa8cc !important; font-size: 0.82rem !important; }

/* Predict button */
div.stButton > button {
    background: linear-gradient(135deg, #005fa3 0%, #0081d4 100%);
    color: #fff;
    border: none;
    border-radius: 10px;
    padding: 0.75rem 2.5rem;
    font-family: 'Space Grotesk', sans-serif;
    font-weight: 600;
    font-size: 1rem;
    letter-spacing: 0.04em;
    cursor: pointer;
    transition: opacity 0.2s;
    width: 100%;
}
div.stButton > button:hover { opacity: 0.88; }

/* Result cards */
.result-mine {
    background: linear-gradient(135deg, #1a0d0d 0%, #0a0e1a 100%);
    border: 2px solid #ff4444;
    border-radius: 16px;
    padding: 2rem;
    text-align: center;
}
.result-rock {
    background: linear-gradient(135deg, #0d1a0d 0%, #0a0e1a 100%);
    border: 2px solid #00e676;
    border-radius: 16px;
    padding: 2rem;
    text-align: center;
}
.result-icon { font-size: 3.5rem; margin-bottom: 0.5rem; }
.result-label {
    font-family: 'Space Mono', monospace;
    font-size: 0.65rem;
    letter-spacing: 0.25em;
    text-transform: uppercase;
    color: #5a7fa0;
    margin-bottom: 0.3rem;
}
.result-verdict {
    font-size: 2rem;
    font-weight: 700;
    line-height: 1.1;
}
.verdict-mine { color: #ff4444; }
.verdict-rock { color: #00e676; }
.result-desc { color: #7fa8cc; font-size: 0.9rem; margin-top: 0.6rem; }

/* Tabs override */
.stTabs [data-baseweb="tab-list"] {
    background: transparent;
    border-bottom: 1px solid #1e3a5f;
    gap: 0;
}
.stTabs [data-baseweb="tab"] {
    font-family: 'Space Mono', monospace !important;
    font-size: 0.72rem !important;
    color: #5a7fa0 !important;
    letter-spacing: 0.12em !important;
    text-transform: uppercase !important;
    border-radius: 0 !important;
    padding: 0.7rem 1.2rem !important;
}
.stTabs [aria-selected="true"] {
    color: #00b4ff !important;
    border-bottom: 2px solid #00b4ff !important;
    background: transparent !important;
}

/* Number input */
div[data-testid="stNumberInput"] input {
    background: #111e33 !important;
    border: 1px solid #1e3a5f !important;
    color: #e2e8f0 !important;
    border-radius: 8px !important;
    font-family: 'Space Mono', monospace !important;
    font-size: 0.82rem !important;
}

/* Textarea */
textarea {
    background: #111e33 !important;
    border: 1px solid #1e3a5f !important;
    color: #e2e8f0 !important;
    border-radius: 8px !important;
    font-family: 'Space Mono', monospace !important;
    font-size: 0.8rem !important;
}

/* Info box */
.info-box {
    background: #0d1b2e;
    border-left: 3px solid #00b4ff;
    border-radius: 0 8px 8px 0;
    padding: 0.9rem 1.2rem;
    font-size: 0.85rem;
    color: #7fa8cc;
    margin-bottom: 1rem;
}

/* Accuracy badge */
.acc-badge {
    display: inline-block;
    background: rgba(0,180,255,0.12);
    border: 1px solid #00b4ff;
    border-radius: 20px;
    padding: 0.2rem 0.8rem;
    font-family: 'Space Mono', monospace;
    font-size: 0.75rem;
    color: #00b4ff;
}

/* Feature index chip */
.feature-chip {
    font-family: 'Space Mono', monospace;
    font-size: 0.65rem;
    color: #3a6080;
}
</style>
""", unsafe_allow_html=True)


# ── Model loading / training ──────────────────────────────────────────────────
MODEL_PATH = "model.pkl"
DATA_PATH  = "sonar.csv"

@st.cache_resource(show_spinner="Training model on SONAR dataset…")
def load_or_train_model():
    if os.path.exists(MODEL_PATH):
        model = joblib.load(MODEL_PATH)
        # We still need accuracy — retrain quickly for stats
        if os.path.exists(DATA_PATH):
            data = pd.read_csv(DATA_PATH, header=None)
            X = data.drop(columns=[60])
            Y = data[60]
            X_train, X_test, Y_train, Y_test = train_test_split(
                X, Y, test_size=0.1, stratify=Y, random_state=1)
            train_acc = accuracy_score(model.predict(X_train), Y_train)
            test_acc  = accuracy_score(model.predict(X_test),  Y_test)
        else:
            train_acc, test_acc = None, None
        return model, train_acc, test_acc, None

    if not os.path.exists(DATA_PATH):
        return None, None, None, "sonar.csv not found. Please upload it."

    data = pd.read_csv(DATA_PATH, header=None)
    X = data.drop(columns=[60])
    Y = data[60]
    X_train, X_test, Y_train, Y_test = train_test_split(
        X, Y, test_size=0.1, stratify=Y, random_state=1)
    model = LogisticRegression(max_iter=10000)
    model.fit(X_train, Y_train)
    joblib.dump(model, MODEL_PATH)
    train_acc = accuracy_score(model.predict(X_train), Y_train)
    test_acc  = accuracy_score(model.predict(X_test),  Y_test)
    return model, train_acc, test_acc, None


model, train_acc, test_acc, model_error = load_or_train_model()


# ── Hero ──────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="hero">
    <div class="hero-eyebrow">🔊 SONAR Signal Classifier</div>
    <div class="hero-title">Rock vs <span>Mine</span><br>Prediction System</div>
    <div class="hero-sub">
        Logistic Regression model trained on 208 SONAR returns
        across 60 frequency-band energy features. Feed it a signal — get a verdict.
    </div>
</div>
""", unsafe_allow_html=True)

# ── Stats row ─────────────────────────────────────────────────────────────────
if model and train_acc:
    st.markdown(f"""
    <div class="stat-row">
        <div class="stat-card">
            <div class="stat-value">{train_acc*100:.1f}%</div>
            <div class="stat-label">Train Accuracy</div>
        </div>
        <div class="stat-card">
            <div class="stat-value">{test_acc*100:.1f}%</div>
            <div class="stat-label">Test Accuracy</div>
        </div>
        <div class="stat-card">
            <div class="stat-value">208</div>
            <div class="stat-label">Training Samples</div>
        </div>
        <div class="stat-card">
            <div class="stat-value">60</div>
            <div class="stat-label">SONAR Features</div>
        </div>
        <div class="stat-card">
            <div class="stat-value">LR</div>
            <div class="stat-label">Algorithm</div>
        </div>
    </div>
    """, unsafe_allow_html=True)

if model_error:
    st.error(f"⚠️ {model_error}")
    st.stop()

# ── Main content ──────────────────────────────────────────────────────────────
tab1, tab2 = st.tabs(["  PREDICT  ", "  UPLOAD CSV  "])


# ══════════════════════════════════════════════════════════════════════════════
# TAB 1 — Manual / Paste input
# ══════════════════════════════════════════════════════════════════════════════
with tab1:
    col_left, col_right = st.columns([3, 2], gap="large")

    with col_left:
        st.markdown('<div class="section-title">Input Method</div>', unsafe_allow_html=True)

        input_method = st.radio(
            "Choose how to enter the 60 SONAR features:",
            ["Paste comma-separated values", "Enter feature sliders", "Use example signal"],
            label_visibility="collapsed",
            horizontal=True,
        )

        features = None

        # ── Option A: Paste CSV row ───────────────────────────────────────────
        if input_method == "Paste comma-separated values":
            st.markdown('<div class="info-box">Paste 60 comma-separated floats (values typically between 0 and 1) representing energy in each SONAR frequency band.</div>', unsafe_allow_html=True)
            raw = st.text_area(
                "60 feature values",
                height=120,
                placeholder="0.0200, 0.0371, 0.0428, ...",
                label_visibility="collapsed",
            )
            if raw.strip():
                try:
                    vals = [float(x.strip()) for x in raw.split(",") if x.strip()]
                    if len(vals) != 60:
                        st.warning(f"Expected 60 values, got {len(vals)}.")
                    else:
                        features = np.array(vals).reshape(1, -1)
                        st.success(f"✓ {len(vals)} features loaded.")
                except ValueError:
                    st.error("Could not parse values — make sure they're all numbers.")

        # ── Option B: Sliders ─────────────────────────────────────────────────
        elif input_method == "Enter feature sliders":
            st.markdown('<div class="info-box">Adjust each of the 60 frequency-band energy values (0.0 – 1.0).</div>', unsafe_allow_html=True)
            vals = []
            cols = st.columns(6)
            for i in range(60):
                with cols[i % 6]:
                    v = st.number_input(
                        f"F{i+1:02d}",
                        min_value=0.0, max_value=1.0,
                        value=0.0, step=0.001, format="%.4f",
                    )
                    vals.append(v)
            features = np.array(vals).reshape(1, -1)

        # ── Option C: Example signal ──────────────────────────────────────────
        else:
            EXAMPLE_MINE = (0.0200,0.0371,0.0428,0.0207,0.0954,0.0986,0.1539,0.1601,
                            0.3109,0.2111,0.1609,0.1582,0.2238,0.0645,0.0660,0.2273,
                            0.3100,0.2999,0.5078,0.4797,0.5783,0.5071,0.4328,0.5550,
                            0.6711,0.6415,0.7104,0.8080,0.6791,0.3857,0.1307,0.2604,
                            0.5121,0.7547,0.8537,0.8507,0.6692,0.6097,0.4943,0.2744,
                            0.0510,0.2834,0.2825,0.4256,0.2641,0.1386,0.1051,0.1343,
                            0.0383,0.0324,0.0232,0.0027,0.0065,0.0159,0.0072,0.0167,
                            0.0180,0.0084,0.0090,0.0032)
            EXAMPLE_ROCK = (0.0262,0.0582,0.1099,0.1083,0.0974,0.2280,0.2431,0.3771,
                            0.5598,0.6194,0.6333,0.7060,0.5544,0.5320,0.6479,0.6931,
                            0.6759,0.7551,0.8929,0.8619,0.7974,0.6737,0.4293,0.3648,
                            0.5331,0.2413,0.5070,0.8533,0.6863,0.2828,0.2083,0.0559,
                            0.3483,0.6877,0.7995,0.8506,0.8882,0.7894,0.6868,0.4942,
                            0.2538,0.2540,0.2106,0.0997,0.1030,0.1040,0.0529,0.0365,
                            0.0343,0.0159,0.0127,0.0103,0.0063,0.0028,0.0081,0.0057,
                            0.0042,0.0032,0.0056,0.0019)

            ex_choice = st.radio(
                "Pick an example:", ["Mine signal", "Rock signal"],
                horizontal=True, label_visibility="collapsed"
            )
            chosen = EXAMPLE_MINE if ex_choice == "Mine signal" else EXAMPLE_ROCK
            st.markdown(f'<div class="info-box">Loaded a known <b>{"Mine" if ex_choice == "Mine signal" else "Rock"}</b> signal from the SONAR dataset.</div>', unsafe_allow_html=True)
            features = np.array(chosen).reshape(1, -1)

        # ── Predict button ────────────────────────────────────────────────────
        st.markdown("<br>", unsafe_allow_html=True)
        predict_btn = st.button("⚡ Run Prediction", use_container_width=True)

    # ── Right col: Result ──────────────────────────────────────────────────────
    with col_right:
        st.markdown('<div class="section-title">Result</div>', unsafe_allow_html=True)

        if predict_btn and features is not None:
            pred   = model.predict(features)[0]
            prob   = model.predict_proba(features)[0]

            if pred == "M":
                conf = prob[list(model.classes_).index("M")] * 100
                st.markdown(f"""
                <div class="result-mine">
                    <div class="result-icon">💣</div>
                    <div class="result-label">Classification</div>
                    <div class="result-verdict verdict-mine">MINE</div>
                    <div class="result-desc">
                        The SONAR return matches a metal mine signature.<br>
                        <strong style="color:#ff4444">{conf:.1f}%</strong> model confidence.
                    </div>
                </div>
                """, unsafe_allow_html=True)
            else:
                conf = prob[list(model.classes_).index("R")] * 100
                st.markdown(f"""
                <div class="result-rock">
                    <div class="result-icon">🪨</div>
                    <div class="result-label">Classification</div>
                    <div class="result-verdict verdict-rock">ROCK</div>
                    <div class="result-desc">
                        The SONAR return matches a natural rock formation.<br>
                        <strong style="color:#00e676">{conf:.1f}%</strong> model confidence.
                    </div>
                </div>
                """, unsafe_allow_html=True)

            # Confidence bar
            st.markdown("<br>", unsafe_allow_html=True)
            st.markdown('<div class="section-title">Confidence breakdown</div>', unsafe_allow_html=True)
            df_prob = pd.DataFrame({
                "Class": ["Rock (R)", "Mine (M)"],
                "Probability": [
                    prob[list(model.classes_).index("R")],
                    prob[list(model.classes_).index("M")],
                ]
            })
            st.bar_chart(df_prob.set_index("Class"), color="#00b4ff", height=180)

        elif predict_btn and features is None:
            st.warning("Please provide feature values before predicting.")
        else:
            st.markdown("""
            <div style="border:1px dashed #1e3a5f; border-radius:14px; padding:3rem 2rem;
                        text-align:center; color:#3a6080; font-size:0.9rem; margin-top:0.5rem;">
                🔊<br><br>Enter SONAR features on the left<br>and click <b>Run Prediction</b>.
            </div>
            """, unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# TAB 2 — Batch CSV upload
# ══════════════════════════════════════════════════════════════════════════════
with tab2:
    st.markdown('<div class="section-title">Batch Prediction via CSV</div>', unsafe_allow_html=True)
    st.markdown('<div class="info-box">Upload a CSV file with 60 columns (no header, no label column). Each row is one SONAR signal. Results will be appended as a new column.</div>', unsafe_allow_html=True)

    uploaded = st.file_uploader("Upload CSV", type=["csv"], label_visibility="collapsed")

    if uploaded:
        try:
            df_up = pd.read_csv(uploaded, header=None)
            if df_up.shape[1] != 60:
                st.error(f"Expected 60 columns, found {df_up.shape[1]}.")
            else:
                preds = model.predict(df_up.values)
                probs = model.predict_proba(df_up.values)
                df_up["Prediction"] = preds
                df_up["Confidence"] = [
                    f"{probs[i][list(model.classes_).index(preds[i])]*100:.1f}%"
                    for i in range(len(preds))
                ]
                st.success(f"✓ Classified {len(df_up)} signals.")
                mine_count = (df_up["Prediction"] == "M").sum()
                rock_count = (df_up["Prediction"] == "R").sum()
                c1, c2 = st.columns(2)
                c1.metric("💣 Mines detected", mine_count)
                c2.metric("🪨 Rocks detected", rock_count)
                st.dataframe(
                    df_up[["Prediction","Confidence"]].rename(
                        index=lambda i: f"Signal {i+1}"),
                    use_container_width=True,
                )
                csv_out = df_up.to_csv(index=False).encode("utf-8")
                st.download_button(
                    "⬇ Download results CSV",
                    data=csv_out,
                    file_name="sonar_predictions.csv",
                    mime="text/csv",
                )
        except Exception as e:
            st.error(f"Error processing file: {e}")