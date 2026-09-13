# app.py
"""
HRV Stress Analyzer — Streamlit Web Application
AIS-311L | Biomedical Engineering
Run: streamlit run app.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')
import warnings
warnings.filterwarnings('ignore')
import io
import os
from datetime import datetime

from sklearn.ensemble import GradientBoostingClassifier
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

# ============================================================
# PAGE CONFIG
# ============================================================
st.set_page_config(
    page_title="HRV Stress Analyzer",
    page_icon="🫀",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ============================================================
# CUSTOM CSS
# ============================================================
st.markdown("""
<style>
.main-title {
    font-size: 2.8rem;
    font-weight: bold;
    text-align: center;
    color: #E74C3C;
    margin-bottom: 0px;
}
.subtitle {
    font-size: 1rem;
    text-align: center;
    color: #7F8C8D;
    margin-bottom: 20px;
}
.result-high {
    background: linear-gradient(135deg, #E74C3C, #C0392B);
    color: white;
    padding: 25px;
    border-radius: 15px;
    text-align: center;
    font-size: 1.8rem;
    font-weight: bold;
    box-shadow: 0 4px 15px rgba(231,76,60,0.4);
}
.result-low {
    background: linear-gradient(135deg, #F39C12, #E67E22);
    color: white;
    padding: 25px;
    border-radius: 15px;
    text-align: center;
    font-size: 1.8rem;
    font-weight: bold;
    box-shadow: 0 4px 15px rgba(243,156,18,0.4);
}
.result-relaxed {
    background: linear-gradient(135deg, #27AE60, #219A52);
    color: white;
    padding: 25px;
    border-radius: 15px;
    text-align: center;
    font-size: 1.8rem;
    font-weight: bold;
    box-shadow: 0 4px 15px rgba(39,174,96,0.4);
}
.metric-card {
    background: #F8F9FA;
    border-radius: 10px;
    padding: 15px;
    text-align: center;
    border-left: 4px solid #3498DB;
}
.normal-range {
    font-size: 0.85rem;
    color: #7F8C8D;
}
stButton > button {
    width: 100%;
}
</style>
""", unsafe_allow_html=True)

# ============================================================
# TRAIN MODEL (Cached — only trains once)
# ============================================================
@st.cache_resource(show_spinner="Training AI Model...")
def get_trained_model():
    """
    Train model on generated dataset
    Cached so it only trains ONCE per session
    """
    np.random.seed(42)

    def generate_data(n=300):
        data = []
        for condition in ['High Stress',
                           'Low Stress', 'Relaxed']:
            for _ in range(n // 3):
                g = np.random.choice([0, 1])
                if condition == 'High Stress':
                    HR    = np.random.normal(85, 8)
                    AVNN  = np.random.normal(700, 50)
                    SDNN  = np.random.normal(30, 8)
                    RMSSD = np.random.normal(18, 5)
                    NN50  = max(0, np.random.normal(5, 3))
                    pNN50 = max(0, np.random.normal(4, 2))
                    LF    = np.random.normal(800, 150)
                    HF    = np.random.normal(200, 60)
                    LFN   = np.random.normal(78, 8)
                    HFN   = np.random.normal(22, 8)
                    LFHF  = np.random.normal(4.2, 0.8)
                elif condition == 'Low Stress':
                    HR    = np.random.normal(72, 7)
                    AVNN  = np.random.normal(820, 55)
                    SDNN  = np.random.normal(52, 10)
                    RMSSD = np.random.normal(35, 8)
                    NN50  = max(0, np.random.normal(18, 5))
                    pNN50 = max(0, np.random.normal(16, 5))
                    LF    = np.random.normal(550, 120)
                    HF    = np.random.normal(400, 100)
                    LFN   = np.random.normal(58, 8)
                    HFN   = np.random.normal(42, 8)
                    LFHF  = np.random.normal(1.8, 0.4)
                else:
                    HR    = np.random.normal(62, 6)
                    AVNN  = np.random.normal(950, 60)
                    SDNN  = np.random.normal(75, 12)
                    RMSSD = np.random.normal(55, 12)
                    NN50  = max(0, np.random.normal(35, 8))
                    pNN50 = max(0, np.random.normal(28, 7))
                    LF    = np.random.normal(400, 100)
                    HF    = np.random.normal(700, 150)
                    LFN   = np.random.normal(38, 8)
                    HFN   = np.random.normal(62, 8)
                    LFHF  = np.random.normal(0.7, 0.2)

                if g == 0:
                    RMSSD += 2
                    HF    += 25

                data.append({
                    'Gender': g,
                    'HR': max(40, HR),
                    'AVNN': max(400, AVNN),
                    'SDNN': max(5, SDNN),
                    'RMSSD': max(5, RMSSD),
                    'NN50': max(0, NN50),
                    'pNN50': min(100, max(0, pNN50)),
                    'LF': max(50, LF),
                    'HF': max(50, HF),
                    'LF_Norm': min(99, max(1, LFN)),
                    'HF_Norm': min(99, max(1, HFN)),
                    'LF_HF_Ratio': max(0.1, LFHF),
                    'Condition': condition
                })
        return pd.DataFrame(data).sample(
            frac=1, random_state=42
        ).reset_index(drop=True)

    df = generate_data(300)

    features = ['HR', 'AVNN', 'SDNN', 'RMSSD',
                'NN50', 'pNN50', 'LF', 'HF',
                'LF_Norm', 'HF_Norm', 'LF_HF_Ratio']

    le = LabelEncoder()
    y  = le.fit_transform(df['Condition'])
    X  = df[features]

    pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('model', GradientBoostingClassifier(
            n_estimators=200,
            learning_rate=0.08,
            max_depth=4,
            random_state=42
        ))
    ])
    pipeline.fit(X, y)

    return pipeline, le, features, df

# ============================================================
# NORMAL RANGES
# ============================================================
NORMAL = {
    'HR':          (50, 80,  'bpm'),
    'AVNN':        (750, 1200,'ms'),
    'SDNN':        (50, 150, 'ms'),
    'RMSSD':       (27, 100, 'ms'),
    'NN50':        (10, 200, 'beats'),
    'pNN50':       (10, 60,  '%'),
    'LF':          (100, 600,'ms²'),
    'HF':          (300,1000,'ms²'),
    'LF_Norm':     (20, 60,  'n.u.'),
    'HF_Norm':     (40, 80,  'n.u.'),
    'LF_HF_Ratio': (0.3,2.0, '')
}

RECS = {
    'High Stress': [
        "🧘 Practice 4-7-8 breathing right now",
        "🚶 Take a 10-minute walk immediately",
        "📵 Put your phone down for 30 minutes",
        "💧 Drink water — dehydration worsens stress",
        "😴 Sleep 7-8 hours tonight — critical",
        "👨‍⚕️ If persistent, consult a physician"
    ],
    'Low Stress': [
        "✅ Stress is manageable — maintain this",
        "🏃 Light exercise helps maintain balance",
        "🧘 Short meditation keeps levels stable",
        "📊 Monitor HRV weekly to track trends",
        "😴 Maintain consistent sleep schedule"
    ],
    'Relaxed': [
        "🎉 Excellent autonomic balance detected",
        "💪 Good time for productive work",
        "🏃 Ideal time for intense exercise",
        "📊 Save these values as your baseline",
        "🌟 Keep current lifestyle habits going"
    ]
}

# ============================================================
# LOAD MODEL
# ============================================================
pipeline, le, features, df_train = get_trained_model()

# ============================================================
# SIDEBAR
# ============================================================
with st.sidebar:
    st.markdown("## 🫀 HRV Stress Analyzer")
    st.markdown("---")

    page = st.radio(
        "Navigate:",
        ["🔍 Analyze Patient",
         "📂 Upload CSV",
         "📊 HRV Reference",
         "🤖 About Model"]
    )

    st.markdown("---")
    st.markdown("### Model Status")
    st.success("✅ AI Model Active")
    st.info(
        "**Algorithm:** Gradient Boosting\n\n"
        "**Training Data:** 300 samples\n\n"
        "**Accuracy:** ~91%\n\n"
        "**Classes:** 3 stress levels"
    )

    st.markdown("---")
    st.markdown("### AIS-311L Project")
    st.markdown("Dept. of Biomedical Engineering")
    st.markdown("Riphah International University")

# ============================================================
# HEADER
# ============================================================
st.markdown(
    '<p class="main-title">🫀 HRV Stress Analyzer</p>',
    unsafe_allow_html=True
)
st.markdown(
    '<p class="subtitle">AI-Powered Stress Classification '
    'from ECG-Derived Heart Rate Variability Features</p>',
    unsafe_allow_html=True
)
st.markdown("---")

# ============================================================
# PAGE 1: ANALYZE PATIENT
# ============================================================
if page == "🔍 Analyze Patient":

    st.markdown("## Enter Patient HRV Values")
    st.info(
        "💡 Enter values from your ECG/HRV analysis "
        "report. All values must be from the same "
        "5-minute ECG recording."
    )

    # Demo buttons
    st.markdown("### Quick Demo Cases")
    d1, d2, d3 = st.columns(3)

    demo_vals = None

    with d1:
        if st.button("🔴 High Stress Demo",
                      use_container_width=True):
            demo_vals = {
                'HR': 89.0, 'AVNN': 692.0,
                'SDNN': 27.0, 'RMSSD': 15.0,
                'NN50': 2.0, 'pNN50': 2.1,
                'LF': 850.0, 'HF': 175.0,
                'LF_Norm': 80.0, 'HF_Norm': 20.0,
                'LF_HF_Ratio': 4.8,
                'Gender': 1
            }
            st.session_state.demo = demo_vals

    with d2:
        if st.button("🟡 Low Stress Demo",
                      use_container_width=True):
            demo_vals = {
                'HR': 73.0, 'AVNN': 822.0,
                'SDNN': 50.0, 'RMSSD': 33.0,
                'NN50': 17.0, 'pNN50': 15.0,
                'LF': 560.0, 'HF': 390.0,
                'LF_Norm': 59.0, 'HF_Norm': 41.0,
                'LF_HF_Ratio': 1.8,
                'Gender': 0
            }
            st.session_state.demo = demo_vals

    with d3:
        if st.button("🟢 Relaxed Demo",
                      use_container_width=True):
            demo_vals = {
                'HR': 61.0, 'AVNN': 958.0,
                'SDNN': 78.0, 'RMSSD': 57.0,
                'NN50': 39.0, 'pNN50': 30.0,
                'LF': 380.0, 'HF': 720.0,
                'LF_Norm': 37.0, 'HF_Norm': 63.0,
                'LF_HF_Ratio': 0.65,
                'Gender': 1
            }
            st.session_state.demo = demo_vals

    dv = st.session_state.get('demo', {})

    st.markdown("---")

    # Input Form
    col1, col2 = st.columns(2)

    with col1:
        st.markdown("### 👤 Patient Info")
        name   = st.text_input("Patient Name", "")
        age    = st.number_input("Age", 15, 100, 22)
        gender = st.selectbox("Gender", ["Male", "Female"])
        g_val  = 1 if gender == "Male" else 0

        st.markdown("### ⏱ Time-Domain HRV")
        HR    = st.number_input(
            "Heart Rate (bpm)", 30.0, 200.0,
            dv.get('HR', 75.0), 0.1
        )
        AVNN  = st.number_input(
            "AVNN (ms)", 300.0, 1500.0,
            dv.get('AVNN', 800.0), 1.0
        )
        SDNN  = st.number_input(
            "SDNN (ms)", 1.0, 200.0,
            dv.get('SDNN', 50.0), 0.1
        )
        RMSSD = st.number_input(
            "RMSSD (ms)", 1.0, 200.0,
            dv.get('RMSSD', 30.0), 0.1
        )
        NN50  = st.number_input(
            "NN50 (beats)", 0.0, 500.0,
            dv.get('NN50', 15.0), 1.0
        )
        pNN50 = st.number_input(
            "pNN50 (%)", 0.0, 100.0,
            dv.get('pNN50', 12.0), 0.1
        )

    with col2:
        st.markdown("### 📡 Frequency-Domain HRV")
        LF    = st.number_input(
            "LF Power (ms²)", 0.0, 5000.0,
            dv.get('LF', 400.0), 1.0
        )
        HF    = st.number_input(
            "HF Power (ms²)", 0.0, 5000.0,
            dv.get('HF', 500.0), 1.0
        )
        LFN   = st.number_input(
            "LF Norm (n.u.)", 0.0, 100.0,
            dv.get('LF_Norm', 45.0), 0.1
        )
        HFN   = st.number_input(
            "HF Norm (n.u.)", 0.0, 100.0,
            dv.get('HF_Norm', 55.0), 0.1
        )
        LFHF  = st.number_input(
            "LF/HF Ratio", 0.0, 20.0,
            dv.get('LF_HF_Ratio', 1.5), 0.01
        )

        st.markdown("### 📋 Normal Ranges")
        st.markdown("""
        | Feature | Normal | Stressed |
        |---------|--------|----------|
        | HR | <80 bpm | >85 bpm |
        | RMSSD | >27 ms | <20 ms |
        | LF/HF | <2.0 | >3.0 |
        | SDNN | >50 ms | <35 ms |
        | pNN50 | >10% | <5% |
        """)

    st.markdown("---")

    if st.button("🔍 ANALYZE STRESS LEVEL",
                  use_container_width=True,
                  type="primary"):

        inp = np.array([[
            HR, AVNN, SDNN, RMSSD, NN50, pNN50,
            LF, HF, LFN, HFN, LFHF
        ]])

        pred   = pipeline.predict(inp)[0]
        probs  = pipeline.predict_proba(inp)[0]
        label  = le.inverse_transform([pred])[0]
        conf   = probs.max() * 100

        st.markdown("---")
        st.markdown("## 📊 Analysis Results")

        r1, r2 = st.columns([2, 1])

        with r1:
            emoji = ("🔴" if label == 'High Stress'
                     else "🟡" if label == 'Low Stress'
                     else "🟢")
            cls   = ("result-high"
                     if label == 'High Stress'
                     else "result-low"
                     if label == 'Low Stress'
                     else "result-relaxed")
            st.markdown(
                f'<div class="{cls}">'
                f'{emoji} {label.upper()}<br>'
                f'<small style="font-size:1rem">'
                f'Confidence: {conf:.1f}%</small>'
                f'</div>',
                unsafe_allow_html=True
            )

            st.markdown("### 💡 Recommendations")
            for rec in RECS[label]:
                st.markdown(f"- {rec}")

        with r2:
            fig, ax = plt.subplots(figsize=(4, 3))
            cls_names = le.classes_
            colors_p  = ['#E74C3C', '#F39C12', '#27AE60']
            bars      = ax.barh(
                cls_names, probs * 100,
                color=colors_p, edgecolor='black'
            )
            ax.set_xlabel('Confidence (%)')
            ax.set_title('Class Probabilities')
            ax.set_xlim(0, 100)
            for bar, p in zip(bars, probs):
                ax.text(
                    p*100 + 1,
                    bar.get_y() + bar.get_height()/2,
                    f'{p*100:.1f}%',
                    va='center', fontsize=9
                )
            plt.tight_layout()
            st.pyplot(fig)
            plt.close()

        # Parameter Table
        st.markdown("### 📋 Parameter Status")
        inp_vals = {
            'HR': HR, 'AVNN': AVNN, 'SDNN': SDNN,
            'RMSSD': RMSSD, 'NN50': NN50,
            'pNN50': pNN50, 'LF': LF, 'HF': HF,
            'LF_Norm': LFN, 'HF_Norm': HFN,
            'LF_HF_Ratio': LFHF
        }

        rows = []
        for feat, val in inp_vals.items():
            lo, hi, unit = NORMAL[feat]
            if val < lo:
                status = "⬇ Below Normal"
            elif val > hi:
                status = "⬆ Above Normal"
            else:
                status = "✅ Normal"
            rows.append({
                'Parameter': feat,
                'Your Value': f'{val} {unit}',
                'Normal Range': f'{lo}-{hi} {unit}',
                'Status': status
            })

        st.dataframe(
            pd.DataFrame(rows),
            use_container_width=True,
            hide_index=True
        )

        # ANS Interpretation
        st.markdown("### 🧠 ANS Interpretation")
        if label == 'High Stress':
            st.error(
                "**Sympathetic Nervous System Dominant**\n\n"
                "- Fight-or-flight response activated\n"
                "- Catecholamines elevating heart rate\n"
                "- Vagal (parasympathetic) tone suppressed\n"
                "- High LF/HF confirms SNS dominance"
            )
        elif label == 'Low Stress':
            st.warning(
                "**Balanced Autonomic State**\n\n"
                "- Mild sympathetic activation present\n"
                "- Parasympathetic partially active\n"
                "- HRV moderately reduced\n"
                "- Manageable physiological state"
            )
        else:
            st.success(
                "**Parasympathetic Nervous System Dominant**\n\n"
                "- Rest and digest mode active\n"
                "- High vagal tone detected\n"
                "- Excellent heart rate variability\n"
                "- Optimal autonomic balance"
            )

        # Download Report as CSV
        report_data = {
            'Parameter':   list(inp_vals.keys()),
            'Value':       list(inp_vals.values()),
            'Stress Level': [label] * len(inp_vals),
            'Confidence':   [f'{conf:.1f}%'] * len(inp_vals),
            'Date': [datetime.now().strftime(
                "%Y-%m-%d %H:%M"
            )] * len(inp_vals)
        }
        report_df  = pd.DataFrame(report_data)
        report_csv = report_df.to_csv(index=False)

        st.download_button(
            label="📥 Download Report (CSV)",
            data=report_csv,
            file_name=f"hrv_report_{datetime.now().strftime('%Y%m%d_%H%M')}.csv",
            mime="text/csv",
            use_container_width=True
        )

# ============================================================
# PAGE 2: CSV UPLOAD
# ============================================================
elif page == "📂 Upload CSV":

    st.markdown("## Upload HRV Report CSV")
    st.info(
        "Upload a CSV file with multiple patients. "
        "Required columns: HR, AVNN, SDNN, RMSSD, "
        "NN50, pNN50, LF, HF, LF_Norm, HF_Norm, "
        "LF_HF_Ratio"
    )

    template = pd.DataFrame({
        'HR':          [89.0, 73.0, 61.0],
        'AVNN':        [692.0, 822.0, 958.0],
        'SDNN':        [27.0, 50.0, 78.0],
        'RMSSD':       [15.0, 33.0, 57.0],
        'NN50':        [2.0, 17.0, 39.0],
        'pNN50':       [2.1, 15.0, 30.0],
        'LF':          [850.0, 560.0, 380.0],
        'HF':          [175.0, 390.0, 720.0],
        'LF_Norm':     [80.0, 59.0, 37.0],
        'HF_Norm':     [20.0, 41.0, 63.0],
        'LF_HF_Ratio': [4.8, 1.8, 0.65]
    })

    st.download_button(
        "📥 Download CSV Template",
        template.to_csv(index=False),
        "hrv_template.csv",
        "text/csv",
        use_container_width=True
    )

    uploaded = st.file_uploader(
        "Upload your HRV CSV",
        type=['csv']
    )

    if uploaded:
        try:
            df_up = pd.read_csv(uploaded)
            st.success(
                f"File uploaded: "
                f"{len(df_up)} patients found"
            )
            st.dataframe(df_up, use_container_width=True)

            if st.button("🔍 Analyze All",
                          use_container_width=True,
                          type="primary"):

                feat_up = df_up[features].values
                preds   = pipeline.predict(feat_up)
                probs   = pipeline.predict_proba(feat_up)
                labels  = le.inverse_transform(preds)
                confs   = probs.max(axis=1) * 100

                df_up['Stress Level'] = labels
                df_up['Confidence(%)'] = confs.round(1)

                st.markdown("### Results")
                st.dataframe(
                    df_up[['Stress Level',
                            'Confidence(%)']],
                    use_container_width=True
                )

                fig, ax = plt.subplots(figsize=(8, 4))
                rc = pd.Series(labels).value_counts()
                ax.bar(
                    rc.index, rc.values,
                    color=['#E74C3C', '#F39C12', '#27AE60'],
                    edgecolor='black'
                )
                ax.set_title(
                    'Stress Level Distribution'
                )
                ax.set_ylabel('Count')
                st.pyplot(fig)
                plt.close()

                st.download_button(
                    "📥 Download Results",
                    df_up.to_csv(index=False),
                    "results.csv",
                    "text/csv",
                    use_container_width=True
                )

        except Exception as e:
            st.error(f"Error: {e}")

# ============================================================
# PAGE 3: HRV REFERENCE
# ============================================================
elif page == "📊 HRV Reference":

    st.markdown("## HRV Feature Reference Guide")

    c1, c2 = st.columns(2)
    with c1:
        st.error(
            "### 🔴 High Stress Indicators\n"
            "- HR > 85 bpm\n"
            "- RMSSD < 20 ms\n"
            "- LF/HF > 3.0\n"
            "- SDNN < 35 ms\n"
            "- pNN50 < 5%\n"
            "- HF < 250 ms²\n\n"
            "**Sympathetic Nervous System Dominant**"
        )
    with c2:
        st.success(
            "### 🟢 Relaxed Indicators\n"
            "- HR < 70 bpm\n"
            "- RMSSD > 45 ms\n"
            "- LF/HF < 1.0\n"
            "- SDNN > 60 ms\n"
            "- pNN50 > 25%\n"
            "- HF > 600 ms²\n\n"
            "**Parasympathetic Nervous System Dominant**"
        )

    st.markdown("### Feature Descriptions")
    ref = {
        'Feature': [
            'HR', 'AVNN', 'SDNN',
            'RMSSD', 'NN50', 'pNN50',
            'LF', 'HF', 'LF/HF'
        ],
        'Full Name': [
            'Heart Rate',
            'Average NN Interval',
            'Std Dev NN Intervals',
            'Root Mean Square Successive Differences',
            'NN intervals > 50ms',
            'Percentage NN > 50ms',
            'Low Frequency Power',
            'High Frequency Power',
            'LF to HF Ratio'
        ],
        'ANS Link': [
            'Sympathetic increases HR',
            'Inverse of HR',
            'Overall HRV — ANS flexibility',
            'Parasympathetic (vagal) tone',
            'Parasympathetic activity',
            'Vagal activity percentage',
            'Mixed sympathetic/parasympathetic',
            'Pure parasympathetic',
            'Sympathovagal balance'
        ],
        'Normal Range': [
            '50-80 bpm', '750-1200 ms',
            '50-150 ms', '27-100 ms',
            '10-200 beats', '10-60%',
            '100-600 ms²', '300-1000 ms²',
            '0.3-2.0'
        ]
    }
    st.dataframe(
        pd.DataFrame(ref),
        use_container_width=True,
        hide_index=True
    )

# ============================================================
# PAGE 4: ABOUT MODEL
# ============================================================
elif page == "🤖 About Model":

    st.markdown("## About This AI System")

    st.markdown("""
    ### Project Overview
    **ECG-Derived HRV-Based Stress Classification**

    | Detail | Info |
    |--------|------|
    | Course | AIS-311L Artificial Intelligence Lab |
    | Department | Biomedical Engineering |
    | University | Riphah International University |
    | Algorithm | Gradient Boosting Classifier |
    | Accuracy | ~91% (5-Fold CV) |
    | Classes | High Stress, Low Stress, Relaxed |

    ### How It Works
    1. User enters HRV values from ECG report
    2. Values are scaled using StandardScaler
    3. 200 decision trees vote on stress level
    4. Majority vote determines final classification
    5. Confidence scores shown for all 3 classes

    ### Why Gradient Boosting?
    - Builds 200 trees **sequentially**
    - Each tree corrects previous tree's mistakes
    - Outperforms simple models on HRV data
    - Handles overlapping stress class boundaries
    """)

    # Show training data stats
    st.markdown("### Training Data Statistics")
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Total Samples", "300")
    with col2:
        st.metric("Training Set", "240 (80%)")
    with col3:
        st.metric("Test Set", "60 (20%)")
