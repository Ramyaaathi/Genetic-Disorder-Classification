import os, json, subprocess, sys
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt

st.set_page_config(page_title="Genetic Disorder Classifier", page_icon="🧬", layout="wide")
st.title("🧬 Genetic Disorder Risk Classification System")
st.caption("Logistic Regression • Preliminary classification support only—not a medical diagnosis.")

MODEL_PATH = os.path.join("models", "model.pkl")
METRICS_PATH = os.path.join("models", "metrics.json")
INFO_PATH = os.path.join("models", "feature_info.json")

def ensure_model():
    if not (os.path.exists(MODEL_PATH) and os.path.exists(METRICS_PATH) and os.path.exists(INFO_PATH)):
        with st.spinner("Training model from dataset. This may take a few minutes..."):
            result = subprocess.run([sys.executable, "train_model.py"], capture_output=True, text=True)
        if result.returncode != 0:
            st.error(result.stderr or result.stdout)
            st.stop()
    return joblib.load(MODEL_PATH), json.load(open(METRICS_PATH)), json.load(open(INFO_PATH))

try:
    model, metrics, info = ensure_model()
except Exception as e:
    st.error(f"Could not load/train model: {e}")
    st.info("Place data/train_genetic_disorders.csv in the project folder and run the app again.")
    st.stop()

with st.sidebar:
    st.header("Model Performance")
    st.metric("Test Accuracy", f"{metrics['accuracy']:.1%}")
    if metrics.get("cv_mean") is not None:
        st.metric("Mean CV Accuracy", f"{metrics['cv_mean']:.1%}")
    st.write("**Test-set classification report**")
    report = metrics["report"]
    rows = []
    for label in metrics["labels"]:
        r = report.get(label, {})
        rows.append({"Category": label, "Precision": r.get("precision", 0),
                     "Recall": r.get("recall", 0), "F1-score": r.get("f1-score", 0)})
    st.dataframe(pd.DataFrame(rows).set_index("Category"), use_container_width=True)

tab1, tab2, tab3 = st.tabs(["Patient Prediction", "Model Evaluation", "Dataset"])

with tab1:
    st.subheader("Enter patient attributes")
    with st.form("prediction_form"):
        inputs = {}
        cols = st.columns(2)
        for i, feature in enumerate(info["features"]):
            with cols[i % 2]:
                if feature in info["numeric"]:
                    default = info["defaults"].get(feature, 0)
                    try: default = float(default)
                    except: default = 0.0
                    inputs[feature] = st.number_input(feature, value=default, key=f"num_{feature}")
                else:
                    options = info["category_options"].get(feature, [])
                    default = str(info["defaults"].get(feature, ""))
                    options = list(dict.fromkeys([default] + options))
                    if options:
                        inputs[feature] = st.selectbox(feature, options, key=f"cat_{feature}")
                    else:
                        inputs[feature] = st.text_input(feature, value=default, key=f"text_{feature}")
        submitted = st.form_submit_button("Predict Genetic Disorder", type="primary")
    if submitted:
        input_df = pd.DataFrame([inputs], columns=info["features"])
        prediction = model.predict(input_df)[0]
        st.success(f"Predicted category: **{prediction}**")
        if hasattr(model, "predict_proba"):
            prob = model.predict_proba(input_df)[0]
            classes = model.named_steps["classifier"].classes_
            best = float(np.max(prob))
            st.metric("Probability for predicted category", f"{best:.1%}")
            st.write("Class probabilities")
            st.bar_chart(pd.DataFrame({"Probability": prob}, index=classes))
        st.warning("This is an educational machine-learning output and must not be used to diagnose or guide treatment.")

with tab2:
    st.subheader("Confusion Matrix")
    cm = np.array(metrics["confusion_matrix"])
    labels = metrics["labels"]
    fig, ax = plt.subplots()
    ax.imshow(cm)
    ax.set_xticks(range(len(labels))); ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.set_yticks(range(len(labels))); ax.set_yticklabels(labels)
    ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, cm[i, j], ha="center", va="center")
    fig.tight_layout()
    st.pyplot(fig)
    st.subheader("Classification Metrics")
    st.dataframe(pd.DataFrame(rows if "rows" in locals() else [
        {"Category": label, "Precision": metrics["report"].get(label,{}).get("precision",0),
         "Recall": metrics["report"].get(label,{}).get("recall",0),
         "F1-score": metrics["report"].get(label,{}).get("f1-score",0)}
        for label in labels]).set_index("Category"), use_container_width=True)
    if metrics.get("cv_scores"):
        st.write("Cross-validation accuracy scores:", [round(x, 3) for x in metrics["cv_scores"]])
        st.write("Mean:", round(metrics["cv_mean"], 3))

with tab3:
    st.subheader("Dataset preview and class distribution")
    path = os.path.join("data", "train_genetic_disorders.csv")
    if os.path.exists(path):
        df = pd.read_csv(path)
        st.write(f"Rows: {len(df):,} | Columns: {len(df.columns)}")
        st.dataframe(df.head(20), use_container_width=True)
        if "Genetic Disorder" in df.columns:
            st.bar_chart(df["Genetic Disorder"].value_counts(dropna=False))
    else:
        st.info("Dataset preview unavailable.")
