import pickle
from pathlib import Path
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Liver Disease Prediction", layout="wide")

@st.cache_resource
def load_models():
    with Path(__file__).with_name("model.pkl").open("rb") as f:
        return pickle.load(f)

data = load_models()
st.markdown("""
<style>
.stApp {
    background-color: #FAF9F6;
    color: #333333;
}

header {
    background-color: #FAF9F6 !important;
}

.block-container {
    max-width: 1050px;
    padding-top: 3rem;
}

h1, h2, h3, p, label {
    color: #333333 !important;
}

.result {
    background-color: #FFFFFF;
    padding: 20px;
    border-radius: 8px;
    border: 1px solid #DDDDDD;
    color: #333333;
}

.track {
    height: 8px;
    background-color: #E5E5E5;
    border-radius: 5px;
    margin: 10px 0;
}

.stButton button {
    background-color: #52796F;
    color: white;
    border-radius: 6px;
    border: none;
}

.stButton button p {
    color: white !important;
}
</style>

<h1 style="text-align:center; font-size:32px;">
Liver Disease Prediction
</h1>

<p style="text-align:center; font-size:16px;">
Logistic Regression and Decision Tree
</p>
<hr>
""", unsafe_allow_html=True)
st.caption("Classroom demo only. Use fictional values. These predictions cannot diagnose or rule out disease.")
predict, compare = st.tabs(["Prediction", "Model comparison"])
colors = ["#087F78", "#7753A6"]
columns = data["columns"]
examples = {
    "Example A": [28, 0, 0.7, 0.2, 160, 18, 23, 7.2, 4.0, 1.25],
    "Example B": [57, 1, 8.2, 4.1, 540, 110, 152, 6.4, 2.4, 0.6]
}

def clear():
    st.session_state.show = False

def fill(example):
    clear()
    for key, value in zip(columns, examples[example]):
        st.session_state[key] = value

if "show" not in st.session_state:
    fill("Example A")

with predict:
    left, right = st.columns([1.65, 1])
    with left:
        st.subheader("Lab values")
        st.caption("Try a sample or edit the values below. Reset restores Example A.")
        for col, example in zip(st.columns(2), examples):
            col.button(example, on_click=fill, args=(example,), use_container_width=True)
        values = {}
        for i, name in enumerate(columns):
            if i % 2 == 0:
                row = st.columns(2)
            field = row[i % 2]
            if name == "Gender":
                values[name] = field.selectbox(name, [0, 1], key=name,
                    format_func=lambda v: ["Female", "Male"][v], on_change=clear)
            elif name in ["Age", "ALP", "ALT", "AST"]:
                label = name + (" (years)" if name == "Age" else " (U/L)")
                values[name] = field.number_input(label, min_value=0, key=name, on_change=clear)
            else:
                unit = " (mg/dL)" if "bilirubin" in name else " (g/dL)"
                label = name if name == "A/G ratio" else name + unit
                values[name] = field.number_input(label, min_value=0.0, step=0.05,
                                                  key=name, on_change=clear)
        a, b = st.columns([2, 1])
        if a.button("Predict", type="primary", use_container_width=True):
            if values["Direct bilirubin"] > values["Total bilirubin"]:
                st.error("Direct bilirubin cannot exceed total bilirubin.")
            elif values["Albumin"] >= values["Total protein"]:
                st.error("Total protein must be greater than albumin.")
            else:
                st.session_state.show = True
        b.button("Reset", on_click=fill, args=("Example A",), use_container_width=True)

    with right:
        st.subheader("Model results")
        sample = pd.DataFrame([values], columns=columns)
        answers = []
        for color, (name, model) in zip(colors, data["models"].items()):
            answer, score, width = "Awaiting prediction", "—", 0
            if st.session_state.show:
                answer = "Class 1 - Liver Disease" if model.predict(sample)[0] else "Class 0 - No Liver Disease"
                answers.append(answer)
                width = model.predict_proba(sample)[0, 1] * 100
                score = f"{width:.1f}%"
            st.markdown(f"""
            <div class="result" style="border-left:5px solid {color}">
            <b style="color:{color}">{name}</b>
            <div style="font-size:23px;margin:10px 0">{answer}</div>
            Disease score <b style="float:right">{score}</b>
            <div class="track"><div style="height:100%;border-radius:8px;
            background:{color};width:{width}%"></div></div></div>
            """, unsafe_allow_html=True)
        if answers:
            st.write("Both models agree." if answers[0] == answers[1] else "The models disagree on this example.")
        st.caption("The bars show the probability assigned to the disease class. Class weighting affects these scores, so they are not estimates of personal medical risk.")

with compare:
    st.subheader("Test set performance")
    st.caption(f"{data['train_size']} training records · {data['test_size']} test records · 80/20 split")
    scores = pd.DataFrame(data["scores"])
    selected = st.multiselect("Metrics to compare", list(scores.index),
                              default=["Accuracy", "Recall", "Specificity", "F1"])
    if selected:
        st.bar_chart(scores.loc[selected] * 100, stack=False, color=colors, y_label="Score (%)")
    st.dataframe(scores.round(3), use_container_width=True)
    name = st.selectbox("Confusion matrix", list(data["models"]))
    matrix = data["matrices"][name]
    st.table(pd.DataFrame(matrix, index=["Actual no disease", "Actual disease"],
                          columns=["Predicted no disease", "Predicted disease"]))
    st.write(f"Missed disease records: {matrix[1][0]} · False positives: {matrix[0][1]}")
    st.caption("Recall counts the share of disease records detected. Specificity counts the share of no-disease records correctly identified.")
