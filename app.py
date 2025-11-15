import streamlit as st
import pickle
import numpy as np

# -----------------------------
# Load models & vectorizer (cached)
# -----------------------------
@st.cache_resource
def load_pickle(path):
    with open(path, "rb") as f:
        obj = pickle.load(f)
    return obj

LOG_REG_PATH = "log_reg_model.pkl"
SVM_PATH = "svm_model.pkl"
VECTORIZER_PATH = "vectorized_data.pkl"   # this should be your Tfidf/CountVectorizer

log_reg_model = load_pickle(LOG_REG_PATH)
svm_model = load_pickle(SVM_PATH)
vectorizer = load_pickle(VECTORIZER_PATH)

# -----------------------------
# Label mapping (change if needed)
# -----------------------------
label_map = {
    0: "Negative",
    1: "Neutral",
    2: "Positive"
}

emoji_map = {
    0: "😡",
    1: "😐",
    2: "😄"
}

color_map = {
    0: "#ff4b4b",   # red
    1: "#f1c40f",   # yellow
    2: "#2ecc71"    # green
}

def to_label_name(label):
    return label_map.get(label, str(label))


# -----------------------------
# Generic prediction function
# -----------------------------
def predict_with_model(model, text: str):
    # convert raw text -> numeric features using the saved vectorizer
    X = vectorizer.transform([text])

    # model prediction
    pred = model.predict(X)[0]

    # probability or score-based approximation
    proba = None
    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(X)[0]
    elif hasattr(model, "decision_function"):
        scores = model.decision_function(X)[0]
        scores = np.array(scores)
        if scores.ndim == 0:
            scores = np.array([scores, -scores])
        scores = scores - np.max(scores)
        exp_scores = np.exp(scores)
        proba = exp_scores / exp_scores.sum()

    return pred, proba


# -----------------------------
# Streamlit Page Config
# -----------------------------
st.set_page_config(
    page_title="Sentiment Analysis App",
    page_icon="🛒",
    layout="centered"
)

# -----------------------------
# HEADER
# -----------------------------
st.markdown(
    """
    <h1 style="text-align:center;">🛒 Amazon Review Sentiment Analysis</h1>
    <p style="text-align:center;">
        Compare <b>Logistic Regression</b> and <b>SVM</b> predictions on your own review text.
    </p>
    """,
    unsafe_allow_html=True,
)

# -----------------------------
# SIDEBAR
# -----------------------------
with st.sidebar:
    st.header("⚙️ Settings")
    model_choice = st.radio(
        "Select model:",
        ["Logistic Regression", "SVM", "Both"],
        index=2
    )
    st.markdown("---")
    st.caption(
        "Make sure <code>log_reg_model.pkl</code>, "
        "<code>svm_model.pkl</code> and <code>vectorized_data.pkl</code> "
        "are in the same folder as this file.",
        unsafe_allow_html=True
    )

# -----------------------------
# INPUT SECTION
# -----------------------------
st.markdown("### ✍️ Enter Review Text")

review_text = st.text_area(
    label="Review Text",
    label_visibility="collapsed",  # keeps Streamlit happy, hides visually
    placeholder="Example: This product is amazing. The quality is great and delivery was fast!",
    height=150
)

col_input1, col_input2 = st.columns([1, 3])
with col_input1:
    predict_button = st.button("🔮 Predict Sentiment")

# -----------------------------
# RESULT CARD HELPER
# -----------------------------
def show_result_card(model_name, pred_label, proba):
    label_name = to_label_name(pred_label)
    emoji = emoji_map.get(pred_label, "❓")
    color = color_map.get(pred_label, "#3498db")

    # nice colored card
    st.markdown(
        f"""
        <div style="
            border-radius: 10px;
            padding: 15px 20px;
            margin-top: 10px;
            margin-bottom: 10px;
            background-color: #111111;
            border: 1px solid #333333;
        ">
            <h3 style="margin-bottom: 8px;">{model_name}</h3>
            <div style="
                display: inline-block;
                padding: 8px 12px;
                border-radius: 20px;
                background-color: {color};
                color: white;
                font-weight: bold;
                margin-bottom: 8px;
            ">
                {emoji} {label_name} (class {pred_label})
            </div>
        """,
        unsafe_allow_html=True
    )

    if proba is not None:
        st.markdown("**Class probabilities:**")
        for idx, p in enumerate(proba):
            name = to_label_name(idx)
            st.write(f"- Class {idx} → {name}: `{p:.3f}`")

    st.markdown("<hr style='border: 0.5px solid #333;'>", unsafe_allow_html=True)


# -----------------------------
# PREDICTION + OUTPUT SECTION
# -----------------------------
if predict_button:
    if not review_text.strip():
        st.warning("Please enter a review first.")
    else:
        st.markdown("### 📤 Model Output")

        if model_choice in ["Logistic Regression", "Both"]:
            pred_lr, proba_lr = predict_with_model(log_reg_model, review_text)

        if model_choice in ["SVM", "Both"]:
            pred_svm, proba_svm = predict_with_model(svm_model, review_text)

        if model_choice == "Logistic Regression":
            show_result_card("🔹 Logistic Regression", pred_lr, proba_lr)

        elif model_choice == "SVM":
            show_result_card("🔸 SVM", pred_svm, proba_svm)

        else:  # Both
            col1, col2 = st.columns(2)
            with col1:
                show_result_card("🔹 Logistic Regression", pred_lr, proba_lr)
            with col2:
                show_result_card("🔸 SVM", pred_svm, proba_svm)
else:
    st.info("Enter a review above and click **Predict Sentiment** to see results.")
