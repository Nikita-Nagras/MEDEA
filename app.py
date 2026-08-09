import streamlit as st
from backend.model_loader import load_supervised_models
from backend.logistic_backend import predict_logistic
from backend.svm_backend import predict_svm
from backend.mlp_backend import predict_mlp
from backend.text_pipeline import prepare_text

st.set_page_config(
    page_title="Middle English Dialect Analysis",
    page_icon="📜",
    layout="wide"
)

supervised_model = load_supervised_models()

st.title("📜 Middle English Dialect Analysis Tool")

st.write(
    """
    Upload or paste a Middle English passage below.
    """
)

text = st.text_area(
    "Middle English Text",
    height=250
)

model = st.selectbox(
    "Classification Model",
    (
        "Logistic Regression",
        "Support Vector Machine (SVM)",
        "MLP Classifier"
    )
)

if st.button("Analyze"):

    me_text, linguistic_profile = prepare_text(text)

    if model == "Logistic Regression":

        result = predict_logistic(
            supervised_model,
            linguistic_profile.pseudo_text,
            linguistic_profile.tokens
        )

    elif model == "Support Vector Machine (SVM)":

        result = predict_svm(
            supervised_model,
            linguistic_profile.pseudo_text,
            linguistic_profile.tokens
        )

    elif model == "MLP Classifier":

        result = predict_mlp(
            supervised_model,
            text
        )

    st.write(result)
