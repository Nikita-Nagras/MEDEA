import streamlit as st

st.set_page_config(
    page_title="Middle English Dialect Analysis",
    page_icon="📜",
    layout="wide"
)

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
    st.write("Text received:")
    st.write(text)

    st.write("Model selected:")
    st.write(model)
