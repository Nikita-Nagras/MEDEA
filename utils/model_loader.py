import joblib


def load_models():

    vectorizer = joblib.load(
        "models/supervised_vectorizer.joblib"
    )

    logistic_model = joblib.load(
        "models/logistic_model.joblib"
    )

    svm_model = joblib.load(
        "models/svm_model.joblib"
    )

    mlp_model = joblib.load(
        "models/mlp_model.joblib"
    )

    mlp_encoder = joblib.load(
        "models/mlp_label_encoder.joblib"
    )

    return {
        "vectorizer": vectorizer,
        "models": {
            "Logistic Regression": logistic_model,
            "SVM": svm_model,
            "MLP": mlp_model
        },
        "mlp_encoder": mlp_encoder
    }
