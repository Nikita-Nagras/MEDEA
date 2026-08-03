import joblib


def load_clustering_model():
    clustering_vectorizer = joblib.load(
        "models/clustering_vectorizer.joblib"
    )

    kmeans_model = joblib.load(
        "models/kmeans_model.joblib"
    )

    return {
        "vectorizer": clustering_vectorizer,
        "model": kmeans_model
    }

def load_supervised_models():

    vectorizer = joblib.load(
        "models/supervised_vectorizer.joblib"
    )

    logistic_model = joblib.load(
        "models/logistic_regression.joblib"
    )

    svm_model = joblib.load(
        "models/svm_linear.joblib"
    )

    mlp_model = joblib.load(
        "models/mlp_classifier.joblib"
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
