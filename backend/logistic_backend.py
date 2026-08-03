from model_loader import load_clustering_model, load_supervised_models

def predict_logistic(model, text):
    vectorizer = model["vectorizer"]
    supervised_models = model["models"]
    logistic_model = supervised_models["Logistic Regression"]

    text_vector = vectorizer.transform(
        [text]
    )

    prediction = logistic_model.predict(text_vector)[0]
    probabilities = logistic_model.predict_proba(text_vector)[0]

    certainty = {
        dialect: round(prob * 100, 2)
        for dialect, prob in zip(
            logistic_model.classes_,
            probabilities
        )
    }

    return {
        "prediction": prediction,
        "certainty": certainty
    }
