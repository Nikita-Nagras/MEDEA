def predict_svm(model, text):
    vectorizer = model["vectorizer"]
    supervised_models = model["models"]
    svm_model = supervised_models["SVM"]

    text_vector = vectorizer.transform(
        [text]
    )

    prediction = svm_model.predict(
        text_vector
    )[0]

    # Raw distance from decision boundaries
    decision_scores = svm_model.decision_function(
        text_vector
    )[0]

    boundary_scores = {
        dialect: round(score, 3)
        for dialect, score in zip(
            svm_model.classes_,
            decision_scores
        )
    }

    return {
        "prediction": prediction,
        "boundary_scores": boundary_scores
    }
