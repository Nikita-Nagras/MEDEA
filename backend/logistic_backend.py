import json
import os

base_path = os.path.dirname(os.path.dirname(__file__))

questionnaire_path = os.path.join(
    base_path,
    "backend",
    "questionnaire_lookup.json"
)

with open(questionnaire_path, "r", encoding="utf-8") as f:
    questionnaire_lookup = json.load(f)

def predict_logistic(model, text, tokens=None):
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

    evidence = []

    if tokens is not None:
        evidence = get_logistic_feature_evidence(
            logistic_model,
            vectorizer,
            text_vector,
            tokens,
            n=5
        )


    return {
        "prediction": prediction,
        "certainty": certainty,
        "evidence": evidence
    }

def get_logistic_feature_evidence(
    logistic_model,
    vectorizer,
    text_vector,
    tokens,
    n=10
):
    feature_names = vectorizer.get_feature_names_out()

    # Find the predicted class
    predicted_class = logistic_model.predict(text_vector)[0]
    class_index = list(logistic_model.classes_).index(predicted_class)

    # Coefficients for the predicted class
    coefficients = logistic_model.coef_[class_index]

    # TF-IDF values for features actually present in this text
    feature_values = text_vector.toarray()[0]

    # Contribution = TF-IDF value × model coefficient
    contributions = feature_values * coefficients

    # features that actually occur in the input
    present_indices = feature_values.nonzero()[0]

    evidence = []

    for index in present_indices:
        contribution = contributions[index]

        # features supporting the prediction
        if contribution <= 0:
            continue

        ngram = feature_names[index]

        # char_wb can produce n-grams containing boundary spaces
        searchable_ngram = ngram.strip()

        matching_tokens = sorted({
            token
            for token in tokens
            if searchable_ngram in token
        })

        evidence.append({
            "ngram": ngram,
            "tfidf": round(feature_values[index], 4),
            "coefficient": round(coefficients[index], 4),
            "contribution": round(contribution, 4),
            "tokens": matching_tokens
        })

    # strongest positive contributions first
    evidence.sort(
        key=lambda item: item["contribution"],
        reverse=True
    )

    return evidence[:n]

def add_questionnaire_evidence(evidence, inverse_lookup):
    for item in evidence:
        questionnaire_items = {}

        for token in item["tokens"]:
            lookup = inverse_lookup.get(token)

            if lookup is not None:
                questionnaire_id = lookup["questionnaire"]

                questionnaire_items.setdefault(
                    questionnaire_id,
                    []
                ).append(token)

        item["questionnaires"] = questionnaire_items

    return evidence

def aggregate_questionnaire_evidence(evidence):
    aggregated = {}

    for item in evidence:
        contribution = item["contribution"]
        ngram = item["ngram"]

        for questionnaire_id, tokens in item["questionnaires"].items():

            if questionnaire_id not in aggregated:
                aggregated[questionnaire_id] = {
                    "tokens": set(),
                    "features": []
                }

            aggregated[questionnaire_id]["tokens"].update(tokens)

            aggregated[questionnaire_id]["features"].append({
                "ngram": ngram,
                "contribution": float(contribution)
            })

    # Convert sets back to lists
    for questionnaire_id, data in aggregated.items():
        data["tokens"] = sorted(data["tokens"])

    return aggregated

def add_questionnaire_descriptions(aggregated_evidence):
    for questionnaire_id, data in aggregated_evidence.items():

        json_id = f"#{questionnaire_id}"

        questionnaire = questionnaire_lookup.get(json_id)

        if questionnaire is not None:
            data["description"] = (
                questionnaire["label"]["plain"]
            )
        else:
            data["description"] = None

    return aggregated_evidence
