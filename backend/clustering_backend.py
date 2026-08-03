from model_loader import load_clustering_model, load_supervised_models


def cluster(model, text):
    vectorizer = model["vectorizer"]
    kmeans_model = model["model"]
    cluster_mapping = model["cluster_mapping"]

    text_vector = vectorizer.transform(
        [text]
    )

    cluster_id = kmeans_model.predict(text_vector)[0]

    return {
        "cluster": cluster_id,
        "description": cluster_mapping[cluster_id]
    }

