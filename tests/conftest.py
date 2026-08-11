import pytest

from backend.model_loader import (
    load_supervised_models,
    load_clustering_model,
    load_training_data,
    load_training_vectors,
)

@pytest.fixture(scope="session")
def supervised_model():
    return load_supervised_models()


@pytest.fixture(scope="session")
def clustering_model():
    return load_clustering_model()


