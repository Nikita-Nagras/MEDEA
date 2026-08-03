from backend.model_loader import load_supervised_models

resources = load_supervised_models()

print(resources.keys())

print(resources["models"].keys())

print(resources["mlp_encoder"].classes_)
