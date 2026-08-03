from backend.model_loader import load_supervised_models

bundle = load_supervised_models()

print(bundle["mlp_encoder"].classes_)
print(bundle["models"]["MLP"].classes_)
