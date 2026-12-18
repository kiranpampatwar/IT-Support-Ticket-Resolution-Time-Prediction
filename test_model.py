
import joblib

model = joblib.load("model_artifacts/ticket_resolution_model.pkl")
features = joblib.load("model_artifacts/model_features.pkl")

print("\n========== MODEL FEATURES ==========")
print(features)

print("\n========== PREPROCESSOR DETAILS ==========")

preprocessor = model.named_steps["preprocessor"]

for name, transformer, columns in preprocessor.transformers_:
    print("\nTransformer name:", name)
    print("Transformer:", transformer)

    if columns is not None:
        print("Columns:", list(columns))

print("\n========== MODEL DETAILS ==========")
print(model)
