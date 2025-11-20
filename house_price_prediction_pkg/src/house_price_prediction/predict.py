import numpy as np
from .training import load_model

def predict(model_path: str, features):
    model = load_model(model_path)
    features = np.array(features).reshape(1, -1)
    return model.predict(features)[0]
