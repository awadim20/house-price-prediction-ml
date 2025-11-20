import pandas as pd
import numpy as np
from house_price_prediction.preprocessing import preprocess

def test_preprocess_minimal():
    df = pd.DataFrame({
        "feature1": [1, 2, 3, 4],
        "feature2": [2, 3, 4, 5],
        "price": [100, 200, 300, 400]
    })
    X_train, X_test, y_train, y_test, scaler = preprocess(df, "price")
    # Check shapes
    assert X_train.shape[1] == 2
    assert len(y_train) + len(y_test) == 4
