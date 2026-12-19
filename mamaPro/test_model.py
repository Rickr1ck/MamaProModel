
import joblib
import pandas as pd
import traceback

from app import add_features

try:
    bundle = joblib.load("maternal_risk_logreg.joblib")
    model = bundle["model"]

    spline = model.named_steps["columntransformer"].named_transformers_["spline"]

    print("Spline transformer:", spline)
    print("Number of splines:", len(spline.bsplines_))
    print("BSpline class:", type(spline.bsplines_[0]))
    print("BSpline has _asarray:", hasattr(spline.bsplines_[0], "_asarray"))

    sample = pd.DataFrame([{
        "Age": 25,
        "BodyTemp": 98.6,
        "SystolicBP": 120,
        "DiastolicBP": 80,
        "BS": 5.5,
        "HeartRate": 78
    }])

    X = add_features(sample)

    print("Testing ColumnTransformer...")
    transformed = model.named_steps["columntransformer"].transform(X)
    print("ColumnTransformer SUCCESS:", transformed.shape)

    print("\nTesting StandardScaler...")
    scaled = model.named_steps["standardscaler"].transform(transformed)
    print("StandardScaler SUCCESS:", scaled.shape)

    print("\nTesting Logistic Regression...")
    probabilities = model.named_steps["logisticregression"].predict_proba(scaled)
    prediction = model.named_steps["logisticregression"].predict(scaled)

    print("Prediction:", prediction)
    print("Probabilities:", probabilities)

    print("\nALL TESTS PASSED.")

except Exception:
    print("\nTEST FAILED:")
    traceback.print_exc()
