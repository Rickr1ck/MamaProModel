import pandas as pd

df = pd.read_pickle("maternal_risk_data.pkl")

low = df[df["Risk"] == 0]

print("Number of Low Risk records:", len(low))

print("\nLow Risk median measurements:")
print(
    low[
        ["Age", "BodyTemp", "SystolicBP",
         "DiastolicBP", "BS", "HeartRate"]
    ].median()
)

print("\nLow Risk measurement ranges:")
print(
    low[
        ["Age", "BodyTemp", "SystolicBP",
         "DiastolicBP", "BS", "HeartRate"]
    ].describe()
)