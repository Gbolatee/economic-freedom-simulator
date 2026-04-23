# train_model.py
import pandas as pd
import statsmodels.api as sm
import joblib
from pathlib import Path

# load data
df = pd.read_csv("economic_freedom_2026_individual.csv")

# choose variables
features = [
    "Property_Rights",
    "Financial_Freedom",
    "Fiscal_Health",
    "Government_Spending"
]
target = "Overall_Score"

X = df[features]
X = sm.add_constant(X)   # statsmodels does not add intercept automatically
y = df[target]

# fit model
model = sm.OLS(y, X).fit()

print(model.summary())

# save model and metadata
Path("models").mkdir(exist_ok=True)
joblib.dump(
    {
        "model": model,
        "features": features
    },
    "models/model2.pkl"
)