import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
import joblib

df = pd.read_csv("archive/train_u6lujuX_CVtuZ9i.csv")

# Keep only the fields used in the form
X = df[
    [
        "ApplicantIncome",
        "CoapplicantIncome",
        "LoanAmount",
        "Loan_Amount_Term",
        "Credit_History"
    ]
]

# Fill missing values
X = X.fillna(X.mean())

y = df["Loan_Status"]

# Convert Y/N to 1/0
y = y.map({"Y": 1, "N": 0})

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = RandomForestClassifier(random_state=42)

model.fit(X_train, y_train)

joblib.dump(model, "loan_model.pkl")

print("Model Saved Successfully")