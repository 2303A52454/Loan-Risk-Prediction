import shap
import joblib
import pandas as pd

model = joblib.load("loan_model.pkl")

explainer = shap.TreeExplainer(model)

sample = pd.DataFrame([{
    "ApplicantIncome":25000,
    "CoapplicantIncome":5000,
    "LoanAmount":200,
    "Loan_Amount_Term":360,
    "Credit_History":0
}])

shap_values = explainer.shap_values(sample)

print(shap_values)