import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, PolynomialFeatures, StandardScaler
from sklearn.feature_selection import SelectKBest, chi2, RFE
from sklearn.linear_model import LogisticRegression, Lasso

# Load dataset
df = pd.read_excel("Feature_Engineering_Dataset_100Rows.xlsx")
print("Original Dataset:")
print(df.head())

# Task 1: Logarithmic Transformation
df["Log_Income"] = np.log1p(df["Family_Income"])
print("\nTask 1: Family_Income and Log_Income")
print(df[["Family_Income", "Log_Income"]].head(10))

# Task 2: Label Encoding
gender_encoder = LabelEncoder()
result_encoder = LabelEncoder()
df["Gender_Encoded"] = gender_encoder.fit_transform(df["Gender"])
df["Result_Encoded"] = result_encoder.fit_transform(df["Final_Result"])
print("\nTask 2: Label Encoding")
print(df[["Gender", "Gender_Encoded", "Final_Result", "Result_Encoded"]].head(10))
print("Gender mapping:", dict(zip(gender_encoder.classes_, gender_encoder.transform(gender_encoder.classes_))))
print("Result mapping:", dict(zip(result_encoder.classes_, result_encoder.transform(result_encoder.classes_))))

# Task 3: One-Hot Encoding
df = pd.get_dummies(df, columns=["Department"], dtype=int)
for col in ["Department_CS", "Department_IT", "Department_SE"]:
    if col not in df.columns:
        df[col] = 0
print("\nTask 3: One-Hot Encoding")
print(df[["Department_CS", "Department_IT", "Department_SE"]].head(10))

# Task 4: Feature Interaction
df["Study_Attendance"] = df["Study_Hours"] * df["Attendance"]
print("\nTask 4: Study_Attendance")
print(df[["Study_Hours", "Attendance", "Study_Attendance"]].head(10))

# Task 5: Polynomial Features
poly = PolynomialFeatures(degree=2, include_bias=False)
poly_array = poly.fit_transform(df[["Study_Hours", "Previous_GPA"]])
poly_df = pd.DataFrame(
    poly_array,
    columns=poly.get_feature_names_out(["Study_Hours", "Previous_GPA"])
)
poly_df = poly_df.rename(columns={
    "Study_Hours^2": "Study_Hours_Squared",
    "Study_Hours Previous_GPA": "Study_Hours_x_Previous_GPA",
    "Previous_GPA^2": "Previous_GPA_Squared"
})
df["Study_Hours_Squared"] = poly_df["Study_Hours_Squared"]
df["Study_Hours_x_Previous_GPA"] = poly_df["Study_Hours_x_Previous_GPA"]
df["Previous_GPA_Squared"] = poly_df["Previous_GPA_Squared"]
print("\nTask 5: Polynomial Features")
print(df[["Study_Hours", "Previous_GPA", "Study_Hours_Squared", "Study_Hours_x_Previous_GPA", "Previous_GPA_Squared"]].head(10))

# Data Preparation for Feature Selection
features = [
    "Study_Hours", "Family_Income", "Attendance", "Previous_GPA",
    "Log_Income", "Gender_Encoded", "Department_CS", "Department_IT",
    "Department_SE", "Study_Attendance", "Study_Hours_Squared",
    "Study_Hours_x_Previous_GPA", "Previous_GPA_Squared"
]
X = df[features]
y = df["Result_Encoded"]

# Task 6: Chi-Square Test
chi_selector = SelectKBest(score_func=chi2, k=3)
chi_selector.fit(X, y)
chi_scores = pd.DataFrame({
    "Feature": features,
    "Chi_Square_Score": chi_selector.scores_
}).sort_values(by="Chi_Square_Score", ascending=False)
print("\nTask 6: Chi-Square Scores")
print(chi_scores)
print("Top 3 Chi-Square Features:")
print(chi_scores.head(3)["Feature"].tolist())

# Scale data for Logistic Regression and LASSO
X_scaled = pd.DataFrame(StandardScaler().fit_transform(X), columns=features)

# Task 7: RFE Wrapper Method
rfe_model = LogisticRegression(max_iter=2000, solver="liblinear")
rfe = RFE(estimator=rfe_model, n_features_to_select=3)
rfe.fit(X_scaled, y)
rfe_ranking = pd.DataFrame({
    "Feature": features,
    "Ranking": rfe.ranking_,
    "Selected": rfe.support_
}).sort_values(by=["Ranking", "Feature"])
print("\nTask 7: RFE Rankings")
print(rfe_ranking)
print("Selected RFE Features:")
print(rfe_ranking[rfe_ranking["Selected"] == True]["Feature"].tolist())

# Task 8: Embedded Method using LASSO
lasso = Lasso(alpha=0.01, max_iter=10000)
lasso.fit(X_scaled, y)
lasso_coefficients = pd.DataFrame({
    "Feature": features,
    "Coefficient": lasso.coef_
})
print("\nTask 8: LASSO Coefficients")
print(lasso_coefficients)
removed = lasso_coefficients[lasso_coefficients["Coefficient"].abs() < 1e-8]["Feature"].tolist()
retained = lasso_coefficients[lasso_coefficients["Coefficient"].abs() >= 1e-8]["Feature"].tolist()
print("Features Removed by LASSO:", removed)
print("Features Retained by LASSO:", retained)
