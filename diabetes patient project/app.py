import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import RobustScaler, PolynomialFeatures
from sklearn.impute import KNNImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, StackingClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.feature_selection import RFECV
from sklearn.metrics import accuracy_score, classification_report
from xgboost import XGBClassifier
from imblearn.over_sampling import SMOTE

# Load dataset
df = pd.read_csv("Diabetes.csv")

# Replace zeros with NaN for specified columns where zeros mean missing
cols_with_zero_missing = ['Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI']
df[cols_with_zero_missing] = df[cols_with_zero_missing].replace(0, np.nan)

# Impute missing values using KNNImputer
imputer = KNNImputer(n_neighbors=5)
df[cols_with_zero_missing] = imputer.fit_transform(df[cols_with_zero_missing])

# Split features and target
X = df.drop('Outcome', axis=1)
y = df['Outcome']

# Handle class imbalance with SMOTE
smote = SMOTE(random_state=42)
X_res, y_res = smote.fit_resample(X, y)

# Scale features using RobustScaler
scaler = RobustScaler()
X_scaled = scaler.fit_transform(X_res)

# Train-test split with stratification
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y_res, test_size=0.2, random_state=42, stratify=y_res
)

# Generate polynomial features of degree 2
poly = PolynomialFeatures(degree=2, include_bias=False)
X_train_poly = poly.fit_transform(X_train)
X_test_poly = poly.transform(X_test)

# Feature selection using RFECV to reduce dimensionality
base_log = LogisticRegression(max_iter=10000, class_weight='balanced', solver='liblinear', random_state=42)
selector = RFECV(estimator=base_log, step=1, cv=10, scoring='accuracy', n_jobs=-1)
selector.fit(X_train_poly, y_train)
X_train_selected = selector.transform(X_train_poly)
X_test_selected = selector.transform(X_test_poly)

# Hyperparameter tuning for Logistic Regression
param_grid = {
    'C': [0.5, 1, 2, 3, 5],
    'penalty': ['l1', 'l2'],
    'solver': ['liblinear', 'saga'],  # saga supports l1 and l2
    'class_weight': ['balanced', None],
    'max_iter': [1000, 2000]
}

grid = GridSearchCV(LogisticRegression(random_state=42), param_grid, cv=10, scoring='accuracy', n_jobs=-1)
grid.fit(X_train_selected, y_train)

print(f"Best Logistic Regression params: {grid.best_params_}")

# Predict and evaluate Logistic Regression on selected polynomial features
y_log_pred = grid.predict(X_test_selected)
print(f"\nLogistic Regression Accuracy: {accuracy_score(y_test, y_log_pred):.4f}")
print("\nClassification Report (Logistic Regression):\n", classification_report(y_test, y_log_pred))


# Define other classifiers with tuned hyperparameters
rf_clf = RandomForestClassifier(n_estimators=300, max_depth=8, min_samples_split=5, random_state=42)
gb_clf = GradientBoostingClassifier(learning_rate=0.05, n_estimators=300, max_depth=4, random_state=42)
svm_clf = SVC(C=2, gamma='scale', kernel='rbf', probability=True, random_state=42)
knn_clf = KNeighborsClassifier(n_neighbors=9, weights='distance', p=2)
xgb_clf = XGBClassifier(
    learning_rate=0.05, n_estimators=300, max_depth=4,
    subsample=0.8, colsample_bytree=0.8, use_label_encoder=False,
    eval_metric='logloss', random_state=42
)

# Fit stacking ensemble (using scaled data) with logistic regression grid best estimator as meta-learner
stacking_clf = StackingClassifier(
    estimators=[
        ('rf', rf_clf),
        ('gb', gb_clf),
        ('svm', svm_clf),
        ('knn', knn_clf),
        ('xgb', xgb_clf)
    ],
    final_estimator=grid.best_estimator_,
    cv=5,
    n_jobs=-1,
    passthrough=False
)

stacking_clf.fit(X_train, y_train)
y_ensemble_pred = stacking_clf.predict(X_test)

print(f"\nStacking Ensemble Accuracy: {accuracy_score(y_test, y_ensemble_pred):.4f}")
print("\nClassification Report (Stacked Ensemble):\n", classification_report(y_test, y_ensemble_pred))


# Individual model accuracy for comparison
for name, model in [
    ('Random Forest', rf_clf),
    ('Gradient Boosting', gb_clf),
    ('SVM', svm_clf),
    ('KNN', knn_clf),
    ('XGBoost', xgb_clf)
]:
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    print(f"{name} Accuracy: {accuracy_score(y_test, y_pred):.4f}")



import numpy as np
from collections import Counter

new_input = [2, 120, 70, 30, 100, 25.6, 0.5, 35]  # replace with actual data

# Preprocess input
input_array = np.array(new_input).reshape(1, -1)
input_scaled = scaler.transform(input_array)

# Logistic Regression (with poly and feature selection)
input_poly = poly.transform(input_scaled)
input_selected = selector.transform(input_poly)
log_pred = grid.predict(input_selected)[0]

# Other models (on scaled original features)
rf_pred = rf_clf.predict(input_scaled)[0]
gb_pred = gb_clf.predict(input_scaled)[0]
svm_pred = svm_clf.predict(input_scaled)[0]
knn_pred = knn_clf.predict(input_scaled)[0]
xgb_pred = xgb_clf.predict(input_scaled)[0]

# Collect all predictions
all_preds = [log_pred, rf_pred, gb_pred, svm_pred, knn_pred, xgb_pred]

# Majority vote decision
vote_count = Counter(all_preds)
final_pred = vote_count.most_common(1)[0][0]

print("Model predictions:")
print(f"Logistic Regression: {'Diabetic' if log_pred else 'Non-Diabetic'}")
print(f"Random Forest: {'Diabetic' if rf_pred else 'Non-Diabetic'}")
print(f"Gradient Boosting: {'Diabetic' if gb_pred else 'Non-Diabetic'}")
print(f"SVM: {'Diabetic' if svm_pred else 'Non-Diabetic'}")
print(f"KNN: {'Diabetic' if knn_pred else 'Non-Diabetic'}")
print(f"XGBoost: {'Diabetic' if xgb_pred else 'Non-Diabetic'}")

print(f"\nFinal prediction by majority vote: {'Diabetic' if final_pred else 'Non-Diabetic'}")


import streamlit as st
import numpy as np

# Define your previously trained model objects and preprocessing pipeline:
# scaler, poly, selector, grid, rf_clf, gb_clf, svm_clf, knn_clf, xgb_clf

def make_prediction(input_data):
    # Preprocess input
    input_array = np.array(input_data).reshape(1, -1)
    input_scaled = scaler.transform(input_array)

    # Logistic Regression with polynomial feat. + feature selection
    input_poly = poly.transform(input_scaled)
    input_selected = selector.transform(input_poly)
    log_pred = grid.predict(input_selected)[0]

    # Other models (scaled data)
    rf_pred = rf_clf.predict(input_scaled)[0]
    gb_pred = gb_clf.predict(input_scaled)[0]
    svm_pred = svm_clf.predict(input_scaled)[0]
    knn_pred = knn_clf.predict(input_scaled)[0]
    xgb_pred = xgb_clf.predict(input_scaled)[0]

    # Majority voting
    from collections import Counter
    all_preds = [log_pred, rf_pred, gb_pred, svm_pred, knn_pred, xgb_pred]
    final_vote = Counter(all_preds).most_common(1)[0][0]

    return final_vote

def main():
    st.title("Diabetes Prediction Web App")

    st.write("Enter the following medical details:")

    pregnancies = st.number_input("Number of Pregnancies", min_value=0, max_value=20, step=1)
    glucose = st.number_input("Glucose Level", min_value=0, max_value=300, step=1)
    bp = st.number_input("Blood Pressure", min_value=0, max_value=200, step=1)
    skin_thickness = st.number_input("Skin Thickness", min_value=0, max_value=100, step=1)
    insulin = st.number_input("Insulin Level", min_value=0.0, max_value=900.0, step=0.1)
    bmi = st.number_input("BMI", min_value=0.0, max_value=70.0, step=0.1)
    dpf = st.number_input("Diabetes Pedigree Function", min_value=0.0, max_value=3.0, step=0.01)
    age = st.number_input("Age", min_value=0, max_value=120, step=1)

    if st.button("Predict"):
        input_data = [pregnancies, glucose, bp, skin_thickness, insulin, bmi, dpf, age]
        result = make_prediction(input_data)
        if result == 1:
            st.error("Prediction: Diabetic")
        else:
            st.success("Prediction: Non-Diabetic")

if __name__ == '__main__':
    main()