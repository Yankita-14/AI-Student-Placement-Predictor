import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    roc_auc_score
)


# ==========================================
# 1. Load Dataset
# ==========================================

df = pd.read_csv(
    "dataset/student_placement_dataset.csv"
)

print("==========================================")
print("AI STUDENT PLACEMENT PREDICTION")
print("==========================================")

print("Dataset Loaded Successfully!")
print("Shape:", df.shape)


# ==========================================
# 2. Select Features
# ==========================================

features = [

    "CGPA",

    "Coding_Score",

    "Communication_Score",

    "Aptitude_Score",

    "Projects",

    "Internships",

    "Certifications",

    "Backlogs",

    "Attendance",

    "Technical_Skills",

    "Soft_Skills",

    "Python",

    "Java",

    "SQL",

    "Machine_Learning",

    "Web_Development",

    "Data_Analysis",

    "Hackathons",

    "Internship_Months"
]


X = df[features]

y = df["Placement"]


print("\nNumber of Features:", len(features))


# ==========================================
# 3. Train-Test Split
# ==========================================

X_train, X_test, y_train, y_test = train_test_split(

    X,

    y,

    test_size=0.20,

    random_state=42,

    stratify=y
)


print("\nTraining samples:", len(X_train))

print("Testing samples:", len(X_test))


# ==========================================
# 4. Feature Scaling
# ==========================================

scaler = StandardScaler()


X_train_scaled = scaler.fit_transform(
    X_train
)


X_test_scaled = scaler.transform(
    X_test
)


# ==========================================
# 5. Train Logistic Regression
# ==========================================

model = LogisticRegression(
    max_iter=1000
)


model.fit(
    X_train_scaled,
    y_train
)


# ==========================================
# 6. Predictions
# ==========================================

y_pred = model.predict(
    X_test_scaled
)


y_probability = model.predict_proba(
    X_test_scaled
)[:, 1]


# ==========================================
# 7. Evaluation
# ==========================================

accuracy = accuracy_score(
    y_test,
    y_pred
)


roc_auc = roc_auc_score(
    y_test,
    y_probability
)


print("\n==========================================")
print("MODEL PERFORMANCE")
print("==========================================")


print(
    "Accuracy:",
    round(accuracy * 100, 2),
    "%"
)


print(
    "ROC-AUC:",
    round(roc_auc * 100, 2),
    "%"
)


print("\nClassification Report:")

print(
    classification_report(
        y_test,
        y_pred
    )
)


print("\nConfusion Matrix:")

print(
    confusion_matrix(
        y_test,
        y_pred
    )
)


# ==========================================
# 8. Save Model
# ==========================================

joblib.dump(
    model,
    "models/placement_model.pkl"
)


joblib.dump(
    scaler,
    "models/scaler.pkl"
)


joblib.dump(
    features,
    "models/features.pkl"
)


print("\n==========================================")
print("MODEL SAVED SUCCESSFULLY")
print("==========================================")

print("✔ placement_model.pkl")

print("✔ scaler.pkl")

print("✔ features.pkl")