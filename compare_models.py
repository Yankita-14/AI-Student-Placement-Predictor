import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.ensemble import GradientBoostingClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score
)


# ==========================================
# 1. Load Dataset
# ==========================================

df = pd.read_csv(
    "dataset/student_placement_dataset.csv"
)

print("==========================================")
print("DATASET LOADED")
print("==========================================")

print("Shape:", df.shape)


# ==========================================
# 2. Select SAME Features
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

print("Features:")
print(features)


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

X_train_scaled = scaler.fit_transform(X_train)

X_test_scaled = scaler.transform(X_test)


# ==========================================
# 5. Define Models
# ==========================================

models = {

    "Logistic Regression":
        LogisticRegression(
            max_iter=1000
        ),

    "Decision Tree":
        DecisionTreeClassifier(
            random_state=42
        ),

    "Random Forest":
        RandomForestClassifier(
            n_estimators=200,
            random_state=42
        ),

    "Gradient Boosting":
        GradientBoostingClassifier(
            random_state=42
        )
}


# ==========================================
# 6. Train & Evaluate
# ==========================================

results = []


for name, model in models.items():

    print("\n")
    print("=" * 50)
    print(name)
    print("=" * 50)


    # Train

    model.fit(
        X_train_scaled,
        y_train
    )


    # Prediction

    y_pred = model.predict(
        X_test_scaled
    )


    # Probability

    y_probability = model.predict_proba(
        X_test_scaled
    )[:, 1]


    # Metrics

    accuracy = accuracy_score(
        y_test,
        y_pred
    )

    precision = precision_score(
        y_test,
        y_pred,
        zero_division=0
    )

    recall = recall_score(
        y_test,
        y_pred,
        zero_division=0
    )

    f1 = f1_score(
        y_test,
        y_pred,
        zero_division=0
    )

    auc = roc_auc_score(
        y_test,
        y_probability
    )


    # Print

    print(
        "Accuracy :",
        round(accuracy * 100, 2),
        "%"
    )

    print(
        "Precision:",
        round(precision * 100, 2),
        "%"
    )

    print(
        "Recall   :",
        round(recall * 100, 2),
        "%"
    )

    print(
        "F1 Score :",
        round(f1 * 100, 2),
        "%"
    )

    print(
        "ROC-AUC  :",
        round(auc * 100, 2),
        "%"
    )


    # Store

    results.append({

        "Model": name,

        "Accuracy": round(
            accuracy * 100, 2
        ),

        "Precision": round(
            precision * 100, 2
        ),

        "Recall": round(
            recall * 100, 2
        ),

        "F1 Score": round(
            f1 * 100, 2
        ),

        "ROC-AUC": round(
            auc * 100, 2
        )

    })


# ==========================================
# 7. Comparison Table
# ==========================================

results_df = pd.DataFrame(
    results
)


print("\n\n")

print("=" * 80)

print("MODEL COMPARISON")

print("=" * 80)

print(
    results_df.to_string(
        index=False
    )
)


# ==========================================
# 8. Find Best Model
# ==========================================

best_index = results_df[
    "F1 Score"
].idxmax()


best_model = results_df.loc[
    best_index
]


print("\n")

print("=" * 50)

print("🏆 BEST MODEL")

print("=" * 50)

print(
    "Model:",
    best_model["Model"]
)

print(
    "Accuracy:",
    best_model["Accuracy"],
    "%"
)

print(
    "F1 Score:",
    best_model["F1 Score"],
    "%"
)

print(
    "ROC-AUC:",
    best_model["ROC-AUC"],
    "%"
)