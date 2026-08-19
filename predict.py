import pandas as pd
import joblib


# Load trained model
model = joblib.load("models/placement_model.pkl")

# Load scaler
scaler = joblib.load("models/scaler.pkl")

# Load feature names
features = joblib.load("models/features.pkl")


# ----------------------------------
# Student Information
# ----------------------------------

student = {
    "CGPA": 8.5,
    "Coding_Score": 85,
    "Communication_Score": 78,
    "Aptitude_Score": 82,
    "Projects": 4,
    "Internships": 2,
    "Certifications": 3,
    "Backlogs": 0,
    "Attendance": 90,
    "Technical_Skills": 8,
    "Soft_Skills": 8,
    "Python": 1,
    "Java": 1,
    "SQL": 1,
    "Machine_Learning": 1,
    "Web_Development": 0,
    "Data_Analysis": 1,
    "Hackathons": 2,
    "Internship_Months": 8
}


# Convert to DataFrame
student_df = pd.DataFrame([student])

# Make sure feature order is correct
student_df = student_df[features]


# ----------------------------------
# Scale input
# ----------------------------------

student_scaled = scaler.transform(student_df)


# ----------------------------------
# Prediction
# ----------------------------------

prediction = model.predict(student_scaled)[0]

probability = model.predict_proba(student_scaled)[0][1]


# ----------------------------------
# Display Result
# ----------------------------------

print("\n==============================")
print("STUDENT PLACEMENT RESULT")
print("==============================")

print("Placement Probability:",
      round(probability * 100, 2), "%")


if prediction == 1:
    print("Prediction: LIKELY TO BE PLACED")
else:
    print("Prediction: NOT LIKELY TO BE PLACED")