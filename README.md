🎓 AI Student Placement Prediction & Career Recommendation System

An AI-powered web application that predicts a student's placement
probability and provides career guidance based on academic performance,
technical skills, internships, projects, certifications, coding ability,
communication skills, and other placement-related factors.

The project combines Machine Learning, Explainable AI (XAI), and
Streamlit to create an interactive student placement dashboard.

🚀 Project Overview

The system takes a student's profile as input and produces:

📊 Placement Probability

🟢🔴 Placement Prediction

💼 Career / Job Role Recommendation

🎯 Personalized Skill-Gap Suggestions

🔍 Explainable AI -- factors influencing the prediction

📈 Feature contribution visualization

📋 Student profile summary

The goal is to help students understand their placement readiness and
identify areas that can be improved.

✨ Key Features

1. 🎓 Student Profile

The application collects student information and placement-related
attributes such as:

CGPA

Coding Score

Communication Score

Aptitude Score

Number of Projects

Internships

Internship Duration

Certifications

Backlogs

Attendance

Technical Skills

Soft Skills

Hackathons

2. 💻 Technical Skills

The system considers multiple technical skill indicators:

Python

Java

SQL

Machine Learning

Web Development

Data Analysis

3. 🔮 Placement Prediction

A trained Logistic Regression model predicts whether the student is
likely to be placed.

Example:

Placement Probability: 99.94%

Prediction:
LIKELY TO BE PLACED

4. 💼 Career Recommendation

Based on the student's profile and skills, the application recommends
suitable career paths such as:

Data Analyst

Software Developer

Machine Learning Engineer

Web Developer

Python Developer

Other suitable technical roles

5. 🎯 Skill Gap Analysis

The system identifies areas where the student can improve.

Examples:

Improve coding score

Improve communication

Learn SQL

Strengthen Python

Gain internship experience

Build more projects

Improve technical skills

6. 🔍 Explainable AI

The project goes beyond simply giving a prediction.

For Logistic Regression, the application calculates feature
contributions using:

Feature Contribution
=
Scaled Feature Value × Model Coefficient

This allows the application to show factors that contributed positively
or negatively to the prediction.

Example:

🟢 Positive Factors
- CGPA
- Coding Score
- Projects
- Internship Experience

🔴 Areas to Improve
- Communication
- Technical Skills

Important: A negative feature contribution does not necessarily
mean that the feature is inherently bad. It represents how that
student's value for the feature interacts with the learned model
coefficients and training-data distribution.

🤖 Machine Learning

Dataset

The project uses a dataset containing 1,500 student records and 21
columns.

The placement prediction model uses 19 numerical/binary input
features.

Job_Role is not used as an input to the placement model.

Model Features

CGPA
Coding_Score
Communication_Score
Aptitude_Score
Projects
Internships
Certifications
Backlogs
Attendance
Technical_Skills
Soft_Skills
Python
Java
SQL
Machine_Learning
Web_Development
Data_Analysis
Hackathons
Internship_Months

Target

Placement

🧠 Model Selection

Four classification algorithms were compared using the same train/test
split:

Model                        Accuracy     F1 Score      ROC-AUC

🥇 Logistic Regression     81.33%   81.33%   91.08%
Random Forest                  80.00%       79.73%       88.53%
Gradient Boosting              79.67%       79.32%       87.09%
Decision Tree                  71.00%       70.10%       71.00%

🏆 Selected Model

Logistic Regression

The model was selected because it achieved the highest performance among
the tested models:

Accuracy: 81.33%

Precision: 81.33%

Recall: 81.33%

F1 Score: 81.33%

ROC-AUC: 91.08%

⚙️ Machine Learning Pipeline

Student Dataset
      │
      ▼
Data Selection
      │
      ▼
19 Placement Features
      │
      ▼
Train / Test Split
      │
      ▼
StandardScaler
      │
      ▼
Logistic Regression
      │
      ▼
Placement Prediction
      │
      ├───────────────┐
      ▼               ▼
Probability       Prediction
      │               │
      └───────┬───────┘
              ▼
       Streamlit Dashboard
              │
      ┌───────┼───────────┐
      ▼       ▼           ▼
 Career   Skill Gap     XAI

🛠️ Technologies Used

Programming Language

Python

Machine Learning

Scikit-learn

Logistic Regression

StandardScaler

Data Processing

Pandas

NumPy

Visualization

Matplotlib

Model Storage

Joblib

Web Application

Streamlit

HTML

CSS

📁 Project Structure

AI-Student-Placement-Predictor/
│
├── dataset/
│   └── student_placement_dataset.csv
│
├── models/
│   ├── placement_model.pkl
│   ├── scaler.pkl
│   └── features.pkl
│
├── train_model.py
├── compare_models.py
├── predict.py
├── gitignore
├── app.py
├── requirements.txt
└── README.md

💻 Installation

1. Clone the Repository

git clone https://github.com/Yankita-14/AI-Student-Placement-Predictor.git

Move into the project directory:

cd AI-Student-Placement-Predictor

2. Create a Virtual Environment (Recommended)

python -m venv venv

Activate it on Windows:

venv\Scripts\activate

3. Install Dependencies

pip install -r requirements.txt

📦 requirements.txt

Recommended dependencies:

pandas
numpy
scikit-learn
joblib
streamlit
matplotlib

🏋️ Train the Model

To train the placement prediction model:

python train_model.py

The script generates:

models/placement_model.pkl
models/scaler.pkl
models/features.pkl

📊 Compare Machine Learning Models

To compare the tested classification algorithms:

python compare_models.py

The script evaluates:

Accuracy

Precision

Recall

F1 Score

ROC-AUC

🔮 Test a Prediction

To test the trained model without the web interface:

python predict.py

Example output:

==============================
STUDENT PLACEMENT RESULT
==============================
Placement Probability: 99.94 %
Prediction: LIKELY TO BE PLACED

🌐 Run the Streamlit Application

Start the web application with:

python -m streamlit run app.py

Streamlit will open the application in your browser.

🎨 Application Workflow

        🎓 Student
            │
            ▼
   Enter Profile Details
            │
            ▼
   Academic Information
            │
            ▼
    Technical Skills
            │
            ▼
 Internship / Project Details
            │
            ▼
     🚀 Analyze Profile
            │
            ▼
   Machine Learning Model
            │
            ▼
   ┌────────┴────────┐
   ▼                 ▼
Placement        Probability
Prediction
   │
   ├───────────────┐
   ▼               ▼
Career           Skill Gap
Recommendation   Analysis
   │
   ▼
Explainable AI

📈 Model Evaluation

The dataset is divided into:

Training Data: 80%
Testing Data: 20%

The split uses:

random_state=42
stratify=y

Feature scaling is performed using:

StandardScaler()

The final model is:

LogisticRegression(max_iter=1000)

🔍 Explainable AI Details

The application uses Logistic Regression coefficients to estimate
individual feature contributions.

For each student:

feature_effects = student_scaled[0] * coefficients

The result is then used to identify the strongest positive and negative
contributions.

The application visualizes the top contributing features through a
horizontal bar chart.

Interpretation

A positive contribution means that the student's feature value
contributed positively to the model's placement score.

A negative contribution means that the feature value contributed
negatively to the model's calculated score.

This should be interpreted as a model explanation, not as a
universal statement that a particular skill or characteristic is good or
bad.

🎯 Example Use Case

Suppose a student enters:

CGPA                : 8.5
Coding Score        : 85
Communication Score : 78
Aptitude Score      : 82
Projects            : 4
Internships         : 2
Certifications      : 3
Backlogs            : 0
Attendance          : 90
Technical Skills    : 8
Soft Skills         : 8
Hackathons          : 2
Internship Months   : 8

The system processes the profile and provides:

Placement Probability
        ↓
Placement Prediction
        ↓
Career Recommendation
        ↓
Skill Gap Analysis
        ↓
Explainable AI

💡 Why This Project?

This project demonstrates multiple skills in a single application:

Machine Learning

Classification

Data preprocessing

Feature scaling

Model evaluation

Model comparison

Probability prediction

Explainable AI

Data visualization

Web application development

Streamlit

Python

Career recommendation logic

It provides a practical real-world use case for students and placement
preparation.

🔮 Future Enhancements

Possible future improvements include:

📊 Interactive analytics dashboard

📈 More advanced model tuning

🤖 SHAP-based explanations

🧠 Personalized learning roadmap

📚 Course recommendations

💼 Resume analysis

📄 Resume skill extraction

🎤 Interview preparation module

🏢 Company-specific placement prediction

☁️ Cloud deployment

🔐 User authentication

💾 Student profile database

📱 Mobile-friendly interface

⚠️ Limitations

The prediction quality depends on the dataset used for training.

An 81.33% accuracy does not mean that a student's real-world
placement outcome can be predicted with 81.33% certainty.

Placement decisions can depend on many factors that are not represented
in the dataset, including:

Interview performance

Resume quality

Company hiring requirements

Economic conditions

Communication during interviews

Job availability

Competition

Company-specific selection criteria

Therefore, the system should be considered a decision-support and
educational tool, not a guaranteed placement predictor.

👨‍💻 Project Learning Outcomes

By completing this project, you demonstrate experience with:

Python
  ↓
Pandas
  ↓
Data Preprocessing
  ↓
Scikit-learn
  ↓
Machine Learning
  ↓
Model Evaluation
  ↓
Explainable AI
  ↓
Data Visualization
  ↓
Streamlit
  ↓
AI Web Application

📌 Resume Description

AI Student Placement Prediction & Career Recommendation System

Technologies: Python, Pandas, Scikit-learn, Logistic Regression,
Matplotlib, Streamlit

Developed an AI-powered student placement prediction system using 19
academic, technical, and experience-based features. Compared Logistic
Regression, Decision Tree, Random Forest, and Gradient Boosting models
and selected Logistic Regression based on 81.33% accuracy and 91.08%
ROC-AUC. Built an interactive Streamlit dashboard with placement
probability, career recommendation, skill-gap analysis, and
Explainable AI feature contributions.

⭐ Project Highlights

✔ 1,500 Student Records
✔ 19 ML Input Features
✔ 4 ML Algorithms Compared
✔ 81.33% Accuracy
✔ 91.08% ROC-AUC
✔ Placement Probability
✔ Career Recommendation
✔ Skill Gap Analysis
✔ Explainable AI
✔ Interactive Streamlit UI

📜 License

This project is intended for educational, academic, and portfolio
purposes.

🙌 Acknowledgement

Built as an academic/portfolio project to demonstrate the practical
application of Machine Learning and Explainable AI in student placement
and career guidance.