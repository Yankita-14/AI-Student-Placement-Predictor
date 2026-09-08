# 🎓 AI Student Placement Prediction & Career Recommendation System

An AI-powered web application that predicts a student's placement probability and provides career guidance based on academic performance, technical skills, internships, projects, certifications, coding ability, communication skills, and other placement-related factors.

The project combines **Machine Learning, Explainable AI (XAI), and Streamlit** to create an interactive student placement dashboard.

## 📸 Project Preview

![AI Student Placement Predictor](placement_ss.png)

## 🚀 Project Overview

The system takes a student's profile as input and produces:

- 📊 Placement Probability
- 🟢🔴 Placement Prediction
- 💼 Career / Job Role Recommendation
- 🎯 Personalized Skill-Gap Suggestions
- 🔍 Explainable AI — factors influencing the prediction
- 📈 Feature contribution visualization
- 📋 Student profile summary

## ✨ Key Features

### 1. 🎓 Student Profile

The application collects:

- CGPA
- Coding Score
- Communication Score
- Aptitude Score
- Projects
- Internships and Internship Duration
- Certifications
- Backlogs
- Attendance
- Technical Skills
- Soft Skills
- Hackathons

### 2. 💻 Technical Skills

The system considers:

- Python
- Java
- SQL
- Machine Learning
- Web Development
- Data Analysis

### 3. 🔮 Placement Prediction

A trained **Logistic Regression** model predicts whether the student is likely to be placed.

**Example:**

```text
Placement Probability: 99.94%
Prediction: LIKELY TO BE PLACED
```

### 4. 💼 Career Recommendation

The application recommends suitable career paths such as:

- Data Analyst
- Software Developer
- Machine Learning Engineer
- Web Developer
- Python Developer
- Other suitable technical roles

### 5. 🎯 Skill Gap Analysis

The system identifies areas where the student can improve, such as coding, communication, SQL, Python, internships, projects, and technical skills.

### 6. 🔍 Explainable AI

For Logistic Regression, feature contributions are calculated using:

```text
Feature Contribution = Scaled Feature Value × Model Coefficient
```

This helps show which factors contributed positively or negatively to an individual prediction.

> **Note:** A negative feature contribution does not necessarily mean that the feature is inherently bad. It represents how that student's value interacts with the learned model coefficients and training-data distribution.

## 🤖 Machine Learning

### Dataset

- **Records:** 1,500 students
- **Columns:** 21
- **Placement Model Features:** 19 numerical/binary features
- **Target:** `Placement`
- `Job_Role` is not used as an input to the placement model.

### Model Features

```text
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
```

## 🧠 Model Selection

Four classification algorithms were compared using the same train/test split:

| Model | Accuracy | F1 Score | ROC-AUC |
|---|---:|---:|---:|
| 🥇 Logistic Regression | 81.33% | 81.33% | 91.08% |
| Random Forest | 80.00% | 79.73% | 88.53% |
| Gradient Boosting | 79.67% | 79.32% | 87.09% |
| Decision Tree | 71.00% | 70.10% | 71.00% |

### 🏆 Selected Model

**Logistic Regression**

- Accuracy: **81.33%**
- Precision: **81.33%**
- Recall: **81.33%**
- F1 Score: **81.33%**
- ROC-AUC: **91.08%**

## ⚙️ Machine Learning Pipeline

```text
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
       ┌──────┼──────┐
       ▼      ▼      ▼
    Career  Skill Gap  XAI
```

## 🛠️ Technologies Used

- **Python**
- **Pandas & NumPy** — data processing
- **Scikit-learn** — machine learning
- **Logistic Regression** — final model
- **StandardScaler** — feature scaling
- **Matplotlib** — visualization
- **Joblib** — model storage
- **Streamlit** — web application
- **HTML & CSS** — UI styling

## 📁 Project Structure

```text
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
├── placement_ss.png
│
├── train_model.py
├── compare_models.py
├── predict.py
├── .gitignore
├── app.py
├── requirements.txt
└── README.md
```

## 💻 Installation

### 1. Clone the Repository

```bash
git clone https://github.com/Yankita-14/AI-Student-Placement-Predictor.git
cd AI-Student-Placement-Predictor
```

### 2. Create a Virtual Environment

```bash
python -m venv venv
```

Windows:

```bash
venv\Scripts\activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

## 🏋️ Train the Model

```bash
python train_model.py
```

This generates:

```text
models/placement_model.pkl
models/scaler.pkl
models/features.pkl
```

## 📊 Compare Models

```bash
python compare_models.py
```

The script evaluates Accuracy, Precision, Recall, F1 Score, and ROC-AUC.

## 🔮 Test a Prediction

```bash
python predict.py
```

Example:

```text
STUDENT PLACEMENT RESULT

Placement Probability: 99.94 %
Prediction: LIKELY TO BE PLACED
```

## 🌐 Run the Streamlit Application

```bash
python -m streamlit run app.py
```

The application will open in your browser.

## 🎨 Application Workflow

```text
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
    ├───────────────┐
    ▼               ▼
Placement       Probability
Prediction          │
    │               │
    └───────┬───────┘
            ▼
    ┌───────┼────────┐
    ▼       ▼        ▼
 Career  Skill Gap   XAI
Recommendation Analysis
```

## 📈 Model Evaluation

- Training Data: **80%**
- Testing Data: **20%**
- `random_state = 42`
- `stratify = y`
- Feature scaling: `StandardScaler()`
- Final model: `LogisticRegression(max_iter=1000)`

## 🔍 Explainable AI Details

The application uses Logistic Regression coefficients to estimate individual feature contributions:

```python
feature_effects = student_scaled[0] * coefficients
```

The top contributing features are displayed using a horizontal bar chart.

## 🎯 Example Use Case

A sample student profile:

```text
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
```

The system provides:

```text
Placement Probability
        ↓
Placement Prediction
        ↓
Career Recommendation
        ↓
Skill Gap Analysis
        ↓
Explainable AI
```

## 💡 Why This Project?

This project demonstrates practical skills in:

- Machine Learning
- Classification
- Data preprocessing
- Feature scaling
- Model evaluation and comparison
- Probability prediction
- Explainable AI
- Data visualization
- Streamlit web development
- Career recommendation logic

## 🔮 Future Enhancements

- Interactive analytics dashboard
- Advanced model tuning
- SHAP-based explanations
- Personalized learning roadmap
- Course recommendations
- Resume analysis and skill extraction
- Interview preparation module
- Company-specific placement prediction
- Cloud deployment
- User authentication and student database

## ⚠️ Limitations

The prediction quality depends on the dataset used for training. An **81.33% accuracy** does not mean that a student's real-world placement outcome can be predicted with 81.33% certainty.

Real placement decisions can also depend on interview performance, resume quality, company requirements, economic conditions, job availability, competition, and other factors not represented in the dataset.

Therefore, this system should be considered an **educational decision-support tool**, not a guaranteed placement predictor.

## 📌 Resume Description

**AI Student Placement Prediction & Career Recommendation System**

Developed an AI-powered student placement prediction system using 19 academic, technical, and experience-based features. Compared Logistic Regression, Decision Tree, Random Forest, and Gradient Boosting models and selected Logistic Regression based on **81.33% accuracy** and **91.08% ROC-AUC**. Built an interactive Streamlit dashboard with placement probability, career recommendation, skill-gap analysis, and Explainable AI feature contributions.

## ⭐ Project Highlights

- ✔ 1,500 Student Records
- ✔ 19 ML Input Features
- ✔ 4 ML Algorithms Compared
- ✔ 81.33% Accuracy
- ✔ 91.08% ROC-AUC
- ✔ Placement Probability
- ✔ Career Recommendation
- ✔ Skill Gap Analysis
- ✔ Explainable AI
- ✔ Interactive Streamlit UI

## 📜 License

This project is intended for educational, academic, and portfolio purposes.

## 🙌 Acknowledgement

Built as an academic/portfolio project to demonstrate the practical application of Machine Learning and Explainable AI in student placement and career guidance.
