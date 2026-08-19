import streamlit as st
import pandas as pd
import joblib
import random
import matplotlib.pyplot as plt

# =========================================================
# LOAD MODEL
# =========================================================

model = joblib.load("models/placement_model.pkl")
scaler = joblib.load("models/scaler.pkl")
features = joblib.load("models/features.pkl")


# =========================================================
# PAGE CONFIG
# =========================================================

st.set_page_config(
    page_title="AI Placement Predictor",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="collapsed"
)


# =========================================================
# CUSTOM CSS
# =========================================================

st.markdown("""
<style>

@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

/* ================= BACKGROUND ================= */

.stApp {
    background:
        radial-gradient(circle at 10% 20%, rgba(0, 198, 255, 0.15), transparent 30%),
        radial-gradient(circle at 90% 10%, rgba(132, 0, 255, 0.18), transparent 30%),
        radial-gradient(circle at 50% 90%, rgba(0, 255, 170, 0.10), transparent 30%),
        linear-gradient(135deg, #050816, #0a1025, #050816);

    color: white;
}

/* ================= HIDE STREAMLIT ================= */

#MainMenu {
    visibility: hidden;
}

footer {
    visibility: hidden;
}

header {
    visibility: hidden;
}

/* ================= HERO ================= */

.hero {
    padding: 50px 30px;
    margin-bottom: 30px;
    border-radius: 30px;

    background:
        linear-gradient(
            135deg,
            rgba(20, 30, 70, 0.9),
            rgba(8, 15, 40, 0.85)
        );

    border: 1px solid rgba(255,255,255,0.12);

    box-shadow:
        0 20px 80px rgba(0,0,0,0.45),
        inset 0 0 50px rgba(0,200,255,0.04);

    text-align: center;

    animation: heroFloat 5s ease-in-out infinite;
}

.hero h1 {

    font-size: 55px;
    font-weight: 800;

    background: linear-gradient(
        90deg,
        #00d4ff,
        #7c4dff,
        #00ffa3
    );

    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;

    margin-bottom: 10px;
}

.hero p {

    color: #b8c4e0;

    font-size: 18px;

    max-width: 750px;

    margin: auto;
}

@keyframes heroFloat {

    0%,100% {
        transform: translateY(0px);
    }

    50% {
        transform: translateY(-7px);
    }

}

/* ================= SECTION TITLE ================= */

.section-title {

    font-size: 28px;

    font-weight: 700;

    margin-top: 30px;
    margin-bottom: 20px;

    color: #ffffff;

}

/* ================= GLASS CARD ================= */

.glass {

    padding: 25px;

    border-radius: 22px;

    background:
        linear-gradient(
            145deg,
            rgba(255,255,255,0.08),
            rgba(255,255,255,0.025)
        );

    border: 1px solid rgba(255,255,255,0.10);

    box-shadow:
        0 15px 50px rgba(0,0,0,0.30),
        inset 0 1px 0 rgba(255,255,255,0.08);

    backdrop-filter: blur(18px);

    transition: all 0.35s ease;
}

.glass:hover {

    transform: translateY(-7px) scale(1.01);

    border-color: rgba(0,212,255,0.35);

    box-shadow:
        0 20px 70px rgba(0,212,255,0.10);

}

/* ================= INPUTS ================= */

.stNumberInput input,
.stTextInput input {

    background: rgba(255,255,255,0.6) !important;

    color: black !important;
    font-weight: 700;

    border: 2px solid rgba(255,255,255,0.12) !important;

    border-radius: 12px !important;}


.stNumberInput label,
.stSlider label,
.stCheckbox label {
    color: #80d5e8 !important;
    font-size: 15px !important;
    font-weight: 600 !important;
}




/* ================= BUTTON ================= */

.stButton > button {

    width: 100%;

    height: 60px;

    border-radius: 18px;

    border: none;

    font-size: 18px;

    font-weight: 700;

    color: white;

    background:
        linear-gradient(
            90deg,
            #0066ff,
            #7c3aed,
            #00c6ff
        );

    box-shadow:
        0 10px 35px rgba(0,120,255,0.35);

    transition: all 0.3s ease;

}

.stButton > button:hover {

    transform: translateY(-4px) scale(1.02);

    box-shadow:
        0 15px 50px rgba(0,200,255,0.45);

}

/* ================= METRIC ================= */

.metric-card {

    padding: 30px;

    border-radius: 24px;

    text-align: center;

    background:
        linear-gradient(
            145deg,
            rgba(0,212,255,0.10),
            rgba(124,58,237,0.08)
        );

    border: 1px solid rgba(255,255,255,0.12);

    box-shadow:
        0 20px 60px rgba(0,0,0,0.3);

}

.metric-number {

    font-size: 48px;

    font-weight: 800;

    background:
        linear-gradient(
            90deg,
            #00e5ff,
            #8b5cf6
        );

    -webkit-background-clip: text;

    -webkit-text-fill-color: transparent;

}

/* ================= RESULT ================= */

.success-card {

    padding: 30px;

    border-radius: 24px;

    text-align: center;

    background:
        linear-gradient(
            145deg,
            rgba(0,255,150,0.12),
            rgba(0,120,255,0.05)
        );

    border: 1px solid rgba(0,255,150,0.25);

    box-shadow:
        0 0 50px rgba(0,255,150,0.10);

    animation: resultPulse 2.5s infinite;

}

.danger-card {

    padding: 30px;

    border-radius: 24px;

    text-align: center;

    background:
        linear-gradient(
            145deg,
            rgba(255,40,80,0.12),
            rgba(120,0,50,0.05)
        );

    border: 1px solid rgba(255,50,80,0.25);

}

@keyframes resultPulse {

    0%,100% {
        box-shadow: 0 0 30px rgba(0,255,150,0.08);
    }

    50% {
        box-shadow: 0 0 60px rgba(0,255,150,0.20);
    }

}

/* ================= ROLE CARD ================= */

.role-card {

    padding: 35px;

    border-radius: 25px;

    text-align: center;

    background:
        linear-gradient(
            135deg,
            rgba(124,58,237,0.18),
            rgba(0,212,255,0.10)
        );

    border: 1px solid rgba(124,58,237,0.30);

    transition: 0.3s;

}

.role-card:hover {

    transform: rotateX(3deg) rotateY(-3deg) scale(1.02);

}

.role {

    font-size: 25px;

    font-weight: 800;

}

/* ================= FOOTER ================= */

.footer {

    text-align: center;

    margin-top: 60px;

    padding: 25px;

    color: #7f8aa8;

    border-top: 1px solid rgba(255,255,255,0.08);

}

/* ================= MOBILE ================= */

@media(max-width: 768px) {

    .hero h1 {
        font-size: 36px;
    }

    .hero p {
        font-size: 15px;
    }

}

</style>
""", unsafe_allow_html=True)


# =========================================================
# HERO
# =========================================================

st.markdown("""
<div class="hero">

<h1>🎓 AI Student Placement Predictor</h1>

<p>
An intelligent machine learning platform that analyzes your
academic performance, technical skills, projects and experience
to predict placement opportunities and recommend suitable careers.
</p>

</div>
""", unsafe_allow_html=True)


# =========================================================
# STUDENT PROFILE
# =========================================================

st.markdown(
    '<div class="section-title">👨‍🎓 Student Profile</div>',
    unsafe_allow_html=True
    
)

col1, col2, col3 = st.columns(3)

with col1:

    cgpa = st.number_input(
        "CGPA",
        0.0,
        10.0,
        8.5,
        0.1
    )

with col2:

    attendance = st.number_input(
        "Attendance (%)",
        0,
        100,
        90
    )

with col3:

    backlogs = st.number_input(
        "Backlogs",
        0,
        20,
        0
    )


# =========================================================
# SCORES
# =========================================================

st.markdown(
    '<div class="section-title">📊 Academic & Skill Performance</div>',
    unsafe_allow_html=True
)

col1, col2, col3, col4 = st.columns(4)

with col1:

    coding_score = st.slider(
        "💻 Coding Score",
        0,
        100,
        85
    )

with col2:

    communication_score = st.slider(
        "🗣️ Communication",
        0,
        100,
        78
    )

with col3:

    aptitude_score = st.slider(
        "🧠 Aptitude",
        0,
        100,
        82
    )

with col4:

    technical_skills = st.slider(
        "⚙️ Technical Skills",
        0,
        10,
        8
    )


col1, col2, col3 = st.columns(3)

with col1:

    soft_skills = st.slider(
        "🤝 Soft Skills",
        0,
        10,
        8
    )

with col2:

    projects = st.number_input(
        "🛠️ Projects",
        0,
        20,
        4
    )

with col3:

    certifications = st.number_input(
        "📜 Certifications",
        0,
        20,
        3
    )


# =========================================================
# EXPERIENCE
# =========================================================

st.markdown(
    '<div class="section-title">💼 Experience</div>',
    unsafe_allow_html=True
)

col1, col2, col3 = st.columns(3)

with col1:

    internships = st.number_input(
        "Internships",
        0,
        10,
        2
    )

with col2:

    internship_months = st.number_input(
        "Internship Months",
        0,
        60,
        8
    )

with col3:

    hackathons = st.number_input(
        "🏆 Hackathons",
        0,
        20,
        2
    )


# =========================================================
# TECHNICAL SKILLS
# =========================================================

st.markdown(
    '<div class="section-title">💻 Technical Skills</div>',
    unsafe_allow_html=True
)

col1, col2, col3, col4 = st.columns(4)

with col1:
    python_skill = st.checkbox("🐍 Python")

with col2:
    java_skill = st.checkbox("☕ Java")

with col3:
    sql_skill = st.checkbox("🗄️ SQL")

with col4:
    ml_skill = st.checkbox("🤖 Machine Learning")


col1, col2 = st.columns(2)

with col1:
    web_skill = st.checkbox("🌐 Web Development")

with col2:
    data_analysis_skill = st.checkbox("📊 Data Analysis")


# =========================================================
# PREDICT BUTTON
# =========================================================

st.markdown("<br>", unsafe_allow_html=True)

predict_button = st.button(
    "🚀 ANALYZE MY PLACEMENT",
    use_container_width=True
)


# =========================================================
# PREDICTION
# =========================================================

if predict_button:

    student = {

        "CGPA": cgpa,

        "Coding_Score": coding_score,

        "Communication_Score":
            communication_score,

        "Aptitude_Score":
            aptitude_score,

        "Projects": projects,

        "Internships": internships,

        "Certifications": certifications,

        "Backlogs": backlogs,

        "Attendance": attendance,

        "Technical_Skills":
            technical_skills,

        "Soft_Skills": soft_skills,

        "Python":
            int(python_skill),

        "Java":
            int(java_skill),

        "SQL":
            int(sql_skill),

        "Machine_Learning":
            int(ml_skill),

        "Web_Development":
            int(web_skill),

        "Data_Analysis":
            int(data_analysis_skill),

        "Hackathons": hackathons,

        "Internship_Months":
            internship_months
    }


    student_df = pd.DataFrame([student])

    student_df = student_df[features]

    student_scaled = scaler.transform(
        student_df
    )

    prediction = model.predict(
        student_scaled
    )[0]

    probability = model.predict_proba(
        student_scaled
    )[0][1]

    probability_percent = probability * 100 
# =====================================================
# EXPLAINABLE AI
# =====================================================

    coefficients = model.coef_[0]
    feature_effects = student_scaled[0] * coefficients
    explanation_df = pd.DataFrame({
    "Feature": features,
    "Effect": feature_effects
    })

# Sort by strongest effect
    explanation_df["Absolute"] = (
    explanation_df["Effect"].abs()
    )

    explanation_df = explanation_df.sort_values(
    "Absolute",
    ascending=False
    )

    


    # =====================================================
    # RESULTS
    # =====================================================

    st.markdown(
        '<div class="section-title">🔮 AI Prediction Result</div>',
        unsafe_allow_html=True
    )

    col1, col2 = st.columns(2)


    # Probability

    with col1:

        st.markdown(f"""

        <div class="metric-card">

        <div>PLACEMENT PROBABILITY</div>

        <div class="metric-number">
        {probability_percent:.2f}%
        </div>

        <div style="color:#9aa7c7;">
        AI Model Confidence
        </div>

        </div>

        """, unsafe_allow_html=True)


    # Prediction

    with col2:

        if prediction == 1:

            st.markdown("""

            <div class="success-card">

            <h1>🟢</h1>

            <h2>LIKELY TO BE PLACED</h2>

            <p>
            Your current profile shows strong
            placement potential.
            </p>

            </div>

            """, unsafe_allow_html=True)

        else:

            st.markdown("""

            <div class="danger-card">

            <h1>🔴</h1>

            <h2>NOT LIKELY TO BE PLACED</h2>

            <p>
            Focus on improving the recommended
            skills below.
            </p>

            </div>

            """, unsafe_allow_html=True)

        # =====================================================
    # EXPLAINABLE AI DISPLAY
    # =====================================================

    st.markdown(
        '<div class="section-title">🔍 Why This Prediction?</div>',
        unsafe_allow_html=True
    )

    positive_factors = explanation_df[
        explanation_df["Effect"] > 0
    ].head(5)

    negative_factors = explanation_df[
        explanation_df["Effect"] < 0
    ].head(5)


    # =====================================================
    # POSITIVE & NEGATIVE FACTORS
    # =====================================================

    col1, col2 = st.columns(2)


    # ---------- POSITIVE ----------

    with col1:

        st.markdown("""
        <div class="glass">

        <h2 style="color:#00ffa3;">
        🟢 Positive Factors
        </h2>

        <p style="color:#9aa7c7;">
        Factors contributing positively to your
        placement prediction.
        </p>

        </div>
        """, unsafe_allow_html=True)

        for _, row in positive_factors.iterrows():

            st.success(
                f"🟢 {row['Feature']}"
            )


    # ---------- NEGATIVE ----------

    with col2:

        st.markdown("""
        <div class="glass">

        <h2 style="color:#ff6b8a;">
        🔴 Areas to Improve
        </h2>

        <p style="color:#9aa7c7;">
        Factors that may be limiting your
        placement prediction.
        </p>

        </div>
        """, unsafe_allow_html=True)

        for _, row in negative_factors.iterrows():

            st.warning(
                f"🟡 {row['Feature']}"
            )


    # =====================================================
    # FEATURE CONTRIBUTION CHART
    # =====================================================

    st.markdown(
        '<div class="section-title">📊 Feature Contribution</div>',
        unsafe_allow_html=True
    )

    chart_df = explanation_df.head(10).copy()

    chart_df = chart_df.sort_values(
        "Effect"
    )


    fig, ax = plt.subplots(
        figsize=(10, 5)
    )


    ax.barh(
        chart_df["Feature"],
        chart_df["Effect"]
    )


    ax.axvline(
        0,
        linewidth=1
    )


    ax.set_xlabel(
        "Contribution to Placement Prediction"
    )


    ax.set_title(
        "Top Factors Influencing Your Prediction"
    )


    fig.tight_layout()


    st.pyplot(fig)


    # =====================================================
    # XAI SUMMARY
    # =====================================================

    strongest_factor = explanation_df.iloc[0]["Feature"]

    st.markdown(f"""
    <div class="glass">

    <h3>🧠 AI Explanation</h3>

    <p style="color:#b8c4e0; font-size:16px;">

    Based on your profile, 
    <b style="color:#00e5ff;">
    {strongest_factor}
    </b>
    is one of the strongest factors influencing
    the placement prediction.

    The model analyzes your academic performance,
    technical skills, projects and experience
    together to generate the final probability.

    </p>

    </div>
    """, unsafe_allow_html=True)


    # =====================================================
    # PROGRESS
    # =====================================================

    st.markdown("<br>", unsafe_allow_html=True)

    st.progress(
        float(probability)
    )


    # =====================================================
    # CAREER RECOMMENDATION
    # =====================================================

    st.markdown(
        '<div class="section-title">💼 AI Career Recommendation</div>',
        unsafe_allow_html=True
    )


    if ml_skill and python_skill:

        role = "🤖 Machine Learning Engineer / Data Scientist"

    elif python_skill and data_analysis_skill and sql_skill:

        role = "📊 Data Analyst"

    elif java_skill and sql_skill:

        role = "☕ Java Developer"

    elif web_skill:

        role = "🌐 Full Stack / Web Developer"

    elif python_skill:

        role = "🐍 Python Developer"

    elif data_analysis_skill:

        role = "📊 Data Analyst"

    else:

        role = "💻 Software Developer"


    st.markdown(f"""

    <div class="role-card">

    <div style="font-size:50px;">
    💼
    </div>

    <div style="color:#9aa7c7;">
    RECOMMENDED CAREER
    </div>

    <div class="role">
    {role}
    </div>

    </div>

    """, unsafe_allow_html=True)


    # =====================================================
    # SKILL GAP
    # =====================================================

    st.markdown(
        '<div class="section-title">🎯 Skill Gap Analysis</div>',
        unsafe_allow_html=True
    )


    improvements = []


    if coding_score < 70:
        improvements.append(
            "💻 Improve Coding & DSA"
        )

    if communication_score < 70:
        improvements.append(
            "🗣️ Improve Communication"
        )

    if aptitude_score < 70:
        improvements.append(
            "🧠 Improve Aptitude"
        )

    if technical_skills < 7:
        improvements.append(
            "⚙️ Improve Technical Skills"
        )

    if soft_skills < 7:
        improvements.append(
            "🤝 Improve Soft Skills"
        )

    if projects < 2:
        improvements.append(
            "🛠️ Build More Projects"
        )

    if internships < 1:
        improvements.append(
            "💼 Gain Internship Experience"
        )

    if certifications < 2:
        improvements.append(
            "📜 Earn More Certifications"
        )

    if not python_skill:
        improvements.append(
            "🐍 Learn Python"
        )

    if not sql_skill:
        improvements.append(
            "🗄️ Learn SQL"
        )


    if improvements:

        cols = st.columns(
            min(len(improvements), 3)
        )

        for i, skill in enumerate(improvements):

            with cols[i % len(cols)]:

                st.markdown(
                    f"""
                    <div class="glass">

                    <h3>{skill}</h3>

                    <p style="color:#9aa7c7;">
                    Recommended for improving
                    your placement profile.
                    </p>

                    </div>
                    """,
                    unsafe_allow_html=True
                )

    else:

        st.success(
            "🎉 Excellent profile! Keep building your skills."
        )


# =========================================================
# FOOTER
# =========================================================

st.markdown("""

<div class="footer">

🎓 <b>AI Student Placement Prediction & Career Recommendation System</b>

<br><br>

Built with Python • Scikit-Learn • Streamlit • Machine Learning

<br>

© 2026 Student AI Career Platform

</div>

""", unsafe_allow_html=True)