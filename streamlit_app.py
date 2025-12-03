import streamlit as st
import pandas as pd
import joblib, json
import numpy as np

# Page setup
st.set_page_config(page_title="SmartFit — Fitness Recommendation System", layout="wide")

st.title("💪 SmartFit — Personalized Fitness Recommendation")

# Load model and mapping
@st.cache_resource
def load_model():
    return joblib.load(r"D:\Samsung\project 2\fitness_recommender_pipeline.joblib")

@st.cache_resource
def load_mapping():
    with open(r"D:\Samsung\project 2\fitness_type_mapping.json", "r", encoding="utf-8") as f:
        return json.load(f)

model = load_model()
mapping = load_mapping()

# ---- User Inputs ----
st.sidebar.header("Enter Your Information")

sex = st.sidebar.selectbox("Sex", ["Male", "Female"])
age = st.sidebar.number_input("Age", min_value=10, max_value=100, value=25)
height = st.sidebar.number_input("Height (m)", min_value=1.0, max_value=2.5, value=1.75, format="%.2f")
weight = st.sidebar.number_input("Weight (kg)", min_value=30.0, max_value=200.0, value=70.0, format="%.1f")

hypertension = st.sidebar.selectbox("Hypertension?", ["No", "Yes"])
diabetes = st.sidebar.selectbox("Diabetes?", ["No", "Yes"])
level = st.sidebar.selectbox("Fitness Level", ["Normal", "Beginner", "Intermediate", "Advanced"])
fitness_goal = st.sidebar.selectbox("Fitness Goal", [
    "Weight Loss","Weight Gain","Muscle Gain",
    "Endurance","General Fitness","Flexibility","Rehabilitation"
])
equipment = st.sidebar.multiselect(
    "Available Equipment (optional)",
    ["None","Dumbbells","Barbell","Kettlebell","Resistance Bands","Bodyweight","Machine","Cardio Machine"],
    default=["None"]
)
custom_equipment = " ".join(equipment) if equipment else "None"

# Calculate BMI
bmi = weight / (height**2)
st.sidebar.markdown(f"**Your BMI:** {bmi:.2f}")

# ---- Recommendation ----
if st.sidebar.button("Get Recommendation"):
    # Prepare input
    input_df = pd.DataFrame([{
        "Sex": sex,
        "Age": age,
        "Height": height,
        "Weight": weight,
        "Hypertension": hypertension,
        "Diabetes": diabetes,
        "BMI": bmi,
        "Level": level,
        "Fitness Goal": fitness_goal,
        "Equipment": custom_equipment
    }])

    # Predict
    pred = model.predict(input_df)[0]
    proba = model.predict_proba(input_df)

    # Display result
    st.subheader("🔮 Main Recommendation")
    st.markdown(f"### Recommended Fitness Type: **{pred}**")

    try:
        classes = model.classes_
        idx = list(classes).index(pred)
        conf = proba[0][idx]
        st.write(f"Prediction Confidence: {conf*100:.1f}%")
    except Exception:
        pass

    # Additional info from mapping
    info = mapping.get(pred, {})

    st.markdown("---")
    st.subheader("🏋️ Suggested Exercises")
    st.write(info.get("top_exercises", "No data available"))

    st.subheader("🛠️ Suggested Equipment")
    st.write(info.get("top_equipment", "No data available"))

    st.subheader("🥗 General Diet Plan")
    st.write(info.get("diet", "No data available"))

    st.subheader("📌 General Recommendations")
    st.write(info.get("recommendation", "No data available"))

    # Plan customization
    st.markdown("---")
    st.subheader("⚙️ Customize Your Plan")
    days = st.slider("Workout Days per Week", 1, 7, 4)
    session_mins = st.slider("Session Duration (minutes)", 10, 120, 45)

    st.write(f"Suggested: {days} days × {session_mins} minutes")

    # Quick workout template
    st.subheader("📋 Sample Workout Program")
    if "muscular" in pred.lower() or "muscle" in pred.lower():
        st.markdown(f"""
        - **Days/week:** {days}  
        - **Type:** Strength / Hypertrophy  
        - **Example Exercises:** {info.get('top_exercises','')}  
        - **Reps/Sets:** 3–5 sets × 6–12 reps  
        - **Rest:** 60–120 seconds
        """)
    elif "cardio" in pred.lower() or "endurance" in pred.lower():
        st.markdown(f"""
        - **Days/week:** {days}  
        - **Type:** Cardio / Endurance  
        - **Example Exercises:** Running / Cycling / Swimming / HIIT  
        - **Duration:** {session_mins} minutes
        """)
    else:
        st.markdown(f"""
        - **Days/week:** {days}  
        - **Type:** Mixed (Strength + Cardio + Flexibility)  
        - **Example Exercises:** {info.get('top_exercises','')}
        """)

    # Export plan
    st.markdown("---")
    st.subheader("⬇️ Export Plan")
    plan_text = f"""
    Fitness Plan
    ------------
    Type: {pred}
    Days/week: {days}
    Session (min): {session_mins}
    Exercises: {info.get('top_exercises','')}
    """
    st.download_button("Download as TXT", data=plan_text, file_name="fitness_plan.txt")

st.markdown("---")
st.caption("⚠️ SmartFit — Educational demo. Not a substitute for professional medical or fitness advice.")
