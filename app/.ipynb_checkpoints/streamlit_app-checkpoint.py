import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os
import matplotlib.pyplot as plt

# -----------------------------
# PAGE CONFIG
# -----------------------------
st.set_page_config(page_title="Employee Performance Predictor", layout="wide")

st.title("📊 Employee Performance Predictor")
st.write("AI-powered HR Analytics Dashboard")

st.markdown("""
<style>
.big-font {
    font-size:20px !important;
    font-weight: bold;
}
</style>
""", unsafe_allow_html=True)
# -----------------------------
# PATH HANDLING (FIXED)
# -----------------------------
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DATA_PATH = os.path.join(BASE_DIR, "data", "hr_data.csv")
MODEL_PATH = os.path.join(BASE_DIR, "models", "model.pkl")

# -----------------------------
# LOAD MODEL
# -----------------------------
@st.cache_resource
def load_model():
    if os.path.exists(MODEL_PATH):
        return joblib.load(MODEL_PATH)
    else:
        st.error("❌ Model file not found. Please train and save model.pkl")
        return None

model = load_model()

# -----------------------------
# LOAD DATA
# -----------------------------
st.sidebar.header("📂 Upload Data")

uploaded_file = st.sidebar.file_uploader("Upload CSV", type=["csv"])

if uploaded_file is not None:
    df = pd.read_csv(uploaded_file)
else:
    if os.path.exists(DATA_PATH):
        df = pd.read_csv(DATA_PATH)
    else:
        st.error("❌ Dataset not found in /data folder")
        st.stop()

# -----------------------------
# DATA PREVIEW
# -----------------------------
tab1, tab2, tab3 = st.tabs(["📊 Data Preview", "🤖 Predictions", "📈 Insights"])

with tab1:
    st.subheader("📁 Dataset Preview")
    st.dataframe(df.head())

# -----------------------------
# PREPROCESSING (SAFE)
# -----------------------------
# -----------------------------
# CLEAN INPUT FOR MODEL
# -----------------------------
df_input = df.copy()

# Drop unwanted columns
drop_cols = ["enrollee_id", "target"]
for col in drop_cols:
    if col in df_input.columns:
        df_input = df_input.drop(col, axis=1)

# Encode categorical columns
for col in df_input.select_dtypes(include='object').columns:
    df_input[col] = df_input[col].astype('category').cat.codes

# -----------------------------
# PREDICTION
# -----------------------------
with tab2:
    st.subheader("🤖 Model Predictions")

    if model is not None:
        try:
            with st.spinner("Generating predictions..."):
                predictions = model.predict(df_input)

            df["Predicted_Performance"] = predictions

            st.success("✅ Predictions generated successfully")
            st.dataframe(df.head())

        except Exception as e:
            st.error(f"❌ Prediction Error: {e}")
# -----------------------------
# BASIC INFO
# -----------------------------
st.subheader("📈 Key Metrics")

col1, col2, col3 = st.columns(3)

col1.metric("Total Employees", len(df))

if "Predicted_Performance" in df.columns:
    col2.metric("High Performers", int(df["Predicted_Performance"].sum()))
    col3.metric("Low Performers", int((df["Predicted_Performance"] == 0).sum()))
# -----------------------------
# VISUALIZATION
# -----------------------------
with tab3:
    if "Predicted_Performance" in df.columns:
        st.subheader("📊 Performance Distribution")

        fig, ax = plt.subplots()

        counts = df["Predicted_Performance"].value_counts().sort_index()
        labels = ["Low Performance (0)", "High Performance (1)"]

        ax.pie(
            counts,
            labels=labels,
            autopct="%1.1f%%",
            startangle=90
        )

        ax.set_title("Performance Distribution")

        st.pyplot(fig)
# -----------------------------
# FEATURE IMPORTANCE (SAFE)
# -----------------------------
with tab3:
    st.subheader("🔥 Feature Importance")

    try:
        if hasattr(model, "named_steps"):
            feature_names = df_input.columns
            importances = model.named_steps["model"].feature_importances_

            imp_df = pd.DataFrame({
                "Feature": feature_names,
                "Importance": importances
            }).sort_values(by="Importance", ascending=False)

            fig2, ax2 = plt.subplots()
            ax2.barh(imp_df["Feature"].head(10), imp_df["Importance"].head(10))
            ax2.invert_yaxis()
            ax2.set_title("Top Features")

            st.pyplot(fig2)

    except:
        st.warning("Feature importance not available")

# -----------------------------
# SINGLE PREDICTION (IMPROVED UI)
# -----------------------------
st.sidebar.header("👤 Employee Details")

# ----------- BASIC INFO -----------
st.sidebar.subheader("🧾 Basic Information")

city = st.sidebar.selectbox("City", df["city"].dropna().unique())
gender = st.sidebar.selectbox("Gender", ["Male", "Female", "Other"])
st.sidebar.markdown("---")
# ----------- EDUCATION -----------
st.sidebar.subheader("🎓 Education")

education_level = st.sidebar.selectbox(
    "Education Level", 
    ["Graduate", "Masters", "PhD"]
)

major_discipline = st.sidebar.selectbox(
    "Major Discipline", 
    ["STEM", "Business Degree", "Arts", "Other"]
)

enrolled_university = st.sidebar.selectbox(
    "University Type",
    ["no_enrollment", "Full time course", "Part time course"]
)
st.sidebar.markdown("---")
# ----------- EXPERIENCE -----------
st.sidebar.subheader("💼 Experience")

experience = st.sidebar.selectbox(
    "Experience",
    ["<1", "1", "2", "3", "4", "5", "10", "15", ">20"]
)

relevant_experience = st.sidebar.selectbox(
    "Relevant Experience",
    ["Has relevant experience", "No relevant experience"]
)
st.sidebar.markdown("---")
# ----------- COMPANY -----------
st.sidebar.subheader("🏢 Company Details")

company_size = st.sidebar.selectbox(
    "Company Size",
    ["<10", "10-49", "50-99", "100-500", "500-999", "1000+"]
)

company_type = st.sidebar.selectbox(
    "Company Type",
    ["Pvt Ltd", "Funded Startup", "Public Sector", "NGO", "Other"]
)
st.sidebar.markdown("---")
# ----------- TRAINING -----------
st.sidebar.subheader("📚 Training")

training_hours = st.sidebar.slider("Training Hours", 0, 200, 50)

last_new_job = st.sidebar.selectbox(
    "Last Job Change",
    ["never", "1", "2", "3", "4", ">4"]
)
st.sidebar.markdown("---")
city_dev_index = st.sidebar.slider("City Development Index", 0.0, 1.0, 0.5)

# ----------- PREDICTION BUTTON -----------
if st.sidebar.button("🔮 Predict Performance"):

    input_dict = {
        "city": city,
        "city_development_index": city_dev_index,
        "gender": gender,
        "relevant_experience": relevant_experience,
        "enrolled_university": enrolled_university,
        "education_level": education_level,
        "major_discipline": major_discipline,
        "experience": experience,
        "company_size": company_size,
        "company_type": company_type,
        "last_new_job": last_new_job,
        "training_hours": training_hours
    }

    input_df = pd.DataFrame([input_dict])

    # Encode categorical
    for col in input_df.columns:
        if col in df.columns and df[col].dtype == 'object':
           mapping = dict(enumerate(df[col].astype('category').cat.categories))
           reverse_mapping = {v: k for k, v in mapping.items()}
           input_df[col] = input_df[col].map(reverse_mapping).fillna(0)

    # Match training columns
    input_df = input_df.reindex(columns=df_input.columns, fill_value=0)

    try:
        pred = model.predict(input_df)

        if pred[0] == 1:
            st.sidebar.markdown("### 🌟 High Performer")
        else:
            st.sidebar.markdown("### ⚠️ Needs Improvement")

    except Exception as e:
        st.sidebar.error(f"❌ Error: {e}")

# -----------------------------
# RECOMMENDATIONS (SAFE)
# -----------------------------
st.subheader("💡 HR Recommendations")

def recommend(row):
    actions = []

    if 'training_hours' in row and row['training_hours'] < 30:
        actions.append("Increase training hours")

    if 'experience' in row:
        try:
            if str(row['experience']) in ['<1', '1']:
                actions.append("Assign mentorship")
        except:
            pass

    if len(actions) == 0:
        actions.append("Good performance")

    return ", ".join(actions)

df["Recommendations"] = df.apply(recommend, axis=1)

st.dataframe(df[["Recommendations"]].head())

# -----------------------------
# DOWNLOAD RESULTS
# -----------------------------
st.subheader("⬇️ Download Predictions")

csv = df.to_csv(index=False)

st.download_button(
    label="Download CSV",
    data=csv,
    file_name="employee_predictions.csv",
    mime="text/csv"
)

# -----------------------------
# DEBUG (OPTIONAL)
# -----------------------------
with st.expander("⚙️ Debug Info"):
    st.write("Working Directory:", os.getcwd())
    st.write("Data Path:", DATA_PATH)
    st.write("Model Path:", MODEL_PATH)