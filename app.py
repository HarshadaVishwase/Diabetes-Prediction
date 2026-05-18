import streamlit as st
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

# --------------------------------------------------
# Page Configuration
# --------------------------------------------------
st.set_page_config(
    page_title="Diabetes Prediction System",
    page_icon="🩺",
    layout="wide"
)

# --------------------------------------------------
# Custom CSS Styling
# --------------------------------------------------
st.markdown("""
    <style>
    .main {
        background-color: #f4f6f9;
    }
    .stButton>button {
        background-color: #4CAF50;
        color: white;
        font-size: 18px;
        border-radius: 10px;
        padding: 10px 24px;
    }
    .stButton>button:hover {
        background-color: #45a049;
    }
    </style>
""", unsafe_allow_html=True)

# --------------------------------------------------
# Load Dataset
# --------------------------------------------------
@st.cache_data
def load_data():
    df = pd.read_csv("dataset/kaggle_diabetes.csv")
    df = df.rename(columns={'DiabetesPedigreeFunction': 'DPF'})
    return df

# --------------------------------------------------
# Train Model
# --------------------------------------------------
@st.cache_resource
def train_model(df):
    df_copy = df.copy()

    # Replace 0 with NaN
    cols = ['Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI']
    df_copy[cols] = df_copy[cols].replace(0, np.nan)

    # Fill missing values
    df_copy['Glucose'].fillna(df_copy['Glucose'].mean(), inplace=True)
    df_copy['BloodPressure'].fillna(df_copy['BloodPressure'].mean(), inplace=True)
    df_copy['SkinThickness'].fillna(df_copy['SkinThickness'].median(), inplace=True)
    df_copy['Insulin'].fillna(df_copy['Insulin'].median(), inplace=True)
    df_copy['BMI'].fillna(df_copy['BMI'].median(), inplace=True)

    X = df_copy.drop(columns='Outcome')
    y = df_copy['Outcome']

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=0
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    model = RandomForestClassifier(n_estimators=50, random_state=0)
    model.fit(X_train_scaled, y_train)

    y_pred = model.predict(X_test_scaled)
    accuracy = round(accuracy_score(y_test, y_pred) * 100, 2)
    cm = confusion_matrix(y_test, y_pred)

    return model, scaler, accuracy, cm

# --------------------------------------------------
# Plot Confusion Matrix
# --------------------------------------------------
def plot_confusion_matrix(cm):
    fig, ax = plt.subplots()
    sns.heatmap(cm, annot=True, fmt='g', cmap='Blues', ax=ax)
    ax.set_xlabel('Predicted')
    ax.set_ylabel('Actual')
    ax.set_title('Confusion Matrix (Test Set)')
    return fig

# --------------------------------------------------
# Main App
# --------------------------------------------------
def main():

    st.title("🩺 Diabetes Prediction System")
    st.markdown("### Machine Learning Based Health Risk Prediction")

    df = load_data()

    # Sidebar
    st.sidebar.header("📊 Project Information")
    st.sidebar.write("Algorithm Used: Random Forest Classifier")
    st.sidebar.write("Type: Supervised Machine Learning (Classification)")
    st.sidebar.write("Dataset: PIMA Indians Diabetes Dataset")

    if st.sidebar.checkbox("Show Raw Data"):
        st.dataframe(df)

    # Train Model
    model, scaler, accuracy, cm = train_model(df)

    st.success(f"✅ Model Trained Successfully — Accuracy: {accuracy}%")

    with st.expander("📈 Model Evaluation"):
        fig = plot_confusion_matrix(cm)
        st.pyplot(fig)

    st.markdown("---")
    st.header("🧾 Enter Patient Details")

    defaults = df.median()

    col1, col2 = st.columns(2)

    with col1:
        pregnancies = st.number_input("Pregnancies", 0, 20, int(defaults.get("Pregnancies", 1)))
        glucose = st.number_input("Glucose", 0.0, value=float(defaults.get("Glucose", 120)))
        blood_pressure = st.number_input("Blood Pressure", 0.0, value=float(defaults.get("BloodPressure", 70)))
        skin_thickness = st.number_input("Skin Thickness", 0.0, value=float(defaults.get("SkinThickness", 20)))

    with col2:
        insulin = st.number_input("Insulin", 0.0, value=float(defaults.get("Insulin", 80)))
        bmi = st.number_input("BMI", 0.0, value=float(defaults.get("BMI", 30.0)))
        dpf = st.number_input("DPF", 0.0, value=float(defaults.get("DPF", 0.5)))
        age = st.number_input("Age", 0, 120, int(defaults.get("Age", 33)))

    if st.button("🔍 Predict"):
        input_data = [[pregnancies, glucose, blood_pressure,
                       skin_thickness, insulin, bmi, dpf, age]]

        input_scaled = scaler.transform(input_data)
        prediction = model.predict(input_scaled)[0]

        if prediction == 1:
            st.error("⚠️ High Risk: The Person is Diabetic")
        else:
            st.success("✅ Low Risk: The Person is Not Diabetic")

        # Probability
        proba = model.predict_proba(input_scaled)[0]
        st.info(f"Probability → No Diabetes: {round(proba[0]*100,2)}% | Diabetes: {round(proba[1]*100,2)}%")

# --------------------------------------------------
if __name__ == "__main__":
    main()