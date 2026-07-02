import streamlit as st
import pandas as pd
from sklearn.neighbors import KNeighborsClassifier

# -----------------------------
# Sample Dataset
# -----------------------------
data = {
    "Attendance": [95, 90, 85, 80, 75, 70, 65, 60, 55, 50],
    "Internal": [48, 45, 42, 40, 38, 35, 30, 28, 25, 20],
    "StudyHours": [5, 5, 4, 4, 3, 3, 2, 2, 1, 1],
    "Result": ["Pass", "Pass", "Pass", "Pass", "Pass",
               "Pass", "Fail", "Fail", "Fail", "Fail"]
}

df = pd.DataFrame(data)

X = df[["Attendance", "Internal", "StudyHours"]]
y = df["Result"]

# Train KNN Model
model = KNeighborsClassifier(n_neighbors=3)
model.fit(X, y)

# -----------------------------
# Streamlit UI
# -----------------------------
st.title("🎓 Student Pass/Fail Prediction")

st.write("Enter Student Details")

attendance = st.slider("Attendance (%)", 0, 100, 75)
internal = st.slider("Internal Marks", 0, 50, 35)
study = st.slider("Study Hours per Day", 0, 10, 3)

if st.button("Predict"):

    prediction = model.predict([[attendance, internal, study]])

    if prediction[0] == "Pass":
        st.success("✅ Student is likely to PASS")
    else:
        st.error("❌ Student is likely to FAIL")