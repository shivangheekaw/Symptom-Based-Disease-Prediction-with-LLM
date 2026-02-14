import streamlit as st
from medical_agent import medical_pipeline   # ✅ import pipeline instead of agent

st.set_page_config(
    page_title="Healthcare Symptom Bot",
    page_icon="🩺",
    layout="centered"
)

st.title("🩺 Healthcare – Symptom to Medical Guidance Bot")
st.write("Enter your symptoms and get medical guidance.")

# User input
user_input = st.text_area(
    "Describe your symptoms:",
    placeholder="Example: I have high fever and headache with nausea."
)

location = st.text_input(
    "Enter your city:",
    placeholder="Example: Mumbai"
)

if st.button("Analyze Symptoms"):
    if user_input.strip() == "":
        st.warning("Please enter symptoms.")
    elif location.strip() == "":
        st.warning("Please enter your city.")
    else:
        with st.spinner("Analyzing symptoms..."):
            # ✅ Direct function call
            result = medical_pipeline(user_input, location)

        st.success("Analysis Complete")
        st.markdown("### 🩺 Result")
        st.write(result)
