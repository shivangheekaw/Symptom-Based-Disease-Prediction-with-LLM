import pandas as pd
import joblib
import ast
from langchain_community.llms import Ollama

# -------------------------
# LOAD MODEL + DATA
# -------------------------

model = joblib.load("disease_model.pkl")

df = pd.read_csv("Training.csv")
symptom_columns = df.drop("prognosis", axis=1).columns

llm = Ollama(model="mistral")

# -------------------------
# SPECIALIST MAP
# -------------------------

specialist_map = {

    # Skin
    "Fungal infection": "Dermatologist",
    "Allergy": "Dermatologist",
    "Drug Reaction": "Dermatologist",

    # Gastro
    "GERD": "Gastroenterologist",
    "Peptic ulcer diseae": "Gastroenterologist",
    "Chronic cholestasis": "Gastroenterologist",
    "Gastroenteritis": "Gastroenterologist",
    "Jaundice": "Gastroenterologist",

    # Endocrine
    "Diabetes": "Endocrinologist",
    "Hypothyroidism": "Endocrinologist",
    "Hyperthyroidism": "Endocrinologist",

    # Cardio
    "Hypertension": "Cardiologist",

    # Neuro / Ortho
    "Migraine": "Neurologist",
    "Paralysis (brain hemorrhage)": "Neurologist",
    "Cervical spondylosis": "Orthopedic",

    # Respiratory
    "Bronchial Asthma": "Pulmonologist",
    "Pneumonia": "Pulmonologist",
    "Tuberculosis": "Pulmonologist",

    # Infectious
    "Malaria": "Infectious Disease Specialist",
    "Dengue": "Infectious Disease Specialist",
    "Typhoid": "Infectious Disease Specialist",
    "AIDS": "Infectious Disease Specialist",
}

# -------------------------
# PIPELINE FUNCTION
# -------------------------

def medical_pipeline(user_input: str, location: str):

    # 1️⃣ Extract symptoms using LLM
    prompt = f"""
You are a medical assistant.

From the text below, extract only the symptoms that match medical symptom names.
Return the symptoms as a Python list.

Text:
{user_input}

Only return the list.
"""

    extracted = llm.invoke(prompt)

    try:
        symptom_list = ast.literal_eval(extracted)
    except:
        return "Could not extract symptoms properly."

    # 2️⃣ Convert symptoms into model input
    input_data = [0] * len(symptom_columns)

    for symptom in symptom_list:
        if symptom in symptom_columns:
            index = symptom_columns.get_loc(symptom)
            input_data[index] = 1

    input_df = pd.DataFrame([input_data], columns=symptom_columns)

    # 3️⃣ Predict disease
    prediction = model.predict(input_df)
    disease = prediction[0]

    # 4️⃣ Map specialist
    specialist = specialist_map.get(disease, "General Physician")

    # 5️⃣ Ask LLM for doctor recommendations
    doctor_prompt = f"""
Suggest 3 real and well-known {specialist}s in {location}.
Include hospital name.
Keep it short and clear.
"""

    doctor_response = llm.invoke(doctor_prompt)

    # 6️⃣ Return final formatted result
    return f"""
Possible condition: {disease}

Recommended Specialist: {specialist}

Top 3 {specialist}s in {location}:

{doctor_response}
"""


# -------------------------
# DIRECT TEST RUN
# -------------------------

if __name__ == "__main__":
    test_result = medical_pipeline(
        "I have cough, breathlessness, and chest pain.",
        "Delhi"
    )
    print("\nFinal Result:\n", test_result)
