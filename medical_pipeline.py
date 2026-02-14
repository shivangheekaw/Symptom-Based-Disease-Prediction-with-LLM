import pandas as pd
import joblib
import ast
from langchain_community.llms import Ollama

# Load model
model = joblib.load("disease_model.pkl")

# Load dataset columns
df = pd.read_csv("Training.csv")
symptom_columns = df.drop("prognosis", axis=1).columns

# Load LLM
llm = Ollama(model="mistral")


def extract_symptoms(user_input):
    prompt = f"""
You are a medical assistant.

From the text below, extract only the symptoms that match medical symptom names.
Return the symptoms as a Python list.

Text:
{user_input}

Only return the list.
"""
    response = llm.invoke(prompt)
    return response


def predict_disease(symptom_list):
    input_data = [0] * len(symptom_columns)

    for symptom in symptom_list:
        if symptom in symptom_columns:
            index = symptom_columns.get_loc(symptom)
            input_data[index] = 1

    input_df = pd.DataFrame([input_data], columns=symptom_columns)
    prediction = model.predict(input_df)

    return prediction[0]


if __name__ == "__main__":
    user_input = "I have high fever and headache with nausea"

    # Step 1: Extract
    extracted = extract_symptoms(user_input)

    # Convert string list to actual Python list
    symptoms_list = ast.literal_eval(extracted)

    print("Extracted:", symptoms_list)

    # Step 2: Predict
    disease = predict_disease(symptoms_list)

    print("Predicted Disease:", disease)
