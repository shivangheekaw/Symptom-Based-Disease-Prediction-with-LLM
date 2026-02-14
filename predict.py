import pandas as pd
import joblib

# Load model
model = joblib.load("disease_model.pkl")

# Load dataset to get column names
df = pd.read_csv("Training.csv")
symptom_columns = df.drop("prognosis", axis=1).columns


def predict_disease(symptom_list):
    # Create empty input vector
    input_data = [0] * len(symptom_columns)

    # Mark symptoms present
    for symptom in symptom_list:
        if symptom in symptom_columns:
            index = symptom_columns.get_loc(symptom)
            input_data[index] = 1

    # Convert to DataFrame
    input_df = pd.DataFrame([input_data], columns=symptom_columns)

    # Predict
    prediction = model.predict(input_df)

    return prediction[0]


# Example test
if __name__ == "__main__":
    test_symptoms = ["fever", "headache"]
    result = predict_disease(test_symptoms)
    print("Predicted Disease:", result)
