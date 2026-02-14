from langchain_community.llms import Ollama

llm = Ollama(model="mistral")

def extract_symptoms(user_input):
    prompt = f"""
You are a medical assistant.

From the text below, extract only the symptoms that match medical symptom names.

Return the symptoms as a Python list.

Text:
{user_input}

Only return the list. No explanation.
"""

    response = llm.invoke(prompt)
    return response


if __name__ == "__main__":
    text = "I have high fever and headache with nausea"
    symptoms = extract_symptoms(text)
    print("Extracted Symptoms:", symptoms)
