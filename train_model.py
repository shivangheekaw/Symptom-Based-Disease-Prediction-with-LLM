import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import joblib

# 1️⃣ Load dataset
df = pd.read_csv(r"C:\Users\Admin\Desktop\ML\Day_One\Training.csv")

# 2️⃣ Separate features and target
X = df.drop("prognosis", axis=1)
y = df["prognosis"]

# 3️⃣ Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 4️⃣ Train model
model = RandomForestClassifier()
model.fit(X_train, y_train)

# 5️⃣ Evaluate
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)

print("Model Accuracy:", accuracy)

# 6️⃣ Save model
joblib.dump(model, "disease_model.pkl")
print("Model saved successfully!")
