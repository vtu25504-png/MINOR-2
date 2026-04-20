import pandas as pd
import pickle
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.neural_network import MLPClassifier

# Load dataset
df = pd.read_csv("crop_data.csv")

# Input features and target
X = df[["N", "P", "K"]]
y = df["crop"]

# Convert crop names into numbers
le = LabelEncoder()
y_encoded = le.fit_transform(y)

# Scale input values
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Create improved Feedforward Neural Network model
model = MLPClassifier(
    hidden_layer_sizes=(100, 50),
    activation="relu",
    solver="adam",
    max_iter=2000,
    random_state=42
)

# Train model
model.fit(X_scaled, y_encoded)

# Save trained model and preprocessing files
pickle.dump(model, open("model.pkl", "wb"))
pickle.dump(scaler, open("scaler.pkl", "wb"))
pickle.dump(le, open("label_encoder.pkl", "wb"))

print("Model trained successfully!")