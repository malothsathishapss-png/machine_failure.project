import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import joblib

# Load Dataset
# Make sure CSV file is in same folder

df = pd.read_csv('Machine_Failure_clean.csv')

print(df.head())
print(df.columns)

# Example feature selection
# Change column names according to your dataset

X = df[['Air temperature [K]',
        'Process temperature [K]',
        'Rotational speed [rpm]',
        'Torque [Nm]',
        'Tool wear [min]']]

# Target column
# Replace with your actual target column

y = df['Machine failure']

# Split Dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train Model
model = RandomForestClassifier(n_estimators=100)
model.fit(X_train, y_train)

# Accuracy
predictions = model.predict(X_test)
print("Accuracy:", accuracy_score(y_test, predictions))

# Save Model
joblib.dump(model, 'model.pkl')

print("Model Saved Successfully")