import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report
import pickle
import os

# 1. Load the Titanic dataset
URL = "https://raw.githubusercontent.com/datasciencedojo/datasets/master/titanic.csv"
df = pd.read_csv(URL)

# 2. Data Preprocessing
df['Age'] = df['Age'].fillna(df['Age'].median())
df['Embarked'] = df['Embarked'].fillna(df['Embarked'].mode()[0])
df['Fare'] = df['Fare'].fillna(df['Fare'].median())

features = ['Pclass', 'Sex', 'Age', 'SibSp', 'Fare']
X = df[features]
y = df['Survived']

le_sex = LabelEncoder()
X = X.copy()
X['Sex'] = le_sex.fit_transform(X['Sex'])

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# 3. Implement Machine Learning Algorithm (Random Forest)
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)
model = RandomForestClassifier(n_estimators=100, random_state=42)

# 4. Train the model
model.fit(X_train, y_train)

# 5. Evaluate the model
y_pred = model.predict(X_test)
print(classification_report(y_test, y_pred))

# 6. Save the trained model and preprocessors using Pickle
# We'll save them as a dictionary for convenience in loading
model_data = {
    'model': model,
    'scaler': scaler,
    'le_sex': le_sex
}

with open('model/titanic_survival_model.pkl', 'wb') as f:
    pickle.dump(model_data, f)

print(f"Model and preprocessors saved to model/titanic_survival_model.pkl")
