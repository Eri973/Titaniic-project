from flask import Flask, render_template, request
import pickle
import pandas as pd
import os

app = Flask(__name__)

# Load the saved model and preprocessors from the single .pkl file
MODEL_PATH = os.path.join('model', 'titanic_survival_model.pkl')

try:
    with open(MODEL_PATH, 'rb') as f:
        data = pickle.load(f)
        model = data['model']
        scaler = data['scaler']
        le_sex = data['le_sex']
    print("Model artifacts loaded successfully!")
except Exception as e:
    print(f"Error loading model artifacts: {e}")

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        pclass = int(request.form.get('pclass'))
        sex = request.form.get('sex')
        age = float(request.form.get('age'))
        sibsp = int(request.form.get('sibsp'))
        fare = float(request.form.get('fare'))

        features = ['Pclass', 'Sex', 'Age', 'SibSp', 'Fare']
        input_df = pd.DataFrame([[pclass, sex, age, sibsp, fare]], columns=features)
        
        # Preprocess
        input_df['Sex'] = le_sex.transform(input_df['Sex'])
        input_scaled = scaler.transform(input_df)

        # Predict
        prediction = model.predict(input_scaled)[0]
        result = "Survived" if prediction == 1 else "Did Not Survive"
        
        return render_template('index.html', 
                               prediction_text=f'Prediction: {result}',
                               result_class='survived' if prediction == 1 else 'not-survived')
    
    except Exception as e:
        return render_template('index.html', prediction_text=f'Error: {str(e)}')

if __name__ == "__main__":
    app.run(debug=True)
