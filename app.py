from flask import Flask, request, render_template, jsonify
import joblib
import numpy as np
import os

app = Flask(__name__)

# Load the model and scaler
MODEL_PATH = os.path.join('model', 'breast_cancer_model.pkl')
SCALER_PATH = os.path.join('model', 'scaler.pkl')

model = joblib.load(MODEL_PATH)
scaler = joblib.load(SCALER_PATH)

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Get data from form
        features = [
            float(request.form['radius_mean']),
            float(request.form['texture_mean']),
            float(request.form['perimeter_mean']),
            float(request.form['area_mean']),
            float(request.form['smoothness_mean'])
        ]
        
        # Reshape and scale the data
        final_features = scaler.transform([features])
        
        # Prediction
        prediction = model.predict(final_features)
        
        # Get result
        output = 'Malignant' if prediction[0] == 0 else 'Benign'
        # Note: In sklearn Breast Cancer dataset, 0 is malignant and 1 is benign
        
        return render_template('index.html', prediction_text=f'Analysis Result: {output}')
    
    except Exception as e:
        return render_template('index.html', prediction_text=f'Error: {str(e)}')

if __name__ == "__main__":
    app.run(debug=True)
