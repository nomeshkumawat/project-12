from flask import Flask, render_template, request
import numpy as np
import joblib
import os

app = Flask(__name__)

# ==========================================
# 1. CROP MODEL & PROCESSORS LOAD KARNA
# ==========================================
# Dhyan dein: Yahan apne best crop model ka exact naam rakhein
CROP_MODEL_NAME = 'random_forest_model.pkl' 

try:
    crop_model = joblib.load(os.path.join('models', CROP_MODEL_NAME))
    crop_scaler = joblib.load(os.path.join('models', 'scaler.pkl'))
    crop_encoder = joblib.load(os.path.join('models', 'label_encoder.pkl'))
    print("✅ Crop Models Loaded Successfully.")
except Exception as e:
    print(f"❌ Crop Model Error: {e}")

# ==========================================
# 2. FERTILIZER MODEL & PROCESSORS LOAD KARNA
# ==========================================
try:
    fert_model = joblib.load(os.path.join('models', 'fertilizer_rf_model.pkl'))
    fert_scaler = joblib.load(os.path.join('models', 'fert_scaler.pkl'))
    fert_soil_encoder = joblib.load(os.path.join('models', 'fert_soil_encoder.pkl'))
    fert_crop_encoder = joblib.load(os.path.join('models', 'fert_crop_encoder.pkl'))
    fert_target_encoder = joblib.load(os.path.join('models', 'fert_target_encoder.pkl'))
    print("✅ Fertilizer Models Loaded Successfully.")
except Exception as e:
    print(f"❌ Fertilizer Model Error: {e}")

# ==========================================
# 3. ROUTES (Pages and Navigation)
# ==========================================

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/crop_recommend')
def crop_recommend():
    return render_template('crop.html')

@app.route('/fertilizer_recommend')
def fertilizer_recommend():
    return render_template('fertilizer.html')

# ==========================================
# 4. PREDICTION LOGIC (CROP)
# ==========================================
@app.route('/predict_crop', methods=['POST'])
def predict_crop():
    if request.method == 'POST':
        try:
            # HTML Form se data fetch karna
            N = float(request.form['N'])
            P = float(request.form['P'])
            K = float(request.form['K'])
            temperature = float(request.form['temperature'])
            humidity = float(request.form['humidity'])
            ph = float(request.form['ph'])
            rainfall = float(request.form['rainfall'])

            # Data ko array me convert karke scale karna
            features = np.array([N, P, K, temperature, humidity, ph, rainfall]).reshape(1, -1)
            scaled_features = crop_scaler.transform(features)
            
            # Predict karna aur wapas naam me badalna
            pred = crop_model.predict(scaled_features)
            crop_name = crop_encoder.inverse_transform(pred)[0]

            # Result ko naye result.html par bhejna
            final_result = f"The best crop to cultivate is {crop_name.capitalize()} 🌾"
            return render_template('result.html', prediction_text=final_result)
            
        except Exception as e:
            return render_template('result.html', prediction_text=f"Error occurred during prediction: {e}")

# ==========================================
# 5. PREDICTION LOGIC (FERTILIZER)
# ==========================================
@app.route('/predict_fertilizer', methods=['POST'])
def predict_fertilizer():
    if request.method == 'POST':
        try:
            # HTML form se numerical data fetch karna
            Temp = float(request.form['Temperature'])
            Moist = float(request.form['Moisture'])
            Rain = float(request.form['Rainfall'])
            pH = float(request.form['PH'])
            N = float(request.form['Nitrogen'])
            P = float(request.form['Phosphorous'])
            K = float(request.form['Potassium'])
            Carbon = float(request.form['Carbon'])
            
            # Form se categorical (text) data fetch karna
            Soil_Text = request.form['Soil']
            Crop_Text = request.form['Crop']

            # Text ko wahi numbers me encode karna jo training me use hue the
            Soil_Encoded = fert_soil_encoder.transform([Soil_Text])[0]
            Crop_Encoded = fert_crop_encoder.transform([Crop_Text])[0]

            # Sequence exactly dataset wali honi chahiye: 
            # Temp, Moist, Rain, pH, N, P, K, Carbon, Soil, Crop
            features = np.array([Temp, Moist, Rain, pH, N, P, K, Carbon, Soil_Encoded, Crop_Encoded]).reshape(1, -1)
            
            # Scale and Predict
            scaled_features = fert_scaler.transform(features)
            pred = fert_model.predict(scaled_features)
            
            # Number ko wapas Fertilizer ke actual naam me convert karna
            fert_name = fert_target_encoder.inverse_transform(pred)[0]

            # Result ko naye result.html par bhejna
            final_result = f"The recommended fertilizer is {fert_name} 🧪"
            return render_template('result.html', prediction_text=final_result)
            
        except Exception as e:
            return render_template('result.html', prediction_text=f"Error occurred during prediction: {e}")

# App run karna
if __name__ == '__main__':
    app.run(debug=True)