from flask import Flask, render_template, request
import pickle
import pandas as pd
import numpy as np

app = Flask(__name__)

print("Loading ML models...")
# We load the saved files from Phase 1
with open('model/credit_model.pkl', 'rb') as f:
    model = pickle.load(f)
    
with open('model/scaler.pkl', 'rb') as f:
    scaler = pickle.load(f)
    
with open('model/encoders.pkl', 'rb') as f:
    encoders = pickle.load(f)

# Route 1: The Home Page
@app.route('/')
def home():
    # This will load your HTML form
    return render_template('index.html')

# Route 2: The Prediction Logic
@app.route('/predict', methods=['POST'])
def predict():
    if request.method == 'POST':
        try:
            # 1. Capture all the inputs from the HTML form
            age = float(request.form['person_age'])
            income = float(request.form['person_income'])
            home_ownership = request.form['person_home_ownership']
            emp_length = float(request.form['person_emp_length'])
            loan_intent = request.form['loan_intent']
            loan_grade = request.form['loan_grade']
            loan_amnt = float(request.form['loan_amnt'])
            loan_int_rate = float(request.form['loan_int_rate'])
            loan_percent_income = float(request.form['loan_percent_income'])
            default_on_file = request.form['cb_person_default_on_file']
            cred_hist_length = float(request.form['cb_person_cred_hist_length'])

            # 2. Put them in a Pandas DataFrame (exact same column names as training!)
            input_data = pd.DataFrame([[
                age, income, home_ownership, emp_length, loan_intent, 
                loan_grade, loan_amnt, loan_int_rate, loan_percent_income, 
                default_on_file, cred_hist_length
            ]], columns=[
                'person_age', 'person_income', 'person_home_ownership', 'person_emp_length', 
                'loan_intent', 'loan_grade', 'loan_amnt', 'loan_int_rate', 
                'loan_percent_income', 'cb_person_default_on_file', 'cb_person_cred_hist_length'
            ])

            # 3. Encode the text data to numbers using our saved encoders
            categorical_columns = ['person_home_ownership', 'loan_intent', 'loan_grade', 'cb_person_default_on_file']
            for col in categorical_columns:
                # We use transform() here, not fit_transform(), because the rules are already set!
                input_data[col] = encoders[col].transform(input_data[col])

            # 4. Scale the data
            input_scaled = scaler.transform(input_data)

            # 5. Make the Prediction!
            prediction = model.predict(input_scaled)

            # 1 means High Risk / Rejected, 0 means Safe / Approved
            if prediction[0] == 1:
                result_text = "Loan Rejected (High Risk of Default)"
                color = "red"
            else:
                result_text = "Loan Approved (Safe)"
                color = "green"

            # 6. Send the result to the result.html page
            return render_template('result.html', prediction_text=result_text, color=color)

        except Exception as e:
            return f"An error occurred: {e}"

if __name__ == "__main__":
    # This starts our local server
    app.run(debug=True)