from flask import Flask, render_template, request
import pickle
import pandas as pd

app = Flask(__name__)

# Memuat file kecerdasan buatan yang sudah kamu buat di Colab
with open('model.pkl', 'rb') as f:
    models = pickle.load(f)
with open('scaler.pkl', 'rb') as f:
    scaler = pickle.load(f)

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if request.method == 'POST':
        # Mengambil data yang diketik user di web
        data = {
            'Pregnancies': int(request.form['pregnancies']),
            'Glucose': int(request.form['glucose']),
            'BloodPressure': int(request.form['blood_pressure']),
            'SkinThickness': int(request.form['skin_thickness']),
            'Insulin': int(request.form['insulin']),
            'BMI': float(request.form['bmi']),
            'DiabetesPedigreeFunction': float(request.form['dpf']),
            'Age': int(request.form['age'])
        }
        
        df = pd.DataFrame([data])
        X_scaled = scaler.transform(df)
        
        # Menentukan model sesuai pilihan dropdown
        pilihan_model = request.form['model']
        clf = models[pilihan_model]
        
        # Melakukan tebakan/prediksi
        y = clf.predict(X_scaled)
        
        if int(y[0]) == 1:
            prediction = 'Positif Diabetes'
        else:
            prediction = 'Negatif Diabetes / Normal'
            
        return render_template('index.html', prediction=prediction)

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5001)