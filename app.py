from flask import Flask, render_template, request
import pandas as pd
import joblib
import sklearn
import numpy as np

app = Flask(__name__)

# Chargement du modèle
try:
    artefacts = joblib.load('car_price_predictor_v2.pkl')
    model = artefacts['model']
    encoders = artefacts['encoders']
    print("Modèle chargé avec succès")
except Exception as e:
    print(f"Erreur lors du chargement du modèle: {str(e)}")
    model = None
    encoders = None

CATEGORIES = {
    'Fuel_Type': ['Diesel', 'Petrol', 'CNG'],
    'Selling_type': ['Dealer', 'Individual'],
    'Transmission': ['Manual', 'Automatic']
}

YEARS = list(range(2000, 2024))

@app.route('/', methods=['GET', 'POST'])
def home():
    prediction = None
    car_info = None
    
    if request.method == 'POST' and model is not None:
        try:
            car_data = {
                'Year': int(request.form['year']),
                'Present_Price': float(request.form['present_price']),
                'Driven_kms': int(request.form['kms']),
                'Fuel_Type': request.form['fuel_type'],
                'Selling_type': request.form['seller_type'],
                'Transmission': request.form['transmission'],
                'Owner': int(request.form['owner'])
            }
            
            car_info = {
                'name': request.form.get('car_name', ''),
                'year': car_data['Year'],
                'present_price': car_data['Present_Price'],
                'kms': car_data['Driven_kms'],
                'fuel': car_data['Fuel_Type'],
                'seller': car_data['Selling_type'],
                'transmission': car_data['Transmission'],
                'owner': car_data['Owner']
            }
            
            # Préparation des données
            input_df = pd.DataFrame([car_data])
            
            # Encodage
            for col in ['Fuel_Type', 'Selling_type', 'Transmission']:
                if col in encoders:
                    le = encoders[col]
                    input_df[col] = le.transform(input_df[col])
            
            # Réorganisation des colonnes pour correspondre à l'entraînement
            input_df = input_df[['Year', 'Present_Price', 'Driven_kms', 'Fuel_Type', 
                                'Selling_type', 'Transmission', 'Owner']]
            
            # Prédiction
            predicted_value = model.predict(input_df)[0]
            prediction = round(predicted_value, 2)
            
        except Exception as e:
            print(f"Erreur de prédiction: {str(e)}")
            prediction = f"Erreur: {str(e)}"
    
    return render_template('index.html',
                         prediction=prediction,
                         car_info=car_info,
                         fuel_types=CATEGORIES['Fuel_Type'],
                         seller_types=CATEGORIES['Selling_type'],
                         transmissions=CATEGORIES['Transmission'],
                         years=YEARS)

if __name__ == '__main__':
    app.run(debug=True)