import utils.net
import utils.clients
import utils.http_session
import utils.transport
import utils.session
from flask import Flask, request, jsonify, render_template, redirect, url_for
import joblib
import numpy as np
from pymongo import MongoClient

app = Flask(__name__)

# MongoDB connection using the provided connection string
mongo_uri = "mongodb+srv://arnobhasanice:NVSZUMkLUTWnfFXR@fl1.qnsxy.mongodb.net/?retryWrites=true&w=majority&appName=fl1"
client = MongoClient(mongo_uri)
db = client['diabetes_db']
collection = db['predictions']

# Load the trained model and label encoders
try:
    model = joblib.load('diabetes_model.pkl')
    label_encoders = joblib.load('label_encoders.pkl')
except Exception as e:
    print(f"Error loading model or encoders: {e}")
    model = None
    label_encoders = None

# Routes
@app.route('/')
def home():
    """Home page route"""
    return render_template('index.html')

@app.route('/about')
def about():
    """About page route"""
    return render_template('about.html')

@app.route('/contact')
def contact():
    """Contact page route"""
    return render_template('contact.html')

@app.route('/predict_page')
def predict_page():
    """Route to the prediction page"""
    return render_template('predict.html')

@app.route('/predict', methods=['POST'])
def predict():
    """Prediction route for diabetes with risk categorization"""
    if model is None or label_encoders is None:
        return render_template('predict.html', prediction_text="Error: Model or encoders not loaded.")
    try:
        # Parse input data from the form
        input_data = {
            'Age': int(request.form['Age']),  # Ensure Age is a Python int
            'Gender': request.form['Gender'],
            'Polyuria': request.form['Polyuria'],
            'Polydipsia': request.form['Polydipsia'],
            'sudden weight loss': request.form['sudden_weight_loss'],
            'weakness': request.form['weakness'],
            'Polyphagia': request.form['Polyphagia'],
            'visual blurring': request.form['visual_blurring'],
            'Itching': request.form['Itching'],
            'Irritability': request.form['Irritability'],
            'delayed healing': request.form['delayed_healing'],
            'partial paresis': request.form['partial_paresis'],
            'muscle stiffness': request.form['muscle_stiffness'],
            'Alopecia': request.form['Alopecia'],
            'Obesity': request.form['Obesity']
        }

        # Encode categorical inputs
        for key, le in label_encoders.items():
            if key in input_data and key != 'Age':  # Skip 'Age' (it's numeric)
                input_data[key] = int(le.transform([input_data[key]])[0])  # Convert to Python int

        # Prepare data for prediction
        features = np.array([list(input_data.values())])

        # Make prediction and calculate probability
        probabilities = model.predict_proba(features)
        probability_positive = float(probabilities[0][1] * 100)  # Convert to Python float

        # Categorize risk
        if probability_positive > 90:
            risk_category = "High Risk"
            color = "red"
        elif 80 <= probability_positive <= 90:
            risk_category = "Moderate Risk"
            color = "orange"
        else:
            risk_category = "Low Risk"
            color = "green"

        # Save prediction to MongoDB
        prediction_record = {
            'input_data': {k: int(v) if isinstance(v, np.integer) else v for k, v in input_data.items()},
            'probability': float(probability_positive),  # Ensure probability is a Python float
            'risk_category': risk_category
        }
        collection.insert_one(prediction_record)

        # Create the prediction text
        prediction_text = f'Risk of Developing Diabetes: <span style="color:{color};">{risk_category}</span>'

        # Feature importance ranking
        feature_importance = dict(zip(input_data.keys(), model.feature_importances_))
        sorted_features = sorted(feature_importance.items(), key=lambda x: x[1], reverse=True)

        return render_template(
            'result.html',
            prediction_text=prediction_text,
            sorted_features=sorted_features,
            back_url=url_for('home')
        )
    except Exception as e:
        return render_template('predict.html', prediction_text=f'Error: {str(e)}')

@app.route('/suggest', methods=['GET'])
def suggest():
    """Suggestion route based on feature ranking"""
    try:
        # Fetch the latest prediction from MongoDB
        latest_prediction = collection.find_one(sort=[('_id', -1)])
        if not latest_prediction:
            return render_template('suggest.html', suggestions="No predictions found.")

        # Get top 3 features contributing to the risk
        feature_importance = dict(zip(latest_prediction['input_data'].keys(), model.feature_importances_))
        sorted_features = sorted(feature_importance.items(), key=lambda x: x[1], reverse=True)[:3]

        # Generate suggestions
        suggestions = []
        for feature, _ in sorted_features:
            if feature == 'Age':
                suggestions.append("Monitor your age-related health risks regularly.")
            elif feature == 'Polyuria':
                suggestions.append("Consult a doctor if you experience frequent urination.")
            elif feature == 'Polydipsia':
                suggestions.append("Stay hydrated but consult a doctor if excessive thirst persists.")
            elif feature == 'sudden weight loss':
                suggestions.append("Seek medical advice for unexplained weight loss.")
            elif feature == 'weakness':
                suggestions.append("Ensure proper nutrition and rest to manage weakness.")
            elif feature == 'Polyphagia':
                suggestions.append("Monitor your eating habits and consult a doctor if needed.")
            elif feature == 'visual blurring':
                suggestions.append("Get your eyes checked if you experience blurred vision.")
            elif feature == 'Itching':
                suggestions.append("Use moisturizers and consult a dermatologist if itching persists.")
            elif feature == 'Irritability':
                suggestions.append("Practice stress management techniques.")
            elif feature == 'delayed healing':
                suggestions.append("Seek medical advice for slow-healing wounds.")
            elif feature == 'partial paresis':
                suggestions.append("Consult a neurologist for muscle weakness.")
            elif feature == 'muscle stiffness':
                suggestions.append("Stretch regularly and consult a doctor if stiffness persists.")
            elif feature == 'Alopecia':
                suggestions.append("Consult a dermatologist for hair loss issues.")
            elif feature == 'Obesity':
                suggestions.append("Adopt a healthy diet and exercise regularly.")

        return render_template('suggest.html', suggestions=suggestions, back_url=url_for('home'))
    except Exception as e:
        return render_template('suggest.html', suggestions=f'Error: {str(e)}')

if __name__ == '__main__':
    app.run(debug=True)