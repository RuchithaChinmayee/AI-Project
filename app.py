from flask import Flask, render_template, request, jsonify
import nltk
from nltk.tokenize import word_tokenize
import google.generativeai as genai
import os

# Download NLP data
nltk.download('punkt')

app = Flask(__name__)

# Configure Gemini API
genai.configure(api_key="YOUR_GEMINI_API_KEY")

model = genai.GenerativeModel("gemini-pro")

def analyze_symptoms(symptoms):
    tokens = word_tokenize(symptoms.lower())

    prompt = f"""
    A patient reports the following symptoms:
    {symptoms}

    1. Predict the possible disease.
    2. Recommend the doctor specialization.
    3. Give brief advice.
    """

    response = model.generate_content(prompt)
    return response.text

@app.route('/')
def home():
    return render_template("index.html")

@app.route('/analyze', methods=['POST'])
def analyze():
    symptoms = request.form['symptoms']
    result = analyze_symptoms(symptoms)
    return jsonify({"result": result})

if __name__ == "__main__":
    app.run(debug=True)
