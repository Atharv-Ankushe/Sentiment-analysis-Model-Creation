import os
import pickle
import numpy as np
from flask import Flask, request, render_template_string

app = Flask(__name__)

# Exact file names based on your new uploads
MODEL_PATH = "model(1).pkl"
VECTOR_PATH = "vector (1).pkl"

model = None
vectorizer = None

# Gracefully attempt to load the scikit-learn model and TF-IDF Vectorizer
if os.path.exists(MODEL_PATH) and os.path.exists(VECTOR_PATH):
    try:
        with open(MODEL_PATH, 'rb') as f:
            model = pickle.load(f)
        with open(VECTOR_PATH, 'rb') as f:
            vectorizer = pickle.load(f)
        print("Successfully loaded model and vectorizer.")
    except Exception as e:
        print(f"Error loading pickle files: {e}")
else:
    print(f"Warning: Make sure '{MODEL_PATH}' and '{VECTOR_PATH}' are in the same folder as this script.")

# Premium Dark Glassmorphism HTML UI
HTML_TEMPLATE = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>AI Sentiment Intelligence</title>
    <style>
        * {
            box-sizing: border-box;
            margin: 0;
            padding: 0;
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
        }
        body {
            background: radial-gradient(circle at 50% 50%, #1a1f36 0%, #0d1117 100%);
            color: #f0f6fc;
            min-height: 100vh;
            display: flex;
            justify-content: center;
            align-items: center;
            padding: 20px;
        }
        .app-card {
            background: rgba(22, 27, 34, 0.8);
            backdrop-filter: blur(12px);
            -webkit-backdrop-filter: blur(12px);
            border: 1px solid rgba(240, 246, 252, 0.1);
            padding: 40px;
            border-radius: 16px;
            width: 100%;
            max-width: 650px;
            box-shadow: 0 20px 40px rgba(0, 0, 0, 0.5);
        }
        h1 {
            font-size: 28px;
            font-weight: 700;
            margin-bottom: 8px;
            background: linear-gradient(45deg, #58a6ff, #bc8cff);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            text-align: center;
        }
        .subtitle {
            color: #8b949e;
            font-size: 14px;
            margin-bottom: 30px;
            text-align: center;
        }
        textarea {
            width: 100%;
            height: 140px;
            background-color: #0d1117;
            color: #c9d1d9;
            padding: 16px;
            border: 1px solid #30363d;
            border-radius: 10px;
            resize: none;
            font-size: 16px;
            outline: none;
            transition: all 0.3s ease;
            margin-bottom: 24px;
            line-height: 1.5;
        }
        textarea:focus {
            border-color: #58a6ff;
            box-shadow: 0 0 0 3px rgba(88, 166, 255, 0.15);
        }
        button {
            background: linear-gradient(90deg, #1f6feb 0%, #238636 100%);
            color: #ffffff;
            border: none;
            padding: 16px;
            font-size: 16px;
            font-weight: 600;
            border-radius: 10px;
            cursor: pointer;
            width: 100%;
            transition: opacity 0.2s ease, transform 0.1s ease;
        }
        button:hover {
            opacity: 0.95;
        }
        button:active {
            transform: scale(0.99);
        }
        .result-container {
            margin-top: 28px;
            padding: 20px;
            border-radius: 10px;
            font-size: 18px;
            font-weight: 600;
            text-align: center;
            animation: fadeIn 0.4s ease-in-out;
        }
        .positive {
            background-color: rgba(46, 160, 67, 0.15);
            color: #56d364;
            border: 1px solid rgba(46, 160, 67, 0.4);
        }
        .negative {
            background-color: rgba(248, 81, 73, 0.15);
            color: #ff7b72;
            border: 1px solid rgba(248, 81, 73, 0.4);
        }
        .alert {
            background-color: rgba(210, 153, 34, 0.15);
            color: #e3b341;
            border: 1px solid rgba(210, 153, 34, 0.4);
        }
        @keyframes fadeIn {
            from { opacity: 0; transform: translateY(10px); }
            to { opacity: 1; transform: translateY(0); }
        }
    </style>
</head>
<body>

<div class="app-card">
    <h1>Sentiment Intelligence Classifier</h1>
    <p class="subtitle">Enter text below to evaluate real-time linguistic sentiment prediction.</p>
    
    <form method="POST" action="/">
        <textarea name="text_input" placeholder="Type or paste text context here..." required>{{ user_text }}</textarea>
        <button type="submit">Execute Analysis</button>
    </form>

    {% if prediction %}
        {% if prediction == 'positive' %}
            <div class="result-container positive">
                🟢 Prediction: Positive Tone Identified
            </div>
        {% elif prediction == 'negative' %}
            <div class="result-container negative">
                🔴 Prediction: Negative Tone Identified
            </div>
        {% else %}
            <div class="result-container alert">
                ⚠️ {{ prediction }}
            </div>
        {% endif %}
    {% endif %}
</div>

</body>
</html>
"""

@app.route('/', methods=['GET', 'POST'])
def index():
    prediction = None
    user_text = ""
    
    if request.method == 'POST':
        user_text = request.form.get('text_input', '')
        
        if not model or not vectorizer:
            prediction = "System Setup Error: Binary models not loaded correctly."
        elif not user_text.strip():
            prediction = "System Alert: Text field cannot be processed blank."
        else:
            try:
                # Transform using TfidfVectorizer input
                features = vectorizer.transform([user_text])
                # Generate prediction from Logistic Regression model
                raw_pred = model.predict(features)[0]
                prediction = str(raw_pred).lower().strip()
            except Exception as e:
                prediction = f"Execution Failure: {str(e)}"
                
    return render_template_string(HTML_TEMPLATE, prediction=prediction, user_text=user_text)

if __name__ == '__main__':
    app.run(debug=True, port=5000)
