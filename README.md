# 🧠 Sentiment Intelligence Classifier

A sleek, premium, single-page web application that utilizes a machine learning model to perform real-time sentiment analysis on text inputs. Built with Flask, scikit-learn, and styled with a modern glassmorphic dark-theme UI.

🚀 **Live Demo:** [https://sentiment-analysis-model-creation-0c0f.onrender.com/](https://sentiment-analysis-model-creation-0c0f.onrender.com/)

---

## ✨ Features
* **Instant Analysis:** Submits text inputs and returns immediate sentiment predictions (Positive/Negative).
* **Premium Glassmorphic UI:** Designed with a gorgeous, responsive, modern dark mode interface.
* **Lightweight & Efficient:** Uses a pre-trained TF-IDF Vectorizer and Classification model for incredibly fast, low-latency predictions.
* **No Template Mess:** Bundles frontend and backend seamlessly into a single production-ready `app.py` file.

---

## 🛠️ Project Structure
```text
├── app.py              # Main Flask application (including HTML/CSS)
├── requirements.txt    # Production dependencies
├── model(1).pkl        # Trained machine learning model file
├── vector (1).pkl      # Fitted TF-IDF Vectorizer file
└── README.md           # Project documentation
