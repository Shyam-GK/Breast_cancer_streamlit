# Breast Cancer Classification App
A Machine Learning–powered web application for predicting whether a breast tumor is **Benign** or **Malignant** based on user-provided diagnostic features.  
Built using **Python**, **scikit-learn**, and **Streamlit**, and deployed across multiple platforms for reliability and easy access.

---

## Live Deployments

Try the model online using any of these deployed versions:

### 🔗 Streamlit (Primary Deployment)
➡️ https://mllogisticregression.streamlit.app/

### 🔗 HuggingFace Spaces Deployment  
➡️ https://huggingface.co/spaces/Shyam-GK/breast-cancer-streamlit

### 🔗 Render Deployment  
➡️ https://breast-cancer-classification-kf9r.onrender.com/

### 🔗 Railway Deployment  
➡️ https://breastcancerclassification-production.up.railway.app/

> **Note:** Some deployments may take 30–60 seconds to wake from sleep due to free-hosting limitations.

---

## Project Overview

Breast cancer is one of the most common cancers among women worldwide.  
Early detection significantly improves survival rates—this project provides a quick ML-based diagnostic tool to assist in preliminary screening.

This application uses the **Breast Cancer Wisconsin (Diagnostic) Dataset** and a trained classification model that predicts tumor type based on features like:

- Radius  
- Texture  
- Perimeter  
- Area  
- Compactness  
- Concavity  
- Smoothness  
- Symmetry  
- Fractal dimension  
… and more.

The web interface allows users to input feature values manually and see the prediction instantly.

---

## Machine Learning Model

- **Algorithm:** Logistic Regression (or the model used in your implementation)  
- **Dataset:** Breast Cancer Wisconsin Diagnostic Dataset  
- **Preprocessing:**  
  - Scaling / normalization  
  - Handling missing values  
  - Feature selection  
- **Accuracy:** Model typically reaches **94–97%**, depending on preprocessing and hyperparameters.

---

## Tech Stack

### **Core**
- Python  
- scikit-learn  
- pandas  
- numpy  

### **Web App**
- Streamlit  
- FastAPI / Flask (optional depending on build)  

### **Deployment**
- Streamlit Cloud  
- HuggingFace Spaces  
- Render  
- Railway  

---
