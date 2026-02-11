import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
from sklearn.metrics import (accuracy_score, roc_auc_score, precision_score, 
                             recall_score, f1_score, matthews_corrcoef)
from sklearn.preprocessing import label_binarize
from sklearn.model_selection import train_test_split

st.set_page_config(page_title="Model Benchmarking", layout="wide")
st.title("Machine Learning | By 2025ab05101 - Nitin Khaitan")

@st.cache_data
def get_cached_metrics(_models_dict, X_val, y_val, _sc):
    report = []
    classes = [0, 1, 2, 3]
    y_test_binarized = label_binarize(y_val, classes=classes)
    
    for name, model in _models_dict.items():
        # Scale only for distance-based models
        X_input = _sc.transform(X_val) if name in ["Logistic Regression", "K-Nearest Neighbor"] else X_val
        
        y_pred = model.predict(X_input)
        y_prob = model.predict_proba(X_input)
        
        metrics = {
            "Model": name,
            "Accuracy": accuracy_score(y_val, y_pred),
            "AUC Score": roc_auc_score(y_test_binarized, y_prob, multi_class='ovr', average='weighted'),
            "Precision": precision_score(y_val, y_pred, average='weighted'),
            "Recall": recall_score(y_val, y_pred, average='weighted'),
            "F1 Score": f1_score(y_val, y_pred, average='weighted'),
            "MCC Score": matthews_corrcoef(y_val, y_pred)
        }
        report.append(metrics)
    return pd.DataFrame(report)

@st.cache_data
def load_and_prep_data():
    try:
        df = pd.read_csv("https://raw.githubusercontent.com/amankharwal/Website-data/master/mobile_prices.csv")
        X = df.drop('price_range', axis=1)
        y = df['price_range']
        _, X_test, _, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        return X_test, y_test
    except Exception as e:
        st.error(f"Error while loading dataset: {e}")
        return None, None

X_test, y_test = load_and_prep_data()

@st.cache_resource
def load_artifacts():
    scaler = joblib.load('model/scaler.pkl')
    models = {
        "Logistic Regression": joblib.load('model/logistic_regression.pkl'),
        "Decision Tree": joblib.load('model/decision_tree.pkl'),
        "K-Nearest Neighbor": joblib.load('model/knn.pkl'),
        "Naive Bayes": joblib.load('model/naive_bayes.pkl'),
        "Random Forest": joblib.load('model/random_forest.pkl'),
        "XGBoost": joblib.load('model/xgboost.pkl')
    }
    return scaler, models

try:
    scaler, models = load_artifacts()
except Exception as e:
    st.error("Model files (.pkl) not found. Please run 'python3 model/train_models.py' first!")
    st.stop()

# Use Session State to keep results visible after the button is clicked
if 'results' not in st.session_state:
    st.session_state.results = None

if st.button('Run Model Performance Comparison'):
    if X_test is not None:
        with st.spinner('Calculating metrics...'):
            # Note the underscores in arguments: tells Streamlit not to hash the models/scaler
            st.session_state.results = get_cached_metrics(models, X_test, y_test, scaler)

if st.session_state.results is not None:
    matrics_df = st.session_state.results
    
    st.subheader("1. Evaluation Metrics")
    st.dataframe(matrics_df.style.highlight_max(axis=0, subset=matrics_df.columns[1:], color='#D4EFDF').format(precision=3))
    
    st.divider()
    
    st.subheader("2. Model Accuracy Comparison")
    
    # FIX 3: Use Streamlit's native bar chart for instant rendering if Matplotlib is slow
    # st.bar_chart(matrics_df.set_index('Model')['Accuracy']) 
    
    # Or keep Matplotlib but optimize the drawing
    fig, ax = plt.subplots(figsize=(10, 4))
    max_acc = matrics_df['Accuracy'].max()
    colors = ["#00ff40" if x == max_acc else "#0099ff" for x in matrics_df['Accuracy']]
    
    bars = ax.bar(matrics_df['Model'], matrics_df['Accuracy'], color=colors)
    ax.set_ylabel('Accuracy Score')
    ax.set_ylim(0, 1.1)
    
    for bar in bars:
        height = bar.get_height()
        ax.annotate(f'{height:.2f}',
                    xy=(bar.get_x() + bar.get_width() / 2, height),
                    xytext=(0, 3),
                    textcoords="offset points",
                    ha='center', va='bottom')
    
    st.pyplot(fig)
    st.success("Comparison Complete!")