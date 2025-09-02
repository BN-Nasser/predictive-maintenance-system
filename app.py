import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, classification_report
from sklearn.preprocessing import LabelEncoder, OneHotEncoder
from sklearn.compose import ColumnTransformer
from imblearn.over_sampling import SMOTE
import joblib
import os
from data_preprocessing import preprocess_stage1, preprocess_stage2
from model_utils import train_stage1, train_stage2
from evaluation import evaluate_model

st.set_page_config(
    page_title="Predictive Maintenance System",
    page_icon="⚙️",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 10px;
        border-left: 5px solid #1f77b4;
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 2px;
    }
    .stTabs [data-baseweb="tab"] {
        height: 50px;
        padding-left: 20px;
        padding-right: 20px;
    }
</style>
""", unsafe_allow_html=True)

st.markdown("<h1 class=\"main-header\">⚙️ Advanced Predictive Maintenance System</h1>", unsafe_allow_html=True)

@st.cache_data
def load_data():
    try:
        df = pd.read_csv("predictive_maintenance.csv")
        return df
    except FileNotFoundError:
        st.error("Data file not found. Please ensure predictive_maintenance.csv exists")
        return None

@st.cache_resource
def load_models():
    models = {}
    if os.path.exists("stage1_voting_classifier.pkl"):
        models["stage1"] = joblib.load("stage1_voting_classifier.pkl")
    if os.path.exists("stage2_voting_classifier.pkl"):
        models["stage2"] = joblib.load("stage2_voting_classifier.pkl")
    return models

# Define the preprocessor globally or load it with the models
@st.cache_resource
def load_preprocessor(df):
    categorical_features = ["Type"]
    numerical_features = ["Air temperature [K]", "Process temperature [K]", "Rotational speed [rpm]", "Torque [Nm]", "Tool wear [min]"]

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", "passthrough", numerical_features),
            ("cat", OneHotEncoder(handle_unknown='ignore'), categorical_features)
        ],
        remainder='drop'
    )
    # Fit the preprocessor on the full training data to ensure consistent feature space
    X_full = df.drop(columns=["Target", "Failure Type"])
    preprocessor.fit(X_full)
    return preprocessor

def create_data_overview(df):
    st.subheader("📊 Data Overview")
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.markdown("<div class=\"metric-card\">", unsafe_allow_html=True)
        st.metric("Total Samples", len(df))
        st.markdown("</div>", unsafe_allow_html=True)
    
    with col2:
        failure_count = df["Target"].sum()
        st.markdown("<div class=\"metric-card\">", unsafe_allow_html=True)
        st.metric("Failure Cases", failure_count)
        st.markdown("</div>", unsafe_allow_html=True)
    
    with col3:
        failure_rate = (failure_count / len(df)) * 100
        st.markdown("<div class=\"metric-card\">", unsafe_allow_html=True)
        st.metric("Failure Rate", f"{failure_rate:.2f}%")
        st.markdown("</div>", unsafe_allow_html=True)
    
    with col4:
        unique_types = df["Type"].nunique()
        st.markdown("<div class=\"metric-card\">", unsafe_allow_html=True)
        st.metric("Product Types", unique_types)
        st.markdown("</div>", unsafe_allow_html=True)

def create_visualizations(df):
    st.subheader("📈 Data Visualizations")
    
    tab1, tab2, tab3, tab4 = st.tabs(["Failure Distribution", "Feature Analysis", "Correlations", "Failure Types"])
    
    with tab1:
        col1, col2 = st.columns(2)
        
        with col1:
            fig_pie = px.pie(df, names="Target", title="Distribution of Failure vs Success",
                           labels={0: "No Failure", 1: "Failure"})
            st.plotly_chart(fig_pie, use_container_width=True)
        
        with col2:
            failure_by_type = df.groupby(["Type", "Target"]).size().unstack(fill_value=0)
            fig_bar = px.bar(failure_by_type, title="Failures by Product Type")
            st.plotly_chart(fig_bar, use_container_width=True)
    
    with tab2:
        numerical_cols = ["Air temperature [K]", "Process temperature [K]", 
                         "Rotational speed [rpm]", "Torque [Nm]", "Tool wear [min]"]
        
        selected_feature = st.selectbox("Select Feature for Analysis", numerical_cols)
        
        col1, col2 = st.columns(2)
        
        with col1:
            fig_hist = px.histogram(df, x=selected_feature, color="Target", 
                                  title=f"Distribution of {selected_feature}")
            st.plotly_chart(fig_hist, use_container_width=True)
        
        with col2:
            fig_box = px.box(df, x="Target", y=selected_feature, 
                           title=f"Comparison of {selected_feature} between Failure and No Failure")
            st.plotly_chart(fig_box, use_container_width=True)
    
    with tab3:
        corr_matrix = df[numerical_cols].corr()
        fig_heatmap = px.imshow(corr_matrix, text_auto=True, aspect="auto",
                              title="Feature Correlation Matrix")
        st.plotly_chart(fig_heatmap, use_container_width=True)
    
    with tab4:
        failure_types = df[df["Target"] == 1]["Failure Type"].value_counts()
        fig_failure_types = px.bar(x=failure_types.index, y=failure_types.values,
                                 title="Distribution of Failure Types")
        st.plotly_chart(fig_failure_types, use_container_width=True)

def model_training_section(df):
    st.subheader("🤖 Model Training")
    
    if st.button("Start Model Training", type="primary"):
        with st.spinner("Training models... This may take some time"):
            progress_bar = st.progress(0)
            
            progress_bar.progress(20)
            st.info("Preparing data for Stage 1...")
            x_train, x_test, y_train, y_test, le = preprocess_stage1(df)
            
            progress_bar.progress(40)
            st.info("Training Stage 1 model (Failure Prediction)...")
            voting_clf, best_scores = train_stage1(x_train, y_train)
            
            progress_bar.progress(60)
            st.info("Preparing data for Stage 2...")
            df_failure_only = df[df["Target"] == 1]
            X2_train, X2_test, y2_train, y2_test, le2 = preprocess_stage2(df_failure_only)
            
            progress_bar.progress(80)
            st.info("Training Stage 2 model (Failure Type Classification)...")
            voting_clf2, best_scores2 = train_stage2(X2_train, y2_train)
            
            progress_bar.progress(100)
            st.success("Models trained successfully!")
            
            col1, col2 = st.columns(2)
            with col1:
                st.write("**Stage 1 Results:**")
                for model, score in best_scores.items():
                    st.write(f"- {model}: {score:.4f}")
            
            with col2:
                st.write("**Stage 2 Results:**")
                for model, score in best_scores2.items():
                    st.write(f"- {model}: {score:.4f}")

def prediction_section():
    st.subheader("🔮 Real-time Prediction")
    
    models = load_models()
    df = load_data()
    preprocessor = load_preprocessor(df)

    if not models:
        st.warning("No trained models found. Please train models first.")
        return
    
    st.write("Enter parameter values for prediction:")
    
    col1, col2 = st.columns(2)
    
    with col1:
        air_temp = st.number_input("Air Temperature (K)", min_value=290.0, max_value=310.0, value=298.0)
        process_temp = st.number_input("Process Temperature (K)", min_value=300.0, max_value=320.0, value=308.0)
        rotational_speed = st.number_input("Rotational Speed (rpm)", min_value=1000, max_value=3000, value=1500)
    
    with col2:
        torque = st.number_input("Torque (Nm)", min_value=0.0, max_value=100.0, value=40.0)
        tool_wear = st.number_input("Tool Wear (min)", min_value=0, max_value=300, value=50)
        product_type = st.selectbox("Product Type", ["L", "M", "H"])
    
    if st.button("Make Prediction", type="primary"):
        input_data = pd.DataFrame({
            "UDI": [1],
            "Product ID": ["TEST001"],
            "Type": [product_type],
            "Air temperature [K]": [air_temp],
            "Process temperature [K]": [process_temp],
            "Rotational speed [rpm]": [rotational_speed],
            "Torque [Nm]": [torque],
            "Tool wear [min]": [tool_wear],
            "Target": [0],
            "Failure Type": ["No Failure"]
        })
        
        try:
            # Use the pre-fitted preprocessor for transforming new input data
            x_processed = preprocessor.transform(input_data.drop(columns=["UDI", "Product ID", "Target", "Failure Type"]))
            
            if "stage1" in models:
                prediction = models["stage1"].predict(x_processed)[0]
                probability = models["stage1"].predict_proba(x_processed)[0]
                
                col1, col2 = st.columns(2)
                
                with col1:
                    if prediction == 1:
                        st.error("⚠️ Failure Predicted!")
                        st.write(f"Failure Probability: {probability[1]:.2%}")
                        
                        if "stage2" in models:
                            # Need to get the LabelEncoder from the trained model or re-fit it
                            # For now, using a hardcoded list for demonstration. This needs to be dynamic.
                            failure_types = ["Heat Dissipation Failure", "No Failure", "Overstrain Failure", 
                                           "Power Failure", "Random Failures", "Tool Wear Failure"]
                            failure_prediction = models["stage2"].predict(x_processed)[0]
                            failure_proba = models["stage2"].predict_proba(x_processed)[0]
                            predicted_failure_type = failure_types[failure_prediction]
                            st.write(f"Predicted Failure Type: {predicted_failure_type}")
                            st.write(f"Confidence: {failure_proba.max():.2%}")
                    else:
                        st.success("✅ No Failure Expected")
                        st.write(f"No Failure Probability: {probability[0]:.2%}")
                
                with col2:
                    fig = go.Figure(data=[
                        go.Bar(x=["No Failure", "Failure"], y=probability, 
                               marker_color=["green", "red"])
                    ])
                    fig.update_layout(title="Prediction Probabilities", yaxis_title="Probability")
                    st.plotly_chart(fig, use_container_width=True)
        
        except Exception as e:
            st.error(f"Prediction error: {str(e)}")

def model_performance_section():
    st.subheader("📊 Model Performance")
    
    models = load_models()
    df = load_data()
    
    if not models or df is None:
        st.warning("No trained models or data found. Please train models first.")
        return
    
    tab1, tab2 = st.tabs(["Stage 1", "Stage 2"])
    
    with tab1:
        if "stage1" in models:
            st.write("**Failure Prediction Model**")
            x_train, x_test, y_train, y_test, le = preprocess_stage1(df)
            
            y_pred = models["stage1"].predict(x_test)
            y_proba = models["stage1"].predict_proba(x_test)
            
            col1, col2 = st.columns(2)
            
            with col1:
                cm = confusion_matrix(y_test, y_pred)
                fig_cm = px.imshow(cm, text_auto=True, aspect="auto",
                                 title="Confusion Matrix - Stage 1")
                st.plotly_chart(fig_cm, use_container_width=True)
            
            with col2:
                from sklearn.metrics import roc_curve, auc
                fpr, tpr, _ = roc_curve(y_test, y_proba[:, 1])
                roc_auc = auc(fpr, tpr)
                
                fig_roc = go.Figure()
                fig_roc.add_trace(go.Scatter(x=fpr, y=tpr, name=f"ROC Curve (AUC = {roc_auc:.2f})"))
                fig_roc.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Random"))
                fig_roc.update_layout(title="ROC Curve - Stage 1",
                                    xaxis_title="False Positive Rate",
                                    yaxis_title="True Positive Rate")
                st.plotly_chart(fig_roc, use_container_width=True)
    
    with tab2:
        if "stage2" in models:
            st.write("**Failure Type Classification Model**")
            df_failure_only = df[df["Target"] == 1]
            X2_train, X2_test, y2_train, y2_test, le2 = preprocess_stage2(df_failure_only)
            
            y2_pred = models["stage2"].predict(X2_test)
            
            cm2 = confusion_matrix(y2_test, y2_pred)
            fig_cm2 = px.imshow(cm2, text_auto=True, aspect="auto",
                              title="Confusion Matrix - Stage 2")
            st.plotly_chart(fig_cm2, use_container_width=True)

def main():
    df = load_data()
    
    if df is None:
        return
    
    sidebar = st.sidebar
    sidebar.title("🔧 Control Panel")
    
    page = sidebar.selectbox(
        "Select Page",
        ["Overview", "Data Visualizations", "Prediction", "Model Performance"]
    )
    
    if page == "Overview":
        create_data_overview(df)
        st.subheader("📋 Data Sample")
        st.dataframe(df.head(10), use_container_width=True)
        
        st.subheader("📈 Descriptive Statistics")
        st.dataframe(df.describe(), use_container_width=True)
    
    elif page == "Data Visualizations":
        create_visualizations(df)
    
    
    elif page == "Prediction":
        prediction_section()
    
    elif page == "Model Performance":
        model_performance_section()

if __name__ == "__main__":
    main()

