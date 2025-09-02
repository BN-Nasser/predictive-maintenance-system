# Advanced Predictive Maintenance System

This project is a comprehensive predictive maintenance system built with Python. It utilizes a two-stage machine learning model to first predict machine failure and then classify the specific type of failure. The system includes an interactive web dashboard built with Streamlit for data visualization, model training, and real-time predictions.

## Features

- **Two-Stage Prediction Model**:
  1.  **Stage 1**: Predicts whether a machine will fail or not (Binary Classification).
  2.  **Stage 2**: If a failure is predicted, it classifies the type of failure (e.g., Power Failure, Tool Wear Failure).
- **Ensemble Learning**: Uses a soft `VotingClassifier` combining `DecisionTreeClassifier`, `RandomForestClassifier`, and `XGBClassifier` for robust performance.
- **Data Balancing**: Employs the SMOTE (Synthetic Minority Over-sampling Technique) to handle the imbalanced nature of failure data.
- **Interactive Dashboard**: A user-friendly UI built with `Streamlit` to:
    - Visualize the dataset and feature distributions.
    - Input machine parameters for real-time failure prediction.
    - View model performance metrics and confusion matrices.
- **Modular Code**: The project is structured into separate modules for data preprocessing, model training, and evaluation.

## Tech Stack

- **Backend**: Python, Pandas, Scikit-learn, XGBoost, Imbalanced-learn
- **Frontend (Dashboard)**: Streamlit
- **Data Visualization**: Plotly, Matplotlib, Seaborn
- **Model Persistence**: Joblib

## Project Structure

```
.
├── predictive_maintenance.csv
├── app.py
├── data_preprocessing.py
├── model_utils.py
├── evaluation.py
├── requirements.txt
├── .gitignore
└── README.md
```

## How to Run the Project Locally

1.  **Clone the repository:**
    ```bash
    git clone https://github.com/your-username/your-repository-name.git
    cd your-repository-name
    ```

2.  **Create and activate a virtual environment (recommended ):**
    ```bash
    # For Windows
    python -m venv venv
    venv\Scripts\activate

    # For macOS/Linux
    python3 -m venv venv
    source venv/bin/activate
    ```

3.  **Install the required dependencies:**
    ```bash
    pip install -r requirements.txt
    ```

4.  **Run the Streamlit application:**
    ```bash
    streamlit run app.py
    ```

5.  Open your web browser and navigate to `http://localhost:8501`.

## Screenshots

*(Optional but highly recommended: Add screenshots of your Streamlit dashboard here )*

![Dashboard Overview](link-to-your-screenshot.png)
![Real-time Prediction](link-to-your-screenshot.png)

## Dataset

The project uses the "AI4I 2020 Predictive Maintenance Dataset". You can find the `predictive_maintenance.csv` file in the root directory.

---
*This project was developed by [Your Name].*
