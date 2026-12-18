# 🎫 IT Support Ticket Resolution Time Prediction

## 📌 Project Overview

IT Support Ticket Resolution Time Prediction is a Machine Learning regression project that predicts the estimated time required to resolve IT support tickets.

In IT service management, resolving support tickets within an expected timeframe is important for maintaining service quality and customer satisfaction.

This project uses historical IT incident management data and regression algorithms to estimate ticket resolution time based on ticket characteristics such as priority, category, urgency, impact, and contact type.

The trained machine learning model is deployed through an interactive Streamlit web application.

## 🎯 Project Objectives

- Predict IT support ticket resolution time using Machine Learning.
- Analyze historical IT incident management data.
- Apply regression algorithms to solve a real-world business problem.
- Compare model performance using evaluation metrics.
- Build an interactive web application for real-time predictions.

## 📊 Dataset

**Dataset Name:** Incident Management Process Enriched Event Log

**Source:** UCI Machine Learning Repository

**Dataset Link:** https://archive.ics.uci.edu/dataset/498/incident+management+process+enriched+event+log

The dataset contains historical IT incident management records.

The target variable is:

`Resolution_Time_Hours`

It represents the elapsed time between ticket creation and resolution, measured in hours.

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Programming language |
| Pandas | Data manipulation |
| NumPy | Numerical operations |
| Matplotlib / Seaborn | Data visualization |
| Scikit-learn | Machine Learning |
| Random Forest Regressor | Prediction model |
| Joblib | Model serialization |
| Streamlit | Web application |

## ⚙️ Machine Learning Workflow

1. Data collection
2. Data cleaning and preprocessing
3. Exploratory Data Analysis (EDA)
4. Feature engineering
5. Train-test splitting
6. Model development
7. Model evaluation
8. Hyperparameter tuning
9. Model serialization
10. Streamlit deployment

## 🤖 Models Implemented

The project explores multiple regression approaches:

- Linear Regression
- Decision Tree Regressor
- Random Forest Regressor
- Hyperparameter-tuned Random Forest Regressor

**Final model:** Random Forest Regressor

## 📥 Input Features

The application uses the following six ticket characteristics:

| Feature | Description |
|---|---|
| Priority | Ticket priority |
| Category | Main incident category |
| Subcategory | Incident subcategory |
| Urgency | Ticket urgency |
| Impact | Business impact |
| Contact Type | Method of ticket submission |

## 🎯 Target Variable

`Resolution_Time_Hours`

The model predicts the estimated resolution time in hours.

## 📈 Model Evaluation

The regression models are evaluated using:

- **MAE (Mean Absolute Error):** Measures average absolute prediction error.
- **RMSE (Root Mean Squared Error):** Measures prediction error while penalizing larger errors.
- **R² Score:** Measures how much target variability is explained by the model.

Evaluation results are saved in `model_artifacts/model_metrics.csv`.

## 🚀 Streamlit Application

The application allows users to:

- Enter IT support ticket details.
- Select ticket characteristics.
- Generate predicted resolution time.
- View estimated resolution time in hours and days.
- Review saved model performance metrics.

## 📂 Project Structure

```text
IT_Ticket_Resolution_Prediction/
│
├── app.py
├── train_model.py
├── requirements.txt
├── README.md
│
└── model_artifacts/
    ├── ticket_resolution_model.pkl
    ├── model_features.pkl
    └── model_metrics.csv
```

## 💻 Installation and Setup

### 1. Clone the Repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

### 2. Navigate to the Project Folder

```bash
cd IT_Ticket_Resolution_Prediction
```

### 3. Create a Virtual Environment (Optional)

```bash
python -m venv .venv
```

Activate it on Windows:

```bash
.venv\Scripts\activate
```

### 4. Install Dependencies

```bash
pip install -r requirements.txt
```

### 5. Run the Application

```bash
python -m streamlit run app.py
```

The application will be available at:

`http://localhost:8501`

## 📦 Model Artifacts

The trained model and supporting files are stored in the `model_artifacts` folder.

- `ticket_resolution_model.pkl` – Trained regression pipeline.
- `model_features.pkl` – Saved training feature list.
- `model_metrics.csv` – Model evaluation results.

The model can be loaded directly without retraining.

## 🔮 Future Enhancements

- Deploy the application on Streamlit Community Cloud.
- Add persistent prediction history using a database.
- Integrate live IT ticket management systems.
- Add SLA breach prediction.
- Improve model performance through additional feature engineering.
- Build interactive analytics and reporting dashboards.

## 👩‍💻 Author

**Kiran Pampatwar**

Computer Engineering | Python | Machine Learning | Data Analytics

---

⭐ If you find this project interesting, feel free to explore the repository and share your feedback.

**Note:** Predicted resolution time is an estimate based on historical data and does not guarantee actual ticket resolution time.