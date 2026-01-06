#  Wildfire Prediction using Machine Learning

##  Project Overview
This project focuses on **predicting wildfire occurrence and fire intensity (FRP)** using satellite-derived features and machine learning models.  
Two modeling approaches are used:

- **Regression** → Predict Fire Radiative Power (FRP)
- **Classification** → Predict wildfire occurrence (Fire vs No Fire)

The project demonstrates a complete **end-to-end ML pipeline** including preprocessing, feature engineering, model comparison, and evaluation.

---

##  Objectives
- Predict **fire intensity (FRP)** using regression models
- Predict **wildfire occurrence** using classification models
- Compare multiple ML models and justify final model selection
- Build a clean, reproducible, and scalable ML workflow

---

##  Models Used

### 🔹 Regression Models (FRP Prediction)
| Model | MAE | RMSE | R² |
|------|-----|------|----|
| CatBoost Regressor | 61.89 | 153.77 | 0.498 |
| Linear Regression | 81.64 | 210.89 | 0.056 |
| XGBoost Regressor | **57.65** | **144.33** | **0.558** |

✔ **CatBoost Regressor** was selected due to its stability, robustness to feature interactions, and strong performance without extensive tuning.

---

### 🔹 Classification Models (Fire Detection)
| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
|------|----------|-----------|--------|----------|---------|
| Logistic Regression | 0.911 | 0.55 | 0.099 | 0.168 | 0.859 |
| Random Forest | 0.943 | **0.860** | 0.441 | 0.583 | **0.922** |
| XGBoost Classifier | **0.943** | 0.789 | **0.505** | **0.615** | 0.909 |

✔ **XGBoost Classifier** was chosen for its **better recall and F1-score**, which are critical for wildfire detection tasks.

---

##  Features Used
- **Brightness** – Proxy for fire intensity
- **Scan & Track** – Satellite spatial resolution indicators
- **Latitude & Longitude** – Geographic location
- **Date (Temporal Features)** – Seasonality and fire patterns
- **Confidence** – Reliability of fire detection

- ##  Challenges Faced
- **Class imbalance** in wildfire occurrence data, making fire detection more difficult than no-fire prediction  
- **High feature correlation**, which reduced the effectiveness of linear models  
- **Temporal dependency** in wildfire patterns, requiring careful handling of date-related features  
- **Recall vs Precision trade-off** in classification, where reducing false alarms increased missed fire events  

---

##  Future Enhancements
- Integrate **weather variables** such as temperature, wind speed, and humidity  
- Apply **spatio-temporal deep learning models** (e.g., CNN-LSTM) for improved forecasting  
- Extend predictions beyond California to enable **multi-region wildfire modeling**  
- Deploy the model using **Streamlit or Flask** for real-time inference  

---

##  Applicability
- Currently trained on **California wildfire data**  
- The modeling framework is **region-agnostic** and can be adapted to other geographic locations with relevant data  

---

##  Tech Stack
- Python  
- Pandas, NumPy  
- Scikit-learn  
- XGBoost, CatBoost  
- Matplotlib, Seaborn  

---

## Author
**Saket Shah**  
Postgraduate Student – Artificial Intelligence & Data Analytics  


