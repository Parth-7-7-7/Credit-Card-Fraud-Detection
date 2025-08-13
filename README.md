# Credit Fraud Detection

## 📌 Project Overview
This project focuses on building a **machine learning model** to detect fraudulent transactions from financial datasets. Fraudulent transactions are rare compared to legitimate ones, leading to a highly **imbalanced dataset**. The model uses **SMOTE (Synthetic Minority Oversampling Technique)** to balance the data and **ensemble learning methods** to improve detection accuracy.

The goal is to maximize **Precision, Recall, and ROC-AUC** scores to ensure the system effectively identifies fraud while minimizing false alarms.

---

## 🚀 Features
- Handles **imbalanced datasets** effectively.
- Uses **SMOTE** for oversampling minority class.
- Implements **ensemble methods** (Random Forest, XGBoost, etc.).
- Evaluates performance using **Precision, Recall, F1-score, and ROC-AUC**.
- Provides **confusion matrix visualization** for result interpretation.

---

## 🗂 Dataset
- **Source:** [Kaggle - Credit Card Fraud Detection Dataset](https://www.kaggle.com/mlg-ulb/creditcardfraud)  
- **Description:** Contains transactions made by European cardholders in September 2013.  
  - **Total transactions:** 284,807  
  - **Fraud cases:** 492 (0.172%)  
  - Features: 30 numerical features (V1-V28 are PCA components, plus Time & Amount).  

---

## 🛠 Technologies Used
- **Python 3**
- **Pandas, NumPy** – Data manipulation
- **Matplotlib, Seaborn** – Data visualization
- **Scikit-learn** – Machine learning & model evaluation
- **Imbalanced-learn (SMOTE)** – Handling class imbalance
- **XGBoost / RandomForest** – Ensemble models

---

## 📊 Model Workflow
1. **Data Preprocessing**
   - Handle missing values
   - Feature scaling (StandardScaler)
2. **Exploratory Data Analysis (EDA)**
   - Class distribution visualization
   - Correlation analysis
3. **Handling Imbalance**
   - Apply SMOTE to oversample minority class
4. **Model Training**
   - Train ensemble models (Random Forest, XGBoost)
5. **Model Evaluation**
   - Precision, Recall, F1-score
   - ROC-AUC curve
   - Confusion matrix

---

## 📈 Results
- Achieved **high Precision-Recall** balance to minimize false positives.
- ROC-AUC optimized for fraud detection performance.
- Significant improvement over baseline models without SMOTE.

---

## 📦 Installation & Usage
```bash
# Clone the repository
git clone https://github.com/yourusername/credit-fraud-detection.git

# Navigate to project directory
cd credit-fraud-detection

# Install dependencies
pip install -r requirements.txt

# Run the main script
python fraud_detection.py
