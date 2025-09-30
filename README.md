# Machine Learning Techniques for Predicting Heart Disease

This project applies machine learning techniques to the UCI Heart Disease dataset to build predictive models that can help assess heart disease risk.

## Dataset
- [UCI Machine Learning Repository – Heart Disease](https://archive.ics.uci.edu/dataset/45/heart+disease)
- **CSV Available at:** https://www.kaggle.com/datasets/nishantbansal01/uci-cleveland-heart-dataset
- 303 patient records with 13 features (mix of numeric and categorical) and 1 binary target (presence of heart disease).
- Features include: age, sex, chest pain type, blood pressure, cholesterol, maximum heart rate, exercise-induced angina, and more.

## Methodology

1. **Preprocessing**
- One-hot encoding of categorical variables
- Standardization (z-score normalization)
- Dimensionality reduction with PCA (26 features after One-hot encoding → 17 PCs used for modeling)

2. **Models Trained**
- Logistic Regression
- K-Nearest Neighbors (KNN)
- Random Forest

3. **Evaluation**
- 4-fold cross-validation
- Metrics: Accuracy, Precision, Recall, F1-score, ROC-AUC
- confusion matrices logged

## Results (mean across folds)

| Classifier                   | Validation Accuracy | Precision | Recall | F1 Score | ROC AUC |
|-------------------------------|---------------------|-----------|--------|----------|---------|
| Logistic Regression           | 0.8400              | 0.8404    | 0.8706 | 0.8550   | 0.9075  |
| KNN                           | 0.8033              | 0.8413    | 0.8461 | 0.8427   | 0.7756  |
| Random Forest with trees = 10 | 0.8133              | 0.8418    | 0.8100 | 0.8246   | 0.7398  |
| Random Forest with trees = 50 | 0.8300              | 0.8323    | 0.8644 | 0.8466   | 0.7356  |

**KNN and Random Forest** showed strengths such as strong recall and competitive F1 scores. However, they were limited by lower ROC AUC values and higher variability across folds.

**Logistic Regression** emerged as the best-performing classifier, achieving the highest mean ROC AUC of 90.75%, indicating superior discriminative ability. It also maintained a strong balance between precision and recall with consistent performance across all folds.

## Repo Structure
- `Machine-Learning-Techniques-for-Predicting-Heart-Health.ipynb` - main notebook
- `Project-Report.pdf` - full report with methods, metrics, and references
- `heart.csv` - dataset
- `README.md`
- `requirements.txt`

## Quickstart
```bash
# Clone
git clone https://github.com/<your-username>/<your-repo>.git
cd <your-repo>

# Install deps
pip install -r requirements.txt

# Run the notebook
jupyter lab  # or: jupyter notebook
```
