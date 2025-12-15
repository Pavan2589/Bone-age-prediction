# Bone Age Prediction from Pediatric Hand X-rays

## Overview

This project focuses on **predicting pediatric bone age** from left-hand X-ray images using machine learning and deep learning techniques. Bone age estimation is a critical clinical task used to assess skeletal maturity and diagnose growth-related disorders.

The problem is modeled primarily as a **regression task** (predicting bone age in months) with an additional **ordinal classification** analysis to study age-stage prediction behavior.

---

## Dataset

* **Source:** RSNA Pediatric Bone Age Dataset (Kaggle)
* **Size:** ~12,000 hand X-ray images
* **Labels:**

  * Bone age (in months)
  * Gender (male / female)
* **Split:**

  * Training: 70%
  * Validation: 15%
  * Test: 15%

---

## Methodology

### Preprocessing

* Images resized to **224 × 224**
* Normalized using **EfficientNet preprocessing**
* Gender encoded as a binary feature and concatenated with visual features

### Feature Extraction

* **EfficientNet-B0** pretrained on ImageNet
* Classification head removed
* Extracted **1280-dimensional visual features**
* Final feature vector size: **1281** (image features + gender)

### Regression Model

* **XGBoost Regressor** trained on extracted CNN features
* Tuned hyperparameters:

  * `n_estimators = 600`
  * `learning_rate = 0.05`
  * `max_depth = 4`
  * `subsample = 0.6`
  * `colsample_bytree = 0.6`
  * `objective = reg:squarederror`

---

## Model Comparison

A total of **7+ models** were evaluated:

| Method                     | R²        | MAE (months) |
| -------------------------- | --------- | ------------ |
| HOG + CatBoost             | 0.57      | 31           |
| HOG + XGBoost              | 0.66      | 29           |
| PCA + XGBoost              | 0.43      | 34           |
| Extra Trees                | 0.42      | 35           |
| EfficientNet + CatBoost    | 0.78      | 14.8         |
| **EfficientNet + XGBoost** | **0.814** | **13.7**     |

The hybrid **EfficientNet-B0 + XGBoost** pipeline consistently outperformed classical and alternative deep learning baselines.

---

## Results

### Regression Performance

**Test Set**

* MAE: **13.665 months**
* RMSE: **17.851 months**
* R²: **0.814**

**Validation Set**

* MAE: **14.330 months**
* RMSE: **18.796 months**
* R²: **0.799**

### Classification Metrics (Age Bins)

* Accuracy: ~0.72
* F1-score: ~0.72
* Quadratic Weighted Kappa: **~0.70**

---

## Error and Bias Analysis

### Gender-wise MAE

* Performance varies across genders and shows **bias reversal** between test and validation splits.

### Age Group-wise MAE

* **Lowest error:** Ages 8–12 years (≈ 11–12 months)
* **Highest error:** Ages 0–2 years (≈ 25 months)

This highlights the difficulty of predicting skeletal maturity in infants due to subtle and rapidly changing anatomical features.

---

## Key Insights

* CNN-based representations capture medical texture patterns far better than handcrafted features.
* Tree-based regressors effectively model non-linear developmental relationships.
* Including gender information improves predictive performance.
* Despite higher absolute error in younger age groups, the model preserves relative age ordering (stable QWK).

---

## Technologies Used

* **Deep Learning:** TensorFlow, EfficientNet-B0
* **Machine Learning:** XGBoost, scikit-learn
* **Data Processing:** NumPy, Pandas, OpenCV
* **Visualization:** Matplotlib
* **Platform:** Python

---

## References

* RSNA Pediatric Bone Age Dataset (Kaggle)
* Halabi et al., *Radiology: Artificial Intelligence*, 2019
* EfficientNet: Tan & Le, ICML 2019

---
* Write a **short “For Recruiters” section**
* Or trim this to a **minimal README** for faster review
