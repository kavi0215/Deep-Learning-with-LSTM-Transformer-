# Deep-Learning-with-LSTM-Transformer-
Developed an advanced time series forecasting model using LSTM and Transformer architectures to predict stock prices accurately. Integrated explainability techniques like SHAP to interpret model predictions and understand feature contributions.
# Advanced Time Series Forecasting with LSTM and Transformer

## 📌 Project Overview

This project focuses on **advanced time series forecasting** using deep learning models, specifically **Long Short-Term Memory (LSTM)** networks and **Transformer-based architectures**. The goal is to model temporal dependencies in sequential data and compare the predictive performance, stability, and interpretability of both approaches.

The project is implemented entirely in **PyTorch** and follows a research-oriented workflow including preprocessing, model training, evaluation, and explainability using **SHAP**.

---

## 🧠 Models Implemented

### 1. LSTM Model

LSTM networks are designed to capture long-term dependencies in sequential data using gated memory cells.

**Key characteristics:**

* Handles vanishing gradient problems
* Suitable for univariate and multivariate time series
* Learns temporal patterns through recurrence

**Architecture:**

* Input Layer → LSTM Layer(s)
* Fully Connected Dense Layer
* Mean Squared Error (MSE) loss

---

### 2. Transformer Model

The Transformer model leverages **self-attention mechanisms** instead of recurrence, enabling parallel processing and improved long-range dependency learning.

**Key characteristics:**

* Self-attention for temporal relevance
* Positional encoding for sequence order
* Better scalability for longer sequences

**Architecture:**

* Input Embedding
* Multi-Head Self-Attention
* Feed-Forward Network
* Output Regression Head

---

## 🔄 Data Processing Pipeline

1. Missing value handling
2. Feature scaling using MinMaxScaler
3. Sliding window sequence generation
4. Train–test temporal split
5. Conversion to PyTorch `DataLoader`

---

## 🧪 Training Strategy

* Optimizer: Adam
* Loss Function: Mean Squared Error (MSE)
* Epoch reduction applied to prevent overfitting
* Walk-forward (rolling) validation used for robustness

```text
Epoch 5  → Loss stabilized
Epoch 10 → Marginal improvement
Epoch 15 → Convergence observed
```

---

## 📊 Evaluation Metrics

The following metrics are used to assess model performance:

* Mean Absolute Error (MAE)
* Root Mean Squared Error (RMSE)
* Visual comparison of predictions vs actual values

---

## 🔍 Explainability with SHAP (Final Component)

To ensure interpretability, **SHAP KernelExplainer** was integrated with PyTorch models.

### Explainability Coverage

SHAP explanations were generated for **three distinct time periods**:

1. Stable market phase
2. High volatility phase
3. Recovery phase

### SHAP Outputs

* SHAP summary plot (global feature importance)
* SHAP force plots (local explanations)

**Key Insight:**

> Recent time steps consistently exhibit higher contribution to predictions, confirming the temporal relevance learned by both LSTM and Transformer models.

---

## 📁 Repository Structure

```
├── data/
│   └── dataset.csv
├── notebooks/
│   └── Untitled11.ipynb
├── models/
│   ├── lstm_model.py
│   └── transformer_model.py
├── explainability/
│   └── shap_analysis.py
├── README.md
```

---

## 🚀 How to Run

1. Install dependencies

```bash
pip install torch numpy pandas matplotlib shap scikit-learn
```

2. Run the notebook

```bash
jupyter notebook Untitled11.ipynb
```

---

## 🎯 Key Outcomes

* LSTM performs well on short-to-medium sequences
* Transformer excels at capturing long-range dependencies
* SHAP confirms temporal importance consistency
* PyTorch + SHAP integration achieved successfully

---

## 🏁 Conclusion

This project demonstrates a complete, end-to-end deep learning pipeline for time series forecasting, combining **predictive accuracy**, **model comparison**, and **explainability**. The inclusion of SHAP ensures transparency and aligns the work with modern ML interpretability standards.

---


Advanced Time Series Forecasting Project

