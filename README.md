# 🧠 Machine Learning Projects

[![GitHub Repository](https://img.shields.io/badge/GitHub-Machine--Learning--1-blue?style=flat&logo=github)](https://github.com/jeremyjrnt/Machine-Learning-1)

This repository contains **five independent projects** illustrating essential concepts in **supervised learning, optimization, and generalization**.  
Each project combines **theory**, **implementation**, and **experiments** to help understand how machine learning models learn, optimize, and generalize.

**Repository:** [https://github.com/jeremyjrnt/Machine-Learning-1](https://github.com/jeremyjrnt/Machine-Learning-1)

---

## **Project 1 — k-Nearest Neighbors (k-NN) Classification**

### 🎯 Objective
Analyze the behavior of the **k-NN algorithm** across different parameter settings to understand **overfitting**, **underfitting**, and **sample size effects**.

### ⚙️ Methods
- Synthetic dataset generation from **three 2D Gaussian distributions**.
- Custom helper functions:
  - `generate_sample()` → generates labeled samples.
  - `scatter_plot()` → visualizes class clusters.
  - `error_rate()` → computes training and testing errors.
  - `plot_errors()` → plots performance across varying *k* values.
- Tested the impact of **k** and **training size** on classification accuracy.

### 📘 Theory
The **k-NN** algorithm classifies each point by majority vote of its *k* nearest neighbors.  
- Small *k* → low bias, high variance → overfitting.  
- Large *k* → high bias, low variance → underfitting.

### 📊 Results
- For `k = 1`: **Train Error = 0%**, **Test Error ≈ 25.7%** → clear overfitting.
- Increasing *k* generally reduces test error (though not monotonically).
- Increasing training data size lowers both errors.
- Repeated runs show similar trends, confirming model stability.

---

## **Project 2 — Gradient Descent Optimization**

### 🎯 Objective
Illustrate the working principle of the **Gradient Descent algorithm** and how parameters affect convergence when minimizing a convex quadratic function.

### ⚙️ Methods
- Function: \( f(x) = 2x^2 + x + 1 \)  
  Derivative: \( f'(x) = 4x + 1 \)
- Implemented:
  - `grad_f()`, `grad_update()`, `gradient_descent()`.
- Tested for multiple learning rates (`η`), convergence thresholds (`ε`), and initializations (`x_init`).

### 📘 Theory
**Gradient Descent** iteratively updates parameters by moving opposite to the gradient direction.  
For convex functions, convergence is guaranteed if the step size \( η \) satisfies \( 0 < η < 2/L \),  
where *L* is the gradient’s Lipschitz constant.

### 📊 Results
- True minimum: \( x^* = -0.25 \), \( f(x^*) = 0.875 \)
- Algorithm converged to \( x = -0.2500018 \), extremely close to optimum.
- Fastest convergence: **x_init = 15**, **η = 0.125**, **ε = 0.125** → 7 iterations.
- Demonstrates how gradient descent approximates optima even without closed-form solutions.

---

## **Project 3 — SVM via Stochastic Gradient Descent (SGD)**

### 🎯 Objective
Implement **Support Vector Machines** optimized using **Stochastic Gradient Descent**, and study the impact of the **regularization parameter (λ)** and **epoch count** on generalization.

### ⚙️ Methods
- Dataset: **Iris** (binary classification, 2 features).
- Implemented:
  - `svm_with_sgd()` (both *practical* and *theoretical* versions).
  - `calculate_error()` for performance tracking.
- Evaluated models for various **λ** values and **epoch** counts.
- Visualized training, validation, and test error dynamics.

### 📘 Theory
SVM optimization problem:
\[
\min_{w,b} \frac{1}{n}\sum_i \max(0, 1 - y_i(w^Tx_i + b)) + \lambda ||w||^2
\]
- λ controls trade-off between **margin width** and **training error**.
- SGD approximates full-batch gradient updates using single examples, improving efficiency.

### 📊 Results
- Best generalization with **λ = 0.05**.
- Larger λ → wider margin but higher bias.
- Theoretical SGD converges smoothly; practical SGD shows variance due to data shuffling.
- Illustrates bias–variance and regularization trade-offs in linear models.

---

## **Project 4 — SVM Kernels on Fashion-MNIST**

### 🎯 Objective
Compare different **kernelized SVMs** on the **Fashion-MNIST** dataset to analyze the impact of feature transformation on accuracy.

### ⚙️ Methods
- Dataset: 7,000 subsampled 28×28 grayscale images (10 clothing categories).
- Implemented:
  - `cross_validation_error()` with 4-fold CV.
  - `SVM_results()` for linear, polynomial (degrees 2–8), and RBF (γ = 0.001–10).
- Compared **train**, **validation**, and **test** errors via bar plots.

### 📘 Theory
Kernel functions implicitly project data into higher-dimensional spaces:
- **Linear:** \( K(x,x') = x^Tx' \)
- **Polynomial:** \( K(x,x') = (x^Tx' + 1)^d \)
- **RBF:** \( K(x,x') = e^{-\gamma||x-x'||^2} \)

Regularization and kernel parameters control model complexity and generalization.

### 📊 Results
- **Polynomial kernel (degree 2)** achieved lowest validation/test errors (~17%).
- **RBF kernels** had perfect training but poor test accuracy → overfitting.
- **Cross-validation** proved essential for model selection.

---

## **Project 5 — Decision Trees & Random Forests**

### 🎯 Objective
Compare **Decision Trees** and **Random Forests** using the **Wine Quality dataset**, studying the effects of ensemble methods on accuracy and overfitting.

### ⚙️ Methods
- Data preprocessing:
  - Binarized quality: `1` if >5 else `0`.
  - Split 60/40 into train/test sets.
- Models:
  1. Decision Tree (`max_depth=12`)
  2. Random Forest (`n_estimators=100`)
  3. Random Forest (`max_features=None`) for comparison.
- Accuracy plotted against number of estimators.

### 📘 Theory
Decision Trees overfit due to low bias and high variance.  
Random Forests mitigate overfitting via:
- **Bootstrap aggregation (bagging)**  
- **Feature subsampling** per split.

### 📊 Results
| Model | Train Accuracy | Test Accuracy | Comment |
|--------|----------------|----------------|----------|
| Decision Tree | 0.99 | 0.73 | Overfitting |
| Random Forest (100 trees) | 0.999 | 0.80 | Best generalization |
| Random Forest (no feature sampling) | ≈1.00 | ↓ | Overfitting again |

The number of estimators improves stability up to convergence.

---

## 🧩 Summary

| Concept | Algorithm | Dataset | Key Learning |
|----------|------------|----------|---------------|
| Model Complexity | k-NN | Synthetic | Overfitting vs Underfitting |
| Optimization | Gradient Descent | Quadratic Function | Convergence Dynamics |
| Regularization | SVM + SGD | Iris | Margin–Loss Trade-off |
| Kernel Methods | SVM Kernels | Fashion-MNIST | Feature Mapping Power |
| Ensemble Learning | Random Forest | Wine Quality | Variance Reduction |


---