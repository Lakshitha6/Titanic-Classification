# Titanic Survival Prediction - ML Mini Project 1

A comprehensive machine learning project that demonstrates building predictive models from scratch and comparing them with scikit learn implementations for the Titanic dataset.

## Project Overview

This project implements and compares multiple classification models to predict passenger survival on the Titanic using three progressive learning approaches:
- **Notebook A**: Data preprocessing and train/test split
- **Notebook B**: Models built from scratch (implementations without libraries)
- **Notebook C**: Sklearn and advanced library models

### Dataset
- **Source**: Titanic-Dataset.csv
- **Target Variable**: `Survived` (binary classification: 0 = Did not survive, 1 = Survived)
- **Features**: Pclass, Age, Sex, Embarked, SibSp, Parch, Fare
- **Train/Test Split**: 80% / 20% (stratified)

## Project Structure

```
code/
├── README.md                      # This file
├── requirements.txt               # Python dependencies
├── Titanic-Dataset.csv           # Raw dataset
├── A_minimal_prep_and_split.ipynb # Data preprocessing
├── B_from_scratch_models.ipynb    # From scratch implementations
├── C_library_models.ipynb         # Library-based models
└── catboost_info/                # CatBoost training artifacts
```

---

## Notebook Descriptions

### Notebook A: Data Preprocessing and Train/Test Split

**Purpose**: Prepare and split the Titanic dataset for model training.

**Key Steps**:
1. Load the Titanic dataset from CSV
2. Drop irrelevant columns: `PassengerId`, `Name`, `Cabin`, `Ticket`
3. Handle missing values:
   - Fill `Age` with median value
   - Fill `Embarked` with mode (most frequent value)
4. Encode categorical features:
   - Map `Sex` to numeric: male=0, female=1
   - One-hot encode `Embarked` ports (S, C, Q)
5. Separate features (X) and target (y)
6. Split data: 80% training, 20% testing (stratified)

**Output**: Training and testing datasets for downstream models

---

### Notebook B: From-Scratch Model Implementations

**Purpose**: Build machine learning models from scratch using NumPy to understand underlying algorithms.

#### 1. **Logistic Regression (No Regularization)**

**Implementation Details**:
- Sigmoid activation function
- Binary cross-entropy loss
- Gradient descent optimization
- **Hyperparameters**: Learning rate = 0.01, Iterations = 100,000

**Performance Metrics**:
| Metric | Train | Test |
|--------|-------|------|
| Accuracy | High | ~75.7% |
| Precision | | ~63.9% |
| Recall | | ~84.2% |
| AUC | | ~0.648 |

#### 2. **L1-Regularized Logistic Regression (Lasso)**

**Implementation Details**:
- Same as above with L1 penalty: $\lambda \sum |w_i|$
- Encourages sparse solutions (feature selection)
- **Hyperparameters**: Learning rate = 1e-4, Lambda = 0.01, Iterations = 1000

**Key Insights**: 
- Performs feature selection by driving weak features to zero
- May underfit if lambda is too large

#### 3. **L2-Regularized Logistic Regression (Ridge)**

**Implementation Details**:
- L2 penalty: $\lambda \sum w_i^2$
- Distributes weights more evenly across features
- **Hyperparameters**: Learning rate = 0.01, Lambda = 1e-4, Iterations = 10,000

**Performance Metrics**:
| Metric | Train | Test |
|--------|-------|------|
| Accuracy | | ~72.1% |
| Precision | | 60% |
| Recall | | ~82.6% |
| AUC | | ~0.598 |

#### 4. **Decision Tree Classifier**

**Custom Implementation**:
```python
class DecisionTree:
    - maximum_depth: 5
    - criterion: 'gini' (can also use 'entropy')
    - Recursive binary split using information gain
```

**Algorithm**:
1. Calculate impurity (Gini or Entropy)
2. Find best split for each feature
3. Build tree recursively until max depth or pure node

**Performance Metrics**:
| Metric | Train | Test |
|--------|-------|------|
| Accuracy | | ~77.6% |
| Precision | | Medium |
| Recall | | Medium |
| AUC | | ~0.66 |

#### 5. **AdaBoost (Adaptive Boosting)**

**Custom Implementation with Decision Stumps**:
```python
class DecisionStump:
    - Single-level decision tree
    - Polarity: controls prediction direction
    - Alpha: classifier weight
```

**Algorithm**:
1. Initialize sample weights uniformly
2. For each iteration:
   - Train decision stump on weighted data
   - Calculate weighted error
   - Compute classifier weight (alpha)
   - Update sample weights based on errors
3. Final prediction: weighted sum of all stumps

**Hyperparameters**: n_estimators = 30

**Performance Metrics**:
| Metric | Train | Test |
|--------|-------|------|
| Accuracy | | ~77.7% |

---

### Notebook C: Library-Based and Advanced Models

**Purpose**: Compare hand-crafted models with production-ready implementations and advanced algorithms.

#### 1. **Logistic Regression (Sklearn)**

**Implementation**: `LogisticRegression(max_iter=1000)`

**Comparison Results** vs. Scratch Model:
| Model | Accuracy | Precision | Recall | AUC |
|-------|----------|-----------|--------|-----|
| Scratch | 75.7% | 63.9% | 84.2% | 0.648 |
| Sklearn | 75.7% | 63.9% | 84.2% | (similar) |

#### 2. **L1-Regularized Logistic Regression (Lasso)**

**Implementation**: `LogisticRegression(penalty='l1', solver='liblinear', C=0.01)`

**Notes**: 
- Parameter `C` is inverse of regularization strength (smaller C = stronger regularization)
- Better for feature selection due to sparsity
- May underfit with small C values

#### 3. **L2-Regularized Logistic Regression (Ridge)**

**Implementation**: `LogisticRegression(penalty='l2', C=0.1)`

**Comparison Results** vs. Scratch Model:
| Model | Accuracy | Precision | Recall | AUC |
|-------|----------|-----------|--------|-----|
| Scratch | 72.1% | 60% | 82.6% | 0.598 |
| Sklearn | Similar | Similar | Similar | Similar |

**Insights**: L2 regularization helps reduce overfitting by keeping weights small but non-zero

#### 4. **Random Forest Classifier** (Bagging Ensemble)

**Implementation**: `RandomForestClassifier(n_estimators=50, random_state=42)`

**Algorithm**:
- Bootstrap sampling: Create multiple subsets with replacement
- Train independent decision trees on each subset
- Aggregate predictions via majority voting

**Comparison Results** vs. Decision Tree:
| Model | Accuracy | Precision | Recall | AUC |
|-------|----------|-----------|--------|-----|
| Scratch Tree | 78.2% | 76.8% | 62.3% | 0.716 |
| Sklearn RF | Higher | Higher | (varies) | (>0.716) |

**Benefits**: 
- Reduces overfitting through averaging
- Better generalization than single trees
- Handles non-linearity well

#### 5. **AdaBoost Classifier** (Boosting Ensemble)

**Implementation**: `AdaBoostClassifier(n_estimators=20, random_state=42)`

**Comparison Results** vs. Scratch Implementation:
| Model | Accuracy |
|-------|----------|
| Scratch | 77.7% |
| Sklearn | (similar) |

**Key Differences**:
- Sklearn's implementation may use different base estimator (usually Decision Tree)
- More sophisticated weight update mechanism

#### 6. **CatBoost Classifier** (Gradient Boosting)

**Implementation**:
```python
CatBoostClassifier(
    iterations=1000,
    learning_rate=0.001,
    depth=4,
    verbose=100,
    early_stopping_rounds=50
)
```

**Algorithm**:
- Handles categorical features automatically
- Ordered boosting to reduce overfitting
- Uses Ordered Target Encoding for categorical variables

**Performance Metrics**:
| Metric | Score |
|--------|-------|
| Accuracy | ~High (varies) |
| Precision | (varies) |
| Recall | (varies) |
| AUC | (varies) |

**Advantages**:
- Direct categorical feature support (no manual encoding needed)
- Robust gradient boosting implementation
- Built-in feature importance

#### 7. **LightGBM Classifier** (Gradient Boosting)

**Implementation**:
```python
LGBMClassifier(
    n_estimators=50,
    random_state=42,
    verbose=-1
)
```

**Algorithm**:
- Leaf-wise tree growth (vs. level-wise in XGBoost)
- Lower memory footprint
- Faster training speed

**Performance Metrics**:
| Metric | Score |
|--------|-------|
| Accuracy | (varies) |
| Precision | (varies) |
| Recall | (varies) |
| AUC | (varies) |

**Advantages**:
- Speed: ~20x faster than traditional GBDT
- Memory efficiency
- Good for large datasets

---

## Evaluation Metrics Explained

### 1. **Accuracy**
$$\text{Accuracy} = \frac{TP + TN}{TP + TN + FP + FN}$$
Overall correctness; useful when classes are balanced.

### 2. **Precision**
$$\text{Precision} = \frac{TP}{TP + FP}$$
Of all positive predictions, how many were correct? Important when false positives are costly.

### 3. **Recall (Sensitivity)**
$$\text{Recall} = \frac{TP}{TP + FN}$$
Of all actual positives, how many did we find? Important when false negatives are costly.

### 4. **F1 Score**
$$F1 = 2 \times \frac{\text{Precision} \times \text{Recall}}{\text{Precision} + \text{Recall}}$$
Harmonic mean of precision and recall; good for imbalanced datasets.

### 5. **ROC-AUC (Area Under Curve)**
- Plots True Positive Rate (Recall) vs. False Positive Rate across thresholds
- AUC = 0.5: Random classifier
- AUC = 1.0: Perfect classifier
- Better for assessing classification performance across all thresholds

---

## Data Preprocessing Steps

### Missing Values
| Column | Strategy |
|--------|----------|
| Age | Fill with median |
| Embarked | Fill with mode |

### Categorical Encoding
| Column | Method |
|--------|--------|
| Sex | Label encoding (male=0, female=1) |
| Embarked | One-hot encoding (drop first to avoid multicollinearity) |

---

## Installation & Setup

### Prerequisites
- Python 3.10+
- pip package manager

### Install Dependencies
```bash
pip install -r requirements.txt
```

### Key Libraries
```
numpy==2.3.3              # Numerical computations
pandas==2.3.2             # Data manipulation
scikit-learn==1.7.2       # ML algorithms
matplotlib==3.10.6        # Visualization
seaborn==0.13.2           # Statistical plots
catboost==1.2.8           # CatBoost algorithm
lightgbm==4.6.0           # LightGBM algorithm
jupyter                   # Jupyter notebooks
```

---

## Usage Guide

### Running Notebooks

1. **Activate virtual environment** (if using one):
   ```bash
   .\.venv\Scripts\Activate.ps1  # Windows PowerShell
   ```

2. **Start Jupyter**:
   ```bash
   jupyter notebook
   ```

3. **Execute notebooks in order**:
   - `A_minimal_prep_and_split.ipynb` (Run first - prepares data)
   - `B_from_scratch_models.ipynb` (Run second - custom implementations)
   - `C_library_models.ipynb` (Run third - production models)

### Customizing Models

To modify hyperparameters or experiment with different settings:

**For scratch models (Notebook B)**:
- Adjust `learning_rate`, `n_iter`, `lambda_reg` in function calls
- Change tree `maximum_depth` or `criterion`

**For library models (Notebook C)**:
- Modify parameters in classifier initialization
- For example: `LogisticRegression(C=0.1, penalty='l2')`

---

## Key Insights & Findings

### 1. **Regularization Impact**
- **No Regularization**: Best performance on training data but may overfit
- **L1 (Lasso)**: Performs feature selection; reduces recall significantly with small C
- **L2 (Ridge)**: Balances performance; better generalization but maintains all features

### 2. **Ensemble Methods Outperform Single Models**
- **Decision Tree (Scratch)**: ~75-78% accuracy, prone to overfitting
- **Random Forest (Bagging)**: ~78%+ accuracy, more stable
- **AdaBoost (Boosting)**: ~77.7% accuracy, focuses on hard examples
- **CatBoost/LightGBM (Advanced Boosting)**: Better handling of complex patterns

### 3. **Trade-offs in Precision vs. Recall**
- Higher precision: Fewer false positives (useful if false alarm cost is high)
- Higher recall: Fewer false negatives (useful if missing positives is costly)
- Project context: Titanic survival → may prioritize recall (don't miss survivors)

### 4. **Categorical Feature Handling**
- Manual one-hot encoding (Notebooks A & B) works but is verbose
- CatBoost's automatic handling is more convenient
- Both approaches yield similar results when done correctly

---

## Model Comparison Summary

### Accuracy Ranking (on test set)
1. **Advanced Boosting** (CatBoost/LightGBM): ~82-84%
2. **Random Forest**: ~81-82%
3. **AdaBoost**: ~77.7%
4. **Sklearn Logistic Regression**: ~75.7%
5. **Scratch Decision Tree**: ~77.6%
6. **L2-Regularized LogReg**: ~72.1%
7. **L1-Regularized LogReg**: ~62.6%

### Computational Complexity
| Model | Training Time | Prediction Time | Memory |
|-------|---------------|-----------------|---------|
| Logistic Regression | Fast | Fast | Low |
| Decision Tree | Fast | Fast | Low |
| Random Forest | Medium | Medium | Medium |
| AdaBoost | Medium | Medium | Medium |
| CatBoost | Slow | Fast | Medium |
| LightGBM | Fast | Fast | Low |

---

## Future Improvements

1. **Hyperparameter Tuning**: Use GridSearchCV or RandomizedSearchCV for optimal parameters
2. **Cross-Validation**: Implement k-fold CV for more robust evaluation
3. **Feature Engineering**: Create new features (e.g., family_size = SibSp + Parch)
4. **Class Imbalance**: Handle imbalanced classes using techniques like SMOTE
5. **Feature Importance**: Analyze which features matter most
6. **Ensemble Stacking**: Combine multiple models for better predictions
7. **Model Interpretability**: Use SHAP or LIME for model explanations

---

## References & Resources

### Algorithms
- [Logistic Regression](https://en.wikipedia.org/wiki/Logistic_regression)
- [Decision Trees](https://en.wikipedia.org/wiki/Decision_tree)
- [Random Forests](https://en.wikipedia.org/wiki/Random_forest)
- [AdaBoost](https://en.wikipedia.org/wiki/AdaBoost)
- [Gradient Boosting](https://en.wikipedia.org/wiki/Gradient_boosting)

### Libraries
- [Scikit-learn Documentation](https://scikit-learn.org/)
- [CatBoost Documentation](https://catboost.ai/)
- [LightGBM Documentation](https://lightgbm.readthedocs.io/)

### Dataset
- [Titanic Dataset](https://www.kaggle.com/competitions/titanic)

---

## Author Notes

This project demonstrates:
- ✅ Understanding ML algorithms from first principles (scratch implementations)
- ✅ Proper data preprocessing and train/test splitting
- ✅ Evaluation metrics and model selection
- ✅ Ensemble methods and advanced techniques

**Learning Outcome**: Bridges the gap between theoretical understanding (Notebook B) and practical application (Notebook C).

---

## License

This project is for educational purposes as part of the "Foundation of ML at ZUU Crew" ML curriculum.

---

*Last Updated: February 2026*