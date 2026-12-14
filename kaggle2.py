import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, classification_report, confusion_matrix
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
import warnings
warnings.filterwarnings('ignore')

# ============================================================
# 1. LOAD DATA
# ============================================================
train = pd.read_csv('train.csv')
test = pd.read_csv('test.csv')
sample_sub = pd.read_csv('sample_submission.csv')

print(f"Train shape: {train.shape}")
print(f"Test shape: {test.shape}")
print(f"\nTarget distribution:\n{train['Satisfaction'].value_counts()}")

# ============================================================
# 2. PREPROCESSING
# ============================================================

# Encode target: Satisfied -> 1, Neutral or Dissatisfied -> 0
train['target'] = (train['Satisfaction'] == 'Satisfied').astype(int)

# Drop ID and target from features
X = train.drop(columns=['ID', 'Satisfaction', 'target'])
y = train['target']
X_test = test.drop(columns=['ID'])

# Handle missing values
# Arrival Delay has some missing values - fill with median
for df in [X, X_test]:
    if 'Arrival Delay' in df.columns:
        df['Arrival Delay'] = df['Arrival Delay'].fillna(df['Arrival Delay'].median())

# Identify categorical and numerical columns
cat_cols = ['Gender', 'Customer Type', 'Type of Travel', 'Class']
num_cols = [c for c in X.columns if c not in cat_cols]

print(f"\nCategorical columns: {cat_cols}")
print(f"Numerical columns: {num_cols}")

# ============================================================
# 3. BUILD PIPELINE
# ============================================================

# Preprocessing: OneHotEncode categoricals, scale numerics
preprocessor = ColumnTransformer(
    transformers=[
        ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), cat_cols),
        ('num', StandardScaler(), num_cols)
    ])

# Try multiple models
models = {
    'RandomForest': RandomForestClassifier(
        n_estimators=300, max_depth=15, min_samples_leaf=5,
        random_state=42, n_jobs=-1, class_weight='balanced'
    ),
    'GradientBoosting': GradientBoostingClassifier(
        n_estimators=200, max_depth=5, learning_rate=0.1,
        random_state=42
    ),
    'LogisticRegression': LogisticRegression(
        max_iter=2000, random_state=42, class_weight='balanced'
    )
}

# ============================================================
# 4. CROSS-VALIDATION TO SELECT BEST MODEL
# ============================================================

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
results = {}

for name, model in models.items():
    pipe = Pipeline([('prep', preprocessor), ('clf', model)])
    scores = cross_val_score(pipe, X, y, cv=cv, scoring='f1_micro', n_jobs=-1)
    results[name] = scores.mean()
    print(f"{name}: F1-micro = {scores.mean():.4f} (+/- {scores.std():.4f})")

best_model_name = max(results, key=results.get)
print(f"\nBest model: {best_model_name}")

# ============================================================
# 5. TRAIN FINAL MODEL AND PREDICT
# ============================================================

best_pipe = Pipeline([('prep', preprocessor), ('clf', models[best_model_name])])
best_pipe.fit(X, y)

# Predict on test set
test_preds = best_pipe.predict(X_test)

# ============================================================
# 6. CREATE SUBMISSION
# ============================================================

submission = pd.DataFrame({
    'ID': test['ID'],
    'Datisfaction': test_preds  # Note: column name as specified in task
})
submission.to_csv('submission.csv', index=False)
print(f"\nSubmission saved: {submission.shape}")
print(submission.head(10))