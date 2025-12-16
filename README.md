# Insurance-Claim-Prediction

# Step 1: environment & imports
import os, gc, zipfile, warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.metrics import roc_auc_score, accuracy_score, precision_score, recall_score, f1_score
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
# optional libraries (install if you want better models/explainability)
try:
    import xgboost as xgb
    has_xgb = True
except Exception:
    has_xgb = False

try:
    import lightgbm as lgb
    has_lgb = True
except Exception:
    has_lgb = False

try:
    import shap
    has_shap = True
except Exception:
    has_shap = False

import matplotlib.pyplot as plt

RANDOM_STATE = 42

from google.colab import drive
drive.mount('/content/drive')

# Step 2: load dataset - put train.csv in same folder or set path
local_csv_path = '/content/train.csv'   # change if needed

if not os.path.exists(local_csv_path):
    raise FileNotFoundError(f"{local_csv_path} not found. Please place the CSV in working directory.")

df = pd.read_csv(local_csv_path)
print("Loaded shape:", df.shape)
df.head()


# Step 3: auto-detect target column (common names), else fallback to last column
possible_targets = [c for c in df.columns if c.lower() in ('target','claim','response','y','label')]
if possible_targets:
    target_col = possible_targets[0]
else:
    target_col = df.columns[-1]

print("Assumed target:", target_col)
print("Target value counts:\n", df[target_col].value_counts(dropna=False))
print("\nColumns count:", len(df.columns))


# Step 4: separate data and infer feature types
X = df.drop(columns=[target_col]).copy()
y = df[target_col].copy()

numeric_cols = X.select_dtypes(include=['int64','float64']).columns.tolist()
cat_cols = X.select_dtypes(include=['object','category']).columns.tolist()

# Heuristic: if a numeric column has small unique values treat it as categorical
for c in list(numeric_cols):
    if X[c].nunique() <= 10:
        numeric_cols.remove(c)
        cat_cols.append(c)

print("Numeric columns:", len(numeric_cols))
print("Categorical columns:", len(cat_cols))


from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder

# Step 1: Identify numeric and categorical columns
numeric_cols = X.select_dtypes(include=['int64', 'float64']).columns
cat_cols = X.select_dtypes(include=['object']).columns

# Step 2: Numeric Pipeline
numeric_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', StandardScaler())
])

# Step 3: Categorical Pipeline
categorical_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
])

# Step 4: Combine Preprocessor
preprocessor = ColumnTransformer(
    transformers=[
        ('num', numeric_transformer, numeric_cols),
        ('cat', categorical_transformer, cat_cols)
    ],
    remainder='drop'   # drop other columns if any
)

preprocessor

# Step 6: train-test split (stratify on target)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
)
print("Train:", X_train.shape, "Test:", X_test.shape)


# Step 7: helper to fit pipeline and evaluate on test set
from sklearn.metrics import confusion_matrix, classification_report

def fit_and_eval(model, model_name="model"):
    pipe = Pipeline([('preprocessor', preprocessor), ('model', model)])
    pipe.fit(X_train, y_train)
    preds = pipe.predict(X_test)
    # probability (if supported)
    proba = None
    try:
        proba = pipe.predict_proba(X_test)[:,1]
    except Exception:
        proba = None
    metrics = {
        'model': model_name,
        'accuracy': accuracy_score(y_test, preds),
        'precision': precision_score(y_test, preds, zero_division=0),
        'recall': recall_score(y_test, preds, zero_division=0),
        'f1': f1_score(y_test, preds, zero_division=0),
        'roc_auc': roc_auc_score(y_test, proba) if proba is not None else None
    }
    print(f"\n{model_name} results:")
    for k,v in metrics.items():
        if k!='model':
            print(f" {k}: {v}")
    print("\nConfusion matrix:\n", confusion_matrix(y_test, preds))
    return pipe, metrics


# Step 8: baseline models
models = [
    (LogisticRegression(max_iter=1000, random_state=RANDOM_STATE), 'LogisticRegression'),
    (DecisionTreeClassifier(random_state=RANDOM_STATE), 'DecisionTree'),
    (RandomForestClassifier(n_estimators=100, n_jobs=-1, random_state=RANDOM_STATE), 'RandomForest')
]
if has_xgb:
    models.append((xgb.XGBClassifier(use_label_encoder=False, eval_metric='logloss', random_state=RANDOM_STATE), 'XGBoost'))
if has_lgb:
    models.append((lgb.LGBMClassifier(random_state=RANDOM_STATE), 'LightGBM'))

trained = {}
results = []
for mdl, name in models:
    try:
        pipe, res = fit_and_eval(mdl, name)
        trained[name] = pipe
        results.append(res)
    except Exception as e:
        print("Error training", name, e)

results_df = pd.DataFrame(results)
results_df


# Step 9: cross-validated AUC comparison
scoring = 'roc_auc'
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

cv_results = []
for mdl, name in models:
    pipe = Pipeline([('preprocessor', preprocessor), ('model', mdl)])
    try:
        scores = cross_val_score(pipe, X, y, cv=cv, scoring=scoring, n_jobs=-1)
        print(f"{name} CV AUC mean: {scores.mean():.4f} (std: {scores.std():.4f})")
        cv_results.append({'model': name, 'cv_mean_auc': scores.mean(), 'cv_std_auc': scores.std()})
    except Exception as e:
        print("CV error for", name, e)

cv_df = pd.DataFrame(cv_results).sort_values(by='cv_mean_auc', ascending=False)
cv_df


# Step 10: feature importances (if tree model trained)

best_tree_name = None
for candidate in ['RandomForest','XGBoost','LightGBM','DecisionTree']:
    if candidate in trained:
        best_tree_name = candidate
        break

if best_tree_name:
    best_pipe = trained[best_tree_name]

    # Get preprocessor
    pre = best_pipe.named_steps['preprocessor']

    # Transform training data
    X_tr_trans = pre.transform(X_train)

    # ---- Build feature names correctly ----
    num_names = list(numeric_cols)
    cat_names = []

    if len(cat_cols) > 0:
        ohe = pre.named_transformers_['cat'].named_steps['onehot']
        cat_names = list(ohe.get_feature_names_out(cat_cols))

    feature_names = num_names + cat_names
    print("Total features after preprocessing:", len(feature_names))

    # ---- Extract feature importances ----
    model_obj = best_pipe.named_steps['model']

    if hasattr(model_obj, 'feature_importances_'):
        importances = model_obj.feature_importances_

        # Safety check
        if len(importances) != len(feature_names):
            print("⚠️ Feature name length mismatch. Skipping plot.")
        else:
            fi = (
                pd.Series(importances, index=feature_names)
                .sort_values(ascending=False)
                .head(30)
            )

            print("Top 30 features:\n", fi)

            plt.figure(figsize=(8,6))
            fi.sort_values().plot(kind='barh')
            plt.title(f"Top 30 Feature Importances – {best_tree_name}")
            plt.tight_layout()
            plt.show()
    else:
        print(f"{best_tree_name} does not support feature_importances_")
else:
    print("No tree-based model found among trained models.")


# Step 11: SHAP explanation (optional)
if has_shap and best_tree_name:
    try:
        model_obj = best_pipe.named_steps['model']
        # use a small sample for SHAP
        X_sample = X_test.sample(n=min(1000, len(X_test)), random_state=RANDOM_STATE)
        # create combined preprocessor+model pipeline for easy usage
        X_sample_trans = pre.transform(X_sample)
        # Use TreeExplainer for tree models
        explainer = shap.TreeExplainer(model_obj)
        shap_values = explainer.shap_values(X_sample_trans)
        # Convert transformed array to DataFrame for plotting with feature names
        X_sample_df = pd.DataFrame(X_sample_trans, columns=feature_names)
        shap.summary_plot(shap_values, X_sample_df)
    except Exception as e:
        print("SHAP failed:", e)
else:
    print("SHAP not available or no tree model.")


print("Saved pipeline as:", f"best_pipeline_{selected}.pkl")


# Step 12: choose best model (based on cv_df or results_df) and save
if not cv_df.empty:
    selected = cv_df.iloc[0]['model']
else:
    # fallback to test roc_auc
    results_df_sorted = results_df.sort_values(by='roc_auc', ascending=False)
    selected = results_df_sorted.iloc[0]['model']

print("Selected model:", selected)
best_pipeline = trained.get(selected)
if best_pipeline is None:
    # if model from cv_df not trained earlier, pick best available
    best_pipeline = list(trained.values())[0]
    selected = list(trained.keys())[0]
    print("Fallback to:", selected)

# save pipeline
import joblib
joblib.dump(best_pipeline, f"best_pipeline_{selected}.pkl")
print("Saved pipeline as:", f"best_pipeline_{selected}.pkl")


