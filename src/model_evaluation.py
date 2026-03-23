import pandas as pd
import pickle
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from dvclive import Live
import os
import yaml
import json

# Load params
with open('params.yaml', 'r') as f:
    params = yaml.safe_load(f)

# Load test data
test = pd.read_csv('./data/processed/test_processed.csv')

# Separate features and target
X_test = test.drop(columns=['Placed'])
y_test = test['Placed']

# Load the trained model
with open('model.pkl', 'rb') as f:
    rf = pickle.load(f)

# Verify feature alignment
print("X_test columns:", X_test.columns.tolist())


# Make predictions
y_pred = rf.predict(X_test)

# Calculate metrics
accuracy  = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred)
recall    = recall_score(y_test, y_pred)
f1        = f1_score(y_test, y_pred)

# Log metrics AND params inside the Live context
with Live(save_dvc_exp=True) as live:
    # Log metrics
    live.log_metric('accuracy',  accuracy)
    live.log_metric('precision', precision)
    live.log_metric('recall',    recall)
    live.log_metric('f1_score',  f1)

    # Log params — fixed: 'value' not 'val', and inside the with block
    for param, value in params.items():
        for key, val in value.items():
            live.log_param(f'{param}_{key}', val)

# Save metrics to JSON for DVC compatibility
metrics = {
    'accuracy':  accuracy,
    'precision': precision,
    'recall':    recall,
    'f1_score':  f1
}

with open('metrics.json', 'w') as f:
    json.dump(metrics, f, indent=4)

print("Evaluation complete:", metrics)