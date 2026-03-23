import pandas as pd
import pickle
from sklearn.ensemble import RandomForestClassifier
import yaml
import os

# Load parameters
with open('params.yaml', 'r') as file:
    params = yaml.safe_load(file)

n_estimators = params['model_training']['n_estimators']
max_depth     = params['model_training']['max_depth']
bootstrap     = params['model_training']['bootstrap']
criterion     = params['model_training']['criterion']

# Load processed data
train = pd.read_csv('./data/processed/train_processed.csv')

# Separate features and target
X_train = train.drop(columns=['Placed'])
y_train = train['Placed']

# Initialize model
rf = RandomForestClassifier(
    n_estimators=n_estimators,
    max_depth=max_depth,
    bootstrap=bootstrap,
    criterion=criterion,
    random_state=42
)

# ✅ Fit BEFORE saving
rf.fit(X_train, y_train)

# Save the fitted model
with open('model.pkl', 'wb') as f:
    pickle.dump(rf, f)

print(f"Model trained and saved — estimators: {len(rf.estimators_)}")