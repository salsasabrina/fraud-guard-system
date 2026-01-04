import pandas as pd
import joblib
import os
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from xgboost import XGBClassifier
from imblearn.over_sampling import SMOTE

# 1. Load Data
df = pd.read_csv('data/synthetic_fraud_dataset.csv')

# 2. Pilih Fitur
features = ['Transaction_Amount', 'Transaction_Type', 'Device_Type', 'Merchant_Category', 'Avg_Transaction_Amount_7d', 'Authentication_Method', 'Account_Balance', 'Transaction_Distance']
X = df[features].copy()
y = df['Fraud_Label']

# 3. Encoding
encoders = {}
for col in ['Transaction_Type', 'Device_Type', 'Merchant_Category', 'Authentication_Method']:
    le = LabelEncoder()
    X[col] = le.fit_transform(X[col])
    encoders[col] = le

# 4. SMOTE (Biar data seimbang)
smote = SMOTE(random_state=42)
X_res, y_res = smote.fit_resample(X, y)

# 5. Training
model = XGBClassifier()
model.fit(X_res, y_res)

# 6. Simpan ke folder models
if not os.path.exists('models'): os.makedirs('models')
joblib.dump(model, 'models/fraud_model.pkl')
joblib.dump(encoders, 'models/encoders.pkl')

print("Sukses! Model sudah siap di folder models.")