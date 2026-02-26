"""
Anomaly Detection Pipeline for Payment Transactions
Converts notebook code to executable Python script
"""

import pandas as pd
import numpy as np
from datetime import timedelta
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import RobustScaler

# ============================================================================
# 1. LOAD AND INITIAL DATA PROCESSING
# ============================================================================

print("Loading data...")
data = pd.read_csv('hackathon_int20h_dataset_test.csv')
print(f"Data shape: {data.shape}")
print(data.head(5))
print(data.info())

# Convert timestamps
data['created_at'] = pd.to_datetime(data['created_at'])
data['processed_at'] = pd.to_datetime(data['processed_at'])
data['duration'] = (data['processed_at'] - data['created_at']).dt.total_seconds()

# ============================================================================
# 2. ENCODE STATUS AND FLAGS
# ============================================================================

# 1 = success, 0 = fail
data['status'] = data['status'].apply(lambda x: 1 if x == 'success' else 0)
data['has_refund'] = data['has_refund'].apply(lambda x: 1 if x == True else 0)
data['is_secured'] = data['is_secured'].apply(lambda x: 1 if x == True else 0)

# ============================================================================
# 3. CATEGORICAL ENCODING
# ============================================================================

data = pd.get_dummies(data, columns=['order_type', 'payment_method', 'psp_id'], dtype=int)

# ============================================================================
# 4. GEOGRAPHIC AND SECURITY FEATURES
# ============================================================================

data['trans_border'] = (data['ip_country'] != data['bin_country']).astype(int)

print("\nValue counts for categorical features:")
for column in ['ip_country', 'currency', 'bin_country']:
    print(f"\n{column}:")
    print(data[column].value_counts())
    print(f"Unique values: {data[column].nunique()}")

# ============================================================================
# 5. CURRENCY CONVERSION TO UAH
# ============================================================================

rates = {
    "USD": 41.50,
    "CAD": 30.20,
    "EUR": 44.80,
    "UAH": 1.00,
    "GBP": 53.10,
    "MXN": 2.20,
    "PLN": 10.40
}

data['amount_UAH'] = data.apply(
    lambda row: row['amount'] * rates[row['currency']],
    axis=1
)

data['refunded_amount_UAH'] = data.apply(
    lambda row: row['refunded_amount'] * rates[row['currency']],
    axis=1
)

# Log transform amounts
data['amount_UAH'] = np.log1p(data['amount_UAH'])
data['refunded_amount_UAH'] = np.log1p(data['refunded_amount_UAH'])
data = data.drop(['amount', 'refunded_amount'], axis=1)

print("\nAmount statistics:")
print(data['amount_UAH'].describe())

# ============================================================================
# 6. TIME-BASED ANOMALIES
# ============================================================================

# Processing time anomalies (negative or > 1 hour)
data['processing_time_anomaly'] = ((data['duration'] < 0) | (data['duration'] > 3600)).astype(int)

# Inter-transaction time features
data = data.sort_values(['user_id', 'created_at']).reset_index(drop=True)
data['inter_transaction_time'] = (data.groupby('user_id')['created_at'].diff().dt.total_seconds())
median_inter = data['inter_transaction_time'].median()
data['inter_transaction_time'] = data['inter_transaction_time'].fillna(median_inter)
data['rapid_transaction_time'] = (data['inter_transaction_time'] < 30).astype(int)

# ============================================================================
# 7. ROLLING WINDOW AGGREGATIONS
# ============================================================================

print("\nCreating rolling window features...")
windows = ['5min', '15min', '30min', '1h', '6h', '24h']
for w in windows:
    data[f'sum_amount_{w}'] = data.groupby('user_id').rolling(w, on='created_at')['amount_UAH'].sum().reset_index(drop=True)
    data[f'transaction_count_{w}'] = data.groupby('user_id').rolling(w, on='created_at')['order_id'].count().reset_index(drop=True)

print("Sample transaction counts:")
print(data['transaction_count_5min'].value_counts())

# ============================================================================
# 8. USER-LEVEL STATISTICAL FEATURES
# ============================================================================

# Global user statistics
global_stats = data.groupby('user_id')['amount_UAH'].agg(['mean', 'std']).rename(
    columns={'mean': 'user_global_mean', 'std': 'user_global_std'}
).reset_index()

data = data.merge(global_stats, on='user_id', how='left')

# Rolling 60-day statistics
data['user_mean_amount_60d'] = (
    data.groupby('user_id')
    .rolling('60D', on='created_at')['amount_UAH']
    .mean().reset_index(drop=True)
)
data['user_std_amount_60d'] = (
    data.groupby('user_id')
    .rolling('60D', on='created_at')['amount_UAH']
    .std().reset_index(drop=True)
)

# Z-score with MAD fallback
effective_std = data['user_std_amount_60d'].fillna(data['user_global_std']).fillna(0)
effective_mean = data['user_mean_amount_60d'].fillna(data['user_global_mean'])

median_amount = data['amount_UAH'].median()
mad = (data['amount_UAH'] - median_amount).abs().median()

data['user_zscore_amount_60d'] = np.where(
    effective_std > 0,
    (data['amount_UAH'] - effective_mean) / effective_std,
    (data['amount_UAH'] - median_amount) / (mad + 1e-8)
)

# Amount spike/probe detection
data['amount_spike'] = (data['user_zscore_amount_60d'] > 2.5).astype(int)
data['amount_probe'] = (data['user_zscore_amount_60d'] < -1.5).astype(int)

# ============================================================================
# 9. FRAUD INDICATORS
# ============================================================================

data['over_original'] = (data['refunded_amount_UAH'] > data['amount_UAH']).astype(int)
data['trans_border_alert'] = (
    data['trans_border'] & ~data['is_secured'] & 
    (data['amount_UAH'] > data['amount_UAH'].quantile(0.9))
).astype(int)

# Fraud error codes
fraud_codes = {'3.10'}
data['is_fraud_error'] = data['error_code'].apply(
    lambda x: 1 if (pd.notna(x) and str(x).startswith('4.') or str(x) in fraud_codes) else 0
)

# Order payment type
data['order_payment_type'] = data['order_payment_type'].fillna('regular')
data = pd.get_dummies(data, columns=['order_payment_type'], dtype=int)

# ============================================================================
# 10. USER AGGREGATED STATISTICS
# ============================================================================

user_stats = data.groupby('user_id').agg(
    user_total_txns=('order_id', 'count'),
    user_fail_rate=('status', lambda x: (x == 0).mean()),
    user_distinct_banks=('bank_id', 'nunique'),
    user_distinct_countries=('ip_country', 'nunique'),
).reset_index()

data = data.merge(user_stats, on='user_id', how='left')

print("\nData after feature engineering:")
print(data.head(5))

# ============================================================================
# 11. DAILY UNIQUE FEATURES
# ============================================================================

data["is_fail"] = (data["status"].astype(str).str.lower() == "fail").astype(int)
data["date"] = data["created_at"].dt.floor("D")

daily = (data.groupby(["user_id", "date"])
         .agg(
             uniq_bank_day=("bank_id", "nunique"),
             uniq_ip_country_day=("ip_country", "nunique"),
         ).sort_index())

window = 1
daily["uniq_bank_1d"] = (
    daily.groupby(level=0)["uniq_bank_day"]
    .rolling(window, min_periods=1).sum()
    .reset_index(level=0, drop=True))

daily["uniq_ip_country_1d"] = (
    daily.groupby(level=0)["uniq_ip_country_day"]
    .rolling(window, min_periods=1).sum()
    .reset_index(level=0, drop=True)
)

data = data.merge(daily[["uniq_bank_1d", "uniq_ip_country_1d"]].reset_index(), 
                  on=["user_id", "date"], how="left")
data = data.drop(columns=["date", "is_fail"])

# ============================================================================
# 12. FAILURE RATE FEATURES
# ============================================================================

w = '15min'
data[f'fail_count_{w}'] = (
    data.groupby('user_id').rolling(w, on='created_at')['status']
    .sum().reset_index(drop=True).fillna(0).astype(int)
)

data[f'tx_count_{w}'] = (
    data.groupby('user_id').rolling(w, on='created_at')['order_id']
    .count().reset_index(drop=True).fillna(0).astype(int)
)

data[f'fail_rate_{w}'] = (data[f'fail_count_{w}'] / data[f'tx_count_{w}'].clip(lower=1))
data['fail_alert'] = (data[f'fail_count_{w}'] >= 2).astype(int)

print(f"\nFail alerts: {data['fail_alert'].value_counts()}")

# Save featured dataset
print("\nSaving featured dataset...")
data.to_csv('featured_hackathon_int20h_dataset_test.csv', index=False)

# ============================================================================
# 13. PREPARE DATA FOR ANOMALY DETECTION
# ============================================================================

cols_to_drop = [
    'created_at', 'processed_at',
    'ip_country', 'bin_country', 'currency',
    'order_id', 'user_id',
    'user_global_mean', 'user_global_std',
    'user_mean_amount_60d', 'user_std_amount_60d',
    'inter_transaction_time',
    'error_code',
]

order_ids = data['order_id'].copy()
X = data.drop(columns=cols_to_drop)
X = X.fillna(0)

print(f"\nFeature matrix shape: {X.shape}")
print(f"Features: {X.columns.tolist()}")

# ============================================================================
# 14. ISOLATION FOREST ANOMALY DETECTION
# ============================================================================

print("\n" + "="*70)
print("ANOMALY DETECTION WITH ISOLATION FOREST")
print("="*70)

scaler = RobustScaler()
X_scaled = scaler.fit_transform(X)

iso = IsolationForest(
    n_estimators=400,
    max_samples=0.6,
    max_features=0.8,
    bootstrap=False,
    random_state=42,
    n_jobs=-1
)

print("Training Isolation Forest...")
iso.fit(X_scaled)

scores = iso.score_samples(X_scaled)
raw_pred = iso.predict(X_scaled)  # -1 = anomaly, 1 = normal

print("\nScore distribution:")
print(pd.Series(scores).describe())
print(f"\n{(raw_pred == -1).sum()} anomalies flagged by Isolation Forest")

print("\nPercentile thresholds:")
for pct in [1, 2, 3, 5, 8, 10]:
    threshold = np.percentile(scores, pct)
    n_flagged = (scores < threshold).sum()
    print(f"  Top {pct}% → threshold={threshold:.4f} → {n_flagged} anomalies")

# ============================================================================
# 15. HARD RULES
# ============================================================================

print("\n" + "="*70)
print("APPLYING HARD RULES")
print("="*70)

hard_rules = (
    (data['over_original'] == 1) |
    (data['processing_time_anomaly'] == 1) |
    (data['trans_border_alert'] == 1)
).astype(int)

print(f"Hard rules flags {hard_rules.sum()} transactions")

# ============================================================================
# 16. COMBINED PREDICTIONS
# ============================================================================

# Convert Isolation Forest predictions (-1 -> 1, 1 -> 0)
test = raw_pred * (-1)
predictions_final = np.maximum(test, hard_rules.values)

print(f"\nAfter combining hard rules: {predictions_final.sum()} anomalies ({predictions_final.mean()*100:.2f}%)")

# ============================================================================
# 17. GENERATE SUBMISSION
# ============================================================================

print("\n" + "="*70)
print("GENERATING SUBMISSION")
print("="*70)

submission = pd.DataFrame({
    'order_id': order_ids,
    'is_anomaly': predictions_final
})

submission.to_csv('submission.csv', index=False)
print("\n✓ Submission saved to 'submission.csv'")
print(f"\nAnomalies distribution:")
print(submission['is_anomaly'].value_counts())

print(f"\nSample of flagged anomalies:")
print(submission[submission['is_anomaly'] == 1].head(10))

print("\n" + "="*70)
print("PIPELINE COMPLETED SUCCESSFULLY")
print("="*70)
