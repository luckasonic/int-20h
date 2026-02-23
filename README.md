# Payment Transaction Anomaly Detection

## Overview

This project analyzes 1 million payment system transactions to detect anomalies such as fraud attacks, technical delays, and suspicious patterns. The goal is to label each transaction as either anomalous (1) or normal (0).

## Task Details

- **Dataset:** 1,000,000 payment transactions from 2025
- **Objective:** Identify anomalous transactions in payment system
- **Output:** CSV file with `order_id` and `is_anomaly` (0=normal, 1=anomalous)
- **Evaluation Metric:** F1-Score (balances precision and recall for imbalanced data)
- **Deliverables:**
  - Submission file (CSV with predictions)
  - Analytical report (Jupyter Notebook with analysis and model justification)

## Dataset Description

### Identifiers

- **order_id:** Unique transaction ID
- **user_id:** Unique customer ID
- **bank_id:** Bank issuer ID
- **psp_id:** Payment service provider ID

### Timestamps

- **created_at:** Payment initiation time
- **processed_at:** Final status received time

### Financial Information

- **amount:** Transaction amount in local currency
- **currency:** Payment currency (ISO code: USD, EUR, UAH, etc.)
- **has_refund:** Refund flag (True/False)
- **refunded_amount:** Total refunded amount

### Payment Details

- **payment_method:** Payment instrument (card, applepay, googlepay)
- **order_type:** Payment category (first, recurring)
- **order_payment_type:** Initiation scenario (1-click, rebill, recurring, retry)

### Geography & Security

- **ip_country:** User's country by IP
- **bin_country:** Card origin country
- **is_secured:** 3D-Secure usage flag

### Status & Errors

- **status:** Final result (success, fail)
- **error_code:** Decline reason code (see Solidgate error codes documentation)

## Anomaly Indicators

### High Priority

1. Fraud-related error codes (4.01, 4.02, 4.05, 4.07, 4.09, 3.10)
2. Geographic mismatches (IP country ≠ BIN country)
3. Unusual refund patterns
4. Abnormal transaction amounts
5. High-frequency user behavior

### Medium Priority

6. Suspicious timestamps (unusual hours/patterns)
7. Missing 3DS on high-value transactions
8. Recurring specific error codes
9. Unusual payment method combinations
10. Processing time outliers

## Project Structure

```
.
├── data/
│   ├── raw/              # Original transaction data (transactions.csv)
│   ├── processed/        # Cleaned and engineered features
│   └── external/         # External datasets (if any)
│
├── notebooks/            # Jupyter notebooks for exploration and analysis
│   └── 01_eda_transaction_anomalies.ipynb  # Comprehensive EDA
│
├── src/                  # Source code
│   ├── data_preprocessing.py    # Data loading and cleaning
│   ├── feature_engineering.py   # Feature creation and transformation
│   ├── models.py                # ML models and training
│   └── visualization.py         # Plotting utilities
│
├── models/               # Trained model files
│
├── outputs/              # Generated figures, reports, results
│   └── submission.csv    # Final submission file
│
├── tests/                # Unit tests
│
├── docs/                 # Documentation
│
├── requirements.txt      # Python dependencies
├── .gitignore           # Git ignore file
└── README.md            # This file
```

## Setup

### 1. Create Virtual Environment

```bash
python -m venv venv
```

### 2. Activate Virtual Environment

**Windows:**

```bash
venv\Scripts\activate
```

**Linux/Mac:**

```bash
source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

## Usage

### Data Preprocessing

```python
from src.data_preprocessing import load_data, clean_data, split_data

# Load data
df = load_data('data/raw/dataset.csv')

# Clean data
df_clean = clean_data(df)

# Split into train/test
X_train, X_test, y_train, y_test = split_data(df_clean, target_col='target')
```

### Feature Engineering

Workflow

1. **Exploratory Data Analysis** - Understanding patterns and anomalies
2. **Feature Engineering** - Creating anomaly detection features
3. **Model Development** - Building detection models (Isolation Forest, Autoencoder, etc.)
4. **Evaluation** - F1-Score optimization
5. **Submission** - Generate final predictions

## Results

*Document your findings, model performance, and insights here after completing the analysis.*atures

# Create new features

df_features = create_features(df)

# Scale features

df_scaled, scaler = scale_features(df_features)

````

### Model Training

```python
from src.models import ModelTrainer

# Initialize and train model
trainer = ModelTrainer(model_type='random_forest')
trainer.train(X_train, y_train)

# Evaluate
results = trainer.evaluate(X_test, y_test)
print(f"Accuracy: {results['accuracy']}")

# Save model
trainer.save_model('models/my_model.pkl')
````

### Visualization

```python
from src.visualization import plot_distributions, plot_correlation_matrix

# Plot distributions
fig = plot_distributions(df, columns=['col1', 'col2', 'col3'])
fig.savefig('outputs/distributions.png')

# Plot correlation matrix
fig = plot_correlation_matrix(df)
fig.savefig('outputs/correlation.png')
```

## Development

### Running Tests

```bash
pytest tests/
```

### Code Style

Follow PEP 8 guidelines. Use tools like `black` and `flake8`:

```bash
pip install black flake8
black src/
flake8 src/
```

## Results

Document your findings, model performance, and insights here.

## License

[Specify your license]

## Contact

[Your contact information]
