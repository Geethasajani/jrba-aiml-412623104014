# Model Card – Customer Churn Prediction

## 1. What the model does

This model predicts whether a customer is likely to leave Malligai Fibernet (MFN). It helps the retention team identify customers who may need additional support or retention offers.

## 2. Data

The model uses 600 customer records. The dataset contains numerical features such as tenure, monthly fee, internet speed, outages, support calls and late payments, along with categorical features such as plan and payment mode.

The data was split into 450 training records and 150 testing records. Customer ID, area and area type were excluded from model training. The final bill column was also excluded to prevent data leakage.

## 3. Results

| Model | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| Baseline | 0.733 | 0.000 | 0.000 | 0.000 |
| Logistic | 0.800 | 0.750 | 0.375 | 0.500 |
| Logistic Balanced | 0.680 | 0.429 | 0.600 | 0.500 |
| Decision Tree | 0.747 | 0.571 | 0.200 | 0.296 |
| Leakage run (Logistic + final_bill_raised) | 0.993 | 1.000 | 0.975 | 0.987 |

The balanced logistic model achieved a cross-validation F1 score of 0.527 ± 0.055.

## 4. Fairness check

The model achieved a recall of 0.500 for rural customers compared to 0.682 for urban customers, even though actual churn was almost equal in both groups. Differences in outages, internet speed or cash payments may vary by area and indirectly represent location, and only 68 rural customers were included in the test data. MFN should regularly monitor recall across areas and collect more rural customer data to improve fairness and reliability.

## 5. Limitations and safe use

The model provides predictions and should not make automatic decisions about customers. The retention team should review predictions before contacting customers. It must not be used to deny services, discriminate against customers or make decisions based on their location.

The model's predictions are not guaranteed to be correct. The leakage experiment using final_bill_raised produced an artificially high F1 score of 0.987 because the column reveals information about account closure. It must never be used for actual churn prediction.
