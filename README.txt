# Telco Customer Churn & Retention Streamlit App
 
Live app: https://telco-customer-churn-cmu.streamlit.app/
 
Files
-----
app.py              Streamlit app
churn_utils.py      Upload validation, predictions, risk drivers, intervention rules
model.pkl           Trained model (preprocessing + K-Means + logistic regression)
test_data.csv       Held-out sample of 1,409 customers (predictors only). Used as the
                    sample upload file and as the "typical customer" for risk drivers.
train_model.ipynb   Notebook that cleans the data and trains model.pkl
requirements.txt    Python packages
 
Run locally: pip install -r requirements.txt, then streamlit run app.py
Keep all files in the same folder.
 
Data
----
IBM Telco Customer Churn dataset (7,043 customers). Geographic fields, CustomerID,
Count, and outcome fields (Churn Label, Churn Score, Churn Reason, Churn Value) are
not model inputs. The model uses 20 predictor columns; the app lists them under
"Expected CSV columns / example file".
 
Model
-----
- Split: 60% train / 20% validation / 20% test, stratified on churn.
- Preprocessing: median imputation + standard scaling for numeric fields;
  most-frequent imputation + one-hot encoding for categorical fields.
- 4 K-Means customer clusters, added to the model as indicator features.
- Logistic regression with L2 regularization (C = 1.0).
- Default classification threshold: 0.425, chosen on the validation set by F1.
  Users can change it in the app; this changes labels, not probabilities.
 
Upload checks
-------------
- Blocked: empty file, missing required columns, duplicate column names, or a column
  where more than half the values are unrecognized (e.g. Senior Citizen as 0/1
  instead of Yes/No, or "$70.50" instead of 70.50).
- Accepted automatically: category values that differ only in capitalization or
  spacing (e.g. "two year" is read as "Two year").
- Flagged and filled in from training data: occasional blank, non-numeric,
  negative, infinite, or unrecognized values. Affected customers are listed in the
  data quality report and marked in the results.
- Warning: outcome columns such as Churn Value are detected and ignored.
 
App sections
------------
1. Data quality assessment
2. Risk threshold and summary (High / Medium / Low risk)
3. Segment-level analysis (the 4 clusters)
4. Customer prioritization: filters, sorting, and Top Risk Drivers
   (the 3 factors raising each customer's risk most versus a typical customer,
   based on the model's coefficients)
5. Outreach shortlist: top N customers for the team's capacity, identified by
   CustomerID or by row number in the uploaded CSV
6. Recommended interventions (rule-based, first match wins):
   Low risk -> No action (monitor)
   Tenure under 12 months -> Onboarding support
   High risk + month-to-month + bill of $70/month or more -> Discount for contract upgrade
   Has internet but no tech support or no online security -> Tech support / security call
   Anything else -> General check-in call
7. Model uncertainty and appropriate use
8. Global model interpretation (logistic regression coefficients)
 
Limitations
-----------
- Churn probabilities are model estimates, not certainties.
- The dataset has no defined prediction window, so the model is not validated
  for a specific horizon (e.g. churn in the next 30 days).
- Risk drivers and coefficients are associations, not causes.
- Interventions are business rules, not model predictions; the model does not
  estimate which action will keep a customer. An agent reviews each suggestion.
 
