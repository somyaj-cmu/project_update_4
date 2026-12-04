"""Run: streamlit run app.py (alongside trusted model.pkl)."""
from pathlib import Path
import pickle

import numpy as np
import pandas as pd
import streamlit as st

from churn_utils import (validate_and_prepare, predict_customers, apply_threshold, segment_summary, make_outreach_shortlist, reference_profile, INTERVENTIONS)

st.set_page_config(page_title="Customer Churn & Retention Dashboard", page_icon="📊", layout="wide")
st.title("Customer Churn & Retention Dashboard")
st.caption("Estimate churn risk, review customer segments, and prepare an outreach shortlist.")

with st.expander("About this app", expanded=False):
    st.markdown("""**How to use it**
1. Upload a CSV of current customers (download the sample file below to see the format).
2. Review the data quality check, confirm the checkbox, and click **Generate churn predictions**.
3. Use the shortlist (section 5) to decide who to contact and the recommended interventions (section 6) to decide how.

**What it was built on:** the IBM Telco Customer Churn dataset, a fictional California telecom
company's 7,043 residential customers over one quarter. The model is an L2-regularized logistic
regression with 4 customer clusters as extra features.

**When not to trust it:** for customers unlike the training data (other countries, business accounts,
other service types), for files with many flagged or filled-in values, or as proof of *why* a customer
will leave. Risk scores are estimates, risk drivers are associations, and interventions are business
rules, not tested predictions of what will work.""")

with st.expander("Intended workflow", expanded=False):
    st.markdown("A retention agent uploads a batch of **currently active** customers "
        "during a periodic outreach-planning cycle, reviews data-quality warnings, and "
        "selects a limited number of customers for manual review. Only information known "
        "**before** the outreach decision should be provided. The app suggests a retention "
        "action for each customer using simple business rules; an agent reviews every "
        "suggestion before acting.")
    
with st.expander("Prediction timing and dataset limitations", expanded=False):
    st.write("The historical Telco dataset contains churn outcomes but does not establish "
             "a timestamped pre-churn feature snapshot or a defined prediction window. "
             "Therefore this model has **not** been validated to predict churn over the "
             "next 30, 60, or 90 days. Use currently active accounts only for the "
             "intended workflow; the app cannot independently verify active status.")


MODEL_PATH = Path(__file__).with_name("model.pkl")

@st.cache_resource
def load_model():
    # SECURITY: Never load pickle files from users or other untrusted sources.
    with MODEL_PATH.open("rb") as f:
        return pickle.load(f)

try:
    model = load_model()
except FileNotFoundError:
    st.error("Model file missing. Place the trusted `model.pkl` next to `app.py`.")
    st.stop()
except Exception:
    st.error("Unable to load the model. Check that the artifact and scikit-learn version are compatible.")
    st.stop()

@st.cache_resource
def load_reference_profile():
    # "Typical customer" used to explain each prediction. test_data.csv is a held-out
    # sample from the same population as the training data. Returns None if unavailable.
    try:
        return reference_profile(model, pd.read_csv(Path(__file__).with_name("test_data.csv")))
    except Exception:
        return None

with st.expander("Expected CSV columns / example file", expanded=False):
    st.write(", ".join(model["feature_columns"]))
    example = Path(__file__).with_name("test_data.csv")
    if example.exists():
        st.download_button("Download sample customer CSV", example.read_bytes(), "sample_customers.csv", "text/csv")
    st.caption("Extra columns (such as CustomerID) are preserved in downloads but not used to predict churn.")

upload = st.file_uploader("Upload customer data", type="csv")
if upload is None:
    st.info("Upload a CSV to run the data quality check and generate predictions.")
    st.stop()

try:
    original = pd.read_csv(upload)
except (pd.errors.ParserError, UnicodeError, ValueError, pd.errors.EmptyDataError):
    st.error("Unable to read this file. Please upload a valid UTF-8 CSV with column headers.")
    st.stop()

st.subheader("1. Data quality assessment")
st.write(f"Uploaded **{len(original):,} customers** with **{len(original.columns)} columns**.")
outcome_fields = [c for c in ["Churn Value", "Churn Label", "Churn Reason", "Churn Score", "Churn Category"]
                  if c in original.columns]
if outcome_fields:
    st.warning("Outcome/leakage-prone columns detected: " + ", ".join(outcome_fields) + ". "
               "They are not model predictors. Use a snapshot of active customers rather than "
               "records of people who have already left. Do not interpret these columns as "
               "information available at the time of an outreach decision.")
x, issues, flags, errors = validate_and_prepare(original, model)
if errors:
    for error in errors:
        st.error(error)
    st.stop()

rows_affected = int((flags["Data Quality Flag"] != "Complete").sum())
missing_cells = int(flags["Missing Inputs"].sum())
invalid_cells = int(flags["Invalid Inputs"].sum())
q1, q2, q3, q4 = st.columns(4)
q1.metric("Customer records", f"{len(original):,}")
q2.metric("Records affected", f"{rows_affected:,}")
q3.metric("Missing inputs", f"{missing_cells:,}")
q4.metric("Invalid inputs", f"{invalid_cells:,}")

if rows_affected:
    st.warning(f"{rows_affected:,} records contain missing or invalid predictor values. "
               "The model will impute them using statistics learned from its training data; "
               "predictions for affected records may be less reliable.")
    st.dataframe(issues, hide_index=True, use_container_width=True)
    with st.expander("Review records that will use imputation"):
        audit = original.copy()
        for col in flags.columns:
            audit[col] = flags[col].to_numpy()
        st.dataframe(audit.loc[flags["Data Quality Flag"] != "Complete"].head(200), use_container_width=True)
        st.download_button("Download full data-quality report", audit.to_csv(index=False).encode(),
                           "data_quality_report.csv", "text/csv")
else:
    st.success("No missing or invalid predictor values detected.")

# Predictions are computed once per upload; threshold/filter changes do not retrain or re-score the model.
# Validated features and model are deterministic. Cached data is not persisted between user sessions.
active_confirmed = st.checkbox(
    "I confirm that this file is intended to represent currently active customers and "
    "that input features were available before the intended outreach decision.",
    help="The app cannot verify account status or when each feature was recorded. "
         "This confirmation describes the intended use, not a guarantee of data quality.")
if st.button("Generate churn predictions", type="primary", disabled=not active_confirmed):
    try:
        st.session_state["predictions"] = predict_customers(original, x, flags, model, load_reference_profile())
        st.session_state["file_id"] = (upload.name, upload.size, upload.getvalue())
    except (ValueError, TypeError, KeyError) as exc:
        st.error(f"Prediction could not be completed. Review your CSV format. ({type(exc).__name__})")
            
file_id = (upload.name, upload.size, upload.getvalue())
if st.session_state.get("file_id") != file_id:
    st.info("Review the data quality report, confirm the intended input snapshot, then select **Generate churn predictions**.")
    st.stop()

st.subheader("2. Risk threshold and summary")
threshold = st.slider("Churn classification threshold", 0.10, 0.90,
                      float(model.get("threshold", 0.5)), step=0.025,
                      help="Customers at or above this estimated probability are labeled predicted churners. "
                           "Changing this cutoff does not change the model's predicted probabilities.")
results = apply_threshold(st.session_state["predictions"], threshold)
a, b, c, d = st.columns(4)
a.metric("Customers analyzed", f"{len(results):,}")
b.metric("Predicted to churn", f"{results['Predicted Churn Value'].sum():,}")
c.metric("Average predicted churn", f"{results['Churn Probability'].mean():.1%}")
d.metric("Affected by imputation", f"{rows_affected:,}")
st.caption("Probabilities are model estimates, not certainties or observed churn rates. "
           "The chosen threshold changes labels, not model scores; labeled data is needed "
           "to evaluate precision and recall at a new threshold.")

st.subheader("3. Segment-level analysis")
segment = segment_summary(results)
st.dataframe(segment.style.format({"Average Churn Probability": "{:.1%}"}),
             hide_index=True, use_container_width=True)
left, right = st.columns(2)
with left:
    st.write("Customers by segment")
    st.bar_chart(segment.set_index("Customer Segment")["Customers"])
with right:
    st.write("Average predicted churn probability by segment")
    st.bar_chart(segment.set_index("Customer Segment")["Average Churn Probability"])

with st.expander("Understand the segments"):
    st.write("Clusters are algorithm-generated groups, not automatically meaningful business segments. "
             "Use the table below to understand differences before assigning descriptive names.")
    profile_cols = [c for c in ["Tenure Months", "Monthly Charges", "Total Charges", "CLTV"]
                    if c in x.columns]
    profile = x[profile_cols].copy()
    profile["Customer Segment"] = results["Customer Segment"].values
    st.dataframe(profile.groupby("Customer Segment")[profile_cols].mean().round(1), use_container_width=True)
    categorical_profile_cols = [c for c in ["Contract", "Internet Service", "Payment Method"] if c in x]
    for col in categorical_profile_cols:
        st.write(f"**{col} distribution within each segment**")
        dist = pd.crosstab(results["Customer Segment"], x[col], normalize="index")
        st.dataframe((dist * 100).round(1).astype(str) + "%", use_container_width=True)

st.subheader("4. Customer prioritization")
s1, s2, s3 = st.columns(3)
selected_risks = s1.multiselect("Risk category", ["High", "Medium", "Low"],
                               default=["High", "Medium", "Low"])
selected_segments = s2.multiselect("Segment", sorted(results["Customer Segment"].unique()),
                                   default=sorted(results["Customer Segment"].unique()))
sort_choice = s3.selectbox("Prioritize by", ["Churn probability", "Expected value at risk (proxy)"])
filtered = results[results["Risk Category"].isin(selected_risks) &
                   results["Customer Segment"].isin(selected_segments)].copy()
sort_col = "Churn Probability" if sort_choice == "Churn probability" else "Expected Value at Risk (proxy)"
if sort_col not in filtered.columns:
    st.info("CLTV not available; sorting by churn probability instead.")
    sort_col = "Churn Probability"
filtered = filtered.sort_values(sort_col, ascending=False)
col_order = ([c for c in ["CustomerID", "Customer Segment", "Churn Probability", "Risk Category", "Top Risk Drivers",
                           "CLTV", "Expected Value at Risk (proxy)", "Data Quality Flag", "Affected Fields"]
              if c in filtered.columns])
other_cols = [c for c in filtered.columns if c not in col_order]
st.dataframe(filtered[col_order + other_cols], hide_index=True, use_container_width=True,
             column_config={"Churn Probability": st.column_config.ProgressColumn(
                 "Churn Probability", format="%.1f", min_value=0, max_value=1)})
st.caption("The risk × CLTV value is a **ranking proxy**, not a monetary forecast of "
           "preventable losses or a measure of retention ROI. Higher-risk customers are "
           "not necessarily more likely to respond to outreach.")
st.caption("**Top Risk Drivers** lists up to three factors that raise this customer's predicted risk "
           "the most compared with a typical customer, based on the model's coefficients. "
           "They explain the prediction; they are associations, not proven reasons the customer will leave.")
st.download_button("Download filtered predictions (CSV)", filtered.to_csv(index=False).encode("utf-8"),
                   "churn_predictions.csv", "text/csv", use_container_width=True)

st.subheader("5. Outreach capacity and review shortlist")
st.write("Choose how many customers the team can review or contact. The app ranks only "
         "customers matching your selected risk and segment filters. This is a "
         "**review list**, not a claim that an incentive will prevent churn.")
capacity = st.number_input("Maximum customers to prioritize", min_value=1,
                           max_value=max(1, len(results)), value=min(25, max(1, len(results))), step=1)
shortlist = make_outreach_shortlist(filtered, capacity=int(capacity), sort_column=sort_col)
qleft, qright = st.columns(2)
qleft.metric("Eligible after filters", f"{len(filtered):,}")
qright.metric("Selected for review", f"{len(shortlist):,}")
if shortlist.empty:
    st.warning("No customers match the current filters. Broaden the risk/segment selection.")
else:
    display_cols = ([c for c in ["Review Priority", "CustomerID", "Source Row Number", "Churn Probability", "Risk Category",
                                  "Top Risk Drivers", "Customer Segment", "CLTV", "Expected Value at Risk (proxy)",
                                  "Data Quality Flag", "Outreach Status", "Agent Notes"]
                     if c in shortlist.columns])
    st.dataframe(shortlist[display_cols], hide_index=True, use_container_width=True)
    if "CustomerID" not in shortlist.columns:
            st.caption("No CustomerID column was uploaded, so customers are identified by "
                       "**Source Row Number**: the line number in your uploaded CSV (the header is line 1).")
    st.download_button("Download prioritized outreach review list (CSV)",
                       shortlist.to_csv(index=False).encode("utf-8"),
                       "outreach_review_shortlist.csv", "text/csv", use_container_width=True)
    st.caption("Outreach Status is initialized to 'Not reviewed'. Update the downloaded "
               "CSV in your team's approved customer-management system. In-app statuses "
               "are not saved or synchronized across agents.")

st.subheader("6. Recommended interventions")
st.write("Each customer gets one suggested retention action based on simple business rules "
         "(below). Use the shortlist from section 5 to decide **who** to contact and this "
         "section to decide **how**.")
with st.expander("How interventions are assigned", expanded=False):
    st.markdown("""Rules are checked in order; the first one that matches is used.
1. **Low risk** → No action (monitor)
2. **Tenure under 12 months** → Onboarding support
3. **High risk, month-to-month contract, monthly bill of $70 or more** → Discount for contract upgrade
4. **Has internet but no tech support or no online security** → Tech support / security call
5. **Anything else** → General check-in call

Discounts cost money, so they are reserved for High-risk customers. These are rule-based
suggestions, not model predictions: the model does not estimate which action will work.""")
    st.dataframe(pd.DataFrame({"Intervention": list(INTERVENTIONS), "What the agent does": list(INTERVENTIONS.values())}),
                 hide_index=True, use_container_width=True)

order = list(INTERVENTIONS)
mix = pd.DataFrame({
    "Customers on shortlist": shortlist["Recommended Intervention"].value_counts() if not shortlist.empty else pd.Series(dtype=int),
    "All customers after filters": filtered["Recommended Intervention"].value_counts(),
}).reindex(order).fillna(0).astype(int)
mix = mix[mix.sum(axis=1) > 0]
st.write("**Intervention mix**")
st.dataframe(mix, use_container_width=True)

if shortlist.empty:
    st.info("No customers on the shortlist. Adjust the filters in section 4.")
else:
    chosen = st.multiselect("Show interventions", [a for a in order if a in set(shortlist["Recommended Intervention"])],
                            default=[a for a in order if a in set(shortlist["Recommended Intervention"])])
    plan = shortlist[shortlist["Recommended Intervention"].isin(chosen)]
    plan_cols = [c for c in ["Review Priority", "CustomerID", "Source Row Number", "Churn Probability",
                             "Risk Category", "Recommended Intervention", "Intervention Reason",
                             "Top Risk Drivers", "Outreach Status", "Agent Notes"] if c in plan.columns]
    st.dataframe(plan[plan_cols], hide_index=True, use_container_width=True)
    st.download_button("Download intervention plan (CSV)", plan[plan_cols].to_csv(index=False).encode("utf-8"),
                       "intervention_plan.csv", "text/csv", use_container_width=True)

st.subheader("7. Model uncertainty and appropriate use")
with st.expander("Read before using predictions for retention decisions", expanded=True):
    st.markdown("""- **Estimated risk is not certainty.** A churn probability is a model estimate, and it may be miscalibrated for new customers or periods.
- **Prediction horizon is unverified.** The historical dataset does not establish whether the model predicts departures in a particular future interval.
- **Input quality matters.** Missing or invalid fields are flagged and imputed from training data; unfamiliar customer types or changes over time may reduce reliability.
- **Associations are not causes.** Model coefficients and segment patterns do not prove why a specific customer might leave.
- **Churn risk is not uplift.** The model does not predict who will respond to a discount, call, or retention offer. Recommended interventions come from business rules, so an agent should review customer context and follow existing eligibility and consent policies before acting.
- **Capacity ranking is a heuristic.** The top-N shortlist prioritizes review, not guaranteed savings, fairness, or optimal intervention selection.""")

st.subheader("8. Global model interpretation")
with st.expander("View logistic regression coefficients and caveats"):
    names = list(model["preprocessor"].get_feature_names_out()) + [
        f"Cluster {i+1} indicator" for i in range(model["cluster_count"])]
    coefs = model["classifier"].coef_.ravel()
    importance = pd.DataFrame({"Encoded feature": names, "Coefficient": coefs})
    importance["Absolute coefficient"] = importance["Coefficient"].abs()
    importance = importance.sort_values("Absolute coefficient", ascending=False)
    st.dataframe(importance.head(20), hide_index=True, use_container_width=True)
    st.caption("Positive coefficients are associated with higher predicted churn log-odds, "
               "holding other encoded inputs constant. These are associations, not causal effects. "
               "One-hot categories and correlated cluster indicators complicate interpretation. "
               "They do not establish the effect of any proposed retention action.")
