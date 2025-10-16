import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from io import StringIO
import kagglehub
from typing import Optional

st.set_page_config(layout="wide", page_title="Customer Churn EDA Dashboard")

@st.cache_data
def load_csv(uploaded_file):
    try:
        return pd.read_csv(uploaded_file)
    except Exception:
        uploaded_file.seek(0)
        return pd.read_csv(StringIO(uploaded_file.getvalue().decode()))


def load_kaggle_dataset():
    path = kagglehub.dataset_download("muhammadshahidazeem/customer-churn-dataset")
    csv_path = f"{path}/customer_churn_dataset-testing-master.csv"
    df = pd.read_csv(csv_path)
    return df, csv_path


def detect_target(df):
    for c in df.columns:
        if "churn" in c.lower():
            return c
    return None


def get_num_cat_cols(df):
    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = df.select_dtypes(include=["object", "category", "bool"]).columns.tolist()
    return num_cols, cat_cols


def encode_binary_target(series: pd.Series) -> Optional[pd.Series]:
    # Try to convert a 2-class target to 0/1 for correlation; return None if impossible
    if series.nunique(dropna=True) != 2:
        return None
    s = series.astype(str).str.lower()
    mapping_yes = {"yes", "true", "1", "y", "churned"}
    mapping_no = {"no", "false", "0", "n", "retained"}
    if set(s.unique()) <= (mapping_yes | mapping_no):
        return s.map(lambda v: 1 if v in mapping_yes else 0)
    # fallback: category codes by frequency (minority as 1)
    counts = series.value_counts()
    if len(counts) == 2:
        pos = counts.idxmin()
        return series.eq(pos).astype(int)
    return None


def find_present_columns(df: pd.DataFrame, candidates: list[str]) -> list[str]:
    """Return columns from candidates that exist in df (case-insensitive match)."""
    actual_by_lower = {c.lower(): c for c in df.columns}
    found = []
    for cand in candidates:
        low = cand.lower()
        if low in actual_by_lower:
            found.append(actual_by_lower[low])
    return found


def churn_rate_by_category(df: pd.DataFrame, target: str, cat_col: str, min_count: int = 30) -> pd.DataFrame:
    """Return churn rate (%) and counts by category, filtered by min_count."""
    y = encode_binary_target(df[target])
    if y is None:
        return pd.DataFrame(columns=[cat_col, "churn_rate_%", "count"])  # empty
    tmp = df[[cat_col]].copy()
    tmp["__y__"] = y
    grp = tmp.groupby(cat_col)["__y__"]
    rates = (grp.mean() * 100).rename("churn_rate_%")
    counts = grp.count().rename("count")
    out = pd.concat([rates, counts], axis=1).sort_values("churn_rate_%", ascending=False)
    out = out[out["count"] >= min_count]
    out.index.name = cat_col
    return out.reset_index()


# --- Sidebar: dataset (Kaggle-only, specific to this project) ------------
st.sidebar.title("Dataset")
try:
    df, loaded_path = load_kaggle_dataset()
    st.sidebar.success("Loaded via KaggleHub")
    st.sidebar.caption(f"File: {loaded_path}")
except Exception as e:
    st.sidebar.error(f"Failed to load Kaggle dataset: {e}")
    st.stop()

st.sidebar.markdown("---")
auto_drop_id = st.sidebar.checkbox("Auto-drop ID columns (CustomerID)", value=True)

# --- Main app ------------------------------------------------------------
st.title("Customer Churn — EDA Dashboard")

if df is None:
    st.warning("No data loaded yet.")
    st.stop()

# Align with notebook: drop CustomerID
if auto_drop_id and "CustomerID" in df.columns:
    df = df.drop(columns=["CustomerID"])  # in-place copy not needed since we reassign

# Basic info
st.header("Dataset overview")
col1, col2, col3 = st.columns([2, 1, 1])
with col1:
    st.subheader("Preview")
    st.dataframe(df.head(100))
with col2:
    st.write("\n")
    st.metric("Rows", df.shape[0])
    st.metric("Columns", df.shape[1])
with col3:
    if loaded_path:
        st.caption(f"Loaded from: {loaded_path}")

st.subheader("Data types & missing values")
missing_counts = df.isnull().sum().sort_values(ascending=False)
missing_percent = (missing_counts / len(df) * 100).round(2)
missing_df = pd.DataFrame({"n_missing": missing_counts, "percent": missing_percent})
st.dataframe(missing_df[missing_df["n_missing"] > 0])

st.write(f"Duplicate rows: {int(df.duplicated().sum())}")

# Detect target (specific default to 'Churn')
target = "Churn" if "Churn" in df.columns else detect_target(df)
if target:
    st.subheader(f"Target detected: `{target}`")
    tgt_counts = df[target].value_counts(dropna=False)
    # KPI cards
    total_customers = int(len(df))
    churn_label_counts = tgt_counts.to_dict()
    # try encoding to compute churn rate
    y_enc = encode_binary_target(df[target])
    if y_enc is not None:
        churn_rate = float((y_enc.mean() * 100).round(2))
        churned = int(y_enc.sum())
        retained = int(total_customers - churned)
    else:
        churn_rate = None
        churned = None
        retained = None
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Total customers", total_customers)
    if churned is not None:
        k2.metric("Churned", churned)
        k3.metric("Retained", retained)
        k4.metric("Churn rate", f"{churn_rate}%")
    st.bar_chart(tgt_counts)
    st.write(pd.DataFrame({"count": tgt_counts}))
else:
    st.info("No obvious target column detected (no column name contains 'churn').")

num_cols, cat_cols = get_num_cat_cols(df)

# Numeric summaries
st.header("Numeric feature exploration")
if len(num_cols) == 0:
    st.info("No numeric columns detected.")
else:
    st.subheader("Summary statistics")
    st.dataframe(df[num_cols].describe().T)

    # Histograms
    st.subheader("Distributions (histograms)")
    cols = num_cols
    per_row = st.sidebar.slider("Numeric plots per row", 1, 4, 3)
    rows = (len(cols) + per_row - 1) // per_row
    fig, axes = plt.subplots(rows, per_row, figsize=(5*per_row, 3*rows))
    if hasattr(axes, "ravel"):
        axes = axes.ravel()
    else:
        axes = np.array([axes])
    i = -1
    for i, c in enumerate(cols):
        sns.histplot(df[c].dropna(), kde=True, ax=axes[i], color="C0")
        axes[i].set_title(c)
    for j in range(i+1, len(axes)):
        try:
            axes[j].axis('off')
        except Exception:
            pass
    st.pyplot(fig)

    # Boxplots
    st.subheader("Boxplots (numeric features)")
    height = int(max(2, len(num_cols)*0.25 + 1))
    fig2, ax2 = plt.subplots(figsize=(12, height))
    sns.boxplot(data=df[num_cols], orient="h", ax=ax2)
    st.pyplot(fig2)

    # Outlier counts (IQR)
    st.subheader("Outlier counts (IQR rule)")
    outlier_counts = {}
    for c in num_cols:
        q1 = df[c].quantile(0.25)
        q3 = df[c].quantile(0.75)
        iqr = q3 - q1
        low = q1 - 1.5*iqr
        high = q3 + 1.5*iqr
        outlier_counts[c] = int(((df[c] < low) | (df[c] > high)).sum())
    out_df = pd.Series(outlier_counts, name="outlier_count").sort_values(ascending=False).to_frame()
    st.dataframe(out_df.head(50))

# Categorical exploration (dataset-specific)
st.header("Churn rate by key segments (dataset-specific)")
if target:
    curated_cats = [
        "Contract", "InternetService", "PaymentMethod", "SeniorCitizen", "Gender", "Partner",
        "Dependents", "TechSupport", "OnlineSecurity", "MultipleLines", "PhoneService",
        "DeviceProtection", "StreamingTV", "StreamingMovies"
    ]
    present_cats = find_present_columns(df, curated_cats)
    if len(present_cats) == 0:
        st.info("No curated categorical columns found in this dataset.")
    else:
        # Show up to 6 segment charts (2 columns layout)
        cols = st.columns(2)
        seg_insights = []
        for idx, cat_col in enumerate(present_cats[:6]):
            seg_df = churn_rate_by_category(df, target, cat_col, min_count=30)
            if seg_df.empty:
                continue
            with cols[idx % 2]:
                st.subheader(f"{cat_col} — churn rate by level")
                st.bar_chart(seg_df.set_index(cat_col)["churn_rate_%"])  # bar of churn rates
                st.dataframe(seg_df)
                # keep top category for conclusions
                top_row = seg_df.iloc[0]
                seg_insights.append((cat_col, str(top_row[cat_col]), float(top_row["churn_rate_%"]), int(top_row["count"])) )
else:
    st.info("Churn target not detected — segment churn analysis requires a binary target.")

# Correlation
st.header("Correlation matrix (numeric)")
if len(num_cols) > 1:
    corr = df[num_cols].corr()
    fig4, ax4 = plt.subplots(figsize=(10, 8))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="RdBu_r", center=0, ax=ax4)
    st.pyplot(fig4)
    st.subheader("Top absolute correlations")
    top_corr = (corr.abs().unstack()
                .sort_values(ascending=False)
                .drop_duplicates()
                .reset_index())
    top_corr.columns = ["feature_1", "feature_2", "abs_corr"]
    top_corr = top_corr[top_corr["feature_1"] != top_corr["feature_2"]]
    st.dataframe(top_corr.head(20))
else:
    st.info("Not enough numeric columns to compute correlations.")

# Numeric by target (aligned with notebook)
if target and len(num_cols) > 0:
    st.header("Numeric features by target")
    cols_to_show = st.multiselect("Choose numeric features for boxplots", num_cols[:min(50, len(num_cols))], default=num_cols[:min(6, len(num_cols))])
    for c in cols_to_show:
        fig, ax = plt.subplots(figsize=(6, 3))
        sns.boxplot(x=target, y=c, data=df, ax=ax)
        ax.set_title(f"{c} by {target}")
        st.pyplot(fig)

# Business KPIs and churn analysis --------------------------------------------------
st.header("Business KPIs and churn analysis")
if target:
    y_enc = encode_binary_target(df[target])
    if y_enc is not None:
        churn_rate = float((y_enc.mean() * 100).round(2))
        st.subheader("Overall churn rate")
        st.write(f"Overall churn rate: {churn_rate}%")

        # Numeric drivers (point-biserial via corr with encoded target)
        st.subheader("Top numeric drivers correlated with churn (|corr|)")
        if len(num_cols):
            driver_corr = df[num_cols].corrwith(y_enc)
            top_drivers = driver_corr.abs().sort_values(ascending=False).head(10)
            st.bar_chart(top_drivers)
            st.write(top_drivers.to_frame(name="abs_corr"))

        # Churn rate by category (choose one)
        if len(cat_cols):
            st.subheader("Churn rate by category")
            cat_for_churn = st.selectbox("Select a categorical feature", cat_cols, key="cat_churn")
            churn_by_cat = df.groupby(cat_for_churn)[target].apply(lambda s: encode_binary_target(s).mean() if encode_binary_target(s) is not None else np.nan)
            churn_by_cat = (churn_by_cat * 100).sort_values(ascending=False)
            st.bar_chart(churn_by_cat.dropna())
            st.write((churn_by_cat.dropna()).to_frame(name="churn_rate_%"))
    else:
        st.info("Churn column is not binary; KPI analysis requires a binary target.")

# Conclusions & summary ---------------------------------------------------
st.header("Conclusions & suggested next steps")
conclusions = []
# class balance and KPIs
if target:
    y_enc_all = encode_binary_target(df[target])
    if y_enc_all is not None:
        counts = df[target].value_counts()
        majority_pct = (counts.max() / counts.sum() * 100).round(2)
        churn_rate = (y_enc_all.mean() * 100).round(2)
        conclusions.append(f"Target: `{target}` — class distribution {counts.to_dict()} (majority {majority_pct}%), overall churn rate {churn_rate}%.")
    else:
        conclusions.append(f"Target detected (`{target}`) but not binary — convert to binary for churn modeling.")
else:
    conclusions.append("No target column named like 'churn' detected.")

# missing
missing_cols = missing_counts[missing_counts > 0]
if len(missing_cols):
    conclusions.append(f"Missing values in {len(missing_cols)} columns — impute numerics (median) and categoricals (most frequent or 'Missing').")
else:
    conclusions.append("No missing values detected.")
# duplicates
if int(df.duplicated().sum()) > 0:
    conclusions.append("Duplicate rows present — consider removing duplicates.")
# numeric skew/outliers
if len(num_cols):
    skewed = df[num_cols].skew().abs().sort_values(ascending=False).head(5)
    conclusions.append(f"Top skewed numeric features (abs skew): {skewed.to_dict()} — consider log transforms or robust scaling.")
# correlations
if len(num_cols) > 1:
    corr_for_concl = df[num_cols].corr()
    top_corr = (corr_for_concl.abs().unstack().sort_values(ascending=False).drop_duplicates().reset_index())
    top_corr.columns = ["feature_1", "feature_2", "abs_corr"]
    top_corr = top_corr[top_corr["feature_1"] != top_corr["feature_2"]]
    if not top_corr.empty and top_corr["abs_corr"].max() > 0.8:
        conclusions.append("Some numeric features are highly correlated (|corr| > 0.8) — drop/reduce multicollinearity or use regularization.")
# categorical high-cardinality
high_card = [c for c in cat_cols if df[c].nunique() > 50]
if len(high_card):
    conclusions.append(f"High-cardinality categoricals: {high_card} — prefer target encoding or embeddings.")
# top risky segments
if target and 'seg_insights' in locals() and len(seg_insights):
    seg_insights_sorted = sorted(seg_insights, key=lambda x: x[2], reverse=True)[:3]
    for cat_col, level, rate, count in seg_insights_sorted:
        conclusions.append(f"Segment at risk: {cat_col} = {level} — churn rate {rate:.1f}% (n={count}).")

# Numeric drivers also contribute to conclusions
if target and len(num_cols):
    y_enc_for_drv = encode_binary_target(df[target])
    if y_enc_for_drv is not None:
        driver_corr = df[num_cols].corrwith(y_enc_for_drv).abs().sort_values(ascending=False)
        for feat, val in driver_corr.head(3).items():
            conclusions.append(f"Top numeric driver: {feat} (|corr| = {val:.2f}).")

for p in conclusions:
    st.write("- ", p)

# Downloadable EDA summary
eda_summary = {
    "rows": int(df.shape[0]),
    "cols": int(df.shape[1]),
    "num_cols": num_cols,
    "cat_cols": cat_cols,
    "missing": missing_counts[missing_counts > 0].to_dict(),
    "duplicates": int(df.duplicated().sum()),
}
if target:
    y_enc_all = encode_binary_target(df[target])
    if y_enc_all is not None:
        eda_summary["target"] = target
        eda_summary["class_distribution"] = df[target].value_counts().to_dict()
        eda_summary["churn_rate_percent"] = float((y_enc_all.mean() * 100).round(2))

import json
st.download_button("Download EDA summary (JSON)", data=json.dumps(eda_summary, indent=2), file_name="eda_summary.json", mime="application/json")

st.markdown("---")
st.write("Suggested immediate next steps:")
st.write("1) Finalize cleaning (drop duplicates, impute missing). 2) Encode categorical features (one-hot low-cardinality; target/ordinal for high-cardinality). 3) Handle class imbalance (class weights, resampling). 4) Train baseline models (logistic regression, random forest) with CV and metrics (ROC AUC, precision/recall).")

st.caption("Generated by Customer Churn EDA Dashboard — aligned with Data Analysis notebook.")
