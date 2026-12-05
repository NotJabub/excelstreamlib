import io
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
import seaborn as sns
import scipy.stats as stats

# File Upload
uploaded_file = st.file_uploader("Upload one or more CSV files", type=["csv", "xlsc", "xlsx"], accept_multiple_files=True)

if not uploaded_file:
    st.warning("Please upload at least one file to begin.")
    st.stop()

dfs = []
for file in uploaded_file:
    try:
        if file.name.endswith('.csv'):
            df = pd.read_csv(file)
        elif file.name.endswith(('.xls', '.xlsx')):
            df = pd.read_excel(file)
        else:
            st.error(f"Unsupported file format: {file.name}")
            continue
        dfs.append(df)
    except Exception as e:
        st.error(f"Error reading {file.name}: {e}")
        
df = pd.concat(dfs, ignore_index=True)

# Filter Data with 3 criteria
all_columns = list(df.columns)
numeric_columns = df.select_dtypes(include=[np.number]).columns.tolist()

# Detecting numeric columns for filtering
for col in all_columns:
    if col not in numeric_columns and col != "_source_file":
      converted = pd.to_numeric(df[col], errors='coerce')
      if converted.notna().sum() > len(df) * 0.5: # If more than 50% can be converted to numeric
        df[col] = converted
        numeric_columns.append(col)
        
    if not numeric_columns:
     st.warning("No numeric columns found for filtering.")
     st.stop()
    col_interest = st.selectbox("Select a numeric column for Benford analysis", options = numeric_columns, index = 0)
    
    st.markdown("**Filter Crtieria (3 critria applied)**")
    f_col1, fcol2, f_col3 = st.columns(3)
    
    filtered_df = df.copy()

# Categorical Filter (1)
cat_cols = [c for c in all_cols if c not in numeric_cols]
with f_col1:
    crit1_col = st.selectbox("Criterion 1 Column (Category/Filter)", options=cat_cols if cat_cols else all_cols)
    unique_vals = sorted(filtered_df[crit1_col].dropna().astype(str).unique().tolist())
    selected_vals = st.multiselect(
        f"Filter {crit1_col} values (leave empty for all)",
        options=unique_vals,
        default=[],
    )
    if selected_vals:
        filtered_df = filtered_df[filtered_df[crit1_col].astype(str).isin(selected_vals)]

  
# Numeric Range Filter (2)
with f_col2:
    s_num = pd.to_numeric(filtered_df[col_interest], errors="coerce").dropna()
    if not s_num.empty and s_num.min() != s_num.max():
        min_v, max_v = float(s_num.min()), float(s_num.max())
        rng = st.slider(
            f"Criterion 2: {col_interest} Range",
            min_value=min_v,
            max_value=max_v,
            value=(min_v, max_v),
        )
        filtered_df = filtered_df[
            pd.to_numeric(filtered_df[col_interest], errors="coerce").between(rng[0], rng[1], inclusive="both")
        ]
    else:
        st.info(f"Not enough range variation in `{col_interest}` for slider.")


# Minimum Absolute Magnitude Threshold Filter (3)
with f_col3:
    min_abs_val = st.number_input(
        f"Criterion 3: Minimum |{col_interest}| threshold",
        min_value=0.0,
        value=0.0,
        step=1.0,
    )
    if min_abs_val > 0.0:
        filtered_df = filtered_df[
            pd.to_numeric(filtered_df[col_interest], errors="coerce").abs() >= min_abs_val
        ]

st.write(f"**Filtered Rows:** {len(filtered_df):,} of {len(df):,}")

# Benford & KS Functions (NumPy)

  #first digit
def benford_1st_probs()-> np.ndarray:
    digits = np.arange(1, 10, dtype=float)
    return np.log10(1.0 + 1.0 / digits)

  #2nd digit
def benford_2nd_probs()-> np.ndarray:
    digits = np.arange(10, 100, dtype=float)
    return np.log10(1.0 + 1.0 / (digits + 1))
  
def extract_leading_digit(series: pd.Series, num_digits: int) -> np.ndarray:
  s = pd.to_numeric(series, errors="coerce").dropna()
  s = s[s != 0].abs()

  if s.empty:
    return np.array([], dtype=int)

  extracted = []
  min_value = 10 ** (num_digits - 1)
  max_value = 10 ** num_digits - 1

  for val in s.to_numpy(dtype=float):
    exponent = int(np.floor(np.log10(val)))
    scaled = int(np.floor(val / (10 ** (exponent - (num_digits - 1)))))
    scaled = min(max(scaled, min_value), max_value)
    extracted.append(scaled)

  return np.array(extracted, dtype=int)

def ks_test_numpy(sample_values: np.ndarray, expected_probs: np.ndarray, is_two_digit: bool):
    """
    Compute the Kolmogorov-Smirnov (KS) statistic comparing empirical CDF
    against the theoretical Benford CDF using NumPy.
    """
    n = len(sample_values)
    if n == 0:
        return {
            "n": 0,
            "ks_stat": np.nan,
            "crit_05": np.nan,
            "p_value": np.nan,
            "reject_null_05": False,
            "emp_cdf": np.array([]),
            "exp_cdf": np.cumsum(expected_probs),
            "obs_counts": np.zeros_like(expected_probs),
            "obs_probs": np.zeros_like(expected_probs),
        }

    if is_two_digit:
        categories = np.arange(10, 100)
    else:
        categories = np.arange(1, 10)

    counts = np.array([np.sum(sample_values == c) for c in categories], dtype=float)
    obs_probs = counts / n
    emp_cdf = np.cumsum(obs_probs)
    exp_cdf = np.cumsum(expected_probs)

    # Max absolute difference between empirical and expected CDFs
    ks_stat = float(np.max(np.abs(emp_cdf - exp_cdf)))
    crit_05 = float(1.3581015 / np.sqrt(n))

    # Kolmogorov asymptotic survival function approximation:
    # P(K <= x) ≈ 1 - 2 * sum_{j=1}^inf (-1)^{j-1} exp(-2 j^2 lambda^2), lambda = ks * sqrt(n)
    lam = ks_stat * np.sqrt(n)
    j = np.arange(1, 101, dtype=float)
    alternating = ((-1.0) ** (j - 1)) * np.exp(-2.0 * (j ** 2) * (lam ** 2))
    p_value = float(np.clip(2.0 * np.sum(alternating), 0.0, 1.0))

    return {
        "n": int(n),
        "ks_stat": ks_stat,
        "crit_05": crit_05,
        "p_value": p_value,
        "reject_null_05": bool(ks_stat > crit_05),
        "emp_cdf": emp_cdf,
        "exp_cdf": exp_cdf,
        "obs_counts": counts.astype(int),
        "obs_probs": obs_probs,
    }


@st.cache_data
def load_uploaded_file(file) -> pd.DataFrame:
    name = file.name.lower()
    if name.endswith(".csv"):
        return pd.read_csv(file)
    elif name.endswith((".xlsx", ".xls")):
        return pd.read_excel(file)
    else:
        raise ValueError(f"Unsupported file type: {file.name}")


# Benford Analysis & KS Calculations

digits_1 = extract_leading_digits(filtered_df[col_interest], num_digits=1)
digits_2 = extract_leading_digits(filtered_df[col_interest], num_digits=2)

probs_1 = benford_1st_probs()
probs_2 = benford_2nd_probs()

res_1 = ks_test_numpy(digits_1, probs_1, is_two_digit=False)
res_2 = ks_test_numpy(digits_2, probs_2, is_two_digit=True)

st.divider()
st.subheader("2. Statistical Analysis Results (KS Statistic)")

m1, m2, m3, m4 = st.columns(4)
m1.metric("1st-Digit KS Statistic", f"{res_1['ks_stat']:.4f}" if res_1["n"] > 0 else "N/A")
m2.metric("1st-Digit Critical (α=0.05)", f"{res_1['crit_05']:.4f}" if res_1["n"] > 0 else "N/A")
m3.metric("First 2-Digits KS Statistic", f"{res_2['ks_stat']:.4f}" if res_2["n"] > 0 else "N/A")
m4.metric("First 2-Digits Critical (α=0.05)", f"{res_2['crit_05']:.4f}" if res_2["n"] > 0 else "N/A")

stat_summary_df = pd.DataFrame(
    [
        {
            "Analysis": "First Digit (1–9)",
            "Sample Size (n)": res_1["n"],
            "KS Statistic": round(res_1["ks_stat"], 6) if res_1["n"] > 0 else np.nan,
            "Critical Value (α=0.05)": round(res_1["crit_05"], 6) if res_1["n"] > 0 else np.nan,
            "Approx. p-value": round(res_1["p_value"], 6) if res_1["n"] > 0 else np.nan,
            "Statistically Different (α=0.05)?": "Yes (Reject H0)" if res_1["reject_null_05"] else "No (Fail to Reject H0)",
        },
        {
            "Analysis": "First Two Digits (10–99)",
            "Sample Size (n)": res_2["n"],
            "KS Statistic": round(res_2["ks_stat"], 6) if res_2["n"] > 0 else np.nan,
            "Critical Value (α=0.05)": round(res_2["crit_05"], 6) if res_2["n"] > 0 else np.nan,
            "Approx. p-value": round(res_2["p_value"], 6) if res_2["n"] > 0 else np.nan,
            "Statistically Different (α=0.05)?": "Yes (Reject H0)" if res_2["reject_null_05"] else "No (Fail to Reject H0)",
        },
    ]
)
st.dataframe(stat_summary_df, use_container_width=True)

# Visualize

st.divider()
st.subheader("3. Visualizations: Actual vs. Benford Distribution")

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Plot 1: First Digit Comparison
d1_labels = np.arange(1, 10)
x1 = np.arange(len(d1_labels))
width = 0.38
axes[0].bar(x1 - width / 2, res_1["obs_probs"], width, label="Actual Proportion")
axes[0].bar(x1 + width / 2, probs_1, width, label="Benford Expected")
axes[0].set_title(f"1st Digit Distribution — {col_interest} (KS={res_1['ks_stat']:.4f})")
axes[0].set_xlabel("Leading Digit")
axes[0].set_ylabel("Proportion")
axes[0].set_xticks(x1)
axes[0].set_xticklabels(d1_labels)
axes[0].legend()
axes[0].grid(axis="y", linestyle="--", alpha=0.4)

# Plot 2: First Two Digits Comparison
d2_labels = np.arange(10, 100)
axes[1].plot(d2_labels, res_2["obs_probs"], marker="o", markersize=3, linewidth=1.2, label="Actual Proportion")
axes[1].plot(d2_labels, probs_2, linestyle="--", linewidth=1.8, label="Benford Expected")
axes[1].set_title(f"First 2 Digits Distribution — {col_interest} (KS={res_2['ks_stat']:.4f})")
axes[1].set_xlabel("First Two Digits (10–99)")
axes[1].set_ylabel("Proportion")
axes[1].legend()
axes[1].grid(True, linestyle="--", alpha=0.4)

plt.tight_layout()
st.pyplot(fig)

# Save chart to buffer for download
img_buf = io.BytesIO()
fig.savefig(img_buf, format="png", dpi=200, bbox_inches="tight")
img_buf.seek(0)

# Detailed digit tables
t1, t2 = st.tabs(["1st Digit Table (1–9)", "First Two Digits Table (10–99)"])

table_1_df = pd.DataFrame(
    {
        "Digit": d1_labels,
        "Observed Count": res_1["obs_counts"],
        "Actual Proportion": np.round(res_1["obs_probs"], 6),
        "Benford Proportion": np.round(probs_1, 6),
        "Actual Cum. Prob": np.round(res_1["emp_cdf"], 6),
        "Benford Cum. Prob": np.round(res_1["exp_cdf"], 6),
        "|Diff CDF|": np.round(np.abs(res_1["emp_cdf"] - res_1["exp_cdf"]), 6),
    }
)

table_2_df = pd.DataFrame(
    {
        "Two Digits": d2_labels,
        "Observed Count": res_2["obs_counts"],
        "Actual Proportion": np.round(res_2["obs_probs"], 6),
        "Benford Proportion": np.round(probs_2, 6),
        "Actual Cum. Prob": np.round(res_2["emp_cdf"], 6),
        "Benford Cum. Prob": np.round(res_2["exp_cdf"], 6),
        "|Diff CDF|": np.round(np.abs(res_2["emp_cdf"] - res_2["exp_cdf"]), 6),
    }
)

with t1:
    st.dataframe(table_1_df, use_container_width=True)

with t2:
    st.dataframe(table_2_df, use_container_width=True)

# ---------------------------------------------------------
# Download & Share Section
# ---------------------------------------------------------
st.divider()
st.subheader("4. Download & Share Summary, Visualizations, and Analysis")

d_col1, d_col2, d_col3, d_col4 = st.columns(4)

with d_col1:
    st.download_button(
        label="Download KS Summary (CSV)",
        data=stat_summary_df.to_csv(index=False).encode("utf-8"),
        file_name=f"benford_ks_summary_{col_interest}.csv",
        mime="text/csv",
    )

with d_col2:
    st.download_button(
        label="Download 1st Digit Analysis (CSV)",
        data=table_1_df.to_csv(index=False).encode("utf-8"),
        file_name=f"benford_1st_digit_{col_interest}.csv",
        mime="text/csv",
    )

with d_col3:
    st.download_button(
        label="Download 2-Digit Analysis (CSV)",
        data=table_2_df.to_csv(index=False).encode("utf-8"),
        file_name=f"benford_2_digits_{col_interest}.csv",
        mime="text/csv",
    )

with d_col4:
    st.download_button(
        label="Download Charts (PNG)",
        data=img_buf,
        file_name=f"benford_charts_{col_interest}.png",
        mime="image/png",
    )

share_text = (
    f"Benford Analysis ({col_interest}, n={res_1['n']}): "
    f"1st-Digit KS={res_1['ks_stat']:.4f} (p≈{res_1['p_value']:.4f}); "
    f"First 2-Digits KS={res_2['ks_stat']:.4f} (p≈{res_2['p_value']:.4f})."
)
st.text_input("Shareable Analysis Summary", value=share_text)
