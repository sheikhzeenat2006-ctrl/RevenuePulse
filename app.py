import io
from io import BytesIO
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st

from student_features import (
    clean_data, revenue_forecasting, deposit_profitability,
    branch_revenue_ratios, correlation_heatmap, chart_gallery,
    automatic_business_insights, anomaly_detection,
    generate_html_report, generate_pdf_report, run_unit_tests,
    bar_chart, donut_chart, line_chart, top_share_points, fmt_inr
)

st.set_page_config(
    page_title="RevenuePulse AI",
    page_icon="💹",
    layout="wide"
)

# ---------- THEME (dark) ----------
st.markdown("""
<style>
.stApp {
    background: linear-gradient(135deg, #0b1120, #111827);
}
[data-testid="stSidebar"] {
    background-color: #0f172a;
    border-right: 1px solid #1f2937;
}
[data-testid="stSidebar"] * {
    color: #e5e7eb !important;
}
.hero {
    background: linear-gradient(120deg, #064e3b, #10b981);
    padding: 28px;
    border-radius: 18px;
    color: white;
    margin-bottom: 22px;
}
.hero h1 { color: white; }
.hero p { color: #d1fae5; }
.kpi {
    background: #111827;
    padding: 18px;
    border-radius: 14px;
    border: 1px solid #1f2937;
    box-shadow: 0 4px 12px #00000040;
}
.kpi-label { color: #9ca3af; font-size: 13px; }
.kpi-value { color: #10b981; font-size: 25px; font-weight: 700; }
</style>
""", unsafe_allow_html=True)


# ---------- SAMPLE DATA ----------
@st.cache_data
def generate_sample_data(n=1500):
    rng = np.random.default_rng(42)

    branches = [
        "Nagpur Central", "Pune City", "Mumbai West",
        "Nashik Main", "Aurangabad", "Delhi Central"
    ]
    deposit_types = [
        "Savings", "Current", "Fixed Deposit", "Recurring Deposit"
    ]
    revenue_sources = [
        "Interest Income", "Processing Fees",
        "Service Charges", "Commissions", "Investment Income"
    ]
    customer_segments = ["Retail", "SME", "Corporate", "Premium"]
    channels = ["Branch", "Mobile Banking", "Internet Banking", "ATM"]

    dates = pd.to_datetime(
        rng.choice(pd.date_range("2025-01-01", "2026-09-30"), n)
    )

    deposit_amount = np.round(
        rng.lognormal(mean=11.5, sigma=0.85, size=n), 2
    )

    revenue_rates = {
        "Interest Income": 0.065,
        "Processing Fees": 0.008,
        "Service Charges": 0.004,
        "Commissions": 0.012,
        "Investment Income": 0.035
    }

    deposit_type = rng.choice(
        deposit_types, n, p=[0.40, 0.20, 0.27, 0.13]
    )
    revenue_source = rng.choice(
        revenue_sources, n, p=[0.45, 0.17, 0.16, 0.12, 0.10]
    )

    rate = np.array([revenue_rates[s] for s in revenue_source])
    revenue = np.maximum(
        50, deposit_amount * rate * rng.uniform(0.65, 1.35, n)
    )

    # Synthetic estimated funding/operating cost.
    costs = revenue * rng.uniform(0.15, 0.65, n)

    return pd.DataFrame({
        "Transaction_ID": [f"RP-{i:05d}" for i in range(1, n + 1)],
        "Date": dates,
        "Branch": rng.choice(branches, n),
        "Deposit_Type": deposit_type,
        "Revenue_Source": revenue_source,
        "Customer_Segment": rng.choice(customer_segments, n),
        "Channel": rng.choice(channels, n),
        "Deposit_Amount_INR": np.round(deposit_amount, 2),
        "Revenue_INR": np.round(revenue, 2),
        "Estimated_Cost_INR": np.round(costs, 2)
    })


def money_inr(value):
    if pd.isna(value):
        return "N/A"
    return fmt_inr(value)


def kpi(label, value):
    st.markdown(
        f'<div class="kpi"><div class="kpi-label">{label}</div>'
        f'<div class="kpi-value">{value}</div></div>',
        unsafe_allow_html=True
    )


def show(fig, points):
    """Show a chart and 2-3 explanation pointers below it."""
    st.pyplot(fig)
    plt.close(fig)
    for point in points:
        st.markdown(f"- {point}")


def excel_bytes(data):
    output = BytesIO()
    with pd.ExcelWriter(output, engine="openpyxl") as writer:
        data.to_excel(writer, index=False, sheet_name="Revenue_Data")
    return output.getvalue()


# ---------- HEADER ----------
st.markdown("""
<div class="hero">
    <h1>💹 RevenuePulse AI</h1>
    <p>Bank revenue, deposit performance and financial intelligence.</p>
</div>
""", unsafe_allow_html=True)

st.sidebar.title("◈ RevenuePulse AI")
st.sidebar.caption("BANKING INTELLIGENCE")

page = st.sidebar.radio(
    "Navigation",
    ["Revenue Overview", "Revenue Sources", "Deposit Analysis",
     "Branch Performance", "Forecasting", "Profitability",
     "Charts & Correlation", "Insights & Anomalies",
     "Explore Data", "Data Quality", "Export Center", "Unit Tests"]
)

uploaded = st.sidebar.file_uploader(
    "Upload banking data",
    type=["csv", "xlsx", "xls"]
)

# ---------- LOAD DATA ----------
if uploaded:
    try:
        if Path(uploaded.name).suffix.lower() == ".csv":
            df = pd.read_csv(uploaded)
        else:
            df = pd.read_excel(uploaded)
        st.sidebar.success(f"Loaded {len(df):,} records")
    except Exception as error:
        st.error(f"Could not read file: {error}")
        st.stop()
else:
    df = generate_sample_data()
    st.sidebar.info("Using 1,500 fictional sample records.")

# copy so the cached sample data is never modified
df = df.copy()

if df.empty:
    st.warning("No records are available.")
    st.stop()

if st.sidebar.checkbox("Apply advanced data cleaning"):
    df = clean_data(df)

# ---------- NUMERIC VALIDATION ----------
for col in [
    "Revenue_INR", "Deposit_Amount_INR", "Estimated_Cost_INR"
]:
    if col in df.columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")

if "Date" in df.columns:
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")

# ---------- FILTERS ----------
st.sidebar.markdown("### Filters")

if "Branch" in df.columns:
    options = sorted(df["Branch"].dropna().astype(str).unique())
    selected_branches = st.sidebar.multiselect(
        "Branch", options, default=options
    )
    df = df[df["Branch"].astype(str).isin(selected_branches)]

if "Deposit_Type" in df.columns:
    options = sorted(df["Deposit_Type"].dropna().astype(str).unique())
    selected_deposits = st.sidebar.multiselect(
        "Deposit type", options, default=options
    )
    df = df[df["Deposit_Type"].astype(str).isin(selected_deposits)]

if "Revenue_Source" in df.columns:
    options = sorted(df["Revenue_Source"].dropna().astype(str).unique())
    selected_sources = st.sidebar.multiselect(
        "Revenue source", options, default=options
    )
    df = df[df["Revenue_Source"].astype(str).isin(selected_sources)]

if df.empty:
    st.warning("No records match your filters.")
    st.stop()


# ---------- METRICS ----------
total_revenue = (
    df["Revenue_INR"].sum()
    if "Revenue_INR" in df.columns else np.nan
)
total_deposits = (
    df["Deposit_Amount_INR"].sum()
    if "Deposit_Amount_INR" in df.columns else np.nan
)
total_cost = (
    df["Estimated_Cost_INR"].sum()
    if "Estimated_Cost_INR" in df.columns else np.nan
)
net_estimated = (
    total_revenue - total_cost
    if pd.notna(total_revenue) and pd.notna(total_cost)
    else np.nan
)
revenue_to_deposit = (
    total_revenue / total_deposits * 100
    if pd.notna(total_revenue) and pd.notna(total_deposits)
    and total_deposits != 0 else np.nan
)


# ---------- REVENUE OVERVIEW ----------
if page == "Revenue Overview":
    st.subheader("Bank Revenue Overview")

    cols = st.columns(4)
    metrics = [
        ("Total Revenue", money_inr(total_revenue)),
        ("Total Deposits", money_inr(total_deposits)),
        ("Estimated Net Revenue", money_inr(net_estimated)),
        (
            "Revenue / Deposit",
            f"{revenue_to_deposit:.2f}%"
            if pd.notna(revenue_to_deposit) else "N/A"
        )
    ]

    for col, (label, value) in zip(cols, metrics):
        with col:
            kpi(label, value)

    st.write("")
    left, right = st.columns(2)

    with left:
        if {"Revenue_Source", "Revenue_INR"}.issubset(df.columns):
            s = df.groupby("Revenue_Source")["Revenue_INR"].sum()
            show(
                bar_chart(s, "Revenue by Source", "Revenue (INR)"),
                top_share_points(s, "revenue source")
            )

    with right:
        if {"Deposit_Type", "Deposit_Amount_INR"}.issubset(df.columns):
            d = df.groupby("Deposit_Type")["Deposit_Amount_INR"].sum()
            show(
                donut_chart(d, "Deposits by Category"),
                top_share_points(d, "deposit category", "deposits")
            )

    if {"Date", "Revenue_INR"}.issubset(df.columns):
        monthly = (
            df.dropna(subset=["Date"])
            .set_index("Date")["Revenue_INR"]
            .resample("MS").sum()
        )
        if not monthly.empty:
            show(
                line_chart(
                    monthly, "Monthly Revenue Trend", "Revenue (INR)"
                ),
                [
                    f"Peak month: {monthly.idxmax():%b %Y} "
                    f"({fmt_inr(monthly.max())}).",
                    f"Lowest month: {monthly.idxmin():%b %Y} "
                    f"({fmt_inr(monthly.min())}).",
                    f"Average monthly revenue: "
                    f"{fmt_inr(monthly.mean())}."
                ]
            )

    if {"Branch", "Revenue_INR"}.issubset(df.columns):
        b = df.groupby("Branch")["Revenue_INR"].sum()
        show(
            bar_chart(b, "Revenue by Branch", "Revenue (INR)"),
            top_share_points(b, "branch")
        )


# ---------- REVENUE SOURCES ----------
elif page == "Revenue Sources":
    st.subheader("Revenue Source Analysis")

    if {"Revenue_Source", "Revenue_INR"}.issubset(df.columns):
        s = df.groupby("Revenue_Source")["Revenue_INR"].sum()
        show(
            donut_chart(s, "Revenue Share by Source"),
            top_share_points(s, "revenue source")
        )
    else:
        st.warning("Required columns: Revenue_Source, Revenue_INR.")


# ---------- DEPOSIT ANALYSIS ----------
elif page == "Deposit Analysis":
    st.subheader("Deposit Portfolio Analysis")

    if {"Deposit_Type", "Deposit_Amount_INR"}.issubset(df.columns):
        d = df.groupby("Deposit_Type")["Deposit_Amount_INR"].sum()
        show(
            donut_chart(d, "Deposit Portfolio Share"),
            top_share_points(d, "deposit category", "deposits")
        )
    else:
        st.warning("Required columns: Deposit_Type, Deposit_Amount_INR.")


# ---------- BRANCH PERFORMANCE ----------
elif page == "Branch Performance":
    st.subheader("Branch-Wise Performance")

    if {"Branch", "Revenue_INR"}.issubset(df.columns):
        b = df.groupby("Branch")["Revenue_INR"].sum()
        show(
            bar_chart(b, "Branch Revenue", "Revenue (INR)"),
            top_share_points(b, "branch")
        )
    else:
        st.warning("Required columns: Branch, Revenue_INR.")


# ---------- FORECASTING ----------
elif page == "Forecasting":
    st.subheader("Revenue Forecasting")
    months = st.slider("Months to forecast", 1, 12, 3)

    try:
        forecast = revenue_forecasting(df, months)
        s = forecast.set_index("Month")["Forecast_Revenue_INR"]
        trend = "upward" if s.iloc[-1] > s.iloc[0] else "downward"
        show(
            line_chart(s, "Revenue Forecast", "Revenue (INR)"),
            [
                f"Forecast trend is {trend} over the next "
                f"{months} month(s).",
                f"Expected revenue in {s.index[-1]:%b %Y}: "
                f"{fmt_inr(s.iloc[-1])}.",
                "Simple linear trend, not a guaranteed prediction."
            ]
        )
    except ValueError as error:
        st.warning(str(error))


# ---------- PROFITABILITY ----------
elif page == "Profitability":
    st.subheader("Deposit Profitability")

    try:
        _, comp = deposit_profitability(df)
        if not comp.empty:
            profit = comp.set_index(comp.columns[0])["Total_Profit"]
            show(
                bar_chart(
                    profit, "Estimated Profit by Category",
                    "Profit (INR)"
                ),
                top_share_points(profit, "category", "profit")
            )
    except ValueError as error:
        st.warning(str(error))

    try:
        ratio = (
            branch_revenue_ratios(df)
            .set_index("Branch")["Ratio_Percent"].dropna()
        )
        if not ratio.empty:
            show(
                bar_chart(
                    ratio, "Revenue-to-Deposit Ratio by Branch",
                    "Ratio (%)", fmt=lambda v: f"{v:.2f}%"
                ),
                [
                    f"{ratio.idxmax()} has the best ratio "
                    f"({ratio.max():.2f}%).",
                    f"{ratio.idxmin()} has the lowest ratio "
                    f"({ratio.min():.2f}%)."
                ]
            )
    except ValueError as error:
        st.warning(str(error))


# ---------- CHARTS & CORRELATION ----------
elif page == "Charts & Correlation":
    st.subheader("Chart Gallery")

    for title, fig in chart_gallery(df):
        st.pyplot(fig)
        plt.close(fig)

    st.markdown("#### Correlation Heatmap")
    try:
        corr, fig = correlation_heatmap(df)
        show(fig, [
            "Values near +1 mean two columns move together; "
            "near -1 means they move opposite.",
            "Revenue and deposit amount are usually strongly "
            "related because revenue is earned on deposits."
        ])
    except ValueError as error:
        st.warning(str(error))


# ---------- INSIGHTS & ANOMALIES ----------
elif page == "Insights & Anomalies":
    st.subheader("Automatic Insights")
    for item in automatic_business_insights(df):
        st.markdown(f"- {item}")

    st.markdown("#### Anomaly Detection (IQR method)")
    try:
        anomalies = anomaly_detection(df)
        st.caption(f"{len(anomalies):,} flagged records")
        if "Branch" in anomalies.columns and not anomalies.empty:
            counts = anomalies.groupby("Branch").size()
            show(
                bar_chart(
                    counts, "Anomalies by Branch", "Flagged records",
                    fmt=lambda v: f"{int(v)}"
                ),
                [
                    f"{counts.idxmax()} has the most flagged records "
                    f"({int(counts.max())}).",
                    "Flags use the IQR rule on revenue and "
                    "deposit amount."
                ]
            )
        elif anomalies.empty:
            st.success("No anomalies detected.")
    except ValueError as error:
        st.warning(str(error))


# ---------- EXPLORE DATA ----------
elif page == "Explore Data":
    st.subheader("Explore Banking Records")

    query = st.text_input("Search visible dataset values")
    view = df.copy()

    if query:
        mask = view.astype(str).apply(
            lambda col: col.str.contains(
                query, case=False, na=False
            )
        ).any(axis=1)
        view = view[mask]

    st.caption(f"{len(view):,} matching records")
    st.dataframe(view, use_container_width=True, height=450)
    st.markdown("#### Statistical Summary")
    st.dataframe(view.describe(include="all").T, use_container_width=True)


# ---------- DATA QUALITY ----------
elif page == "Data Quality":
    st.subheader("Data Quality Monitor")

    c1, c2, c3 = st.columns(3)
    with c1:
        kpi("Records", f"{len(df):,}")
    with c2:
        kpi("Columns", f"{len(df.columns):,}")
    with c3:
        kpi("Duplicate Rows", f"{df.duplicated().sum():,}")

    st.write("")
    missing = df.isna().sum()
    missing = missing[missing > 0]

    if not missing.empty:
        show(
            bar_chart(
                missing, "Missing Values by Column", "Missing count",
                fmt=lambda v: f"{int(v)}"
            ),
            [
                f"{missing.idxmax()} has the most missing values "
                f"({int(missing.max())}).",
                f"{len(missing)} column(s) have missing data."
            ]
        )
    else:
        st.success("No missing values detected.")

    with st.expander("Column profile"):
        profile = pd.DataFrame({
            "Column": df.columns,
            "Data_Type": [str(df[c].dtype) for c in df.columns],
            "Missing_Values": [int(df[c].isna().sum()) for c in df.columns],
            "Unique_Values": [df[c].nunique() for c in df.columns]
        })
        st.dataframe(profile, use_container_width=True)


# ---------- EXPORT CENTER ----------
elif page == "Export Center":
    st.subheader("Export Center")
    st.write("Export the currently filtered banking dataset.")

    st.download_button(
        "Download CSV",
        data=df.to_csv(index=False).encode("utf-8"),
        file_name="revenuepulse_filtered.csv",
        mime="text/csv",
        use_container_width=True
    )

    st.download_button(
        "Download Excel",
        data=excel_bytes(df),
        file_name="revenuepulse_filtered.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        use_container_width=True
    )

    st.download_button(
        "Download HTML Report",
        data=generate_html_report(df),
        file_name="revenuepulse_report.html",
        mime="text/html",
        use_container_width=True
    )

    st.download_button(
        "Download PDF Report",
        data=generate_pdf_report(df),
        file_name="revenuepulse_report.pdf",
        mime="application/pdf",
        use_container_width=True
    )


# ---------- UNIT TESTS ----------
elif page == "Unit Tests":
    st.subheader("Unit Tests")

    if st.button("Run tests"):
        stream = io.StringIO()
        result = run_unit_tests(stream)
        message = (
            f"{result.testsRun} tests run, "
            f"{len(result.failures) + len(result.errors)} failed"
        )
        if result.wasSuccessful():
            st.success(message)
        else:
            st.error(message)
        st.code(stream.getvalue())


st.divider()
st.caption(
    "RevenuePulse AI | Educational project | "
    "All generated records are fictional, not actual bank results."
)