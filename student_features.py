import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from io import BytesIO
from html import escape
import unittest


# ---------- COMMON CHART STYLE ----------

CHART_COLORS = [
    "#2563EB", "#7C3AED", "#DB2777",
    "#059669", "#D97706", "#0891B2",
    "#EA580C", "#4F46E5"
]

TEXT = "#e5e7eb"
BG = "#111827"


def style_chart(fig, ax, title):
    fig.patch.set_facecolor(BG)
    ax.set_facecolor(BG)
    ax.set_title(title, color=TEXT, fontsize=13, pad=14)
    ax.tick_params(colors=TEXT)
    ax.xaxis.label.set_color(TEXT)
    ax.yaxis.label.set_color(TEXT)
    ax.grid(axis="y", alpha=0.2, linestyle="--")
    ax.set_axisbelow(True)
    for spine in ax.spines.values():
        spine.set_color("#374151")


def fmt_inr(value):
    if abs(value) >= 1e7:
        return f"₹{value / 1e7:.2f} Cr"
    if abs(value) >= 1e5:
        return f"₹{value / 1e5:.2f} L"
    return f"₹{value:,.0f}"


# ---------- REUSABLE CHARTS (same palette everywhere) ----------

def bar_chart(series, title, xlabel, fmt=fmt_inr):
    series = series.dropna().sort_values()
    fig, ax = plt.subplots(figsize=(9, 4))
    style_chart(fig, ax, title)
    bars = ax.barh(
        series.index.astype(str), series.values,
        color=[CHART_COLORS[i % len(CHART_COLORS)]
               for i in range(len(series))]
    )
    ax.bar_label(
        bars, labels=[fmt(v) for v in series.values],
        padding=3, fontsize=8, color=TEXT
    )
    ax.set_xlabel(xlabel, color=TEXT)
    ax.margins(x=0.15)
    fig.tight_layout()
    return fig


def donut_chart(series, title):
    series = series.dropna()
    series = series[series > 0].sort_values(ascending=False)
    colors = [CHART_COLORS[i % len(CHART_COLORS)]
              for i in range(len(series))]

    fig, ax = plt.subplots(figsize=(8, 4.5))
    fig.patch.set_facecolor(BG)
    ax.set_facecolor(BG)

    wedges, _, _ = ax.pie(
        series.values, colors=colors, startangle=90,
        autopct="%1.1f%%", pctdistance=0.8,
        wedgeprops=dict(width=0.4, edgecolor=BG),
        textprops=dict(color="white", fontsize=9)
    )
    ax.text(
        0, 0, fmt_inr(series.sum()), ha="center", va="center",
        color=TEXT, fontsize=12, fontweight="bold"
    )
    ax.legend(
        wedges, series.index.astype(str),
        loc="center left", bbox_to_anchor=(1, 0.5),
        facecolor=BG, edgecolor="#374151", labelcolor=TEXT
    )
    ax.set_title(title, color=TEXT, fontsize=13, pad=14)
    fig.tight_layout()
    return fig


def line_chart(series, title, ylabel):
    fig, ax = plt.subplots(figsize=(9, 4))
    style_chart(fig, ax, title)
    ax.plot(
        series.index, series.values, color=CHART_COLORS[1],
        marker="o", linewidth=2.5
    )
    ax.fill_between(
        series.index, series.values,
        color=CHART_COLORS[1], alpha=0.25
    )
    ax.set_ylabel(ylabel, color=TEXT)
    fig.autofmt_xdate()
    fig.tight_layout()
    return fig


def top_share_points(series, name, unit="revenue"):
    """2-3 short explanation points for a chart."""
    series = series.dropna()
    total = series.sum()
    if series.empty or total == 0:
        return ["No data available for this chart."]
    top2 = (
        series.sort_values(ascending=False).head(2).sum() / total * 100
    )
    return [
        f"{series.idxmax()} is the largest {name}: "
        f"{fmt_inr(series.max())} "
        f"({series.max() / total * 100:.1f}% of total).",
        f"{series.idxmin()} is the smallest at "
        f"{fmt_inr(series.min())}.",
        f"Top 2 {name}s together make {top2:.1f}% of total {unit}."
    ]


# 1. ADVANCED DATA CLEANING

def clean_data(df):
    data = df.copy()
    data.columns = data.columns.str.strip()

    for col in data.select_dtypes(include=["object", "string"]).columns:
        data[col] = data[col].apply(
            lambda value: value.strip()
            if isinstance(value, str) else value
        )

    # duplicates are removed AFTER stripping spaces
    data = data.drop_duplicates()

    if "Date" in data.columns:
        data["Date"] = pd.to_datetime(
            data["Date"], errors="coerce"
        )

    for col in [
        "Revenue_INR",
        "Deposit_Amount_INR",
        "Estimated_Cost_INR"
    ]:
        if col in data.columns:
            data[col] = pd.to_numeric(
                data[col].astype(str)
                .str.replace(",", "", regex=False)
                .str.replace("₹", "", regex=False)
                .str.strip(),
                errors="coerce"
            )

    return data.reset_index(drop=True)


# 2. REVENUE FORECASTING

def revenue_forecasting(df, months=3):
    if not {"Date", "Revenue_INR"}.issubset(df.columns):
        raise ValueError(
            "Date and Revenue_INR columns are required."
        )

    data = df[["Date", "Revenue_INR"]].copy()
    data["Date"] = pd.to_datetime(
        data["Date"], errors="coerce"
    )
    data["Revenue_INR"] = pd.to_numeric(
        data["Revenue_INR"], errors="coerce"
    )
    data = data.dropna()

    monthly = (
        data.set_index("Date")["Revenue_INR"]
        .resample("MS").sum()
    )

    if len(monthly) < 2:
        raise ValueError(
            "At least two months of valid revenue data are needed."
        )

    x = np.arange(len(monthly))
    y = monthly.to_numpy()
    slope, intercept = np.polyfit(x, y, 1)

    future_x = np.arange(len(monthly), len(monthly) + months)
    predictions = np.maximum(0, slope * future_x + intercept)

    future_dates = pd.date_range(
        monthly.index[-1] + pd.offsets.MonthBegin(1),
        periods=months,
        freq="MS"
    )

    return pd.DataFrame({
        "Month": future_dates,
        "Forecast_Revenue_INR": predictions.round(2)
    })


# 3. DEPOSIT PROFITABILITY

def deposit_profitability(df):
    required = ["Revenue_INR", "Estimated_Cost_INR"]

    if not all(col in df.columns for col in required):
        raise ValueError(
            "Revenue_INR and Estimated_Cost_INR are required."
        )

    data = df.copy()

    for col in required:
        data[col] = pd.to_numeric(
            data[col], errors="coerce"
        )

    data["Profit_INR"] = (
        data["Revenue_INR"] - data["Estimated_Cost_INR"]
    )

    data["Profit_Margin_Pct"] = np.where(
        data["Revenue_INR"] != 0,
        data["Profit_INR"] / data["Revenue_INR"] * 100,
        np.nan
    )

    group_col = (
        "Deposit_Type" if "Deposit_Type" in data.columns
        else "Branch" if "Branch" in data.columns
        else None
    )

    if group_col is None:
        return data, pd.DataFrame()

    comparison = data.groupby(
        group_col, dropna=False
    ).agg(
        Total_Revenue=("Revenue_INR", "sum"),
        Total_Cost=("Estimated_Cost_INR", "sum"),
        Total_Profit=("Profit_INR", "sum")
    ).reset_index()

    if "Deposit_Amount_INR" in data.columns:
        data["Deposit_Amount_INR"] = pd.to_numeric(
            data["Deposit_Amount_INR"], errors="coerce"
        )
        deposits = data.groupby(
            group_col, dropna=False
        )["Deposit_Amount_INR"].sum().reset_index()

        comparison = comparison.merge(
            deposits, on=group_col, how="left"
        )

    return data, comparison


# 4. BRANCH REVENUE-TO-DEPOSIT RATIO

def branch_revenue_ratios(df):
    required = [
        "Branch", "Revenue_INR", "Deposit_Amount_INR"
    ]

    if not all(col in df.columns for col in required):
        raise ValueError(
            "Branch, Revenue_INR and Deposit_Amount_INR are required."
        )

    data = df.copy()

    for col in ["Revenue_INR", "Deposit_Amount_INR"]:
        data[col] = pd.to_numeric(data[col], errors="coerce")

    result = data.groupby("Branch", dropna=False).agg(
        Total_Revenue=("Revenue_INR", "sum"),
        Total_Deposits=("Deposit_Amount_INR", "sum")
    ).reset_index()

    result["Ratio_Percent"] = (
        result["Total_Revenue"]
        / result["Total_Deposits"].replace(0, np.nan)
        * 100
    ).round(2)

    return result.sort_values(
        "Ratio_Percent", ascending=False, na_position="last"
    )


# 5. CORRELATION HEATMAP

def correlation_heatmap(df):
    numeric = df.select_dtypes(include="number")
    numeric = numeric.loc[:, numeric.nunique(dropna=True) > 1]

    if numeric.shape[1] < 2:
        raise ValueError(
            "At least two varying numeric columns are required."
        )

    correlation = numeric.corr()

    fig, ax = plt.subplots(figsize=(9, 6))
    fig.patch.set_facecolor(BG)
    ax.set_facecolor(BG)
    image = ax.imshow(
        correlation, cmap="coolwarm",
        vmin=-1, vmax=1, aspect="auto"
    )

    ax.set_xticks(range(len(correlation.columns)))
    ax.set_xticklabels(
        correlation.columns, rotation=35, ha="right"
    )
    ax.set_yticks(range(len(correlation.index)))
    ax.set_yticklabels(correlation.index)
    ax.set_title("Financial Correlation Heatmap", color=TEXT)
    ax.tick_params(colors=TEXT)

    for i in range(len(correlation.index)):
        for j in range(len(correlation.columns)):
            value = correlation.iloc[i, j]
            ax.text(
                j, i, f"{value:.2f}",
                ha="center", va="center", fontsize=8,
                color="white" if abs(value) > 0.6 else BG
            )

    cbar = fig.colorbar(image, ax=ax, label="Correlation")
    cbar.ax.yaxis.label.set_color(TEXT)
    cbar.ax.tick_params(colors=TEXT)

    fig.tight_layout()

    return correlation, fig


# Additional colourful charts for the chart gallery

def chart_gallery(df):
    charts = []

    if {"Revenue_Source", "Revenue_INR"}.issubset(df.columns):
        source = df.groupby("Revenue_Source")["Revenue_INR"].sum()
        charts.append((
            "Revenue by Source",
            bar_chart(source, "Revenue by Source", "Revenue (INR)")
        ))

    if {"Date", "Revenue_INR"}.issubset(df.columns):
        data = df[["Date", "Revenue_INR"]].copy()
        data["Date"] = pd.to_datetime(data["Date"], errors="coerce")
        data["Revenue_INR"] = pd.to_numeric(
            data["Revenue_INR"], errors="coerce"
        )
        monthly = (
            data.dropna().set_index("Date")["Revenue_INR"]
            .resample("MS").sum()
        )

        if not monthly.empty:
            charts.append((
                "Monthly Revenue Trend",
                line_chart(
                    monthly, "Monthly Revenue Trend", "Revenue (INR)"
                )
            ))

    if {"Deposit_Type", "Deposit_Amount_INR"}.issubset(df.columns):
        deposits = df.groupby("Deposit_Type")[
            "Deposit_Amount_INR"
        ].sum()
        charts.append((
            "Deposits by Category",
            donut_chart(deposits, "Deposits by Category")
        ))

    if {"Branch", "Revenue_INR"}.issubset(df.columns):
        branch = df.groupby("Branch")["Revenue_INR"].sum()
        charts.append((
            "Branch Revenue Comparison",
            bar_chart(
                branch, "Branch Revenue Comparison", "Revenue (INR)"
            )
        ))

    return charts


# 6. AUTOMATIC BUSINESS INSIGHTS

def automatic_business_insights(df):
    insights = []

    for col, label in [
        ("Revenue_INR", "Total revenue"),
        ("Deposit_Amount_INR", "Total deposits"),
        ("Estimated_Cost_INR", "Total estimated cost")
    ]:
        if col in df.columns:
            values = pd.to_numeric(df[col], errors="coerce")
            insights.append(f"{label}: INR {values.sum():,.2f}")

    if {"Revenue_INR", "Estimated_Cost_INR"}.issubset(df.columns):
        revenue = pd.to_numeric(df["Revenue_INR"], errors="coerce")
        cost = pd.to_numeric(df["Estimated_Cost_INR"], errors="coerce")
        insights.append(
            f"Estimated profit: INR {(revenue - cost).sum():,.2f}"
        )

    if {"Branch", "Revenue_INR"}.issubset(df.columns):
        branch_revenue = df.assign(
            _revenue=pd.to_numeric(df["Revenue_INR"], errors="coerce")
        ).groupby("Branch")["_revenue"].sum()

        if not branch_revenue.empty:
            insights.append(
                f"Highest revenue branch: {branch_revenue.idxmax()}"
            )

    if not insights:
        insights.append("No recognised financial columns were found.")

    insights.append(
        "These insights describe the supplied dataset. "
        "They are not verified bank results or guaranteed predictions."
    )

    return insights


# ANOMALY DETECTION

def anomaly_detection(df):
    data = df.copy()
    numeric_cols = [
        col for col in ["Revenue_INR", "Deposit_Amount_INR"]
        if col in data.columns
    ]

    if not numeric_cols:
        raise ValueError(
            "Revenue_INR or Deposit_Amount_INR is required."
        )

    data["Anomaly_Flag"] = False

    for col in numeric_cols:
        values = pd.to_numeric(data[col], errors="coerce")
        q1 = values.quantile(0.25)
        q3 = values.quantile(0.75)
        iqr = q3 - q1

        if pd.notna(iqr) and iqr > 0:
            flags = (
                (values < q1 - 1.5 * iqr)
                | (values > q3 + 1.5 * iqr)
            )
            data["Anomaly_Flag"] |= flags.fillna(False)

    return data.loc[data["Anomaly_Flag"]].copy()


# 7. HTML AND PDF REPORTS

def generate_html_report(df):
    items = "".join(
        f"<li>{escape(str(item))}</li>"
        for item in automatic_business_insights(df)
    )
    table = df.head(500).to_html(
        index=False, escape=True, border=1
    )

    html = f"""
    <!DOCTYPE html>
    <html>
    <head>
        <meta charset="utf-8">
        <title>RevenuePulse AI Report</title>
        <style>
            body {{ font-family: Arial; margin: 25px; color: #172554; }}
            h1, h2 {{ color: #2563EB; }}
            table {{ border-collapse: collapse; width: 100%; }}
            th, td {{ border: 1px solid #CBD5E1; padding: 6px; }}
            th {{ background: #DBEAFE; }}
            tr:nth-child(even) {{ background: #F8FAFC; }}
        </style>
    </head>
    <body>
        <h1>RevenuePulse AI Report</h1>
        <p>Dataset records: {len(df)}</p>
        <h2>Business Insights</h2>
        <ul>{items}</ul>
        <h2>Dataset Preview (up to 500 records)</h2>
        {table}
        <p>Educational project. Figures are not verified bank results.</p>
    </body>
    </html>
    """
    return html.encode("utf-8")


def generate_pdf_report(df):
    from matplotlib.backends.backend_pdf import PdfPages

    buffer = BytesIO()

    with PdfPages(buffer) as pdf:
        fig, ax = plt.subplots(figsize=(8.27, 11.69))
        fig.patch.set_facecolor("white")
        ax.axis("off")

        lines = [
            "RevenuePulse AI Report",
            "",
            f"Dataset records: {len(df)}",
            "",
            "BUSINESS INSIGHTS",
            ""
        ] + automatic_business_insights(df)

        ax.text(
            0.05, 0.95, "\n".join(lines),
            transform=ax.transAxes, va="top",
            fontsize=11, wrap=True, color="#172554"
        )
        pdf.savefig(fig, bbox_inches="tight")
        plt.close(fig)

        if {"Date", "Revenue_INR"}.issubset(df.columns):
            data = df[["Date", "Revenue_INR"]].copy()
            data["Date"] = pd.to_datetime(data["Date"], errors="coerce")
            data["Revenue_INR"] = pd.to_numeric(
                data["Revenue_INR"], errors="coerce"
            )
            monthly = (
                data.dropna().set_index("Date")["Revenue_INR"]
                .resample("MS").sum()
            )

            if not monthly.empty:
                fig = line_chart(monthly, "Monthly Revenue", "Revenue (INR)")
                pdf.savefig(fig)
                plt.close(fig)

    buffer.seek(0)
    return buffer.getvalue()


# 8. UNIT TESTING

def run_unit_tests(stream=None):
    class RevenuePulseTests(unittest.TestCase):

        def setUp(self):
            self.sample = pd.DataFrame({
                "Date": [
                    "2026-01-01", "2026-02-01", "2026-03-01"
                ],
                "Branch": ["A", "B", "A"],
                "Deposit_Type": ["Savings", "Fixed", "Savings"],
                "Deposit_Amount_INR": [1000, 2000, 1500],
                "Revenue_INR": [100, 200, 150],
                "Estimated_Cost_INR": [40, 50, 60]
            })

        def test_cleaning(self):
            result = clean_data(self.sample)
            self.assertEqual(len(result), 3)

        def test_forecasting(self):
            result = revenue_forecasting(self.sample, 2)
            self.assertEqual(len(result), 2)

        def test_profit(self):
            result, comparison = deposit_profitability(self.sample)
            self.assertEqual(result.loc[0, "Profit_INR"], 60)
            self.assertFalse(comparison.empty)

        def test_branch_ratios(self):
            result = branch_revenue_ratios(self.sample)
            self.assertIn("Ratio_Percent", result.columns)

        def test_insights(self):
            self.assertGreater(
                len(automatic_business_insights(self.sample)), 0
            )

        def test_anomaly(self):
            data = pd.DataFrame({
                "Revenue_INR": [100, 110, 105, 95, 120,
                                100, 115, 108, 102, 1_000_000],
                "Deposit_Amount_INR": [1000] * 10
            })
            self.assertGreaterEqual(len(anomaly_detection(data)), 1)

        def test_html_report(self):
            report = generate_html_report(self.sample)
            self.assertIn(b"RevenuePulse AI Report", report)

    suite = unittest.defaultTestLoader.loadTestsFromTestCase(
        RevenuePulseTests
    )
    return unittest.TextTestRunner(stream=stream, verbosity=2).run(suite)