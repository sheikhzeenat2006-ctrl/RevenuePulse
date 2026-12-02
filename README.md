
# RevenuePulse AI

## Project Overview
RevenuePulse AI is a Streamlit banking analytics dashboard designed
to analyze bank revenue, deposit portfolios, revenue sources, and
branch-level performance using structured data.

## Technology Stack
- Python
- Streamlit
- Pandas
- NumPy
- Matplotlib
- OpenPyXL

## Project Files
- app.py — main Streamlit dashboard
- requirements.txt — Python dependencies
- generate_sample_data.py — generates synthetic data
- sample_revenuepulse_data.xlsx — Excel dataset
- sample_revenuepulse_data.csv — CSV dataset

## Implemented Features — 70%
- Excel and CSV upload
- Revenue and deposit KPI cards
- Revenue source analysis
- Deposit portfolio breakdown
- Branch performance analysis
- Monthly revenue trends
- Search and filters
- Data quality profiling
- CSV and Excel exports

## Student Development Tasks — 30%
- Revenue forecasting
- Advanced deposit profitability comparisons
- Correlation heatmaps
- Anomaly detection
- Automatic business insights
- HTML/PDF report generation
- Advanced data cleaning
- Unit testing

## Installation
Install dependencies:

pip install -r requirements.txt

Generate sample datasets:

python generate_sample_data.py

Run the dashboard:

streamlit run app.py

## Dataset Columns
Transaction_ID, Date, Branch, Deposit_Type, Revenue_Source,
Customer_Segment, Channel, Deposit_Amount_INR, Revenue_INR,
Estimated_Cost_INR

## Important Note
The sample data is entirely synthetic and is intended for educational
demonstrations. It must not be treated as actual bank financial data.

Revenue, deposit balances, estimated costs, and ratios are simplified
for this student project and do not represent audited accounting results.
