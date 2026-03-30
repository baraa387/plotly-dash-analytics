# Interactive Analytics Dashboards with Plotly Dash

Three interactive dashboards built with **Plotly Dash** and **scikit-learn**, demonstrating data visualization, time-series analysis, and machine learning for business insights.

> University project – M.Sc. Management Information Systems, Universität Bremen

---

## Dashboards

### 1. Iris Dataset – Interactive Scatter Plot
Explore feature relationships in the Iris dataset with dynamic axis selection and species-level color coding.

**Tech:** Dash, Plotly Express, scikit-learn

![Iris Scatter Plot](screenshots/01_iris_scatter_plot.png)

### 2. Stock Analysis – Time Series & RSI
Compare stock prices across multiple tickers with an adjustable lookback window and optional RSI (Relative Strength Index) overlay. Live data from Yahoo Finance.

**Tech:** Dash, Plotly, yfinance, pandas

![Stock Dashboard](screenshots/02_stock_analysis_dashboard.png)

### 3. Customer Segmentation – ML Dashboard
A tabbed dashboard combining:
- **Dataset Overview** – distribution analysis of mall customers
- **Unsupervised Learning** – K-Means clustering (k=5) to identify customer segments
- **Supervised Learning** – Linear Regression to predict spending scores with interactive input

**Tech:** Dash, Plotly, scikit-learn (KMeans, LinearRegression), pandas

![Customer Overview](screenshots/03_customer_segmentation_overview.png)
![Clustering](screenshots/04_customer_clustering.png)
![Prediction](screenshots/05_spending_prediction.png)

---

## Project Structure

```
plotly-dash-analytics/
├── dashboards/
│   ├── iris_scatter_plot.py        # Dashboard 1 – Iris scatter plot
│   ├── stock_analysis.py           # Dashboard 2 – Stock time series + RSI
│   └── customer_segmentation.py    # Dashboard 3 – ML segmentation
├── data/
│   └── Mall_Customers.csv          # Kaggle dataset (200 records)
├── screenshots/                    # App screenshots
├── docs/
│   └── Project_Report.pdf          # Full project report
├── requirements.txt
├── .gitignore
└── README.md
```

---

## Getting Started

```bash
# Clone the repo
git clone https://github.com/YOUR_USERNAME/plotly-dash-analytics.git
cd plotly-dash-analytics

# Create a virtual environment (recommended)
python -m venv venv
source venv/bin/activate        # Linux/macOS
venv\Scripts\activate           # Windows

# Install dependencies
pip install -r requirements.txt

# Run any dashboard
python dashboards/iris_scatter_plot.py          # → http://127.0.0.1:8051
python dashboards/stock_analysis.py             # → http://127.0.0.1:8052
python dashboards/customer_segmentation.py      # → http://127.0.0.1:8053
```

---

## Key Concepts Demonstrated

| Concept | Dashboard |
|---|---|
| Interactive data exploration | Iris Scatter Plot |
| Financial time-series analysis | Stock Analysis |
| RSI technical indicator | Stock Analysis |
| K-Means clustering | Customer Segmentation |
| Linear Regression + prediction | Customer Segmentation |
| Tabbed multi-view layouts | Customer Segmentation |
| Dynamic callbacks & user input | All three |

---

## Dataset

Mall Customer Segmentation dataset from [Kaggle](https://www.kaggle.com/datasets/vjchoudhary7/customer-segmentation-tutorial-in-python) (200 records, 5 features).

---

## Author

**Baraa Othman** – M.Sc. Management Information Systems, Universität Bremen

---

## License

This project is for educational purposes. The Mall Customers dataset is provided under its original Kaggle license.
