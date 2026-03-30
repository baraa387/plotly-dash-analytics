"""
Stock Analysis Dashboard – Time Series & RSI
=============================================
An interactive Plotly Dash dashboard for analysing stock prices and the
Relative Strength Index (RSI). Users can compare multiple tickers, adjust
the lookback window, and toggle the RSI overlay.

Author: Baraa Othman

Requirements:
    pip install dash plotly yfinance pandas
"""

import dash
from dash import dcc, html
from dash.dependencies import Input, Output
import yfinance as yf
import pandas as pd
import plotly.graph_objects as go

# ---------------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------------

def calculate_rsi(series: pd.Series, window: int = 14) -> pd.Series:
    """Compute the Relative Strength Index for a price series."""
    delta = series.diff()
    gain = delta.where(delta > 0, 0).rolling(window=window).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=window).mean()
    rs = gain / loss
    return 100 - (100 / (1 + rs))


# ---------------------------------------------------------------------------
# Stock universe (Dow 30 + popular tech)
# ---------------------------------------------------------------------------
STOCKS = [
    "AAPL", "AMGN", "AXP", "BA", "CAT", "CSCO", "CVX", "DIS", "GS", "HD",
    "HON", "IBM", "INTC", "JNJ", "JPM", "KO", "MCD", "MMM", "MRK", "MSFT",
    "NKE", "NVDA", "PG", "TRV", "UNH", "V", "VZ", "WMT", "AMZN", "GOOG",
    "GOOGL", "META", "NFLX", "TSLA",
]

# ---------------------------------------------------------------------------
# Dash app
# ---------------------------------------------------------------------------
app = dash.Dash(__name__)
app.title = "Stock Analysis Dashboard"

app.layout = html.Div(
    [
        html.H1("Stock Analysis Dashboard", style={"textAlign": "center"}),
        html.Div(
            [
                html.Label("Select Stocks:"),
                dcc.Dropdown(
                    id="stock-dropdown",
                    options=[{"label": s, "value": s} for s in STOCKS],
                    value=["AAPL"],
                    multi=True,
                ),
                html.Label("Lookback (days):"),
                dcc.RangeSlider(
                    id="time-slider",
                    min=0,
                    max=30,
                    step=1,
                    marks={i: f"-{i}d" for i in range(0, 31, 5)},
                    value=[0, 30],
                ),
                html.Label("Indicators:"),
                dcc.Checklist(
                    id="rsi-toggle",
                    options=[{"label": " Show RSI", "value": "RSI"}],
                    value=[],
                ),
            ],
            style={"padding": "20px"},
        ),
        dcc.Graph(id="stock-chart"),
    ]
)


@app.callback(
    Output("stock-chart", "figure"),
    [
        Input("stock-dropdown", "value"),
        Input("time-slider", "value"),
        Input("rsi-toggle", "value"),
    ],
)
def update_chart(selected_stocks, time_range, show_rsi):
    """Fetch price data from Yahoo Finance and render chart."""
    fig = go.Figure()

    if not selected_stocks:
        fig.update_layout(title="Select at least one stock")
        return fig

    end_date = (pd.Timestamp.now() - pd.Timedelta(days=time_range[0])).strftime("%Y-%m-%d")
    start_date = (pd.Timestamp.now() - pd.Timedelta(days=time_range[1])).strftime("%Y-%m-%d")

    for stock in selected_stocks:
        try:
            data = yf.Ticker(stock).history(start=start_date, end=end_date)
            if data.empty:
                continue

            fig.add_trace(
                go.Scatter(x=data.index, y=data["Close"], mode="lines", name=f"{stock} Close")
            )

            if "RSI" in (show_rsi or []):
                data["RSI"] = calculate_rsi(data["Close"])
                fig.add_trace(
                    go.Scatter(x=data.index, y=data["RSI"], mode="lines", name=f"{stock} RSI")
                )
        except Exception as exc:
            print(f"Error fetching {stock}: {exc}")

    fig.update_layout(
        title="Stock Prices and RSI",
        xaxis_title="Date",
        yaxis_title="Price / RSI",
        legend_title="Legend",
        template="plotly_white",
    )
    return fig


if __name__ == "__main__":
    app.run_server(debug=True, port=8052)
