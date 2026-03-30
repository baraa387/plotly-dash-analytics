"""
Customer Segmentation Dashboard – ML Insights
==============================================
An interactive Plotly Dash dashboard combining unsupervised learning
(K-Means clustering) and supervised learning (Linear Regression) to
analyse mall-customer behaviour.

Dataset: Mall Customer Segmentation (Kaggle)
Author:  Baraa Othman

Requirements:
    pip install dash plotly pandas scikit-learn
"""

import os
import dash
from dash import dcc, html, Input, Output
import plotly.express as px
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

# ---------------------------------------------------------------------------
# Data preparation
# ---------------------------------------------------------------------------
DATA_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "Mall_Customers.csv")
df = pd.read_csv(DATA_PATH)
df = df.drop(columns=["CustomerID"])
df["Gender"] = df["Gender"].map({"Male": 0, "Female": 1})

# Unsupervised: K-Means clustering
kmeans = KMeans(n_clusters=5, random_state=42, n_init=10)
df["Cluster"] = kmeans.fit_predict(df[["Annual Income (k$)", "Spending Score (1-100)"]])

# Supervised: Linear Regression for spending-score prediction
X = df[["Age", "Gender", "Annual Income (k$)"]]
y = df["Spending Score (1-100)"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = LinearRegression()
model.fit(X_train, y_train)
y_pred = model.predict(X_test)

mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

# ---------------------------------------------------------------------------
# Dash app
# ---------------------------------------------------------------------------
app = dash.Dash(__name__, suppress_callback_exceptions=True)
app.title = "Customer Segmentation Dashboard"

app.layout = html.Div(
    [
        dcc.Tabs(
            [
                # --- Tab 1: Dataset Overview ---
                dcc.Tab(
                    label="Dataset Overview",
                    children=[
                        html.H1("Dataset Overview"),
                        dcc.Graph(
                            id="age-distribution",
                            figure=px.histogram(
                                df, x="Age", nbins=20,
                                title="Age Distribution",
                                template="plotly_white",
                            ),
                        ),
                        html.Div(
                            [
                                html.P(f"Total customers: {len(df)}"),
                                html.P(f"Avg. annual income: ${df['Annual Income (k$)'].mean():.1f}k"),
                                html.P(f"Avg. spending score: {df['Spending Score (1-100)'].mean():.1f}"),
                            ],
                            style={"padding": "20px"},
                        ),
                    ],
                ),
                # --- Tab 2: Unsupervised Learning ---
                dcc.Tab(
                    label="Unsupervised Learning",
                    children=[
                        html.H1("Customer Clustering (K-Means, k=5)"),
                        dcc.Graph(
                            id="cluster-plot",
                            figure=px.scatter(
                                df,
                                x="Annual Income (k$)",
                                y="Spending Score (1-100)",
                                color="Cluster",
                                title="Customer Segmentation Clusters",
                                template="plotly_white",
                            ),
                        ),
                    ],
                ),
                # --- Tab 3: Supervised Learning ---
                dcc.Tab(
                    label="Supervised Learning",
                    children=[
                        html.H1("Spending Score Prediction"),
                        html.Div(
                            [
                                html.Label("Age:"),
                                dcc.Input(id="input-age", type="number", placeholder="e.g. 30"),
                                html.Label("Gender (0 = Male, 1 = Female):"),
                                dcc.Input(id="input-gender", type="number", placeholder="0 or 1"),
                                html.Label("Annual Income (k$):"),
                                dcc.Input(id="input-income", type="number", placeholder="e.g. 60"),
                                html.Button("Predict", id="predict-btn", n_clicks=0),
                            ],
                            style={"margin": "20px"},
                        ),
                        html.Div(id="prediction-output", style={"padding": "10px", "fontSize": "18px"}),
                        html.Div(
                            [
                                html.P(f"Model MSE: {mse:.2f}  |  R²: {r2:.2f}"),
                            ],
                            style={"padding": "10px", "color": "gray"},
                        ),
                        dcc.Graph(
                            id="regression-plot",
                            figure=px.scatter(
                                x=y_test,
                                y=y_pred,
                                labels={"x": "Actual Spending Score", "y": "Predicted Spending Score"},
                                title="Actual vs Predicted Spending Scores",
                                template="plotly_white",
                            ),
                        ),
                    ],
                ),
            ]
        )
    ]
)


@app.callback(
    Output("prediction-output", "children"),
    [
        Input("predict-btn", "n_clicks"),
        Input("input-age", "value"),
        Input("input-gender", "value"),
        Input("input-income", "value"),
    ],
)
def predict_spending_score(n_clicks, age, gender, income):
    """Predict a customer's spending score from age, gender, and income."""
    if n_clicks > 0 and all(v is not None for v in [age, gender, income]):
        prediction = model.predict([[age, gender, income]])[0]
        return f"Predicted Spending Score: {prediction:.2f}"
    return "Enter values and click Predict."


if __name__ == "__main__":
    app.run_server(debug=True, port=8053)
