"""
Interactive Scatter Plot – Iris Dataset
=======================================
An interactive Plotly Dash dashboard for exploring feature relationships
in the classic Iris dataset. Users can dynamically select X/Y axes and
visualize species-level clustering patterns.

Author: Baraa Othman
"""

from dash import Dash, dcc, html, Input, Output
import plotly.express as px
from sklearn.datasets import load_iris
import pandas as pd

# ---------------------------------------------------------------------------
# Data preparation
# ---------------------------------------------------------------------------
iris = load_iris()
df = pd.DataFrame(iris.data, columns=iris.feature_names)
df["species"] = pd.Categorical(
    [iris.target_names[t] for t in iris.target]
)

FEATURES = iris.feature_names

# ---------------------------------------------------------------------------
# Dash app
# ---------------------------------------------------------------------------
app = Dash(__name__)
app.title = "Iris Scatter Plot"

app.layout = html.Div(
    [
        html.H1("Interactive Scatter Plot – Iris Dataset"),
        html.Label("Select X-axis:"),
        dcc.Dropdown(
            id="x-axis",
            options=[{"label": col, "value": col} for col in FEATURES],
            value=FEATURES[0],
        ),
        html.Label("Select Y-axis:"),
        dcc.Dropdown(
            id="y-axis",
            options=[{"label": col, "value": col} for col in FEATURES],
            value=FEATURES[1],
        ),
        dcc.Graph(id="scatter-plot"),
    ]
)


@app.callback(
    Output("scatter-plot", "figure"),
    [Input("x-axis", "value"), Input("y-axis", "value")],
)
def update_scatter_plot(x_col: str, y_col: str):
    """Render a scatter plot coloured by species."""
    fig = px.scatter(
        df,
        x=x_col,
        y=y_col,
        color="species",
        hover_data=FEATURES,
        title=f"{x_col} vs {y_col}",
        template="plotly_white",
    )
    return fig


if __name__ == "__main__":
    app.run_server(debug=True, port=8051)
