import pandas as pd
import plotly.express as px
from sklearn.datasets import load_iris

# ---------------- DATA ----------------
iris = load_iris()

df = pd.DataFrame(data=iris.data, columns=iris.feature_names)

df["species"] = iris.target
df["species"] = df["species"].map({
    0: "Setosa",
    1: "Versicolor",
    2: "Virginica"
})

# ---------------- COLOUR PALETTE ----------------
colors = {
    "Setosa": "#4E79A7",      # blue
    "Versicolor": "#F28E2B",  # orange
    "Virginica": "#E15759"    # red
}

template = "plotly_white"

# ---------------- 1. SCATTER ----------------
fig1 = px.scatter(
    df,
    x="sepal length (cm)",
    y="sepal width (cm)",
    color="species",
    color_discrete_map=colors,
    title="🌸🌿 Scatter Plot 🌿🌸",
    template=template
)

fig1.update_traces(marker=dict(size=8, opacity=0.85, line=dict(width=0.5, color="black")))
fig1.update_layout(title_font_size=22)

fig1.show()

# ---------------- 2. HISTOGRAM ----------------
fig2 = px.histogram(
    df,
    x="petal length (cm)",
    color="species",
    barmode="overlay",
    color_discrete_map=colors,
    opacity=0.75,
    title="🌸🌿 HISTOGRAM 🌿🌸",
    template=template
)

fig2.update_layout(title_font_size=22)

fig2.show()

# ---------------- 3. BOX PLOT ----------------
fig3 = px.box(
    df,
    x="species",
    y="petal width (cm)",
    color="species",
    color_discrete_map=colors,
    points="all",
    title="📦 Box Plot 📦",
    template=template
)

fig3.update_layout(title_font_size=22)

fig3.show()

# ---------------- 4. HEATMAP ----------------
corr = df.drop(columns=["species"]).corr()

fig4 = px.imshow(
    corr,
    text_auto=True,
    color_continuous_scale=[
        "#f7fbff",
        "#c6dbef",
        "#6baed6",
        "#2171b5",
        "#08306b"
    ],
    title="🔥 Correlation Heatmap 🔥"
)

fig4.update_layout(title_font_size=22)

fig4.show()

