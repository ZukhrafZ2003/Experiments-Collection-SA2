# Import libraries 
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris

iris = load_iris()

df = pd.DataFrame(data=iris.data, columns=iris.feature_names)

df["species"] = iris.target
df["species"] = df["species"].map({
    0: "Setosa",
    1: "Versicolor",
    2: "Virginica"
})

sns.set_style("whitegrid")
palette = ["#A8DADC", "#FAD2E1", "#BDE0FE"]

# ---------------- 1. SCATTER ----------------
plt.figure(num="🌸 Sepal Analysis 🌸", figsize=(7,5))

sns.scatterplot(
    data=df,
    x="sepal length (cm)",
    y="sepal width (cm)",
    hue="species",
    palette=palette,
    s=80
)

plt.title("Sepal Length vs Sepal Width", fontsize=16, pad=15)
plt.legend(title="Species")
plt.show()


# ---------------- 2. HISTOGRAM ----------------
plt.figure(num="🌿 Petal Distribution 🌿", figsize=(7,5))

sns.histplot(
    data=df,
    x="petal length (cm)",
    hue="species",
    palette=palette,
    kde=True,
    element="step"
)

plt.title("Petal Length Distribution", fontsize=16, pad=15)
plt.show()


# ---------------- 3. BOX PLOT ----------------
plt.figure(num="📦 Box Plot 📦", figsize=(7,5))

sns.boxplot(
    data=df,
    x="species",
    y="petal width (cm)",
    palette=palette
)

plt.title("Petal Width by Species", fontsize=16, pad=15)
plt.show()


# ---------------- 4. HEATMAP ----------------
plt.figure(num="🔥 Heatmap 🔥", figsize=(8,6))

sns.heatmap(
    df.drop("species", axis=1).corr(),
    annot=True,
    cmap="Pastel1",
    linewidths=0.5,
    fmt=".2f",
    annot_kws={"size": 10}
)

plt.title("Correlation Heatmap", fontsize=16, pad=15)
plt.tight_layout()
plt.show()
