# Import libraries 
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris

# -------------------------------
# LOAD DATASET
# -------------------------------
iris = load_iris()

df = pd.DataFrame(data=iris.data, columns=iris.feature_names)

df["species"] = iris.target
df["species"] = df["species"].map({
    0: "setosa",
    1: "versicolor",
    2: "virginica"
})

# -------------------------------
# DATA CLEANING
# -------------------------------
df = df.drop_duplicates()

# pastel colors 
colors = {
    "setosa": "#A8DADC",
    "versicolor": "#FAD2E1",
    "virginica": "#BDE0FE"
}

# =====================================================
# 1. SCATTER PLOT
# =====================================================
plt.figure(figsize=(6,4), num="🌸 Sepal Scatter Plot 🌸")

for sp in df["species"].unique():
    subset = df[df["species"] == sp]
    plt.scatter(
        subset["sepal length (cm)"],
        subset["sepal width (cm)"],
        label=sp,
        color=colors[sp],
        s=60
    )

plt.title("Sepal Length vs Sepal Width")
plt.xlabel("Sepal Length (cm)")
plt.ylabel("Sepal Width (cm)")
plt.legend()
plt.tight_layout()
plt.gcf().canvas.manager.set_window_title("🌸 Sepal Scatter Plot 🌸")
plt.show()

# =====================================================
# 2. HISTOGRAM
# =====================================================
plt.figure(figsize=(6,4), num="🌿 Petal Histogram 🌿")

plt.hist(
    df["petal length (cm)"],
    bins=20,
    color="#A8DADC",
    edgecolor="black"
)

plt.title("Petal Length Distribution")
plt.xlabel("Petal Length (cm)")
plt.ylabel("Frequency")

plt.tight_layout()
plt.gcf().canvas.manager.set_window_title("🌿 Petal Histogram 🌿")
plt.show()

# =====================================================
# 3. BOX PLOT
# =====================================================
plt.figure(figsize=(6,4), num="📦 Box Plot 📦")

data = [
    df[df["species"] == "setosa"]["petal width (cm)"],
    df[df["species"] == "versicolor"]["petal width (cm)"],
    df[df["species"] == "virginica"]["petal width (cm)"]
]

plt.boxplot(
    data,
    labels=["setosa", "versicolor", "virginica"]
)

plt.title("Petal Width by Species")
plt.xlabel("Species")
plt.ylabel("Petal Width (cm)")

plt.tight_layout()
plt.gcf().canvas.manager.set_window_title("📦 Box Plot 📦")
plt.show()

# =====================================================
# 4. HEATMAP
# =====================================================
plt.figure(figsize=(7,6), num="🔥 Heatmap 🔥")

corr = df.drop("species", axis=1).corr()

plt.imshow(
    corr,
    cmap="RdPu",
    vmin=-1,
    vmax=1
)

plt.colorbar()

# labels
labels = corr.columns

plt.xticks(range(len(labels)), labels, rotation=0, fontsize=9)
plt.yticks(range(len(labels)), labels, rotation=0, fontsize=9)

# add padding so that the text doesn't collide
plt.tick_params(axis='x', pad=10)
plt.tick_params(axis='y', pad=10)

# spacing around plot
plt.margins(0.2)

# grid lines 
plt.gca().set_xticks([x - 0.5 for x in range(len(labels) + 1)], minor=True)
plt.gca().set_yticks([y - 0.5 for y in range(len(labels) + 1)], minor=True)
plt.grid(which="minor", color="white", linestyle="-", linewidth=1)

plt.title("Correlation Heatmap", pad=15)

plt.tight_layout()
plt.gcf().canvas.manager.set_window_title("🔥 Heatmap 🔥")
plt.show()
