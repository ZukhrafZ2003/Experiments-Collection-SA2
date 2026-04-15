# Import libraries
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris

# -------------------------------
# 1. Load Dataset
# -------------------------------
iris = load_iris()

# Convert to DataFrame
df = pd.DataFrame(data=iris.data, columns=iris.feature_names)

# Add species column
df['species'] = iris.target
df['species'] = df['species'].map({0:'setosa',1:'versicolor',2:'virginica'})

# -------------------------------
# 2. Data Cleaning
# -------------------------------
# Check missing values
print("Missing values:\n", df.isnull().sum())

# Remove duplicates
df = df.drop_duplicates()

# -------------------------------
# 3. Scatter Plot
# -------------------------------
plt.figure(figsize=(6,4))

sns.scatterplot(
    x='sepal length (cm)', 
    y='sepal width (cm)', 
    hue='species', 
    data=df
)

plt.title("Scatter Plot: Sepal Length vs Sepal Width")
plt.xlabel("Sepal Length (cm)")
plt.ylabel("Sepal Width (cm)")

plt.gcf().canvas.manager.set_window_title('Scatter Plot 🌸')
plt.tight_layout()
plt.show()

# -------------------------------
# 4. Histogram
# -------------------------------
plt.figure(figsize=(6,4))

plt.hist(df['petal length (cm)'], bins=20)

plt.title("Histogram: Distribution of Petal Length")
plt.xlabel("Petal Length (cm)")
plt.ylabel("Frequency")

plt.gcf().canvas.manager.set_window_title('Histogram 🌿')
plt.tight_layout()
plt.show()

# -------------------------------
# 5. Box Plot
# -------------------------------
plt.figure(figsize=(6,4))

sns.boxplot(
    x='species', 
    y='petal width (cm)', 
    data=df
)

plt.title("Box Plot: Petal Width by Species")
plt.xlabel("Species")
plt.ylabel("Petal Width (cm)")

plt.gcf().canvas.manager.set_window_title('Box Plot 📦')
plt.tight_layout()
plt.show()

# -------------------------------
# 6. Heatmap
# -------------------------------
plt.figure(figsize=(8,6))

corr = df.corr(numeric_only=True)

sns.heatmap(corr, annot=True, cmap='coolwarm')

plt.title("Heatmap: Correlation Between Variables")

plt.gcf().canvas.manager.set_window_title('Heatmap 🔥')
plt.tight_layout()
plt.show()
