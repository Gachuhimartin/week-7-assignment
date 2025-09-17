# Task 1: Load and Explore the Dataset
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

# Load the Iris dataset directly from seaborn
df = sns.load_dataset("iris")

print("===== First 5 Rows of the Dataset =====")
print(df.head())

print("\n===== Dataset Info =====")
print(df.info())

print("\n===== Missing Values =====")
print(df.isnull().sum())

# Clean the dataset (drop missing values if any)
df = df.dropna()

# Task 2: Basic Data Analysis
print("\n===== Statistical Summary =====")
print(df.describe())

# Group by species and compute mean
grouped = df.groupby("species").mean(numeric_only=True)
print("\n===== Mean Values Grouped by Species =====")
print(grouped)

# Interesting finding
max_species = grouped["petal_length"].idxmax()
print(f"\nInteresting finding: {max_species} has the longest average petal length.")

# Task 3: Data Visualization

## 1. Line Chart (Sepal Length Trend Across Samples)
plt.figure(figsize=(8,5))
plt.plot(df.index, df["sepal_length"], label="Sepal Length", color="blue")
plt.title("Sepal Length Trend Across Samples")
plt.xlabel("Sample Index")
plt.ylabel("Sepal Length (cm)")
plt.legend()
plt.show()

## 2. Bar Chart (Average Petal Length per Species)
plt.figure(figsize=(8,5))
sns.barplot(x="species", y="petal_length", data=df, ci=None, palette="viridis")
plt.title("Average Petal Length per Species")
plt.xlabel("Species")
plt.ylabel("Average Petal Length (cm)")
plt.show()

## 3. Histogram (Distribution of Sepal Width)
plt.figure(figsize=(8,5))
plt.hist(df["sepal_width"], bins=20, color="orange", edgecolor="black")
plt.title("Distribution of Sepal Width")
plt.xlabel("Sepal Width (cm)")
plt.ylabel("Frequency")
plt.show()

## 4. Scatter Plot (Sepal Length vs Petal Length by Species)
plt.figure(figsize=(8,5))
sns.scatterplot(x="sepal_length", y="petal_length", hue="species", data=df, palette="deep")
plt.title("Sepal Length vs Petal Length")
plt.xlabel("Sepal Length (cm)")
plt.ylabel("Petal Length (cm)")
plt.legend(title="Species")
plt.show()
