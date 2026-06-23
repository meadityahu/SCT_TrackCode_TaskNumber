import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans
import warnings
warnings.filterwarnings('ignore')

# Save path - saves in same folder as this script
SAVE_DIR = os.path.dirname(os.path.abspath(__file__))

# 1. Load the Mall Customer Dataset
url = "https://raw.githubusercontent.com/SteffiPeTaffy/machineLearningAZ/master/Machine%20Learning%20A-Z%20Template%20Folder/Part%204%20-%20Clustering/Section%2025%20-%20Hierarchical%20Clustering/Mall_Customers.csv"
print("Loading Mall Customer Dataset...")
df = pd.read_csv(url)

print("\nFirst 5 rows of the dataset:")
print(df.head())

# 2. Select Features for Clustering
X = df.iloc[:, [3, 4]].values

# 3. Elbow Method
wcss = []
for i in range(1, 11):
    kmeans = KMeans(n_clusters=i, init='k-means++', random_state=42, n_init=10)
    kmeans.fit(X)
    wcss.append(kmeans.inertia_)

plt.figure(figsize=(8, 5))
plt.plot(range(1, 11), wcss, marker='o', linestyle='--', color='purple')
plt.title('The Elbow Method to Find Optimal K')
plt.xlabel('Number of Clusters (K)')
plt.ylabel('WCSS')
plt.grid(True)
plt.tight_layout()
elbow_path = os.path.join(SAVE_DIR, 'elbow_method.png')
plt.savefig(elbow_path)
print(f"\nElbow method plot saved at: {elbow_path}")
plt.show()
plt.close()  # ✅ Close first plot before drawing second

# 4. Train K-Means with K=5
optimal_k = 5
kmeans = KMeans(n_clusters=optimal_k, init='k-means++', random_state=42, n_init=10)
y_kmeans = kmeans.fit_predict(X)

# 5. Visualize Clusters
fig, ax = plt.subplots(figsize=(10, 8))  # ✅ Use explicit fig/ax

colors = ['red', 'blue', 'green', 'cyan', 'magenta']
cluster_labels = [
    'Sensible (Low Income, Low Spend)',
    'Standard (Average Income, Average Spend)',
    'Target (High Income, High Spend)',
    'Careless (Low Income, High Spend)',
    'Careful (High Income, Low Spend)'
]

for i in range(optimal_k):
    ax.scatter(X[y_kmeans == i, 0], X[y_kmeans == i, 1],
               s=100, c=colors[i], label=cluster_labels[i], alpha=0.7)

ax.scatter(kmeans.cluster_centers_[:, 0], kmeans.cluster_centers_[:, 1],
           s=300, c='yellow', marker='*',
           edgecolors='black', label='Centroids', zorder=5)

ax.set_title('Clusters of Retail Store Customers')
ax.set_xlabel('Annual Income (k$)')
ax.set_ylabel('Spending Score (1-100)')
ax.legend(loc='best')
ax.grid(True)
fig.tight_layout()

cluster_path = os.path.join(SAVE_DIR, 'customer_clusters.png')
fig.savefig(cluster_path)  # ✅ Save using fig.savefig (guaranteed to save correctly)
print(f"Customer clusters plot saved at: {cluster_path}")
plt.show()
plt.close()

# 6. Cluster Summary
print("\n--- Cluster Summary ---")
df['Cluster'] = y_kmeans
print(df.groupby('Cluster')[['Annual Income (k$)', 'Spending Score (1-100)']].mean().round(2))

print("\n✅ All done! Both plots saved in:", SAVE_DIR)