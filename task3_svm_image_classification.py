import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import warnings
warnings.filterwarnings('ignore')

# Save path - saves in same folder as this script
SAVE_DIR = os.path.dirname(os.path.abspath(__file__))

# 1. Generate Synthetic Image Data (Flattened 64x64 pixel images = 4096 features)
print("Simulating image array processing (Flattened 64x64 matrices)...")
np.random.seed(42)
n_samples = 1000
n_features = 64 * 64  # 4096 dimensions

# Cats (0) and Dogs (1) have slightly different pixel distributions
X_cats = np.random.normal(loc=100, scale=30, size=(n_samples // 2, n_features))
X_dogs = np.random.normal(loc=140, scale=35, size=(n_samples // 2, n_features))
X = np.vstack((X_cats, X_dogs))
X = np.clip(X, 0, 255)  # Clip to valid pixel range

# Labels: 0 = Cat, 1 = Dog
y = np.array([0] * (n_samples // 2) + [1] * (n_samples // 2))

# 2. Split into Training and Testing Sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 3. Feature Scaling (Crucial for SVM)
print("Standardizing image pixel distributions...")
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 4. Train SVM Classifier
print("Training Support Vector Classifier (RBF Kernel)...")
svm_model = SVC(kernel='rbf', C=1.0, gamma='scale', random_state=42)
svm_model.fit(X_train_scaled, y_train)

# 5. Evaluate the Model
y_pred = svm_model.predict(X_test_scaled)
accuracy = accuracy_score(y_test, y_pred)

print("\n--- Model Evaluation ---")
print(f"Accuracy Score: {accuracy * 100:.2f}%")
print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=['Cat', 'Dog']))

# 6. Plot Confusion Matrix
fig, ax = plt.subplots(figsize=(6, 5))  # ✅ Explicit fig/ax
cm = confusion_matrix(y_test, y_pred)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=['Cat', 'Dog'],
            yticklabels=['Cat', 'Dog'], ax=ax)  # ✅ Pass ax to heatmap
ax.set_ylabel('Actual Label')
ax.set_xlabel('Predicted Label')
ax.set_title('Cats vs Dogs Classification - SVM Confusion Matrix')
fig.tight_layout()

save_path = os.path.join(SAVE_DIR, 'svm_confusion_matrix.png')
fig.savefig(save_path)  # ✅ fig.savefig guarantees correct save
print(f"\nConfusion matrix saved at: {save_path}")
plt.show()
plt.close()  # ✅ Close after show

print("\n✅ All done!")