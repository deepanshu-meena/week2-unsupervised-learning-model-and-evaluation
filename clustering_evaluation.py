import pandas as pd
import numpy as np
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    confusion_matrix, precision_score, recall_score, f1_score,
    roc_auc_score, roc_curve, classification_report
)
import matplotlib.pyplot as plt

df = pd.read_csv('titanic_small_preprocessed.csv')
print(f"Loaded: {df.shape}")

# ============================================================
# PART A: Unsupervised Learning - Clustering
# ============================================================
X_cluster = df.drop(columns=['survived'])

# Dimensionality reduction to 2D for visualization
pca = PCA(n_components=2, random_state=42)
X_pca = pca.fit_transform(X_cluster)
print(f"\nPCA explained variance ratio: {pca.explained_variance_ratio_}")

# K-Means clustering
kmeans = KMeans(n_clusters=2, random_state=42, n_init=10)
kmeans_labels = kmeans.fit_predict(X_cluster)
kmeans_sil = silhouette_score(X_cluster, kmeans_labels)
print(f"K-Means silhouette score: {kmeans_sil:.3f}")

# Hierarchical (Agglomerative) clustering
hier = AgglomerativeClustering(n_clusters=2)
hier_labels = hier.fit_predict(X_cluster)
hier_sil = silhouette_score(X_cluster, hier_labels)
print(f"Hierarchical clustering silhouette score: {hier_sil:.3f}")

# Plot clusters in PCA space
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
axes[0].scatter(X_pca[:, 0], X_pca[:, 1], c=kmeans_labels, cmap='viridis')
axes[0].set_title(f'K-Means Clusters (silhouette={kmeans_sil:.2f})')
axes[1].scatter(X_pca[:, 0], X_pca[:, 1], c=hier_labels, cmap='viridis')
axes[1].set_title(f'Hierarchical Clusters (silhouette={hier_sil:.2f})')
plt.tight_layout()
plt.savefig('clustering_plot.png', dpi=100)
print("Saved: clustering_plot.png")

# ============================================================
# PART B: Model Evaluation - CV, Confusion Matrix, ROC-AUC, Tuning
# ============================================================
X = df.drop(columns=['survived'])
y = df['survived']
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y
)

# Baseline Random Forest + 5-fold cross-validation
rf = RandomForestClassifier(random_state=42)
cv_scores = cross_val_score(rf, X_train, y_train, cv=5, scoring='accuracy')
print(f"\n5-fold CV accuracy: {cv_scores.mean():.3f} (+/- {cv_scores.std():.3f})")

# Hyperparameter tuning with GridSearchCV
param_grid = {
    'n_estimators': [50, 100],
    'max_depth': [3, 5, None],
}
grid = GridSearchCV(RandomForestClassifier(random_state=42), param_grid, cv=5, scoring='f1')
grid.fit(X_train, y_train)
print(f"Best params: {grid.best_params_}")
print(f"Best CV F1 score: {grid.best_score_:.3f}")

# Evaluate tuned model on test set
best_model = grid.best_estimator_
preds = best_model.predict(X_test)
probs = best_model.predict_proba(X_test)[:, 1]

cm = confusion_matrix(y_test, preds)
precision = precision_score(y_test, preds)
recall = recall_score(y_test, preds)
f1 = f1_score(y_test, preds)
roc_auc = roc_auc_score(y_test, probs)

print(f"\nConfusion Matrix:\n{cm}")
print(f"Precision: {precision:.3f}, Recall: {recall:.3f}, F1: {f1:.3f}, ROC-AUC: {roc_auc:.3f}")

# ROC curve plot
fpr, tpr, _ = roc_curve(y_test, probs)
plt.figure(figsize=(5, 5))
plt.plot(fpr, tpr, label=f'ROC-AUC = {roc_auc:.3f}')
plt.plot([0, 1], [0, 1], 'k--', label='Random')
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC Curve - Tuned Random Forest')
plt.legend()
plt.tight_layout()
plt.savefig('roc_curve.png', dpi=100)
print("Saved: roc_curve.png")

# Save summary
summary = pd.DataFrame([{
    'kmeans_silhouette': round(kmeans_sil, 3),
    'hierarchical_silhouette': round(hier_sil, 3),
    'cv_mean_accuracy': round(cv_scores.mean(), 3),
    'best_params': str(grid.best_params_),
    'test_precision': round(precision, 3),
    'test_recall': round(recall, 3),
    'test_f1': round(f1, 3),
    'test_roc_auc': round(roc_auc, 3),
}])
summary.to_csv('evaluation_summary.csv', index=False)
print("\nSaved: evaluation_summary.csv")
