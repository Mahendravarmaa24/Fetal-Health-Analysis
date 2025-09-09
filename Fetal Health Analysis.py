import kagglehub
from kagglehub import KaggleDatasetAdapter

# Correct file path (change if needed)
file_path = "fetal_health.csv"  # Ensure this is the correct filename from Kaggle

# Load dataset
df = kagglehub.load_dataset(
    KaggleDatasetAdapter.PANDAS,
    "andrewmvd/fetal-health-classification",
    file_path
)

print(df.head())
import numpy as np # linear algebra
import pandas as pd # data processing, CSV file I/O (e.g. pd.read_csv)

# Input data files are available in the read-only "../input/" directory
# For example, running this (by clicking run or pressing Shift+Enter) will list all files under the input directory

import os
for dirname, _, filenames in os.walk('/kaggle/input'):
    for filename in filenames:
        print(os.path.join(dirname, filename))
import matplotlib.pyplot as plt
import seaborn as sns
df = pd.read_csv("C:/fetal_health.csv")
df.head()
df.describe().T
numerical_features = []
categorical_features = []

for col in df.columns:
    col_data = df[col]
    unique_values = col_data.unique()

    # filter out categorical and numerical features
    if col != "fetal_health":
        if len(unique_values) <= 10:
            categorical_features.append(col)
        else:
            numerical_features.append(col)
    print(col, ": ", len(unique_values))
    
corrmat = df.corr()
plt.figure(figsize=(15,15)) 

cmap = sns.diverging_palette(250, 10, s=80, l=55, n=9, as_cmap=True)
sns.heatmap(corrmat,annot=True, cmap=cmap, center=0)
for i in range(len(categorical_features)):
    plt.figure(figsize=(6, 4))
    sns.countplot(data=df, x=categorical_features[i], hue="fetal_health")
    plt.title(f"Count plot with {categorical_features[i]} and fetal health")
    plt.show()
for i in range(len(numerical_features)):
    fig, axs = plt.subplots(1, 2, figsize=(12, 4))
    sns.histplot(ax=axs[0], data=df, x=numerical_features[i], hue="fetal_health", kde=True)
    sns.boxenplot(ax=axs[1], data=df, x=numerical_features[i], hue="fetal_health")
    plt.show()

from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

X = df.drop(columns=['fetal_health']) 
y = df['fetal_health'] 

# Standardize the features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Perform PCA
pca = PCA(n_components=2)  # Using 2 components for 2D visualization
X_pca = pca.fit_transform(X_scaled)

# Combine PCA components with the target column
pca_df = pd.DataFrame(X_pca, columns=['PC1', 'PC2'])
pca_df['fetal_health'] = y.reset_index(drop=True)

# Visualize the PCA results
plt.figure(figsize=(10, 8))
scatter = plt.scatter(pca_df['PC1'], pca_df['PC2'], c=pca_df['fetal_health'], cmap='viridis', edgecolor='k', s=60)
plt.xlabel('Principal Component 1')
plt.ylabel('Principal Component 2')
plt.title('PCA of Fetal Health Dataset')
plt.colorbar(scatter, label='Fetal Health')
plt.show()

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

X = df.drop(columns=['fetal_health'])
y = df['fetal_health']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

random_forest_model = RandomForestClassifier(random_state=42, n_estimators=50)  # You can adjust n_estimators for optimization

# Train the Random Forest model
random_forest_model.fit(X_train, y_train)

# Make predictions with the Random Forest model
y_pred = random_forest_model.predict(X_test)

# Evaluate the Random Forest model
rf_accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred, average='weighted')
recall = recall_score(y_test, y_pred, average='weighted')
f1 = f1_score(y_test, y_pred, average='weighted')
class_report = classification_report(y_test, y_pred)

print("Random Forest Model Evaluation Metrics:")
print(f"Accuracy: {rf_accuracy:.2f}")
print(f"Precision: {precision:.2f}")
print(f"Recall: {recall:.2f}")
print(f"F1 Score: {f1:.2f}")
print("Classification Report:")
print(class_report)


    
