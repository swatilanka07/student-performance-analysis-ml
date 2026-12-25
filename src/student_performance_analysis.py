"""Student Academic Performance Analysis & At-Risk Prediction."""

# %% [markdown]
# Student Academic Performance Analysis and At-Risk Student Prediction Using Machine Learning

# %%
#Importing Python Libraries Required
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC

from sklearn.metrics import accuracy_score
from sklearn.metrics import precision_score
from sklearn.metrics import recall_score
from sklearn.metrics import f1_score
from sklearn.metrics import confusion_matrix
from sklearn.metrics import classification_report

# %%
#Loading the Dataset
df = pd.read_csv(r"C:\Users\swati\OneDrive\Desktop\Stuff\Component4_PfDS\student-mat.csv", sep=";")

print(df.head())

# %%
#Getting the Structure & Summary of the Dataset
print("Dataset Shape:", df.shape)

print("\nDataset Information:")
print(df.info())

print("\nStatistical Summary:")
print(df.describe())

# %%
#Checking for Missing & Duplicate Values
print("Missing Values:")
print(df.isnull().sum())

print("\nDuplicate Records:")
print(df.duplicated().sum())

# %%
#Creating the Target Variable
df['Performance_Status'] = np.where(
    df['G3'] < 10,
    1, #Students at Risk
    0 #Students Not at Risk
)

print(df['Performance_Status'].value_counts())
#Visualising the Target Variable
sns.countplot(
    data=df,
    x='Performance_Status'
)

plt.xticks(
    [0, 1],
    ['Not At Risk', 'At Risk']
)

plt.xlabel("Performance Status")
plt.ylabel("Number of Students")
plt.title("Distribution of Student Performance Categories")

plt.show()

# %% [markdown]
# Exploratory Data Analysis

# %%
plt.hist(df['G3'], bins=10)

plt.xlabel("Final Grade")
plt.ylabel("Number of Students")
plt.title("Distribution of Final Grades")

plt.show()

# %% [markdown]
# Histogram showing the distribution of the Final Grade - G3 (out of 20)

# %%
plt.figure(figsize=(12,8))

sns.heatmap(
    df.select_dtypes(include='number').corr(),
    annot=True,
    cmap='coolwarm'
)

plt.title("Correlation Between Numerical Variables")

plt.show()

# %%
sns.barplot(
    data=df,
    x='studytime',
    y='G3'
)

plt.xlabel("Study Time")
plt.ylabel("Average Final Grade")
plt.title("Study Time vs Final Grade")

plt.show()

# %%
sns.barplot(
    data=df,
    x='failures',
    y='G3'
)

plt.xlabel("Number of Past Failures")
plt.ylabel("Average Final Grade")
plt.title("Past Failures vs Final Grade")

plt.show()

# %%
#Selecting Input & Target Variables
X = df[['age', 'Medu', 'Fedu', 'traveltime',
        'studytime', 'failures', 'famrel',
        'freetime', 'goout', 'Dalc',
        'Walc', 'health', 'absences']]

y = df['Performance_Status']

# %%
#Splitting the dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("Training Records:", len(X_train))
print("Testing Records:", len(X_test))

# %%
scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)

X_test_scaled = scaler.transform(X_test)

# %%
# Model 1: Logistic Regression

model1 = LogisticRegression(max_iter=1000)

model1.fit(X_train_scaled, y_train)


# Model 2: K-Nearest Neighbours

model2 = KNeighborsClassifier(n_neighbors=5)

model2.fit(X_train_scaled, y_train)


# Model 3: Support Vector Machine

model3 = SVC(kernel='linear')

model3.fit(X_train_scaled, y_train)

# %%
pred1 = model1.predict(X_test_scaled)

pred2 = model2.predict(X_test_scaled)

pred3 = model3.predict(X_test_scaled)

# %%
models = {
    "Logistic Regression": pred1,
    "KNN": pred2,
    "SVM": pred3
}

results = []

for name, predictions in models.items():

    accuracy = accuracy_score(y_test, predictions)

    precision = precision_score(
        y_test, predictions, zero_division=0
    )

    recall = recall_score(
        y_test, predictions, zero_division=0
    )

    f1 = f1_score(
        y_test, predictions, zero_division=0
    )

    results.append([
        name,
        accuracy,
        precision,
        recall,
        f1
    ])

results_df = pd.DataFrame(
    results,
    columns=[
        "Model",
        "Accuracy",
        "Precision",
        "Recall",
        "F1 Score"
    ]
)

print(results_df.sort_values(
    by=["Recall", "F1 Score"],
    ascending=False
))

# %%
results_df.set_index("Model")[
    ["Accuracy", "Precision", "Recall", "F1 Score"]
].plot(
    kind="bar",
    figsize=(10,6)
)

plt.title("Performance Comparison of Classification Models")

plt.ylabel("Score")
plt.xlabel("Machine Learning Models")

plt.xticks(rotation=15)
plt.legend(loc="lower right")

plt.show()

# %%
for name, predictions in models.items():

    cm = confusion_matrix(y_test, predictions)

    plt.figure(figsize=(5,4))

    sns.heatmap(
        cm,
        annot=True,
        fmt='d',
        cmap='Blues'
    )

    plt.title(name + " - Confusion Matrix")

    plt.xlabel("Predicted Category")
    plt.ylabel("Actual Category")

    plt.show()

# %%
best_model = results_df.sort_values(
    by=["Recall", "F1 Score"],
    ascending=False
).iloc[0]

print("Best Model:", best_model["Model"])

print("Accuracy:", best_model["Accuracy"])

print("Precision:", best_model["Precision"])

print("Recall:", best_model["Recall"])

print("F1 Score:", best_model["F1 Score"])

# %%
from sklearn.cluster import KMeans

# Select variables for clustering
cluster_data = df[['studytime', 'failures', 'absences']]

# Scale the data
cluster_scaled = StandardScaler().fit_transform(cluster_data)

# Create K-Means model
kmeans = KMeans(
    n_clusters=3,
    random_state=42,
    n_init=10
)

# Generate clusters
df['Student_Cluster'] = kmeans.fit_predict(cluster_scaled)

print(df[['studytime', 'failures',
          'absences', 'Student_Cluster']].head())

# %%
plt.figure(figsize=(8,5))

plt.scatter(
    df['studytime'],
    df['failures'],
    c=df['Student_Cluster']
)

plt.xlabel("Study Time")
plt.ylabel("Past Failures")
plt.title("Student Segmentation Using K-Means")

plt.show()
