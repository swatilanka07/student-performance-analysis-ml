# Student Academic Performance Analysis & At-Risk Prediction

An exploratory data analysis and machine learning project that predicts at-risk students (`G3 < 10`) using classification models and segments students using K-Means clustering.

## Project Structure

```text
student-performance-analysis-ml/
├── data/
│   └── student-mat.xlsx
├── notebooks/
│   └── student_performance_analysis.ipynb
├── src/
│   └── student_performance_analysis.py
└── README.md
```

## Dataset

- **File:** `data/student-mat.xlsx` (395 rows × 33 columns, 0 missing values, 0 duplicates)
- **Target Variable:** `Performance_Status`
  - `0` (Not At Risk, `G3 >= 10`): 265 students
  - `1` (At Risk, `G3 < 10`): 130 students
- **Features Used (13):** `age`, `Medu`, `Fedu`, `traveltime`, `studytime`, `failures`, `famrel`, `freetime`, `goout`, `Dalc`, `Walc`, `health`, `absences`

## Workflow

1. **Data Exploration & Visualization:** Target distribution, final grade histogram, correlation heatmap, study time vs. final grade, and past failures vs. final grade.
2. **Preprocessing:** Stratified 80/20 train-test split (316 train / 79 test) and feature scaling with `StandardScaler`.
3. **Classification Models:** Logistic Regression, K-Nearest Neighbors (`n_neighbors=5`), and linear Support Vector Machine (`SVC(kernel='linear')`).
4. **Clustering:** K-Means (`n_clusters=3`) on scaled `studytime`, `failures`, and `absences`.

## Model Evaluation Results

| Model | Accuracy | Precision | Recall | F1 Score |
| :--- | :---: | :---: | :---: | :---: |
| **Logistic Regression** | **0.75** | **0.75** | **0.35** | **0.47** |
| SVM (Linear) | 0.72 | 0.70 | 0.27 | 0.39 |
| KNN (k=5) | 0.62 | 0.39 | 0.27 | 0.32 |

*Logistic Regression achieved the best overall performance across all evaluated metrics on this test split.*

## Files

- `notebooks/student_performance_analysis.ipynb` — Full EDA, classification, evaluation, and K-Means clustering notebook.
- `src/student_performance_analysis.py` — Python script version of the analysis and ML pipeline.
- `data/student-mat.xlsx` — Dataset used for the project.

## Running Locally

Requires `numpy`, `pandas`, `matplotlib`, `seaborn`, and `scikit-learn` (plus `openpyxl` to read `.xlsx`).

Note: Cell 2 currently points to a local Windows CSV path (`student-mat.csv`). Update it to load the included Excel file:

```python
df = pd.read_excel("data/student-mat.xlsx", sheet_name="student-mat")
```
