# Employee Turnover Analytics (Portobello Tech)

Course-end ML project: predict which employees leave, using HR evaluation data.

## Files
- `Employee_Turnover_Analytics.ipynb` – full executed notebook (EDA, K-means, SMOTE, 5-fold CV, ROC/AUC, retention zones).
- `1722506184_hr_comma_sep.zip` – original supplied archive (unchanged).
- `1722506171_employee_turnover_problem_statement.pdf` – assignment (unchanged).
- `data/HR_comma_sep.csv` – extracted from the zip (14,999 rows, 10 columns).
- `figures/` – plots saved by the notebook.

## Data quality
- No missing values.
- 3,008 exact duplicate rows. They were documented and **kept**.
- The column called `Department` in the assignment is `sales` in the file; it holds department names.

## Method
- Stratified 80/20 split (random_state=123); SMOTE applied to the training data only (inside each CV fold for the CV step).
- Models: Logistic Regression, Random Forest, Gradient Boosting; 5-fold stratified CV, then test-set evaluation.

## Results (test set, 3,000 employees)
| Model | Accuracy | Precision (left) | Recall (left) | F1 (left) | ROC-AUC |
|---|---|---|---|---|---|
| Logistic Regression | 0.782 | 0.532 | 0.720 | 0.612 | 0.821 |
| Random Forest | 0.987 | 0.968 | 0.978 | 0.973 | 0.995 |
| Gradient Boosting | 0.965 | 0.920 | 0.934 | 0.927 | 0.986 |

**Best model: Random Forest.** Recall on "left" is the priority metric because a missed leaver costs more than a false alarm.

Retention zones (Random Forest, test set): Green 2,155 employees (0.5% actual turnover), Yellow 135 (5.2%), Orange 64 (84.4%), Red 646 (99.4%).

K-means (k=3) on leavers: a very unhappy high-performer group (944), a moderately dissatisfied average group (1,650), and a satisfied high-evaluation group (977).

## Limitations
- The Random Forest result is very high. It is for this dataset only and does not establish causation.
- Single train/test split plus CV on the training set; no external validation.

## Run
```bash
source ~/.venvs/simplilearn/bin/activate
pip install numpy pandas scikit-learn imbalanced-learn matplotlib seaborn nbconvert ipykernel
jupyter nbconvert --to notebook --execute --inplace Employee_Turnover_Analytics.ipynb
```
