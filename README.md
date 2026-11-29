# Industrial Machine Failure Prediction for Predictive Maintenance

Applied Predictive Analysis project using the **AI4I 2020 Predictive Maintenance Dataset**. The notebook explores the data, builds classification models to identify records associated with machine failure, compares maintenance alert thresholds, and explores regression for tool wear and torque.

> **Important limitation:** AI4I 2020 is a synthetic benchmark dataset. This project predicts the failure label for a dataset record; it does not establish how long in advance a real machine failure can be predicted. Results are not validated for industrial deployment.

## Notebook

Open the notebook in Google Colab:

[Open Industrial Machine Failure Prediction in Colab](https://colab.research.google.com/github/amanpal01ap/industrial-machine-failure-prediction/blob/main/Industrial_Machine_Failure_Prediction.ipynb)

## Project objectives

- Inspect and clean the dataset, including missing-value and duplicate checks.
- Engineer sensor features: temperature difference, estimated power, and torque multiplied by tool wear.
- Compare Logistic Regression, Decision Tree, Random Forest, and Support Vector Machine (SVM) classifiers.
- Evaluate Precision, Recall, F1-score, ROC-AUC, and PR-AUC with attention to the rare failure class.
- Select and assess a Random Forest maintenance-alert threshold using validation data.
- Explore regression for tool wear and torque.

## Dataset

- **Source:** [UCI AI4I 2020 Predictive Maintenance Dataset](https://archive.ics.uci.edu/dataset/601/ai4i%2B2020%2Bpredictive%2Bmaintenance)
- **Rows:** 10,000
- **CSV columns:** 14
- **Target:** `Machine failure` (0 = no failure, 1 = failure)
- **Class distribution:** 9,661 non-failure records (96.61%) and 339 failure records (3.39%)
- **Data checks:** 0 missing values and 0 duplicate rows

Identifiers (`UDI`, `Product ID`) and failure-mode indicators (`TWF`, `HDF`, `PWF`, `OSF`, `RNF`) were excluded from the classifier inputs. The failure-mode flags can reveal information closely tied to the target.

The dataset is provided by the UCI Machine Learning Repository under **CC BY 4.0**. Citation: *AI4I 2020 Predictive Maintenance Dataset*, DOI [10.24432/C5HS5C](https://doi.org/10.24432/C5HS5C).

## Method

- Stratified 80:20 train/test split (`random_state=42`).
- `Type` is one-hot encoded; numerical features are standardized inside a scikit-learn pipeline.
- Class weighting is used to address the 3.39% failure rate.
- A Random Forest alert threshold of **0.30** was selected using validation data.
- Five-fold stratified cross-validation was used to check the classification model at that threshold.

## Classification results

Default class predictions (`predict`, normally a probability cutoff of 0.50) on the 2,000-record test set:

| Model | Precision | Recall | F1-score | ROC-AUC |
|---|---:|---:|---:|---:|
| Logistic Regression | 0.179 | 0.882 | 0.298 | 0.939 |
| Decision Tree | 0.785 | 0.750 | 0.767 | 0.871 |
| Random Forest | 0.961 | 0.721 | 0.824 | 0.972 |
| SVM | 0.298 | 0.897 | 0.447 | 0.972 |

Random Forest results at the selected **0.30** alert threshold on the test set:

| Precision | Recall | F1-score | ROC-AUC |
|---:|---:|---:|---:|
| 0.933 | 0.824 | 0.875 | 0.972 |

The corresponding confusion counts were **TN = 1,928**, **FP = 4**, **FN = 12**, and **TP = 56** (60 maintenance alerts in total).

Five-fold stratified cross-validation at threshold 0.30 produced:

| Metric | Mean ± standard deviation |
|---|---:|
| Precision | 0.875 ± 0.050 |
| Recall | 0.848 ± 0.041 |
| F1-score | 0.860 ± 0.038 |
| ROC-AUC | 0.971 ± 0.016 |
| PR-AUC (average precision) | 0.897 ± 0.042 |

The threshold changes the balance between missed failures and false alarms. The value 0.30 is an experimental choice for this dataset, not a universal maintenance setting.

## Feature importance

Permutation importance highlighted rotational speed, temperature difference, and torque among the more influential features in the Random Forest analysis. These importance values describe the model's sensitivity on this dataset; they are not causal effects or percentages of failure risk.

## Regression experiments

| Target and model | MAE | RMSE | R² |
|---|---:|---:|---:|
| Tool wear — Random Forest | 50.65 min | 62.02 min | 0.099 |
| Tool wear — mean baseline | 56.78 min | 65.34 min | approximately 0.000 |
| Torque — Random Forest | 3.13 Nm | 4.16 Nm | 0.824 |
| Torque — mean baseline | 7.91 Nm | 9.93 Nm | approximately 0.000 |

Tool-wear regression showed limited improvement over the baseline. Torque regression performed better on this split. The dataset's synthetic nature and the selected input features limit how these regression results should be interpreted.

## Run in Google Colab

1. Open the notebook using the Colab link above.
2. Run the setup and import cells in order.
3. When the upload cell appears, select the UCI CSV file named `ai4i2020.csv`.
4. Continue running the notebook cells from top to bottom.

The notebook uses Python with pandas, NumPy, Matplotlib, and scikit-learn. Keep the notebook outputs with the code when presenting results so the reported metrics and plots are visible.

## Repository

- [GitHub repository](https://github.com/amanpal01ap/industrial-machine-failure-prediction)
- Main notebook: `Industrial_Machine_Failure_Prediction.ipynb`

## References

1. UCI Machine Learning Repository, [AI4I 2020 Predictive Maintenance Dataset](https://doi.org/10.24432/C5HS5C).
2. S. Matzka, “Explainable Artificial Intelligence for Predictive Maintenance Applications,” 2020, [DOI: 10.1109/AI4I49448.2020.00023](https://doi.org/10.1109/AI4I49448.2020.00023).
