# Cognifyz Technologies — Machine Learning Internship

## Task 1: Predict Restaurant Ratings

### Objective
Build a regression model to predict a restaurant's `Aggregate rating` from the other available restaurant attributes.

### Dataset
The supplied dataset contains 9,551 restaurant records and 21 columns. The target is `Aggregate rating`.

### Methodology
1. Inspect the supplied restaurant dataset.
2. Clean categorical text values and impute missing feature values inside the training pipeline.
3. One-hot encode categorical variables and scale numeric features.
4. Exclude `Rating color` and `Rating text` because they are derived from the aggregate rating and would leak target information.
5. Use an 80/20 train-test split with random_state=42.
6. Compare a mean baseline, Decision Tree, Random Forest and Extra Trees regressors.
7. Evaluate using MAE, MSE, RMSE and R-squared; select the best model by test MAE.
8. Interpret predictors using permutation importance on the held-out test set.

### Best result
Random Forest: MAE 0.1930, MSE 0.0891, RMSE 0.2986, R² 0.9608.

The strongest permutation-importance feature was Votes. This is predictive association, not evidence of causation.

### Run locally
Install dependencies:
```bash
pip install -r requirements.txt
```
Then run from this project folder:
```bash
python src/train_rating_model.py
```

The script expects the original file at `data/raw/Dataset.csv` and writes model metrics, predictions, feature importance, figures and the fitted pipeline into their respective folders.

### Project contents
- `src/train_rating_model.py` — complete training/evaluation pipeline
- `requirements.txt` — Python dependencies
- `data/processed/run_summary.json` — run configuration and best metrics
- `data/processed/model_metrics.csv` — model comparison
- `data/processed/feature_importance.csv` — permutation importance
- `data/processed/test_predictions.csv` — held-out predictions

Note: large binary artifacts (dataset, trained model, Word report and PNG figures) are included in the downloadable project ZIP shared in the chat; they are not uploaded in this GitHub text-file pass.
