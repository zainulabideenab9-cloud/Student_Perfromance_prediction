# Student Math Score Estimator

The Streamlit app estimates math assessment scores from reading and writing scores and test-preparation status. It provides single estimates, interactive score scenarios, CSV batch scoring and downloads, and a dashboard for held-out model performance.

## Run locally

Use Python 3.11 from the repository root.

```bash
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

The app serves the checked-in model from `artifacts/student_model.joblib`. Run the tests with `python -m unittest discover -s tests`.

## Train and maintain the model

```bash
python -m src.pipeline.train_pipeline
python -m src.pipeline.train_pipeline --data path/to/new.csv --output artifacts/candidate.joblib
```

The default training data is [StudentsPerformance.csv](notebook/data/StudentsPerformance.csv). Both training and batch scoring require `reading score`, `writing score`, and `test preparation course`. The scores must be between 0 and 100, and test preparation must be `none` or `completed`. Training also requires `math score` and can accept other source columns. Batch scoring requires exactly the three input columns and accepts up to 10,000 rows per upload.

Training compares Ridge and Random Forest with five-fold cross-validation on an 80% training split. It reports MAE, RMSE and R² on the 20% holdout and compares MAE with a median-score baseline. The artifact records the dataset hash, estimator and parameters, row counts, random seed, dependency version, and training time.

Keep the current release while evaluating a candidate. Compare the same metrics on an independent, representative set of recent records before promotion, especially when the source or assessments change. To promote a reviewed candidate, replace `artifacts/student_model.joblib` with the candidate, run the tests, and commit the new artifact to the deploy branch. Keep raw replacement training data out of version control. Use only trusted artifacts produced by the training command.

The [exploratory notebook](<notebook/1 . EDA STUDENT PERFORMANCE .ipynb>) and [model experiment](<notebook/2. MODEL TRAINING.ipynb>) document earlier work. Install Jupyter, CatBoost, XGBoost, Seaborn, and Matplotlib separately to run the notebooks.

## Deploy to Streamlit Community Cloud

1. Open [Streamlit Community Cloud](https://share.streamlit.io/) and create an app from the GitHub repository and branch containing this release.
2. Set the main file path to `app.py` and select Python 3.11 in Advanced settings.
3. Deploy, then verify all three views with the sliders and the example CSV. The app loads the packaged model at startup.

[Streamlit Community Cloud deployment guide](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy)

The bundled data supports educational exploration. The model uses reading and writing results, so it requires those assessment scores to be available. Treat the score range as a historical error reference. Validate performance on the intended student population before using the app in any operational setting. Enter fictional or approved de-identified data in hosted demos.
