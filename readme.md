# Student Math Score Estimator

![3D illustration of textbooks, a pencil, and a glass bar chart](docs/assets/student-analytics-hero.webp)

Explore observed student scores in Power BI and estimate math scores in Streamlit. The estimator uses reading and writing scores and test preparation status.

[Power BI report](#power-bi-report) · [Run locally](#run-locally) · [Train and evaluate](#train-and-evaluate) · [Deploy](#deploy-to-streamlit-community-cloud)

## Power BI report

![Power BI Desktop report showing averages for 1,000 students and score comparisons by test preparation and parental education](docs/assets/power-bi-report.png)

Open [Student Performance.pbix](Student%20Performance.pbix) in Power BI Desktop and select a bar to explore that group. The report uses [StudentsPerformance.csv](notebook/data/StudentsPerformance.csv) and shows averages of **66.1 in math**, **69.2 in reading**, and **68.1 in writing** across **1,000 students**.

The 358 students who completed test preparation had higher average scores in all three subjects than the 642 students in the `none` group. Writing had the largest observed difference at **9.9 points**.

The imported data is included in the PBIX. To refresh it after moving the project, update the CSV path in Power BI Desktop’s **Data source settings**.

## Technology stack

<p>
  <img src="docs/assets/technologies/python.svg" width="40" height="40" alt="Python" title="Python" />&nbsp;&nbsp;
  <img src="docs/assets/technologies/streamlit.svg" width="40" height="40" alt="Streamlit" title="Streamlit" />&nbsp;&nbsp;
  <img src="docs/assets/technologies/pandas.svg" width="40" height="40" alt="pandas" title="pandas" />&nbsp;&nbsp;
  <img src="docs/assets/technologies/numpy.svg" width="40" height="40" alt="NumPy" title="NumPy" />&nbsp;&nbsp;
  <img src="docs/assets/technologies/scikitlearn.svg" width="40" height="40" alt="scikit-learn" title="scikit-learn" />&nbsp;&nbsp;
  <img src="docs/assets/technologies/jupyter.svg" width="40" height="40" alt="Jupyter" title="Jupyter" />&nbsp;&nbsp;
  <img src="docs/assets/technologies/powerbi.svg" width="40" height="40" alt="Power BI" title="Power BI" />
</p>

Python, pandas, NumPy, and scikit-learn support model development. Jupyter hosts the exploratory notebooks, Streamlit serves the estimator, and Power BI Desktop hosts the interactive report.

## Run locally

Use Python 3.11 from the repository root.

```bash
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

The app serves the bundled model from `artifacts/student_model.joblib`. Use it to estimate one score, explore how changes in reading and writing scores affect the estimate, score a CSV and download the results, or review held-out model metrics.

Run the tests with `python -m unittest discover -s tests`.

## Train and evaluate

![3D workflow illustration showing a spreadsheet, a model, and a scorecard](docs/assets/model-workflow.webp)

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

Technology marks are sourced from [Devicon](https://github.com/devicons/devicon/tree/v2.16.0) and [Simple Icons](https://github.com/simple-icons/simple-icons/tree/11.15.0).
