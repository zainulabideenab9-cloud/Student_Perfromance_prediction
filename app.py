import logging

import pandas as pd
import streamlit as st

from src.component.datatransformation import MODEL_PATH, PREP, SCORES
from src.pipeline.predict_pipeline import load_model, predict, score_csv


@st.cache_resource
def deployed_model(revision):
    return load_model()


def estimate(bundle):
    inputs, result = st.columns([1, 1], gap="large")
    with inputs:
        st.subheader("Assessment inputs")
        reading = st.slider("Reading score", 0, 100, 70)
        writing = st.slider("Writing score", 0, 100, 70)
        preparation = st.selectbox("Test preparation course", ["None", "Completed"])
    frame = pd.DataFrame([{SCORES[0]: reading, SCORES[1]: writing, PREP: preparation}])
    estimate_row = predict(bundle, frame).iloc[0]
    score = estimate_row["estimated math score"]
    low, high = estimate_row[["lower reference", "upper reference"]]
    with result:
        st.subheader("Estimated result")
        st.metric("Math score", f"{score:.1f} / 100", border=True)
        st.progress(float(score) / 100, text="Estimated score on a 0–100 scale")
        st.write(f"**{low:.1f}–{high:.1f} points** · Historical error reference")
        st.caption(
            "This range uses the 90th percentile of errors on held-out records. "
            "Coverage for an individual student can vary."
        )

    with st.expander("Explore a change in reading or writing score"):
        subject = st.radio("Score to vary", ["Reading score", "Writing score"], horizontal=True)
        column = subject.lower()
        values = sorted(set(range(0, 101, 5)) | {int(frame.at[0, column])})
        scenarios = pd.concat([frame] * len(values), ignore_index=True).assign(**{column: values})
        curve = predict(bundle, scenarios).assign(**{subject: values})
        st.line_chart(curve, x=subject, y="estimated math score", y_label="Estimated math score")
        st.caption("The other inputs stay fixed in this model comparison.")


def batch(bundle):
    st.subheader("Score a CSV")
    st.write("Upload up to 10,000 rows with reading score, writing score, and test preparation status.")
    st.download_button(
        "Download example CSV",
        "reading score,writing score,test preparation course\n70,75,none\n84,81,completed\n",
        "student-score-template.csv",
        "text/csv",
    )
    upload = st.file_uploader(
        "Upload a CSV under 1 MB",
        type="csv",
        max_upload_size=1,
        help="Use only the three columns in the template. Leave out names and student IDs.",
    )
    if upload is None:
        return

    try:
        results = score_csv(bundle, upload.getvalue())
    except ValueError as exc:
        st.error(str(exc))
        return
    st.success(f"Scored {len(results):,} rows.")
    st.dataframe(results.head(100), hide_index=True)
    if len(results) > 100:
        st.caption("Preview shows the first 100 results. The download includes every row.")
    st.download_button(
        "Download predictions", results.to_csv(index=False), "math-predictions.csv", "text/csv"
    )


def performance(report):
    st.subheader("Held-out performance")
    columns = st.columns(4)
    columns[0].metric("Mean absolute error", f"{report['mae']:.2f} pts", border=True)
    columns[1].metric("Root mean squared error", f"{report['rmse']:.2f} pts", border=True)
    columns[2].metric("R²", f"{report['r2']:.3f}", border=True)
    columns[3].metric("Median baseline MAE", f"{report['baseline_mae']:.2f} pts", border=True)
    st.caption(
        f"{report['model']} was selected by five-fold cross-validation on "
        f"{report['train_rows']:,} training rows and evaluated on {report['test_rows']:,} held-out rows."
    )

    candidates = pd.DataFrame(report["cv_mae"].items(), columns=["Model", "CV MAE (points)"])
    left, right = st.columns(2, gap="large")
    with left:
        st.markdown("**Model comparison**")
        st.bar_chart(candidates, x="Model", y="CV MAE (points)", horizontal=True)
    with right:
        st.markdown("**Held-out error by test preparation status**")
        st.dataframe(
            pd.DataFrame(report["prep_groups"], columns=["Test preparation", "Rows", "MAE"]),
            column_config={"MAE": st.column_config.NumberColumn("MAE (points)", format="%.2f")},
            hide_index=True,
        )
        st.caption("Groups are shown when at least 10 held-out rows are available.")
    with st.expander("Training details"):
        st.json(report)


def main():
    st.set_page_config(page_title="Student Math Score Estimator", layout="wide")
    with st.sidebar:
        st.title("Student performance")
        view = st.radio("View", ["Single estimate", "Batch scoring", "Model performance"])
        st.divider()
        st.caption("For educational analysis. Use independent assessment for decisions about students.")

    st.title("Math score estimator")
    st.write("Estimate a math assessment score from reading, writing, and test preparation.")
    try:
        revision = MODEL_PATH.stat()
        bundle = deployed_model((revision.st_mtime_ns, revision.st_size))
    except Exception:
        logging.exception("Student score model failed to load")
        st.error("The model could not be loaded. Rebuild it with `python -m src.pipeline.train_pipeline`.")
        st.stop()

    if view == "Single estimate":
        estimate(bundle)
    elif view == "Batch scoring":
        batch(bundle)
    else:
        performance(bundle["report"])


main()
