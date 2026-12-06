import logging
from pathlib import Path

import pandas as pd
import streamlit as st

from src.component.datatransformation import MODEL_PATH, PREP, SCORES
from src.pipeline.predict_pipeline import load_model, predict, score_csv


VIEW_COPY = {
    "Single estimate": (
        "Math score estimator",
        "See how reading, writing, and test preparation inform an estimated math score.",
    ),
    "Batch scoring": (
        "Score a class in one upload",
        "Run the same assessment model for up to 10,000 records and download the results.",
    ),
    "Model performance": (
        "How well does the model predict?",
        "Explore errors on held-out records and compare the models considered during training.",
    ),
}


@st.cache_resource
def deployed_model(revision):
    return load_model()


def page_header(view):
    title, description = VIEW_COPY[view]
    st.html(
        f"""
        <header class="scorelab-hero">
            <div class="scorelab-hero-copy">
                <h1>{title}</h1>
                <p>{description}</p>
            </div>
            <div class="scorelab-hero-art" aria-hidden="true">
                <i></i><i></i><i></i><i></i><i></i>
            </div>
        </header>
        """
    )


def estimate(bundle):
    inputs, result = st.columns([1, 1], gap="medium")
    with inputs, st.container(key="assessment_card", border=True):
        st.subheader("Assessment scores", anchor=False)
        st.caption("Adjust either score to update the estimate.")
        reading = st.slider("Reading score", 0, 100, 70, key="assessment_reading")
        writing = st.slider("Writing score", 0, 100, 70, key="assessment_writing")
        preparation = st.selectbox(
            "Test preparation", ["None", "Completed"], key="assessment_prep"
        )
    frame = pd.DataFrame([{SCORES[0]: reading, SCORES[1]: writing, PREP: preparation}])
    estimate_row = predict(bundle, frame).iloc[0]
    score = estimate_row["estimated math score"]
    low, high = estimate_row[["lower reference", "upper reference"]]
    with result, st.container(key="estimate_card", border=True):
        st.metric("Estimated math score", f"{score:.1f} / 100")
        st.html(
            f"""
            <div class="estimate-scale" aria-hidden="true">
                <div class="estimate-track" style="--low:{low}%;--high:{high}%;--score:{score}%">
                    <span class="estimate-band"></span><span class="estimate-dot"></span>
                </div>
                <div class="estimate-axis"><span>0</span><span>50</span><span>100</span></div>
            </div>
            """
        )
        st.write(f"**{low:.1f}–{high:.1f} points** · Historical error range")
        st.caption(
            "This range uses the 90th percentile of errors on held-out records. "
            "Coverage for an individual student can vary."
        )

    with st.expander("What if an assessment score changes?", icon=":material/show_chart:"):
        subject = st.segmented_control(
            "Score to vary", ["Reading score", "Writing score"], default="Reading score", required=True
        )
        column = subject.lower()
        values = sorted(set(range(0, 101, 5)) | {int(frame.at[0, column])})
        scenarios = pd.concat([frame] * len(values), ignore_index=True).assign(**{column: values})
        curve = predict(bundle, scenarios).assign(**{subject: values})
        st.line_chart(
            curve,
            x=subject,
            y="estimated math score",
            y_label="Estimated math score",
            color="#16644D",
            height=260,
            alt=f"Estimated math score as {subject.lower()} varies and the other inputs stay fixed.",
        )
        st.caption("The other inputs stay fixed in this model comparison.")


def batch(bundle):
    template, intake = st.columns([0.9, 1.5], gap="medium")
    with template, st.container(key="template_card", border=True):
        st.subheader("Prepare your file", anchor=False)
        st.write("Fill in the three columns in the template. Leave out names and student IDs.")
        st.download_button(
            "Download CSV template",
            "reading score,writing score,test preparation course\n70,75,none\n84,81,completed\n",
            "student-score-template.csv",
            "text/csv",
            icon=":material/download:",
        )
    with intake, st.container(key="upload_card", border=True):
        st.subheader("Upload student scores", anchor=False)
        upload = st.file_uploader(
            "CSV file", type="csv", max_upload_size=1, label_visibility="collapsed"
        )
        st.caption("Up to 10,000 rows · 1 MB per file")
    if upload is None:
        return

    try:
        results = score_csv(bundle, upload.getvalue())
    except ValueError as exc:
        st.error(str(exc))
        return
    with st.container(key="batch_results", border=True):
        st.subheader(f"Results for {len(results):,} rows", anchor=False)
        if len(results) > 100:
            st.caption("Preview shows the first 100 results. The download includes every row.")
        st.dataframe(results.head(100), hide_index=True)
        st.download_button(
            "Download predictions",
            results.to_csv(index=False),
            "math-predictions.csv",
            "text/csv",
            icon=":material/download:",
            type="primary",
        )


def performance(report):
    with st.container(key="performance_metrics"):
        columns = st.columns(4)
        columns[0].metric(
            "Mean absolute error", f"{report['mae']:.2f} pts", border=True,
            help="The average number of points between an estimate and the actual math score.",
        )
        columns[1].metric(
            "Median baseline MAE", f"{report['baseline_mae']:.2f} pts", border=True,
            help="Average error when every student receives the median training math score.",
        )
        columns[2].metric("RMSE", f"{report['rmse']:.2f} pts", border=True, help="Root mean squared error.")
        columns[3].metric("R²", f"{report['r2']:.3f}", border=True)
        st.caption(
            f"{report['model']} was selected by five-fold cross-validation on "
            f"{report['train_rows']:,} training rows and evaluated on {report['test_rows']:,} held-out rows."
        )

    candidates = pd.DataFrame(report["cv_mae"].items(), columns=["Model", "CV MAE (points)"])
    left, right = st.columns(2, gap="medium")
    with left, st.container(key="comparison_card", border=True):
        st.subheader("Model comparison", anchor=False)
        st.bar_chart(
            candidates, x="Model", y="CV MAE (points)", horizontal=True, color="#16644D", height=190
        )
    with right, st.container(key="group_card", border=True):
        st.subheader("Error by test preparation", anchor=False)
        st.dataframe(
            pd.DataFrame(report["prep_groups"], columns=["Test preparation", "Rows", "MAE"]),
            column_config={"MAE": st.column_config.NumberColumn("MAE (points)", format="%.2f")},
            hide_index=True,
        )
        st.caption("Groups are shown when at least 10 held-out rows are available.")
    with st.expander("Training details", icon=":material/terminal:"):
        st.json(report)


def main():
    st.set_page_config(
        page_title="Scorelab · Student Math Score Estimator", page_icon="📈", layout="wide"
    )
    st.html(Path(__file__).with_name("scorelab.css"))
    with st.container(
        key="scorelab_nav", horizontal=True, horizontal_alignment="distribute",
        vertical_alignment="center", gap="medium", wrap=True
    ):
        st.html('<div class="scorelab-brand"><span aria-hidden="true">Σ</span> Scorelab</div>', width="content")
        view = st.segmented_control(
            "App view", VIEW_COPY.keys(), default="Single estimate", key="app_view",
            required=True, label_visibility="collapsed", wrap=True,
        )
    page_header(view)
    if view != "Single estimate":
        # Preserve the assessment widget values while their view is hidden.
        for key in ("assessment_reading", "assessment_writing", "assessment_prep"):
            if key in st.session_state:
                st.session_state[key] = st.session_state[key]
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

    st.divider()
    st.caption("For educational analysis. Use independent assessment for decisions about students.")


main()
