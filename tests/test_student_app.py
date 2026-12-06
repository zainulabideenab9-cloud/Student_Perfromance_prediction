import unittest
from pathlib import Path

import pandas as pd
from streamlit.testing.v1 import AppTest

from src.component.datatransformation import FEATURES
from src.pipeline.predict_pipeline import load_model, predict, score_csv


APP = Path(__file__).resolve().parents[1] / "app.py"
CSV_HEADER = ",".join(FEATURES).encode() + b"\n"


class PredictionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bundle = load_model()

    def test_batch_results_match_single_estimate(self):
        frame = pd.DataFrame([[70, 75, "completed"]], columns=FEATURES)
        single = predict(self.bundle, frame)
        batch = score_csv(self.bundle, CSV_HEADER + b"70,75, Completed \n")
        pd.testing.assert_frame_equal(batch.drop(columns="data row"), single)
        self.assertEqual(batch.at[0, "data row"], 1)
        estimate, low, high = single.iloc[0]
        self.assertTrue(0 <= low <= estimate <= high <= 100)

    def test_errors_identify_invalid_input(self):
        for data, message in [
            (CSV_HEADER + b"101,75,none\n", "reading score"),
            (CSV_HEADER + b"70,75,unknown\n", "Test preparation"),
            (CSV_HEADER + b"70,75\n", "Data row 1"),
            (CSV_HEADER, "at least one data row"),
            (b"student id,reading score,writing score,test preparation course\n", "exactly"),
        ]:
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                score_csv(self.bundle, data)

    def test_app_views(self):
        app = AppTest.from_file(str(APP)).run()
        self.assertFalse(app.exception)
        start = app.metric[0].value
        app.slider[0].set_value(95).run()
        self.assertNotEqual(app.metric[0].value, start)
        app.segmented_control(key="app_view").set_value("Batch scoring").run()
        self.assertFalse(app.exception)
        self.assertEqual(len(app.get("file_uploader")), 1)
        app.segmented_control(key="app_view").set_value("Model performance").run()
        self.assertFalse(app.exception)
        self.assertEqual(len(app.metric), 4)
        app.segmented_control(key="app_view").set_value("Single estimate").run()
        self.assertEqual(app.slider[0].value, 95)
