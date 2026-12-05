"""Tests for the label store, the label-prediction join, and training on labels."""

import pandas as pd

from src.data import feedback, ingest
from src.data.validate import validate_raw

RAW_COLUMNS = ["Time", *(f"V{i}" for i in range(1, 29)), "Amount"]


class TestLabelStore:
    def test_append_and_find_label(self, log_predictions):
        [prediction_id] = log_predictions([0.9])

        assert feedback.prediction_exists(prediction_id)
        assert not feedback.label_exists(prediction_id)

        feedback.append_label(prediction_id, True)

        assert feedback.label_exists(prediction_id)

    def test_unknown_prediction_is_not_found(self, log_predictions):
        log_predictions([0.1])

        assert not feedback.prediction_exists("00000000-0000-0000-0000-000000000000")

    def test_missing_files_mean_nothing_is_found(self):
        assert not feedback.prediction_exists("anything")
        assert not feedback.label_exists("anything")

    def test_log_from_before_prediction_ids_is_upgraded(self, feedback_paths, log_predictions):
        """Older logs have no prediction_id column; appending must not misalign columns."""
        predictions_path, _ = feedback_paths
        predictions_path.parent.mkdir(parents=True)
        legacy = pd.DataFrame(
            [{**{c: 1.0 for c in RAW_COLUMNS}, "fraud_probability": 0.2, "decision": "allow"}]
        )
        legacy.to_csv(predictions_path, index=False)

        [prediction_id] = log_predictions([0.8])
        log_predictions([0.3])

        log = pd.read_csv(predictions_path)
        assert len(log) == 3
        assert log["prediction_id"].isna().sum() == 1
        assert log.loc[1, "prediction_id"] == prediction_id
        assert log.loc[1, "fraud_probability"] == 0.8
        assert feedback.prediction_exists(prediction_id)


class TestJoin:
    def test_join_keeps_only_labelled_predictions(self, log_predictions):
        ids = log_predictions([0.9, 0.2, 0.7], labels=[True, None, False])

        joined = feedback.load_labelled_predictions()

        assert joined["prediction_id"].tolist() == [ids[0], ids[2]]
        assert joined["Class"].tolist() == [1, 0]
        assert joined["fraud_probability"].tolist() == [0.9, 0.7]

    def test_join_orders_by_prediction_time_not_label_time(self, log_predictions):
        first, second = log_predictions([0.9, 0.2])
        feedback.append_label(second, False)
        feedback.append_label(first, True)

        joined = feedback.load_labelled_predictions()

        assert joined["prediction_id"].tolist() == [first, second]

    def test_labels_for_unknown_predictions_are_ignored(self, log_predictions):
        log_predictions([0.4], labels=[False])
        feedback.append_label("not-a-logged-prediction", True)

        assert len(feedback.load_labelled_predictions()) == 1

    def test_join_without_files_is_empty(self):
        joined = feedback.load_labelled_predictions()

        assert joined.empty
        assert "Class" in joined.columns


class TestTrainingUsesLabels:
    def test_labelled_live_transactions_are_appended(
        self, tmp_path, monkeypatch, sample_raw_data, log_predictions
    ):
        raw_csv = tmp_path / "creditcard.csv"
        sample_raw_data.to_csv(raw_csv, index=False)
        monkeypatch.setattr(ingest, "RAW_CSV", raw_csv)
        log_predictions([0.9, 0.1, 0.6], labels=[True, None, False])

        df = ingest.load_raw_data()

        assert len(df) == len(sample_raw_data) + 2
        added = df.tail(2)
        assert added["Class"].tolist() == [1, 0]
        assert added["Amount"].tolist() == [10.0, 12.0]
        assert set(df.columns) == set(sample_raw_data.columns)
        validate_raw(df)

    def test_feedback_can_be_left_out(
        self, tmp_path, monkeypatch, sample_raw_data, log_predictions
    ):
        raw_csv = tmp_path / "creditcard.csv"
        sample_raw_data.to_csv(raw_csv, index=False)
        monkeypatch.setattr(ingest, "RAW_CSV", raw_csv)
        log_predictions([0.9], labels=[True])

        assert len(ingest.load_raw_data(include_feedback=False)) == len(sample_raw_data)

    def test_rows_that_would_fail_validation_are_dropped(
        self, tmp_path, monkeypatch, sample_raw_data, feedback_paths, log_predictions
    ):
        raw_csv = tmp_path / "creditcard.csv"
        sample_raw_data.to_csv(raw_csv, index=False)
        monkeypatch.setattr(ingest, "RAW_CSV", raw_csv)
        good, bad = log_predictions([0.9, 0.8], labels=[True, True])

        predictions_path, _ = feedback_paths
        log = pd.read_csv(predictions_path)
        log.loc[log["prediction_id"] == bad, "Time"] = -5.0
        log.to_csv(predictions_path, index=False)

        df = ingest.load_raw_data()

        assert len(df) == len(sample_raw_data) + 1
        validate_raw(df)
