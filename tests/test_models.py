from datetime import datetime, timezone

import pytest
from pydantic import ValidationError

from logpulse.models import (
    Anomaly,
    Day1Insights,
    DatasetProfile,
    Evidence,
    Level,
    LogFormat,
    LogRecord,
    Prediction,
    Signal,
)

T0 = datetime(2017, 5, 16, 0, 0, tzinfo=timezone.utc)


def test_logrecord_roundtrip():
    r = LogRecord(dataset="openstack", source_file="a.log", line_no=1, message="m", raw="r", level=Level.ERROR)
    assert LogRecord.model_validate_json(r.model_dump_json()) == r


def test_line_no_must_be_positive():
    with pytest.raises(ValidationError):
        Evidence(source_file="a.log", line_no=0, raw="x")


def test_extra_fields_forbidden():
    with pytest.raises(ValidationError):
        LogRecord(dataset="d", source_file="a", line_no=1, message="m", raw="r", bogus=1)


def test_anomaly_classification_literal():
    base = dict(
        anomaly_id="a1", dataset="bgl", detector="hybrid", severity="HIGH", score=0.9,
        window_start=T0, window_end=T0,
    )
    Anomaly(classification="REAL_ANOMALY", **base)
    with pytest.raises(ValidationError):
        Anomaly(classification="MAYBE", **base)


def test_prediction_probability_bounds():
    with pytest.raises(ValidationError):
        Prediction(incident_id="i", dataset="bgl", predicted_failure_type="x", risk_level="LOW", probability=1.5)


def test_day1_insights_serializes():
    prof = DatasetProfile(dataset="bgl", log_format=LogFormat.BGL, source_files=["x"], total_lines=1,
                          parsed_lines=1, unparsed_lines=0)
    a = Anomaly(anomaly_id="a", dataset="bgl", detector="zscore", classification="REAL_ANOMALY",
                severity="LOW", score=1.0, window_start=T0, window_end=T0,
                signals=[Signal(name="error_rate", value=0.3, baseline=0.01, z_score=5.0)],
                evidence=[Evidence(source_file="x", line_no=3, raw="boom")])
    d = Day1Insights(generated_at=T0, datasets=[prof], anomalies=[a])
    again = Day1Insights.model_validate_json(d.model_dump_json())
    assert again.anomalies[0].evidence[0].line_no == 3
