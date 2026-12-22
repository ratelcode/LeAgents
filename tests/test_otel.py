from leagents.events.bus import Event
from leagents.events.otel import make_otel_subscriber, span_body


def test_span_body_uses_stable_trace_and_event_name():
    event = Event("run-1", "train", "job_finished", cycle=0, payload={"duration_s": 1.5}, ts=10.0)
    span = span_body(event)["resourceSpans"][0]["scopeSpans"][0]["spans"][0]
    assert span["name"] == "train/job_finished"
    assert len(span["traceId"]) == 32
    assert len(span["spanId"]) == 16
    assert span["endTimeUnixNano"] != span["startTimeUnixNano"]


def test_otel_export_failure_is_ignored():
    subscriber = make_otel_subscriber("http://127.0.0.1:1")
    subscriber(Event("run-1", "decide", "decision", cycle=0))
