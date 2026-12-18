from app.services.llm_service import _parse_json


def test_plain_json():
    assert _parse_json('{"answer": "yes"}')["answer"] == "yes"


def test_fenced_json():
    assert _parse_json('```json\n{"answer": "30 days"}\n```')["answer"] == "30 days"


def test_truncated_json_salvages_answer():
    assert _parse_json('{"answer": "Thirty days.", "rationale": "The pol')["answer"] == "Thirty days."


def test_non_json_falls_back_to_raw_text():
    assert _parse_json("Just text")["answer"] == "Just text"
