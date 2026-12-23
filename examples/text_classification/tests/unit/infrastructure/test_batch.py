import pytest

from text_classification.infrastructure.batch import parse_record


@pytest.mark.parametrize(
    "line",
    [
        '{"text":"missing ID"}',
        '{"request_id":1,"text":"numeric ID"}',
        '{"request_id":"001","text":"  "}',
        '{"request_id":"001","text":"hello","sentiment":"positive"}',
        "invalid",
    ],
)
def test_rejects_invalid_record(line: str) -> None:
    with pytest.raises(ValueError):
        parse_record(line)
