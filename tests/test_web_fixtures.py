import json

from tests.web_fixtures import OUT, build


def test_committed_fixtures_match_the_python_frontend():
    committed = json.loads(OUT.read_text())
    assert committed == json.loads(json.dumps(build())), (
        "run `uv run python -m tests.web_fixtures` and commit web/src/frontend/fixtures.json"
    )
