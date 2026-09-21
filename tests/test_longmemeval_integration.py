"""occurred_at plumbing against the live stack."""

import time
from datetime import UTC, datetime

import pytest

from evals.runner import EVAL_USER_PREFIX, preflight, reset_prefix_data


@pytest.mark.skipif(bool(preflight()), reason="full stack required")
def test_ingest_occurred_at_lands_on_episode():
    from frontend import demo_runtime as rt

    handle = rt.bootstrap()
    reset_prefix_data(alias_names=())
    user_id = f"{EVAL_USER_PREFIX}occurred-at-test"
    when = datetime(2023, 5, 20, 2, 21, tzinfo=UTC)
    resp = handle.client.post(
        "/memory/ingest",
        headers=handle.auth,
        json={
            "session_id": f"{user_id}-s000",
            "user_id": user_id,
            "messages": [
                {"role": "user", "content": "I adopted a cat named Miso."},
                {"role": "assistant", "content": "Congratulations on Miso!"},
            ],
            "occurred_at": when.isoformat(),
        },
    )
    assert resp.status_code == 202, resp.text

    from app.api import services as api_services

    deadline = time.monotonic() + 120
    row = None
    while time.monotonic() < deadline and row is None:
        with api_services.get_postgres_engine().connect() as conn:
            row = conn.exec_driver_sql(
                "SELECT start_time, end_time FROM episodes WHERE session_id = %s",
                (f"{user_id}-s000",),
            ).fetchone()
        if row is None:
            time.sleep(1)
    assert row is not None, "episode never appeared"
    assert row[0] == when and row[1] == when
