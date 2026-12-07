from datetime import datetime, timezone

from scheduler import rate_limit_retry_due


def test_rate_limit_retry_waits_until_reset_plus_grace():
    now = datetime(2026, 12, 7, 21, 30, tzinfo=timezone.utc)
    errors = '["GitHub API rate limit reached; reset_epoch=1796679212"]'
    assert rate_limit_retry_due(errors, now) is False
    assert rate_limit_retry_due(errors, datetime(2026, 12, 7, 21, 34, tzinfo=timezone.utc)) is True


def test_rate_limit_retry_returns_none_without_reset_marker():
    assert rate_limit_retry_due("[]", datetime.now(timezone.utc)) is None
