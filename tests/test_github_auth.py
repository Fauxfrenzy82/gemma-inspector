from app.collectors.github import GitHubCollector


def test_github_collector_uses_optional_read_token(monkeypatch):
    monkeypatch.setenv("GITHUB_TOKEN", "test-read-token")
    collector = GitHubCollector()
    try:
        assert collector.client.headers["Authorization"] == "Bearer test-read-token"
    finally:
        collector.client.close()
