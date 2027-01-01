"""Settings share one `.env` with tools that have keys of their own."""

from app.config import Settings


def test_a_key_the_service_does_not_use_is_ignored(tmp_path):
    env = tmp_path / ".env"
    env.write_text("ANTHROPIC_API_KEY=not-a-key\nOLLAMA_MODEL=from-file\n")
    settings = Settings(_env_file=env)
    assert settings.ollama_model == "from-file"
    assert not hasattr(settings, "anthropic_api_key")
