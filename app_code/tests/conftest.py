"""
Pytest configuration and shared fixtures.
"""
import os
import pytest


@pytest.fixture(autouse=True)
def set_test_environment(monkeypatch):
    """Set test environment variables to avoid loading production .env"""
    monkeypatch.setenv("QDRANT_HOST", "localhost")
    monkeypatch.setenv("QDRANT_PORT", "6333")
    monkeypatch.setenv("OLLAMA_BASE_URL", "http://localhost:11434")
    monkeypatch.setenv("REDIS_HOST", "localhost")
    monkeypatch.setenv("REDIS_PORT", "6379")
    monkeypatch.setenv("REDIS_PASSWORD", "test_password")
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "")
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", "")
    monkeypatch.setenv("API_SECRET_KEY", "test_secret_key_32_characters_long_xx")
    monkeypatch.setenv("POSTGRES_PASSWORD", "test")
    monkeypatch.setenv("CLICKHOUSE_PASSWORD", "test")
