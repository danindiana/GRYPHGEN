"""Configuration management for agentic services."""

from functools import lru_cache
from typing import Optional

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""

    # Service Configuration
    service_name: str = Field(default="agentic-service")
    environment: str = Field(default="development")
    debug: bool = Field(default=False)
    log_level: str = Field(default="INFO")

    # API Configuration
    api_host: str = Field(default="0.0.0.0")
    api_port: int = Field(default=8000)
    api_workers: int = Field(default=4)
    api_reload: bool = Field(default=False)

    # Database Configuration
    database_url: str = Field(
        default="postgresql://agentic:agentic_password@localhost:5432/agentic_db"
    )
    db_pool_size: int = Field(default=10)
    db_max_overflow: int = Field(default=20)

    # Kafka Configuration
    kafka_bootstrap_servers: str = Field(default="localhost:29092")
    kafka_topic_code_generation: str = Field(default="code-generation")
    kafka_topic_testing: str = Field(default="automated-testing")
    kafka_topic_documentation: str = Field(default="documentation")
    kafka_topic_project_mgmt: str = Field(default="project-management")
    kafka_topic_collaboration: str = Field(default="collaboration")
    kafka_topic_self_improvement: str = Field(default="self-improvement")

    # Redis Configuration
    redis_url: str = Field(default="redis://localhost:6379")
    redis_password: Optional[str] = None

    # MinIO/S3 Configuration
    minio_endpoint: str = Field(default="localhost:9000")
    minio_access_key: str = Field(default="minioadmin")
    minio_secret_key: str = Field(default="minioadmin")
    minio_bucket: str = Field(default="agentic-artifacts")
    minio_secure: bool = Field(default=False)

    # LLM Backend — ollama | anthropic | openai
    gryphgen_llm_backend: str = Field(default="ollama")

    # Ollama — legacy single-backend (kept for compat)
    ollama_base_url: str = Field(default="http://127.0.0.1:11434")
    ollama_model: str = Field(default="devstral:24b")

    # Tandem pipeline — THINKER (GPU 0) + CODER (GPU 1)
    ollama_thinker_url: str = Field(default="http://127.0.0.1:11434")
    ollama_coder_url: str = Field(default="http://127.0.0.1:11436")
    thinker_model: str = Field(default="deepseek-r1:14b")
    coder_model: str = Field(default="qwen2.5-coder:7b")

    # Anthropic / OpenAI
    openai_api_key: Optional[str] = None
    anthropic_api_key: Optional[str] = None
    anthropic_model: str = Field(default="claude-sonnet-4-6")
    openai_model: str = Field(default="gpt-4o")

    # Mistral API
    mistral_api_key: str = Field(default="")
    mistral_model: str = Field(default="mistral-small-latest")
    gryphgen_worker_concurrency: int = Field(default=6)

    code_gen_temperature: float = Field(default=0.7)
    code_gen_max_tokens: int = Field(default=4096)

    # GPU Configuration
    cuda_visible_devices: str = Field(default="0")
    gpu_memory_limit: int = Field(default=14)  # GB
    use_gpu: bool = Field(default=True)
    mixed_precision: bool = Field(default=True)

    # API key auth — comma-separated SHA-256 hashes
    gryphgen_api_keys: str = Field(default="")

    # Security
    jwt_secret_key: str = Field(default="changeme-in-production")
    jwt_algorithm: str = Field(default="HS256")
    jwt_expiration_minutes: int = Field(default=60)

    # Performance
    max_requests: int = Field(default=1000)
    timeout: int = Field(default=30)

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
    )

    @field_validator("log_level")
    @classmethod
    def validate_log_level(cls, v: str) -> str:
        """Validate log level."""
        valid_levels = ["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"]
        if v.upper() not in valid_levels:
            raise ValueError(f"Invalid log level. Must be one of {valid_levels}")
        return v.upper()


@lru_cache()
def get_settings() -> Settings:
    """Get cached settings instance."""
    return Settings()
