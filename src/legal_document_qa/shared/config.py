import os
from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    app_name: str = Field(
        default="Legal Document Q&A",
        validation_alias="APP_NAME",
    )
    app_version: str = Field(default="0.1.0", validation_alias="APP_VERSION")
    app_env: Literal["development", "test", "production"] = Field(
        default="development",
        validation_alias="APP_ENV",
    )
    logging_level: str = Field(default="INFO", validation_alias="LOGGING_LEVEL")

    gemini_api_key: SecretStr = Field(
        default=SecretStr(""),
        validation_alias="GEMINI_API_KEY",
    )
    gemini_grading_model: str = Field(
        default="gemini-3.5-flash",
        validation_alias="GEMINI_GRADING_MODEL",
    )
    gemini_answer_model: str = Field(
        default="gemini-3.6-flash",
        validation_alias="GEMINI_ANSWER_MODEL",
    )
    gemini_embedding_model: str = Field(
        default="gemini-embedding-001",
        validation_alias="GEMINI_EMBEDDING_MODEL",
    )
    embedding_dimension: int = Field(
        default=768,
        ge=128,
        le=3072,
        validation_alias="EMBEDDING_DIMENSION",
    )
    gemini_temperature: float = Field(
        default=0.0,
        ge=0.0,
        le=2.0,
        validation_alias="GEMINI_TEMPERATURE",
    )
    gemini_max_output_tokens: int = Field(
        default=800,
        ge=64,
        le=8192,
        validation_alias="GEMINI_MAX_OUTPUT_TOKENS",
    )
    provider_timeout_seconds: int = Field(
        default=45,
        ge=5,
        le=300,
        validation_alias="PROVIDER_TIMEOUT_SECONDS",
    )

    pinecone_api_key: SecretStr = Field(
        default=SecretStr(""),
        validation_alias="PINECONE_API_KEY",
    )
    pinecone_index_name: str = Field(
        default="legal-document-qa",
        min_length=1,
        validation_alias="PINECONE_INDEX_NAME",
    )
    pinecone_namespace: str = Field(
        default="sample-corpus-v1",
        min_length=1,
        validation_alias="PINECONE_NAMESPACE",
    )
    pinecone_cloud: Literal["aws", "gcp", "azure"] = Field(
        default="aws",
        validation_alias="PINECONE_CLOUD",
    )
    pinecone_region: str = Field(
        default="us-east-1",
        min_length=1,
        validation_alias="PINECONE_REGION",
    )
    pinecone_index_ready_timeout_seconds: int = Field(
        default=60,
        ge=5,
        le=300,
        validation_alias="PINECONE_INDEX_READY_TIMEOUT_SECONDS",
    )

    retrieval_top_k: int = Field(
        default=6,
        ge=1,
        le=20,
        validation_alias="RETRIEVAL_TOP_K",
    )
    retrieval_min_score: float = Field(
        default=0.35,
        ge=-1.0,
        le=1.0,
        validation_alias="RETRIEVAL_MIN_SCORE",
    )
    context_max_chunks: int = Field(
        default=6,
        ge=1,
        le=10,
        validation_alias="CONTEXT_MAX_CHUNKS",
    )
    graph_recursion_limit: int = Field(
        default=8,
        ge=6,
        le=50,
        validation_alias="GRAPH_RECURSION_LIMIT",
    )
    qa_request_timeout_seconds: float = Field(
        default=90.0,
        ge=0.01,
        le=300.0,
        validation_alias="QA_REQUEST_TIMEOUT_SECONDS",
    )

    corpus_path: Path = Field(default=Path("corpus"), validation_alias="CORPUS_PATH")
    chunk_size: int = Field(
        default=900,
        ge=200,
        le=8000,
        validation_alias="CHUNK_SIZE",
    )
    chunk_overlap: int = Field(
        default=120,
        ge=0,
        le=2000,
        validation_alias="CHUNK_OVERLAP",
    )
    embedding_batch_size: int = Field(
        default=16,
        ge=1,
        le=100,
        validation_alias="EMBEDDING_BATCH_SIZE",
    )
    pinecone_upsert_batch_size: int = Field(
        default=100,
        ge=1,
        le=500,
        validation_alias="PINECONE_UPSERT_BATCH_SIZE",
    )

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    @model_validator(mode="after")
    def validate_chunking_configuration(self) -> "Settings":
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("CHUNK_OVERLAP must be smaller than CHUNK_SIZE")
        if self.context_max_chunks > self.retrieval_top_k:
            raise ValueError("CONTEXT_MAX_CHUNKS cannot exceed RETRIEVAL_TOP_K")
        return self

    def runtime_configuration_errors(self) -> list[str]:
        errors: list[str] = []
        placeholder_fragments = ("replace-with", "your-api-key", "dummy")

        for variable_name, secret in (
            ("GEMINI_API_KEY", self.gemini_api_key),
            ("PINECONE_API_KEY", self.pinecone_api_key),
        ):
            value = secret.get_secret_value().strip()
            if not value or any(
                fragment in value.lower() for fragment in placeholder_fragments
            ):
                errors.append(f"{variable_name} is missing or still a placeholder")

        return errors

    def validate_runtime_configuration(self) -> None:
        errors = self.runtime_configuration_errors()
        if errors:
            raise RuntimeError("Invalid runtime configuration: " + "; ".join(errors))


@lru_cache
def get_settings() -> Settings:
    secrets_dir = os.getenv("APP_SECRETS_DIR", "").strip()
    return Settings(_secrets_dir=secrets_dir or None)  # type: ignore[call-arg]


settings = get_settings()
