"""Configuration is read when a service is created, not at import time."""
import os
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parents[2]

@dataclass(frozen=True)
class GenerationConfig:
    provider: str = 'extractive'
    ollama_url: str = 'http://127.0.0.1:11434'
    ollama_model: str = 'qwen2.5:3b'
    transformer_model: str = 'Qwen/Qwen2.5-0.5B-Instruct'
    timeout_seconds: float = 90
    max_documents: int = 4
    max_evidence_chars: int = 16000
    max_query_chars: int = 6500

    def __post_init__(self):
        if self.provider not in {'extractive','ollama','transformers'}:
            raise ValueError('Unknown SUPPORTIQ_GENERATOR')
        if not 1 <= self.timeout_seconds <= 300 or not 1 <= self.max_documents <= 20:
            raise ValueError('Invalid generation timeout or document limit')
        if not 100 <= self.max_evidence_chars <= 100000 or not 1 <= self.max_query_chars <= 10000:
            raise ValueError('Invalid generation context limit')
        url = urlparse(self.ollama_url)
        if url.scheme not in {'http','https'} or not url.hostname or url.username or url.password:
            raise ValueError('Invalid Ollama server URL')

    @classmethod
    def from_env(cls):
        return cls(provider=os.getenv('SUPPORTIQ_GENERATOR','extractive'),
                   ollama_url=os.getenv('SUPPORTIQ_OLLAMA_URL','http://127.0.0.1:11434'),
                   ollama_model=os.getenv('SUPPORTIQ_OLLAMA_MODEL','qwen2.5:3b'),
                   transformer_model=os.getenv('SUPPORTIQ_GENERATIVE_MODEL','Qwen/Qwen2.5-0.5B-Instruct'),
                   timeout_seconds=float(os.getenv('SUPPORTIQ_GENERATION_TIMEOUT','90')),
                   max_documents=int(os.getenv('SUPPORTIQ_MAX_EVIDENCE_DOCUMENTS','4')),
                   max_evidence_chars=int(os.getenv('SUPPORTIQ_MAX_EVIDENCE_CHARS','16000')))
