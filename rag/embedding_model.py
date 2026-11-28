from __future__ import annotations

import logging
from typing import Any

from utils.progress import progress_iter


def _mean_pool(last_hidden_state: Any, attention_mask: Any) -> Any:
    import torch

    mask = attention_mask.unsqueeze(-1).expand(last_hidden_state.size()).float()
    summed = torch.sum(last_hidden_state * mask, dim=1)
    counts = torch.clamp(mask.sum(dim=1), min=1e-9)
    return summed / counts


class QwenEmbeddingModel:
    def __init__(self, model_name: str, device: str = "auto", max_length: int = 512):
        try:
            import torch
            from transformers import AutoModel, AutoTokenizer
        except ImportError as exc:
            raise RuntimeError("Missing dependencies: pip install torch transformers") from exc

        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = device
        self.max_length = max_length
        logging.info("Loading embedding model=%s device=%s", model_name, device)
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
        self.model = AutoModel.from_pretrained(model_name, trust_remote_code=True)
        self.model.to(device)
        self.model.eval()

    def encode(self, texts: list[str], batch_size: int = 8):
        import numpy as np
        import torch
        import torch.nn.functional as F

        all_vectors = []
        with torch.no_grad():
            batch_starts = range(0, len(texts), batch_size)
            total_batches = (len(texts) + batch_size - 1) // batch_size
            for start in progress_iter(batch_starts, desc="Embedding batches", total=total_batches):
                batch = texts[start : start + batch_size]
                logging.info("Embedding batch %d-%d / %d", start + 1, start + len(batch), len(texts))
                encoded = self.tokenizer(
                    batch,
                    padding=True,
                    truncation=True,
                    max_length=self.max_length,
                    return_tensors="pt",
                )
                encoded = {k: v.to(self.device) for k, v in encoded.items()}
                output = self.model(**encoded)
                if getattr(output, "pooler_output", None) is not None:
                    vectors = output.pooler_output
                else:
                    vectors = _mean_pool(output.last_hidden_state, encoded["attention_mask"])
                vectors = F.normalize(vectors, p=2, dim=1)
                all_vectors.append(vectors.cpu().numpy())
        return np.vstack(all_vectors).astype("float32")


class OpenAICompatibleEmbeddingModel:
    """Embedding client for HTTP/OpenAI-compatible embedding services."""

    def __init__(
        self,
        model_name: str,
        base_url: str,
        api_key: str = "EMPTY",
        timeout: float = 120,
        normalize: bool = True,
        endpoint: str | None = None,
    ):
        if not endpoint and not base_url:
            raise ValueError("embedding.endpoint or embedding.base_url is required when provider=openai_compatible")
        self.model_name = model_name
        self.endpoint = endpoint or build_embedding_endpoint(base_url)
        self.normalize = normalize
        self.api_key = api_key or "EMPTY"
        self.timeout = timeout
        logging.info("Using HTTP embedding model=%s endpoint=%s", model_name, self.endpoint)

    def encode(self, texts: list[str], batch_size: int = 8):
        import numpy as np

        all_vectors: list[list[float]] = []
        batch_starts = range(0, len(texts), batch_size)
        total_batches = (len(texts) + batch_size - 1) // batch_size if texts else 0
        for start in progress_iter(batch_starts, desc="Embedding API batches", total=total_batches):
            batch = texts[start : start + batch_size]
            logging.info("Embedding API batch %d-%d / %d", start + 1, start + len(batch), len(texts))
            payload = post_embedding_request(
                endpoint=self.endpoint,
                model_name=self.model_name,
                inputs=batch,
                api_key=self.api_key,
                timeout=self.timeout,
            )
            all_vectors.extend(extract_embedding_vectors(payload))
        vectors = np.asarray(all_vectors, dtype="float32")
        if self.normalize and vectors.size:
            norms = np.linalg.norm(vectors, axis=1, keepdims=True)
            norms = np.maximum(norms, 1e-12)
            vectors = vectors / norms
        return vectors


def create_embedding_model(config: dict[str, Any]):
    """Create the configured embedding backend.

    provider=local uses transformers on this machine.
    provider=openai_compatible calls a remote OpenAI-compatible /v1/embeddings service.
    """

    provider = str(config.get("provider", "local")).lower()
    model_name = config.get("model_name", "Qwen/Qwen3-Embedding-0.6B")
    if provider in {"openai_compatible", "openai", "api", "server"}:
        return OpenAICompatibleEmbeddingModel(
            model_name=model_name,
            base_url=config.get("base_url", ""),
            api_key=config.get("api_key", "EMPTY"),
            timeout=float(config.get("timeout", config.get("timeout_seconds", 120))),
            normalize=bool(config.get("normalize", True)),
            endpoint=config.get("endpoint"),
        )
    if provider in {"local", "transformers", "hf", "huggingface"}:
        return QwenEmbeddingModel(
            model_name=model_name,
            device=config.get("device", "auto"),
            max_length=int(config.get("max_length", 512)),
        )
    raise ValueError(f"Unsupported embedding.provider: {provider}")


def build_embedding_endpoint(base_url: str) -> str:
    base = (base_url or "").rstrip("/")
    if base.endswith("/embeddings"):
        return base
    return f"{base}/embeddings"


def post_embedding_request(
    endpoint: str,
    model_name: str,
    inputs: list[str],
    api_key: str,
    timeout: float,
) -> dict[str, Any]:
    try:
        import requests
    except ImportError as exc:
        raise RuntimeError("Missing dependency: pip install requests") from exc
    response = requests.post(
        endpoint,
        headers=build_auth_headers(api_key),
        json={"model": model_name, "input": inputs if len(inputs) != 1 else inputs[0]},
        timeout=timeout,
    )
    response.raise_for_status()
    return response.json()


def build_auth_headers(api_key: str) -> dict[str, str]:
    headers = {"Content-Type": "application/json", "Accept": "application/json"}
    if api_key and api_key != "EMPTY":
        headers["Authorization"] = api_key if " " in api_key else f"Bearer {api_key}"
    return headers


def extract_embedding_vectors(payload: dict[str, Any]) -> list[list[float]]:
    data = payload.get("data")
    if isinstance(data, list):
        sorted_data = sorted(
            [item for item in data if isinstance(item, dict) and "embedding" in item],
            key=lambda item: item.get("index", 0),
        )
        return [item["embedding"] for item in sorted_data]
    embeddings = payload.get("embeddings")
    if isinstance(embeddings, list) and embeddings and isinstance(embeddings[0], list):
        return embeddings
    embedding = payload.get("embedding")
    if isinstance(embedding, list):
        return [embedding]
    raise ValueError(f"Embedding response does not contain vectors. keys={list(payload.keys())}")
