"""Keep API tests deterministic and offline."""
import numpy as np
import pytest

from app.services import semantic


class FakeEmbeddingModel:
    def __init__(self):
        self.calls = 0

    def encode(self, texts, normalize_embeddings=True):
        self.calls += 1
        vectors = []
        for text in texts:
            lower = text.casefold()
            vectors.append([
                lower.count("python") + 0.1,
                lower.count("sql") + 0.1,
                lower.count("ai") + 0.1,
            ])
        return np.asarray(vectors, dtype=float)


@pytest.fixture(autouse=True)
def offline_embeddings(monkeypatch):
    model = FakeEmbeddingModel()
    monkeypatch.setattr(semantic, "load_embedding_model", lambda name: model)
    return model
