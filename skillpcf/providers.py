"""Frozen representations and JSON model calls for the SkillPCF experiments."""

import json
import os
from functools import lru_cache

import torch
from torch.nn import functional as F


class Models:
    width = 1536
    embedding = "text-embedding-3-small"
    retriever = "facebook/contriever"

    def __init__(self, backbone, device="cpu"):
        from openai import OpenAI
        from transformers import AutoModel, AutoTokenizer

        self.backbone = backbone
        self.device = device
        self.embeddings = OpenAI(api_key=os.environ["OPENAI_API_KEY"])
        self.chat = OpenAI(
            api_key=os.environ["OPENROUTER_API_KEY"],
            base_url="https://openrouter.ai/api/v1",
        )
        self.tokenizer = AutoTokenizer.from_pretrained(self.retriever)
        self.encoder = AutoModel.from_pretrained(self.retriever).to(device).eval()

        self.embed = lru_cache(maxsize=8192)(self._embed)
        self.key = lru_cache(maxsize=8192)(self._key)

    def _embed(self, text):
        result = self.embeddings.embeddings.create(model=self.embedding, input=[text])
        return torch.tensor(result.data[0].embedding, dtype=torch.float32)

    @torch.no_grad()
    def _key(self, text):
        """Contriever uses masked mean pooling and inner product for retrieval."""
        tokens = self.tokenizer(text, truncation=True, max_length=512, return_tensors="pt")
        tokens = tokens.to(self.device)
        sequence = self.encoder(**tokens).last_hidden_state[0]
        return sequence[tokens.attention_mask[0].bool()].mean(0).cpu()

    def ask(self, prompt, images=(), *, judge=False):
        content = [{"type": "text", "text": prompt}]
        content.extend({"type": "image_url", "image_url": {"url": url}} for url in images)
        response = self.chat.chat.completions.create(
            model="openai/gpt-4o-mini" if judge else self.backbone,
            temperature=0,
            max_tokens=2048,
            response_format={"type": "json_object"},
            messages=[{"role": "user", "content": content}],
        )
        payload = json.loads(response.choices[0].message.content)
        if not isinstance(payload, dict):
            raise ValueError("Expected a single JSON object from the model")
        return payload


def retrieve(models, memory, context, depth=5):
    """Return original indices so an update edits the right record after ranking."""
    if not memory:
        return []
    query = models.key(context)
    keys = torch.stack([models.key(entry) for entry in memory])
    indices = torch.argsort(keys @ query, descending=True, stable=True)[:depth]
    return [(int(i), memory[int(i)]) for i in indices]


def state_vector(models, span, retrieved, pooling):
    current = models.embed(span)
    if not retrieved:
        pooled = torch.zeros_like(current)
    else:
        vectors = torch.stack([models.embed(text) for _, text in retrieved])
        if pooling == "mean":
            pooled = vectors.mean(0)
        elif pooling == "similarity":
            weights = torch.softmax(F.cosine_similarity(vectors, current), dim=0)
            pooled = weights @ vectors
        else:
            raise ValueError(f"Unknown pooling method {pooling}")
    return torch.cat((current, pooled))
