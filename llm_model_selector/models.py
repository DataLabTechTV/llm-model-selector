"""Model search and recommendation from Hugging Face.

Queries the Hugging Face API to find models matching hardware constraints.
"""

import json
import time
from dataclasses import dataclass, field
from typing import Optional
from urllib.request import urlopen, Request
from urllib.error import URLError
from urllib.parse import quote_plus


@dataclass
class ModelInfo:
    """A single model from Hugging Face."""
    id: str
    author: str
    model_name: str
    tags: list = field(default_factory=list)
    downloads: int = 0
    likes: int = 0
    size: str = ""
    quantization: str = ""
    framework: str = ""
    license: str = ""
    description: str = ""
    params_b: float = 0.0
    context_length: int = 0
    score: float = 0.0  # Match score for ranking

    @property
    def is_quantized(self) -> bool:
        return any(q in self.tags for q in ["quantized", "gguf", "bitsandbytes", "4bit", "8bit", "awq", "gptq"])

    @property
    def quantization_bits(self) -> int:
        for tag in self.tags:
            if "4bit" in tag or "4-bit" in tag:
                return 4
            if "8bit" in tag or "8-bit" in tag:
                return 8
            if "16bit" in tag or "16-bit" in tag:
                return 16
            if "32bit" in tag or "32-bit" in tag:
                return 36
        return 16  # default FP16

    def estimated_vram_mb(self, quantization_bits: Optional[int] = None) -> int:
        """Estimate VRAM needed in MB (FP16 = 2 bytes per param)."""
        bits = quantization_bits or self.quantization_bits
        bytes_per_param = bits / 8.0
        return int(self.params_b * 1024**3 * bytes_per_param / (1024 * 1024))

    def estimated_ram_mb(self) -> int:
        """Estimate RAM needed for CPU-only inference (rough)."""
        return int(self.params_b * 1024**3 * 2 / (1024 * 1024)) * 1.5  # 1.5x for overhead


def _hf_api_get(endpoint: str, params: Optional[dict] = None) -> list[dict]:
    """Make a GET request to the Hugging Face API."""
    base = "https://huggingface.co/api"
    url = f"{base}/{endpoint}"
    if params:
        query = "&".join(f"{k}={quote_plus(str(v))}" for k, v in params.items())
        url = f"{url}?{query}"

    req = Request(url, headers={"Accept": "application/json"})
    try:
        with urlopen(req, timeout=15) as resp:
            return json.loads(resp.read().decode())
    except URLError as e:
        print(f"API error: {e}", flush=True)
        return []


def search_models(
    max_params_b: float = 7.0,
    min_downloads: int = 1000,
    frameworks: Optional[list[str]] = None,
    quantized_only: bool = False,
    limit: int = 50,
    sort: str = "downloads",
) -> list[ModelInfo]:
    """Search Hugging Face for models matching constraints.

    Args:
        max_params_b: Maximum model size in billions of parameters.
        min_downloads: Minimum downloads to consider.
        frameworks: Filter by framework (e.g., ["pytorch", "transformers"]).
        quantized_only: Only return quantized models.
        limit: Max results to return.
        sort: Sort field ("downloads", "likes", "created", "modified").

    Returns:
        List of ModelInfo sorted by relevance.
    """
    if frameworks is None:
        frameworks = ["transformers"]

    params: dict = {
        "limit": str(limit),
        "sort": sort,
        "direction": "-1",
        "pipeline_tag": "text-generation",
    }

    if quantized_only:
        params["search"] = "gguf"
        # Remove pipeline_tag filter for quantized search (broader results)
        params.pop("pipeline_tag", None)
        # Also relax framework filter for quantized models
        frameworks = None

    models_data = _hf_api_get("models", params)
    if not models_data:
        return []

    results = []
    for item in models_data:
        model = _parse_model(item)
        if model is None:
            continue

        # Filter by params
        if model.params_b > max_params_b:
            continue

        # Filter by downloads
        if model.downloads < min_downloads:
            continue

        # Filter by framework
        if frameworks and not any(f in model.tags for f in frameworks):
            continue

        results.append(model)

    # Score and sort
    for model in results:
        model.score = _compute_score(model, max_params_b)
    results.sort(key=lambda m: m.score, reverse=True)

    return results


def _parse_model(item: dict) -> Optional[ModelInfo]:
    """Parse a model item from HF API response."""
    model_id = item.get("id", "")
    if not model_id:
        return None

    tags = item.get("tags", [])
    downloads = item.get("downloads", 0)
    likes = item.get("likes", 0)
    card_data = item.get("cardData", {}) or {}

    # Extract params
    params_b = 0.0
    if isinstance(card_data, dict):
        params_b = card_data.get("num_params", 0) or 0
    if params_b == 0:
        # Try to infer from model_id
        params_b = _infer_params_from_id(model_id)

    # Extract context length
    context_len = 0
    if isinstance(card_data, dict):
        context_len = card_data.get("max_model_length", 0) or 0
    if context_len == 0:
        context_len = _infer_context_length(model_id)

    # Extract quantization
    quant = ""
    for tag in tags:
        if any(q in tag.lower() for q in ["gguf", "4bit", "8bit", "awq", "gptq", "bitsandbytes"]):
            quant = tag
            break

    # Extract framework
    framework = ""
    for tag in tags:
        if tag in ["pytorch", "transformers", "tensorflow", "safetensors"]:
            framework = tag
            break

    # Extract license
    license_tag = ""
    for tag in tags:
        if tag.startswith("license:"):
            license_tag = tag.split(":", 1)[1]
            break

    return ModelInfo(
        id=model_id,
        author=model_id.split("/")[0] if "/" in model_id else "",
        model_name=model_id.split("/")[-1] if "/" in model_id else model_id,
        tags=tags,
        downloads=downloads,
        likes=likes,
        quantization=quant,
        framework=framework,
        license=license_tag,
        description=card_data.get("license", "")[:200] if isinstance(card_data, dict) else "",
        params_b=params_b,
        context_length=context_len,
    )


def _infer_params_from_id(model_id: str) -> float:
    """Try to infer parameter count from model ID."""
    import re
    # Common patterns: "7B", "13B", "30B", "70B", "1.5B", "0.5B", "3B", "4B", "8B"
    match = re.search(r'(\d+(?:\.\d+)?)\s*[Bb]', model_id)
    if match:
        return float(match.group(1))
    
    # Handle MoE models: "35B-A3B" means 35B total, 3B active
    match = re.search(r'(\d+(?:\.\d+)?)\s*B.*?A(\d+(?:\.\d+)?)\s*B', model_id)
    if match:
        return float(match.group(2))  # Return active params
    
    # Try to get params from HF API cardData (base_model reference)
    try:
        from urllib.request import urlopen, Request
        from urllib.error import URLError
        url = f"https://huggingface.co/api/models/{model_id}"
        req = Request(url, headers={"Accept": "application/json"})
        with urlopen(req, timeout=5) as resp:
            data = json.loads(resp.read().decode())
            card_data = data.get("cardData", {}) or {}
            if isinstance(card_data, dict):
                num_params = card_data.get("num_params", 0)
                if num_params:
                    return num_params / 1e9  # Convert to billions
                # Check base_model
                base_models = card_data.get("base_model", [])
                if base_models and isinstance(base_models, list) and base_models[0]:
                    return _infer_params_from_id(base_models[0])
    except (URLError, KeyError, TypeError, json.JSONDecodeError):
        pass
    
    return 0.0


def _infer_context_length(model_id: str) -> int:
    """Try to infer context length from model ID."""
    import re
    match = re.search(r'(\d{4,6})\s*(?:ctx|context|seq)', model_id, re.IGNORECASE)
    if match:
        return int(match.group(1))
    return 0


def _compute_score(model: ModelInfo, max_params_b: float) -> float:
    """Compute a relevance score for ranking."""
    score = 0.0

    # Downloads (log scale)
    score += min(model.downloads / 10000, 50)

    # Likes
    score += min(model.likes / 100, 20)

    # Closer to max_params_b is better (within budget)
    if model.params_b > 0:
        ratio = model.params_b / max_params_b
        score += (1 - abs(1 - ratio)) * 20  # Peak when at budget limit

    # Quantized models get a boost (more portable)
    if model.is_quantized:
        score += 10

    # Recent models get a slight boost
    score += 5

    return score


def get_model_details(model_id: str) -> Optional[ModelInfo]:
    """Get detailed info for a specific model."""
    models = search_models(max_params_b=999, min_downloads=0, limit=1)
    for m in models:
        if m.id == model_id:
            return m
    return None


def list_quantized_variants(model_id: str) -> list[ModelInfo]:
    """Find quantized variants of a base model."""
    author = model_id.split("/")[0]
    base_name = model_id.split("/")[-1]

    # Search for GGUF variants
    params = {
        "limit": "30",
        "search": f"{base_name} gguf",
        "sort": "downloads",
        "direction": "-1",
    }
    results = _hf_api_get("models", params)
    variants = []
    for item in results:
        mid = item.get("id", "")
        if mid and mid != model_id and "gguf" in item.get("tags", []):
            model = _parse_model(item)
            if model:
                variants.append(model)
    return variants
