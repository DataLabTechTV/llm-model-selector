# LLM Model Selector

Hardware-aware LLM model selector and benchmark framework.

## Quick Start

```bash
# Detect your hardware
uv run llm-select detect

# Find models that fit your hardware
uv run llm-select search

# Find quantized models (fits in less VRAM)
uv run llm-select search --quantized

# See details for a specific model
uv run llm-select details meta-llama/Llama-3.2-3B

# Save recommendations to JSON
uv run llm-select save -o recs.json
```

## Commands

| Command | Description |
|---------|-------------|
| `detect` | Detect and display your hardware profile |
| `search` | Search Hugging Face for models matching your hardware |
| `details <model>` | Show detailed info for a specific model |
| `save` | Save recommendations to a JSON file |

## Hardware Detection

Automatically detects:
- **CPU**: model, cores, threads
- **GPU**: model, VRAM, vendor (NVIDIA/AMD/Apple)
- **RAM**: total and available
- **OS**: platform information

Based on this, it recommends models that fit your hardware budget.

## Model Selection

Models are ranked by a composite score considering:
- Download count (popularity)
- Likes (community approval)
- Parameter count (closer to your budget = better)
- Quantization availability (more portable)

## Requirements

- Python 3.11+
- Internet connection (for Hugging Face API)
