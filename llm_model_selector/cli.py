"""Command-line interface for LLM model selector."""

import argparse
import json
import sys
from pathlib import Path

from rich.console import Console
from rich.table import Table
from rich.panel import Panel
from rich.markdown import Markdown

from llm_model_selector.hardware import detect_hardware, HardwareProfile
from llm_model_selector.models import search_models, list_quantized_variants, ModelInfo


console = Console()


def cmd_detect(args):
    """Detect and display hardware profile."""
    profile = detect_hardware()
    console.print(Panel(profile.summary(), title="🔍 Hardware Profile", border_style="blue"))


def cmd_search(args):
    """Search for models matching hardware."""
    profile = detect_hardware()

    console.print()
    console.print(Panel(profile.summary(), title="🔍 Hardware Profile", border_style="blue"))
    console.print()

    max_params = args.max_params or profile.recommended_max_params_b
    quantized = args.quantized

    console.print(f"🔎 Searching for models ≤ {max_params:.1f}B params...")
    if quantized:
        console.print("   (quantized only)")

    models = search_models(
        max_params_b=max_params,
        min_downloads=args.min_downloads,
        quantized_only=quantized,
        limit=args.limit,
    )

    if not models:
        console.print("[yellow]No models found matching your criteria.[/yellow]")
        return

    # Display results
    table = Table(title=f"Top {len(models)} Model Recommendations", show_lines=True)
    table.add_column("Model", style="cyan", no_wrap=True)
    table.add_column("Params", justify="right")
    table.add_column("VRAM est.", justify="right")
    table.add_column("Quant", style="green")
    table.add_column("Downloads", justify="right")
    table.add_column("Score", justify="right")

    for i, model in enumerate(models[:20], 1):
        vram = model.estimated_vram_mb()
        table.add_row(
            f"{i}. {model.id}",
            f"{model.params_b:.1f}B" if model.params_b > 0 else "?",
            f"{vram:,} MB",
            model.quantization or "FP16",
            f"{model.downloads:,}",
            f"{model.score:.1f}",
        )

    console.print(table)
    console.print()
    console.print("[dim]💡 Tip: Use --quantized for models that fit in less VRAM[/dim]")
    console.print("[dim]💡 Tip: Use --max-params to override auto-detection[/dim]")


def cmd_details(args):
    """Show details for a specific model."""
    model_id = args.model_id

    console.print(f"📋 Details for: {model_id}")
    console.print()

    # Get model info
    models = search_models(max_params_b=999, min_downloads=0, limit=100)
    found = None
    for m in models:
        if m.id == model_id:
            found = m
            break

    if not found:
        console.print(f"[red]Model '{model_id}' not found in search results.[/red]")
        console.print("[dim]Try running 'search' first to populate the cache.[/dim]")
        return

    # Display info
    vram = found.estimated_vram_mb()
    ram = found.estimated_ram_mb()

    info_table = Table(show_header=False, box=None)
    info_table.add_column("Field", style="bold")
    info_table.add_column("Value")
    info_table.add_row("Model ID", found.id)
    info_table.add_row("Parameters", f"{found.params_b:.1f}B" if found.params_b > 0 else "Unknown")
    info_table.add_row("Estimated VRAM", f"{vram:,} MB")
    info_table.add_row("Estimated RAM (CPU)", f"{ram:,} MB")
    info_table.add_row("Quantization", found.quantization or "FP16")
    info_table.add_row("Framework", found.framework or "N/A")
    info_table.add_row("License", found.license or "N/A")
    info_table.add_row("Downloads", f"{found.downloads:,}")
    info_table.add_row("Likes", f"{found.likes:,}")
    info_table.add_row("Context Length", f"{found.context_length:,}" if found.context_length > 0 else "Unknown")
    info_table.add_row("Tags", ", ".join(found.tags[:10]) if found.tags else "N/A")

    console.print(info_table)

    # Check hardware fit
    console.print()
    profile = detect_hardware()
    if profile.gpu_vram_mb > 0:
        if vram <= profile.gpu_vram_mb * 0.8:  # 80% of VRAM
            console.print("[green]✅ Fits in your GPU VRAM![/green]")
        else:
            console.print(f"[yellow]⚠️  Exceeds VRAM by {vram - profile.gpu_vram_mb:,} MB[/yellow]")
            console.print(f"[dim]   Consider quantized variants or CPU-only inference[/dim]")

    # Show quantized variants
    variants = list_quantized_variants(found.id)
    if variants:
        console.print()
        console.print(f"[bold]📦 {len(variants)} quantized variants found:[/bold]")
        var_table = Table(show_header=True)
        var_table.add_column("Variant", style="cyan")
        var_table.add_column("Quant", style="green")
        var_table.add_column("Downloads", justify="right")
        for v in variants[:10]:
            var_table.add_row(v.id, v.quantization or "GGUF", f"{v.downloads:,}")
        console.print(var_table)


def cmd_save(args):
    """Save recommendations to a file."""
    profile = detect_hardware()
    max_params = args.max_params or profile.recommended_max_params_b

    models = search_models(
        max_params_b=max_params,
        min_downloads=args.min_downloads,
        quantized_only=args.quantized,
        limit=args.limit,
    )

    output = {
        "hardware": {
            "cpu_model": profile.cpu_model,
            "cpu_cores": profile.cpu_cores,
            "gpu_model": profile.gpu_model,
            "gpu_vram_mb": profile.gpu_vram_mb,
            "total_ram_mb": profile.total_ram_mb,
            "recommended_max_params_b": profile.recommended_max_params_b,
        },
        "models": [
            {
                "id": m.id,
                "params_b": m.params_b,
                "vram_mb": m.estimated_vram_mb(),
                "quantization": m.quantization,
                "downloads": m.downloads,
                "score": m.score,
            }
            for m in models
        ],
    }

    path = Path(args.output)
    path.write_text(json.dumps(output, indent=2))
    console.print(f"[green]✅ Saved {len(models)} models to {path}[/green]")


def main():
    parser = argparse.ArgumentParser(
        description="Hardware-aware LLM model selector and benchmark framework",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  llm-select detect              Show your hardware profile
  llm-select search              Find models matching your hardware
  llm-select search --quantized  Only quantized models
  llm-select search --max-params 7  Limit to 7B params
  llm-select details meta-llama/Llama-3.2-3B  Show model details
  llm-select save --output recs.json  Save recommendations
        """,
    )

    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    # detect
    subparsers.add_parser("detect", help="Detect and display hardware profile")

    # search
    search_parser = subparsers.add_parser("search", help="Search for models")
    search_parser.add_argument("--max-params", type=float, help="Max params in billions")
    search_parser.add_argument("--quantized", action="store_true", help="Only quantized models")
    search_parser.add_argument("--min-downloads", type=int, default=1000, help="Min downloads (default: 1000)")
    search_parser.add_argument("--limit", type=int, default=50, help="Max results (default: 50)")

    # details
    details_parser = subparsers.add_parser("details", help="Show model details")
    details_parser.add_argument("model_id", help="Model ID (e.g., meta-llama/Llama-3.2-3B)")

    # save
    save_parser = subparsers.add_parser("save", help="Save recommendations to JSON")
    save_parser.add_argument("--output", "-o", default="recommendations.json", help="Output file")
    save_parser.add_argument("--max-params", type=float, help="Max params in billions")
    save_parser.add_argument("--quantized", action="store_true", help="Only quantized models")
    save_parser.add_argument("--min-downloads", type=int, default=1000, help="Min downloads")
    save_parser.add_argument("--limit", type=int, default=50, help="Max results")

    args = parser.parse_args()

    if not args.command:
        parser.print_help()
        sys.exit(1)

    commands = {
        "detect": cmd_detect,
        "search": cmd_search,
        "details": cmd_details,
        "save": cmd_save,
    }

    cmd = commands.get(args.command)
    if cmd:
        cmd(args)
    else:
        parser.print_help()
        sys.exit(1)


if __name__ == "__main__":
    main()
