import click
from pathlib import Path
from rich.console import Console
from rich.table import Table
from rich.panel import Panel

from extractor.image_processor import get_processed_image
from extractor.fallback_router import extract_with_fallback
from extractor.parser import parse_response
from utils.file_handler import save_result_json, save_results_csv
from utils.logger import logger

console = Console()

SUPPORTED = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

def process_single(image_path: str, engine: str = None) -> dict:
    b64, media_type, pil_img = get_processed_image(image_path)

    if engine:
        from config import ENGINE_PRIORITY
        ENGINE_PRIORITY.clear()
        ENGINE_PRIORITY.insert(0, engine)

    raw, engine_used = extract_with_fallback(b64, media_type, pil_img)
    result = parse_response(raw, source_image=image_path, engine=engine_used)
    data   = result.model_dump()

    table = Table(
        title=f"🔵 [bold]{Path(image_path).name}[/bold] via [bold green]{engine_used.upper()}[/bold green]",
        show_header=True, header_style="bold cyan"
    )
    table.add_column("Field", style="bold yellow", min_width=22)
    table.add_column("Value", style="white")

    skip = {"source_image", "engine_used"}
    for key, val in data.items():
        if key in skip or val is None:
            continue
        display = ", ".join(val) if isinstance(val, list) else str(val)
        table.add_row(key.replace("_", " ").title(), display)

    console.print(table)
    return data


@click.command()
@click.argument("input_path", type=click.Path(exists=True))
@click.option("--save",   is_flag=True, help="Save each result as JSON")
@click.option("--csv",    "to_csv", is_flag=True, help="Save all results to CSV")
@click.option("--engine", default=None, help="Force engine: gemini | groq | ollama")
def run(input_path, save, to_csv, engine):
    """
    Extract gas cylinder info from IMAGE or FOLDER of images.

    Examples:\n
        python main.py cylinder.jpg\n
        python main.py C:\\images\\cylinders\\ --save --csv\n
        python main.py cylinder.jpg --engine groq
    """
    path = Path(input_path)
    all_results = []

    # --- Folder mode ---
    if path.is_dir():
        images = [f for f in path.iterdir() if f.suffix.lower() in SUPPORTED]
        if not images:
            console.print(f"[red]No supported images found in {path}[/red]")
            console.print(f"Supported formats: {', '.join(SUPPORTED)}")
            return

        console.print(Panel(
            f"[bold cyan]Cylinder OCR — Batch Mode[/bold cyan]\n"
            f"Found [bold]{len(images)}[/bold] images in [dim]{path}[/dim]",
            expand=False
        ))

        for img in sorted(images):
            console.rule(f"[dim]{img.name}[/dim]")
            try:
                data = process_single(str(img), engine)
                all_results.append(data)
                if save:
                    out = save_result_json(data, img.stem)
                    console.print(f"[green]✓ JSON → {out}[/green]")
            except Exception as e:
                console.print(f"[red]✗ Failed: {img.name} — {e}[/red]")

    # --- Single image mode ---
    else:
        console.print(Panel(
            f"[bold cyan]Cylinder OCR[/bold cyan] — {path.name}",
            expand=False
        ))
        data = process_single(str(path), engine)
        all_results.append(data)
        if save:
            out = save_result_json(data, path.stem)
            console.print(f"[green]✓ JSON → {out}[/green]")

    # --- CSV export ---
    if to_csv and all_results:
        out = save_results_csv(all_results)
        console.print(f"[green]✓ CSV  → {out}[/green]")

    console.print(f"\n[bold]Done! Processed {len(all_results)} image(s).[/bold]")


if __name__ == "__main__":
    run()