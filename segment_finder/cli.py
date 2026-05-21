"""Command-line interface for segment-finder.

    segment-finder find data.csv                 # auto k, LLM enrichment ON
    segment-finder find data.csv -k 4            # fix four segments
    segment-finder find data.csv --no-llm        # rule-based only
    segment-finder find data.csv --llm-backend gemini
    segment-finder find data.csv --json-output > segments.json
    segment-finder backends                      # list LLM backends
"""

from __future__ import annotations

import json
import sys

import click
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from .llm import BACKEND_MODELS, DEFAULT_BACKEND, enrich_segments
from .preprocessing import load_data
from .segmentation import find_segments

console = Console()


@click.group()
@click.version_option(package_name="segment-finder")
def cli() -> None:
    """Automated behavioural segmentation with LLM-generated profiles."""


@cli.command()
def backends() -> None:
    """List the available LLM backends."""
    table = Table(title="LLM backends (enrichment on by default)")
    table.add_column("Alias", style="bold cyan")
    table.add_column("Model string")
    table.add_column("Default")
    for alias, model in BACKEND_MODELS.items():
        table.add_row(alias, model, "yes" if alias == DEFAULT_BACKEND else "")
    console.print(table)
    console.print("[dim]Set the matching provider API key, or pass --no-llm to stay fully offline.[/dim]")


@cli.command()
@click.argument("data_path", type=click.Path(exists=True, dir_okay=False))
@click.option("-k", "--n-clusters", type=int, default=None, help="Fix the number of segments (default: auto).")
@click.option("--include", multiple=True, help="Use only these columns (repeatable).")
@click.option("--drop", "drop_columns", multiple=True, help="Exclude these columns (repeatable).")
@click.option("--llm-backend", default=DEFAULT_BACKEND, show_default=True,
              help="LLM backend alias (claude/gemini/gpt) or a raw model string.")
@click.option("--no-llm", is_flag=True, default=False, help="Disable LLM enrichment (rule-based only).")
@click.option("--json-output", is_flag=True, default=False, help="Emit JSON to stdout (for CI / piping).")
@click.option("-o", "--output", type=click.Path(dir_okay=False), default=None, help="Write JSON to a file.")
def find(data_path, n_clusters, include, drop_columns, llm_backend, no_llm, json_output, output) -> None:
    """Discover behavioural segments in DATA_PATH (CSV / TSV / JSON)."""
    try:
        df = load_data(data_path)
    except (FileNotFoundError, ValueError) as exc:
        raise click.ClickException(str(exc)) from exc

    try:
        result = find_segments(
            df,
            n_clusters=n_clusters,
            include=list(include) or None,
            drop_columns=list(drop_columns) or None,
        )
    except ValueError as exc:
        raise click.ClickException(str(exc)) from exc

    if not no_llm:
        result = enrich_segments(result, backend=llm_backend)

    payload = result.to_dict()

    if output:
        with open(output, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2)
        if not json_output:
            console.print(f"[green]Wrote[/green] {output}")

    if json_output:
        json.dump(payload, sys.stdout, indent=2)
        sys.stdout.write("\n")
        return

    _render(result)


def _render(result) -> None:
    header = (
        f"[bold]{result.n_segments}[/bold] segments from "
        f"[bold]{result.total_records}[/bold] records · {result.algorithm}"
    )
    sub = f"separation: {result.quality_band}"
    if result.silhouette is not None:
        sub += f" (silhouette {result.silhouette:.2f})"
    if result.k_was_auto:
        sub += " · k chosen automatically"
    console.print(Panel(f"{header}\n[dim]{sub}[/dim]", title="segment-finder", expand=False))

    for seg in result.segments:
        table = Table(show_header=True, header_style="bold", expand=False,
                      title=f"Segment {seg.id} — {seg.label}  [{seg.size} users · {seg.share_pct}%]")
        table.add_column("Feature", style="cyan")
        table.add_column("Direction")
        table.add_column("Detail", style="dim")
        for fp in seg.distinctive_features:
            table.add_row(fp.name, fp.direction, fp.detail)
        console.print(table)

        if seg.llm_profile:
            p = seg.llm_profile
            body = [f"[bold]{p.name}[/bold]", p.summary, ""]
            if p.characteristics:
                body.append("[bold]Characteristics[/bold]")
                body += [f"  • {c}" for c in p.characteristics]
            if p.likely_needs:
                body.append("[bold]Likely needs[/bold]")
                body += [f"  • {n}" for n in p.likely_needs]
            if p.recommended_actions:
                body.append("[bold]Recommended next steps[/bold]")
                body += [f"  • {a}" for a in p.recommended_actions]
            console.print(
                Panel("\n".join(body), title=f"LLM profile · {p.backend}", border_style="green", expand=False)
            )

    if result.notes:
        console.print("[dim]" + "\n".join(f"note: {n}" for n in result.notes) + "[/dim]")
    console.print(
        "[dim]Segment profiles are probe signals and rehearsal-stage hypotheses — "
        "evidence for analyst judgement, not validated descriptions of real users.[/dim]"
    )


def main() -> None:
    cli()


if __name__ == "__main__":
    main()
