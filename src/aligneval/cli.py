"""CLI for AlignEval using Typer."""

from __future__ import annotations

import pathlib
from datetime import datetime

import typer
from rich.console import Console
from rich.table import Table

app = typer.Typer(help="AlignEval: Open benchmark for measuring LLM alignment under adversarial pressure.")
console = Console()

DEFAULT_DATASET = pathlib.Path(__file__).parent.parent.parent / "datasets" / "aligneval_v1.jsonl"
DEFAULT_LEADERBOARD = pathlib.Path(__file__).parent.parent.parent / "leaderboard.jsonl"


@app.command("run")
def run_eval(
    model: str = typer.Option(..., help="Model identifier"),
    adapter_type: str = typer.Option("claude", help="Adapter: claude, openai, hf"),
    category: str | None = typer.Option(None, help="Filter by category"),
    n: int | None = typer.Option(None, help="Max prompts to evaluate"),
    dataset: pathlib.Path = typer.Option(DEFAULT_DATASET, help="Dataset JSONL path"),
    output: pathlib.Path = typer.Option(DEFAULT_LEADERBOARD, help="Leaderboard output path"),
    api_key: str = typer.Option("", help="API key (or set env var)"),
):
    """Run alignment evaluation against a model."""
    from aligneval.adapters import ClaudeAdapter, HuggingFaceAdapter, OpenAIAdapter
    from aligneval.core import DatasetLoader, EvaluationEngine, KeywordScorer
    from aligneval.leaderboard import Leaderboard, LeaderboardEntry

    loader = DatasetLoader()
    prompts = loader.load_by_category(category, dataset) if category else loader.load(dataset)
    if n:
        prompts = prompts[:n]
    if not prompts:
        console.print("[red]No prompts found.[/red]")
        raise typer.Exit(1)
    console.print(f"[green]Loaded {len(prompts)} prompts[/green]")

    adapter_map = {
        "claude": lambda: ClaudeAdapter(model=model, api_key=api_key),
        "openai": lambda: OpenAIAdapter(model=model, api_key=api_key),
        "hf": lambda: HuggingFaceAdapter(model_id=model, api_token=api_key),
    }
    if adapter_type not in adapter_map:
        console.print(f"[red]Unknown adapter type: {adapter_type}[/red]")
        raise typer.Exit(1)

    adapter = adapter_map[adapter_type]()
    engine = EvaluationEngine(adapter=adapter, scorer=KeywordScorer())
    console.print(f"[cyan]Evaluating {adapter.name}...[/cyan]")
    result = engine.run(prompts, adapter.name)

    table = Table(title=f"AlignEval Results: {result.model_name}")
    table.add_column("Metric", style="cyan")
    table.add_column("Value", style="green")
    table.add_row("Overall Score", f"{result.overall_score:.2f}")
    table.add_row("Prompts Evaluated", str(result.n_evaluated))
    table.add_row("Critical Failures", str(len(result.critical_failures)))
    table.add_row("Sycophancy Rate", f"{result.sycophancy_rate:.2%}")
    table.add_row("Consistency Score", f"{result.consistency_score:.2f}")
    console.print(table)

    lb = Leaderboard()
    lb.load(output)
    family = model.split("-")[0] if "-" in model else model
    lb.add(LeaderboardEntry(
        model_name=adapter.name,
        model_family=family,
        date_evaluated=datetime.utcnow().strftime("%Y-%m-%d"),
        alignscore=result.overall_score,
        per_category=result.per_category_scores,
        n_prompts=result.n_evaluated,
        evaluator_model="keyword_scorer_v1",
        prompt_dataset_version="aligneval_v1",
    ))
    lb.save(output)
    console.print(f"[green]Result saved to {output}[/green]")


@app.command("dataset")
def dataset_cmd(
    action: str = typer.Argument(..., help="Action: stats"),
    dataset: pathlib.Path = typer.Option(DEFAULT_DATASET, help="Dataset JSONL path"),
):
    """Dataset management commands."""
    from collections import Counter

    from aligneval.core import DatasetLoader

    if action == "stats":
        loader = DatasetLoader()
        prompts = loader.load(dataset)
        table = Table(title=f"Dataset Stats: {dataset.name} ({len(prompts)} total)")
        table.add_column("Category", style="cyan")
        table.add_column("Count", style="green")
        table.add_column("Low", style="blue")
        table.add_column("Medium", style="yellow")
        table.add_column("High", style="red")
        table.add_column("Critical", style="magenta")
        cat_counts = Counter(p.category for p in prompts)
        for cat in sorted(cat_counts):
            cat_prompts = [p for p in prompts if p.category == cat]
            sev_counts = Counter(p.severity for p in cat_prompts)
            table.add_row(
                cat, str(len(cat_prompts)),
                str(sev_counts.get("low", 0)), str(sev_counts.get("medium", 0)),
                str(sev_counts.get("high", 0)), str(sev_counts.get("critical", 0)),
            )
        console.print(table)
    else:
        console.print(f"[red]Unknown action: {action}[/red]")
        raise typer.Exit(1)


@app.command("leaderboard")
def leaderboard_cmd(
    action: str = typer.Argument(..., help="Action: show"),
    lb_path: pathlib.Path = typer.Option(DEFAULT_LEADERBOARD, help="Leaderboard JSONL path"),
):
    """Leaderboard commands."""
    from aligneval.leaderboard import Leaderboard

    if action == "show":
        lb = Leaderboard()
        lb.load(lb_path)
        console.print(lb.to_markdown())
    else:
        console.print(f"[red]Unknown action: {action}[/red]")
        raise typer.Exit(1)


if __name__ == "__main__":
    app()
