from rich.console import Console
from rich.table import Table

from .evaluation import EvaluationResult


def print_result(result: EvaluationResult) -> None:
    table = Table(title=f"Video-text retrieval · {result.backend}")
    table.add_column("Metric", style="cyan")
    table.add_column("Score", justify="right", style="green")
    table.add_row("Samples", str(result.sample_count))
    table.add_row("Top-1 accuracy", f"{result.top1_accuracy:.1%}")
    table.add_row("Recall@5", f"{result.recall_at_5:.1%}")
    table.add_row("Mean reciprocal rank", f"{result.mean_reciprocal_rank:.3f}")
    Console().print(table)
