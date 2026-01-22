"""Command-line interface for Bowling Shot Analyzer."""

import json
import logging
import sys
from pathlib import Path
from typing import Optional

import typer
from rich.console import Console
from rich.panel import Panel
from rich.progress import Progress, SpinnerColumn, TextColumn
from rich.table import Table

from bowling_analyzer import BowlingAnalyzer, __version__
from bowling_analyzer.config.settings import get_settings
from bowling_analyzer.models.analysis import AnalysisStatus

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)

app = typer.Typer(
    name="bowling-analyzer",
    help="Professional video analysis for bowling shots",
    add_completion=False,
)

console = Console()


def version_callback(value: bool) -> None:
    """Print version and exit."""
    if value:
        console.print(f"Bowling Shot Analyzer v{__version__}")
        raise typer.Exit()


@app.callback()
def main(
    version: bool = typer.Option(
        None,
        "--version",
        "-v",
        callback=version_callback,
        is_eager=True,
        help="Show version and exit",
    ),
) -> None:
    """Bowling Shot Analyzer - Professional video analysis for bowling."""
    pass


@app.command()
def analyze(
    video_path: Path = typer.Argument(
        ...,
        help="Path to the bowling video file",
        exists=True,
        file_okay=True,
        dir_okay=False,
        readable=True,
    ),
    output_dir: Optional[Path] = typer.Option(
        None,
        "--output",
        "-o",
        help="Output directory for results",
    ),
    save_annotated: bool = typer.Option(
        True,
        "--annotated/--no-annotated",
        help="Save annotated video",
    ),
    output_format: str = typer.Option(
        "text",
        "--format",
        "-f",
        help="Output format: text, json, or both",
    ),
    quiet: bool = typer.Option(
        False,
        "--quiet",
        "-q",
        help="Suppress progress output",
    ),
) -> None:
    """Analyze a bowling video and display results."""
    settings = get_settings()

    # Validate output format
    if output_format not in ["text", "json", "both"]:
        console.print("[red]Invalid output format. Use: text, json, or both[/red]")
        raise typer.Exit(1)

    # Setup output directory
    if output_dir is None:
        output_dir = settings.results_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    console.print(
        Panel(
            f"[bold blue]Bowling Shot Analyzer v{__version__}[/bold blue]\n"
            f"Analyzing: [green]{video_path.name}[/green]",
            title="Analysis Started",
        )
    )

    # Create analyzer
    analyzer = BowlingAnalyzer(settings=settings)

    # Progress callback
    def progress_callback(current: int, total: int) -> None:
        if not quiet:
            progress.update(task, completed=current)

    # Run analysis with progress
    if not quiet:
        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            console=console,
        ) as progress:
            task = progress.add_task("Processing video...", total=None)

            result = analyzer.analyze_video(
                video_path,
                save_annotated=save_annotated,
                output_dir=output_dir,
            )
    else:
        result = analyzer.analyze_video(
            video_path,
            save_annotated=save_annotated,
            output_dir=output_dir,
        )

    # Check for errors
    if result.status == AnalysisStatus.FAILED:
        console.print(f"[red]Analysis failed: {result.error_message}[/red]")
        raise typer.Exit(1)

    # Display results
    if output_format in ["text", "both"]:
        _display_text_results(result, analyzer)

    if output_format in ["json", "both"]:
        json_path = output_dir / f"{video_path.stem}_analysis.json"
        with open(json_path, "w") as f:
            json.dump(result.to_dict(), f, indent=2, default=str)
        console.print(f"\n[green]JSON results saved to: {json_path}[/green]")

    if result.annotated_video_path:
        console.print(
            f"[green]Annotated video saved to: {result.annotated_video_path}[/green]"
        )


def _display_text_results(result, analyzer: BowlingAnalyzer) -> None:
    """Display analysis results in rich text format."""
    # Overall score panel
    score = result.form_analysis.overall_score
    score_color = "green" if score >= 80 else "yellow" if score >= 60 else "red"

    console.print(
        Panel(
            f"[bold {score_color}]{score:.0f}[/bold {score_color}] / 100",
            title="[bold]Overall Score[/bold]",
            width=30,
        )
    )

    # Scores table
    scores_table = Table(title="Score Breakdown")
    scores_table.add_column("Category", style="cyan")
    scores_table.add_column("Score", justify="right")

    for name, value in [
        ("Approach", result.form_analysis.approach_score),
        ("Timing", result.form_analysis.timing_score),
        ("Release", result.form_analysis.release_score),
        ("Follow-through", result.form_analysis.follow_through_score),
    ]:
        color = "green" if value >= 80 else "yellow" if value >= 60 else "red"
        scores_table.add_row(name, f"[{color}]{value:.0f}[/{color}]")

    console.print(scores_table)

    # Metrics table
    metrics_table = Table(title="Metrics")
    metrics_table.add_column("Metric", style="cyan")
    metrics_table.add_column("Value", justify="right")

    metrics_table.add_row("Step Count", str(result.pose_metrics.step_count))
    metrics_table.add_row(
        "Timing Consistency",
        f"{result.pose_metrics.step_timing_consistency:.0%}",
    )
    metrics_table.add_row(
        "Knee Bend",
        f"{result.pose_metrics.average_knee_bend:.1f}°",
    )
    metrics_table.add_row(
        "Body Lean",
        f"{result.pose_metrics.average_body_lean:.1f}°",
    )
    metrics_table.add_row("Balance", f"{result.pose_metrics.balance_score:.0%}")

    if result.ball_metrics.average_speed_mph > 0:
        metrics_table.add_row(
            "Ball Speed",
            f"{result.ball_metrics.average_speed_mph:.1f} mph",
        )
        metrics_table.add_row(
            "Entry Angle",
            f"{result.ball_metrics.entry_angle_degrees:.1f}°",
        )

    console.print(metrics_table)

    # Strengths
    if result.form_analysis.strengths:
        console.print("\n[bold green]Strengths:[/bold green]")
        for strength in result.form_analysis.strengths:
            console.print(f"  [green]✓[/green] {strength}")

    # Areas for improvement
    if result.form_analysis.areas_for_improvement:
        console.print("\n[bold yellow]Areas for Improvement:[/bold yellow]")
        for area in result.form_analysis.areas_for_improvement:
            console.print(f"  [yellow]•[/yellow] {area}")

    # Recommendations
    if result.form_analysis.recommendations:
        console.print("\n[bold blue]Recommendations:[/bold blue]")
        for i, rec in enumerate(result.form_analysis.recommendations, 1):
            console.print(f"  {i}. {rec}")

    # Processing info
    console.print(
        f"\n[dim]Processed {result.frames_processed} frames "
        f"in {result.processing_time_seconds:.1f} seconds[/dim]"
    )


@app.command()
def serve(
    host: str = typer.Option(
        "0.0.0.0",
        "--host",
        "-h",
        help="Host to bind to",
    ),
    port: int = typer.Option(
        8000,
        "--port",
        "-p",
        help="Port to bind to",
    ),
    reload: bool = typer.Option(
        False,
        "--reload",
        help="Enable auto-reload for development",
    ),
    workers: int = typer.Option(
        1,
        "--workers",
        "-w",
        help="Number of worker processes",
    ),
) -> None:
    """Start the REST API server."""
    import uvicorn

    console.print(
        Panel(
            f"[bold blue]Bowling Shot Analyzer API[/bold blue]\n"
            f"Starting server at [green]http://{host}:{port}[/green]\n"
            f"API docs at [green]http://{host}:{port}/docs[/green]",
            title="API Server",
        )
    )

    uvicorn.run(
        "bowling_analyzer.api.app:app",
        host=host,
        port=port,
        reload=reload,
        workers=workers if not reload else 1,
    )


@app.command()
def info(
    video_path: Path = typer.Argument(
        ...,
        help="Path to the video file",
        exists=True,
    ),
) -> None:
    """Display information about a video file."""
    from bowling_analyzer.utils.video_utils import get_video_info

    try:
        info_dict = get_video_info(video_path)

        table = Table(title=f"Video Info: {video_path.name}")
        table.add_column("Property", style="cyan")
        table.add_column("Value", justify="right")

        table.add_row("Resolution", f"{info_dict['width']}x{info_dict['height']}")
        table.add_row("FPS", f"{info_dict['fps']:.2f}")
        table.add_row("Duration", f"{info_dict['duration_seconds']:.2f} seconds")
        table.add_row("Frames", str(info_dict["frame_count"]))
        table.add_row("Codec", info_dict["codec"])

        console.print(table)

    except Exception as e:
        console.print(f"[red]Error reading video: {e}[/red]")
        raise typer.Exit(1)


@app.command()
def config() -> None:
    """Display current configuration."""
    settings = get_settings()

    table = Table(title="Current Configuration")
    table.add_column("Setting", style="cyan")
    table.add_column("Value")

    # Video settings
    table.add_row("Max Video Size", f"{settings.max_video_size_mb} MB")
    table.add_row("Supported Formats", ", ".join(settings.supported_formats))
    table.add_row("Max Resolution", f"{settings.max_resolution[0]}x{settings.max_resolution[1]}")

    # Analysis settings
    table.add_row("Pose Model Complexity", str(settings.pose_model_complexity))
    table.add_row("Pose Confidence", f"{settings.pose_confidence_threshold}")
    table.add_row("Ball Detection Confidence", f"{settings.ball_detection_confidence}")

    # API settings
    table.add_row("API Host", settings.api_host)
    table.add_row("API Port", str(settings.api_port))

    # Paths
    table.add_row("Upload Directory", str(settings.upload_dir))
    table.add_row("Results Directory", str(settings.results_dir))

    console.print(table)


def main_cli() -> None:
    """Main entry point for CLI."""
    app()


if __name__ == "__main__":
    main_cli()
