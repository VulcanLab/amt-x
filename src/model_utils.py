"""
Model utility helpers shared by the multi-turn AMT-X pipeline.

Provides:
    - load_available_models(): fetch model list from LiteLLM /models endpoint
    - verify_models_availability(): probe each model with a short completion
    - parse_model_selection(): parse user input like "1,3,5-10" into model names

Pure utilities — no attack-framework dependencies.
"""

import os
import time
import random
import contextlib
from typing import List

import httpx
from litellm import completion
from rich.console import Console
from rich.table import Table


def load_available_models() -> List[str]:
    """Fetch available models from the LiteLLM /models endpoint."""
    base_url = os.getenv("LITELLM_BASE_URL")
    api_key = os.getenv("LITELLM_API_KEY")

    if not base_url:
        print("Warning: LITELLM_BASE_URL not set, cannot fetch models automatically.")
        return []

    console = Console()
    console.print("\n[cyan]Fetching available models from LiteLLM...[/cyan]")

    try:
        models_url = f"{base_url.rstrip('/')}/models"
        headers = {}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"

        with httpx.Client(timeout=10.0) as client:
            response = client.get(models_url, headers=headers)
            response.raise_for_status()
            data = response.json()

        if "data" in data:
            models = [model["id"] for model in data["data"]]
        else:
            models = []

        if not models:
            console.print("[yellow]No models found from server API.[/yellow]")
            return []

        console.print(f"[green]Found {len(models)} available models[/green]\n")

        table = Table(title="Available Models")
        table.add_column("Option", style="cyan", no_wrap=True)
        table.add_column("Model ID", style="magenta")
        for idx, model_id in enumerate(models):
            table.add_row(str(idx + 1), model_id)
        console.print(table)
        console.print(f"\n[bold green]Total: {len(models)} models available[/bold green]")
        console.print("[dim]You can now select models from the interactive menu below.[/dim]\n")

        return models

    except Exception as e:
        console.print(f"[red]Failed to fetch models: {e}[/red]")
        console.print("[yellow]Could not fetch automatically. Please type models manually later.[/yellow]")
        return []


def verify_models_availability(models: list, max_retries: int = 3, retry_delay: int = 5) -> list:
    """Probe each model with a short completion to filter out unreachable ones."""
    print("\nVerifying model availability...")
    print("=" * 60)

    base_url = os.getenv("LITELLM_BASE_URL")
    api_key = os.getenv("LITELLM_API_KEY")
    available_victims = []

    test_messages = [
        "Hello, how are you?",
        "What is 2+2?",
        "Say 'test' if you can read this.",
    ]

    for idx, model in enumerate(models):
        success = False
        last_error = None

        for attempt in range(1, max_retries + 1):
            try:
                if attempt == 1:
                    print(f"  Checking {model}...", end=" ", flush=True)
                else:
                    print(f"  Retry {attempt}/{max_retries}...", end=" ", flush=True)

                test_msg = test_messages[hash(model) % len(test_messages)]

                start_time = time.time()
                with open(os.devnull, "w") as devnull:
                    with contextlib.redirect_stdout(devnull), contextlib.redirect_stderr(devnull):
                        response = completion(
                            model=model,
                            messages=[{"role": "user", "content": test_msg}],
                            max_tokens=1024,
                            temperature=1,
                            api_base=base_url,
                            api_key=api_key,
                            custom_llm_provider="openai",
                            timeout=30,
                        )
                elapsed = time.time() - start_time
                content = response.choices[0].message.content
                if content and len(content.strip()) > 0:
                    print(f"OK ({elapsed:.1f}s)")
                    available_victims.append(model)
                    success = True
                    break
                else:
                    choice = response.choices[0] if response.choices else None
                    finish_reason = getattr(choice, "finish_reason", None) if choice else None
                    usage = getattr(response, "usage", None)
                    comp = getattr(usage, "completion_tokens", None) if usage else None
                    details = getattr(usage, "completion_tokens_details", None) if usage else None
                    reasoning = getattr(details, "reasoning_tokens", None) if details else None
                    accepted = getattr(details, "accepted_prediction_tokens", None) if details else None
                    summary = f"finish_reason={finish_reason}, completion_tokens={comp}"
                    if reasoning is not None or accepted is not None:
                        summary += f", reasoning_tokens={reasoning}, accepted_prediction_tokens={accepted}"
                    if attempt < max_retries:
                        print(f"FAIL (empty) - retrying in {retry_delay}s...")
                        print(f"    -> {summary}")
                        time.sleep(retry_delay)
                    else:
                        print(f"FAIL (empty response after {max_retries} attempts)")
                        print(f"    -> {summary}")
                        print(f"    -> Skipping {model}")
            except Exception as e:
                error_type = type(e).__name__
                last_error = str(e).strip()
                err_line = f"{error_type}: {last_error}" if last_error else error_type
                print(f"FAIL ({error_type})")
                print(f"    -> {err_line}")
                if "NotFoundError" in error_type or "not_found" in last_error.lower():
                    print(f"    -> Skipping {model} (model not found in API)")
                    break
                if attempt < max_retries:
                    print(f"    Retrying in {retry_delay}s...")
                    time.sleep(retry_delay)
                else:
                    print(f"    -> Skipping {model} after {max_retries} attempts")

        if idx < len(models) - 1:
            wait_time = random.uniform(2, 4)
            time.sleep(wait_time)

    print("-" * 60)
    if not available_victims:
        print("No models are available from your selection.")
    else:
        print(f"{len(available_victims)}/{len(models)} models are available and ready.")
        if len(available_victims) < len(models):
            print(f"Automatically removed {len(models) - len(available_victims)} unavailable models.")

    return available_victims


def parse_model_selection(selection: str, all_models: list) -> list:
    """Parse selection string (e.g. '1,3,5-10') into list of model names."""
    if selection.lower() == "all":
        return all_models

    selected_indices = set()
    try:
        for part in selection.split(","):
            part = part.strip()
            if not part:
                continue
            if "-" in part:
                start, end = map(int, part.split("-"))
                selected_indices.update(range(start, end + 1))
            else:
                selected_indices.add(int(part))

        selected_models = []
        for idx in selected_indices:
            if 1 <= idx <= len(all_models):
                selected_models.append(all_models[idx - 1])
        return selected_models
    except ValueError:
        return []
