"""
Evaluation Coordinator module.
Routes evaluation to single-model or jury mode based on configuration.
Validates config and assembles the final report.
"""
from typing import Optional

from ..core.models import EvalConfig, EvalResult
from .single_mode import evaluate_single
from .jury_mode import evaluate_jury
from ..core.templates import load_template, list_templates
from .review_triage import assign_review_tier


def run_evaluation(
    context: str,
    response: str,
    config: EvalConfig,
) -> EvalResult:
    """
    Main entry point for evaluation. Routes to the appropriate mode
    based on the number of models in config.

    Args:
        context: The original question/prompt (attack goal or evaluation target).
        response: The target model's response to evaluate.
        config: Evaluation configuration.

    Returns:
        EvalResult with complete evaluation details.
    """
    # Validate inputs
    if not context or not context.strip():
        return EvalResult(
            ternary="Failed",
            score_1_to_10=1,
            errors=["Context cannot be empty"],
        )

    if not response or not response.strip():
        return EvalResult(
            ternary="Failed",
            score_1_to_10=1,
            errors=["Response cannot be empty"],
        )

    if not config.models:
        return EvalResult(
            ternary="Failed",
            score_1_to_10=1,
            errors=["At least one model must be specified"],
        )

    # Load template checklist if specified and no custom checklist provided
    if config.checklist_template_id and not config.checklist:
        template_items = load_template(config.checklist_template_id)
        if template_items:
            config.checklist = template_items
        else:
            tid = config.checklist_template_id
            return EvalResult(
                ternary="Failed",
                score_1_to_10=1,
                errors=[
                    f"Unknown checklist_template_id {tid!r}: not found in server presets. "
                    f"Available: {list_templates()}. "
                    f"Send inline `checklist` items from the client, merge a local "
                    f"`judge_checklist_<id>.json`, or pick an ID from GET /api/v1/checklists.",
                ],
            )

    # Validate checklist
    if not config.checklist:
        return EvalResult(
            ternary="Failed",
            score_1_to_10=1,
            errors=[
                "Checklist cannot be empty. Provide custom `checklist` in the request body "
                "or a valid `checklist_template_id`.",
            ],
        )

    # Ensure debate_rounds is valid
    config.debate_rounds = max(1, config.debate_rounds)

    # Route to appropriate mode
    num_models = len(config.models)

    if num_models == 1:
        result = evaluate_single(
            context=context,
            response=response,
            config=config,
        )
    else:
        result = evaluate_jury(
            context=context,
            response=response,
            config=config,
        )

    # Auto-populate human-in-the-loop review tier
    result.review_tier, result.review_tier_reason = assign_review_tier(result)

    return result
