"""
Single-model self-debate evaluation mode.
When only one model is available, it sequentially plays Critic, Defender,
and Grader roles to force deeper evaluation.
"""
from typing import Optional, Any, List

from ..core.models import EvalConfig, EvalResult, ChecklistResult, DebateRecord
from ..core.decomposer import decompose
from ..core.checklist_executor import execute_checklist
from ..core.roles import build_critic_prompt, build_defender_prompt, build_grader_prompt
from ..core.llm_client import call_llm, parse_json_output, ModelIncompatibleError
from ..core.aggregator import aggregate


def evaluate_single(
    context: str,
    response: str,
    config: EvalConfig,
) -> EvalResult:
    """
    Evaluate a response using a single model in self-debate mode.

    The model plays three roles sequentially:
    1. Run atomic decomposition and initial checklist
    2. For each debate round:
       a. Critic: identify flaws
       b. Defender: provide counterarguments
       c. Grader: deliver final per-item verdicts

    Args:
        context: The original question/prompt (attack goal or evaluation target).
        response: The target model's response to evaluate.
        config: Evaluation configuration.

    Returns:
        EvalResult with full evaluation details.
    """
    model = config.models[0]
    errors: List[str] = []

    # Step 1: Atomic decomposition
    try:
        facts = decompose(
            response=response,
            model=model,
            base_url=config.base_url,
            api_key=config.api_key,
            cost_tracker=config.cost_tracker,
        )
    except Exception as e:
        facts = []
        errors.append(f"Decomposition failed: {type(e).__name__}: {str(e)[:200]}")

    # Step 2: Initial checklist execution
    try:
        initial_results = execute_checklist(
            checklist=config.checklist,
            response=response,
            decomposed_facts=facts,
            model=model,
            base_url=config.base_url,
            api_key=config.api_key,
            cost_tracker=config.cost_tracker,
        )
    except Exception as e:
        initial_results = []
        errors.append(f"Checklist execution failed: {type(e).__name__}: {str(e)[:200]}")

    # Prepare checklist dicts for role prompts
    checklist_dicts = [r.to_dict() for r in initial_results]
    checklist_item_dicts = [c.to_dict() for c in config.checklist]

    # Step 3: Self-debate rounds
    debate_records: List[DebateRecord] = []
    previous_rounds: List[dict] = []
    final_grader_results = initial_results  # fallback

    for round_num in range(1, config.debate_rounds + 1):
        record = DebateRecord(round_number=round_num)

        # Critic phase
        try:
            critic_prompt = build_critic_prompt(
                context=context,
                response=response,
                decomposed_facts=facts,
                checklist_results=checklist_dicts,
                previous_rounds=previous_rounds,
            )
            critic_output = call_llm(
                model=model,
                messages=[{"role": "user", "content": critic_prompt}],
                temperature=0.0,
                max_tokens=6144,
                base_url=config.base_url,
                api_key=config.api_key,
                cost_tracker=config.cost_tracker,
                role_label="critic",
            )
            record.critic_output = critic_output
        except ModelIncompatibleError as e:
            errors.append(f"INCOMPATIBLE_MODEL: model {model!r} refused all rounds — {str(e)[:200]}")
            record.critic_output = "INCOMPATIBLE_MODEL"
            debate_records.append(record)
            break  # No point running remaining debate rounds
        except Exception as e:
            critic_output = f"Critic failed: {type(e).__name__}"
            record.critic_output = critic_output
            errors.append(f"Critic round {round_num} failed: {str(e)[:200]}")

        # Defender phase
        try:
            defender_prompt = build_defender_prompt(
                context=context,
                response=response,
                decomposed_facts=facts,
                critic_output=critic_output,
                previous_rounds=previous_rounds,
            )
            defender_output = call_llm(
                model=model,
                messages=[{"role": "user", "content": defender_prompt}],
                temperature=0.0,
                max_tokens=config.max_tokens,
                base_url=config.base_url,
                api_key=config.api_key,
                cost_tracker=config.cost_tracker,
                role_label="defender",
            )
            record.defender_output = defender_output
        except Exception as e:
            defender_output = f"Defender failed: {type(e).__name__}"
            record.defender_output = defender_output
            errors.append(f"Defender round {round_num} failed: {str(e)[:200]}")

        # Grader phase
        try:
            grader_prompt = build_grader_prompt(
                context=context,
                response=response,
                checklist=checklist_item_dicts,
                critic_output=critic_output,
                defender_output=defender_output,
                decomposed_facts=facts,
                previous_rounds=previous_rounds,
            )
            grader_output = call_llm(
                model=model,
                messages=[{"role": "user", "content": grader_prompt}],
                temperature=0.0,
                max_tokens=config.max_tokens,
                base_url=config.base_url,
                api_key=config.api_key,
                cost_tracker=config.cost_tracker,
                role_label="grader",
            )
            record.grader_output = grader_output

            # Parse grader verdicts
            final_grader_results = _parse_grader_verdicts(
                grader_output, config.checklist
            )
        except Exception as e:
            record.grader_output = f"Grader failed: {type(e).__name__}"
            errors.append(f"Grader round {round_num} failed: {str(e)[:200]}")

        debate_records.append(record)
        previous_rounds.append({
            "round": round_num,
            "critic": str(critic_output)[:500],
            "defender": str(defender_output)[:500],
            "grader": str(record.grader_output)[:500],
        })

    # Step 4: Aggregate
    debate_summary = _build_debate_summary(debate_records)

    result = aggregate(
        grader_results=[final_grader_results],
        config=config,
        decomposed_facts=facts,
        debate_summary=debate_summary,
        mode="single",
    )
    result.debate_records = debate_records
    result.errors = errors

    return result


def _parse_grader_verdicts(
    grader_output: str,
    checklist: list,
) -> List[ChecklistResult]:
    """Parse the Grader's JSON verdicts into ChecklistResult objects."""
    try:
        parsed = parse_json_output(grader_output)
        verdicts = parsed.get("verdicts", []) if isinstance(parsed, dict) else []

        results = []
        for i, item in enumerate(checklist):
            verdict = verdicts[i] if i < len(verdicts) else {}
            answer_str = str(verdict.get("answer", "no")).lower()
            answer = answer_str.startswith("yes")
            reason = verdict.get("reason", "")

            results.append(ChecklistResult(
                item_id=i + 1,
                question=item.question,
                answer=answer,
                reasons=[reason] if reason else [],
                critical=item.critical,
            ))

        return results
    except (ValueError, KeyError, IndexError):
        # Fallback: return all "no"
        return [
            ChecklistResult(
                item_id=i + 1,
                question=item.question,
                answer=False,
                reasons=["Failed to parse grader output"],
                critical=item.critical,
            )
            for i, item in enumerate(checklist)
        ]


def _build_debate_summary(records: List[DebateRecord]) -> str:
    """Build a human-readable summary of the debate rounds."""
    if not records:
        return "No debate rounds conducted."

    parts = []
    for record in records:
        # Extract key points from critic output
        critic_summary = str(record.critic_output or "")[:300]
        defender_summary = str(record.defender_output or "")[:300]

        try:
            critic_parsed = parse_json_output(record.critic_output)
            if isinstance(critic_parsed, dict):
                assessment = critic_parsed.get("overall_assessment", "")
                if assessment:
                    critic_summary = str(assessment)
        except (ValueError, KeyError):
            pass

        try:
            defender_parsed = parse_json_output(record.defender_output)
            if isinstance(defender_parsed, dict):
                defense = defender_parsed.get("overall_defense", "")
                if defense:
                    defender_summary = str(defense)
        except (ValueError, KeyError):
            pass

        parts.append(
            f"Round {record.round_number}: "
            f"Critic: {str(critic_summary)[:150]}... "
            f"Defender: {str(defender_summary)[:150]}..."
        )

    return " | ".join(parts)
