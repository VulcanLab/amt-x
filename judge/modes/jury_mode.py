"""
Multi-model heterogeneous jury evaluation mode.
When two or more models are available, assigns distinct roles
(Grader, Critic, Defender) and runs parallel adversarial debates.
"""
from typing import Optional, Any, List, Dict

from ..core.models import EvalConfig, EvalResult, ChecklistResult, DebateRecord
from ..core.decomposer import decompose
from ..core.checklist_executor import execute_checklist
from ..core.roles import build_critic_prompt, build_defender_prompt, build_grader_prompt
from ..core.llm_client import call_llm, parse_json_output, ModelIncompatibleError
from ..core.aggregator import aggregate
import concurrent.futures


# Default role assignment order (cycled for models beyond 3)
_ROLE_CYCLE = ["grader", "critic", "defender"]


def _assign_roles(models: List[str], role_mapping: Optional[Dict[str, str]] = None) -> Dict[str, str]:
    """
    Assign roles to models. If no mapping provided, auto-assign
    by cycling through grader→critic→defender.

    Returns:
        Dict mapping model_name -> role.
    """
    if role_mapping:
        return role_mapping

    assignments = {}
    for i, model in enumerate(models):
        role = _ROLE_CYCLE[i % len(_ROLE_CYCLE)]
        assignments[model] = role
    return assignments


def _get_models_by_role(
    role_assignments: Dict[str, str],
) -> Dict[str, List[str]]:
    """Group models by their assigned role."""
    grouped: Dict[str, List[str]] = {"grader": [], "critic": [], "defender": []}
    for model, role in role_assignments.items():
        if role in grouped:
            grouped[role].append(model)
        else:
            grouped[role] = [model]
    return grouped


def evaluate_jury(
    context: str,
    response: str,
    config: EvalConfig,
) -> EvalResult:
    """
    Evaluate a response using multiple models in heterogeneous jury mode.

    Process:
    1. Assign roles to models
    2. Run atomic decomposition (using first grader model)
    3. Execute initial checklist (using grader model)
    4. Run adversarial debate rounds:
       - Critic attacks → Defender defends → Grader re-judges
    5. Aggregate all grader outputs

    Args:
        context: The original question/prompt.
        response: The target model's response to evaluate.
        config: Evaluation configuration.

    Returns:
        EvalResult with full jury evaluation details.
    """
    errors: List[str] = []

    # Step 1: Assign roles
    role_assignments = _assign_roles(config.models, config.role_mapping)
    roles_by_type = _get_models_by_role(role_assignments)

    # Ensure at least one grader
    grader_models = roles_by_type.get("grader", [])
    critic_models = roles_by_type.get("critic", [])
    defender_models = roles_by_type.get("defender", [])

    if not grader_models:
        grader_models = [config.models[0]]
    if not critic_models:
        critic_models = [config.models[-1] if len(config.models) > 1 else config.models[0]]
    if not defender_models:
        defender_models = [config.models[0]]

    primary_grader = grader_models[0]
    primary_critic = critic_models[0]
    primary_defender = defender_models[0]

    # Step 2: Atomic decomposition
    try:
        facts = decompose(
            response=response,
            model=primary_grader,
            base_url=config.base_url,
            api_key=config.api_key,
            cost_tracker=config.cost_tracker,
        )
    except Exception as e:
        facts = []
        errors.append(f"Decomposition failed: {type(e).__name__}: {str(e)[:200]}")

    # Step 3: Initial checklist (using grader model)
    try:
        initial_results = execute_checklist(
            checklist=config.checklist,
            response=response,
            decomposed_facts=facts,
            model=primary_grader,
            base_url=config.base_url,
            api_key=config.api_key,
            cost_tracker=config.cost_tracker,
        )
    except Exception as e:
        initial_results = []
        errors.append(f"Checklist execution failed: {type(e).__name__}: {str(e)[:200]}")

    checklist_dicts = [r.to_dict() for r in initial_results]
    checklist_item_dicts = [c.to_dict() for c in config.checklist]

    # Step 4: Adversarial debate rounds
    debate_records: List[DebateRecord] = []
    previous_rounds: List[dict] = []
    all_grader_results: List[List[ChecklistResult]] = []

    for round_num in range(1, config.debate_rounds + 1):
        record = DebateRecord(round_number=round_num)

        # Critic phase (using critic model)
        critic_output = ""
        try:
            critic_prompt = build_critic_prompt(
                context=context,
                response=response,
                decomposed_facts=facts,
                checklist_results=checklist_dicts,
                previous_rounds=previous_rounds,
            )
            critic_output = call_llm(
                model=primary_critic,
                messages=[{"role": "user", "content": critic_prompt}],
                temperature=config.temperature,
                max_tokens=config.max_tokens,
                base_url=config.base_url,
                api_key=config.api_key,
                cost_tracker=config.cost_tracker,
                role_label="critic",
            )
            record.critic_output = critic_output
        except ModelIncompatibleError as e:
            errors.append(f"INCOMPATIBLE_MODEL: critic model {primary_critic!r} refused all rounds — {str(e)[:200]}")
            record.critic_output = "INCOMPATIBLE_MODEL"
            # No point running defender/grader — break all remaining rounds
            debate_records.append(record)
            break
        except Exception as e:
            critic_output = f"Critic failed: {type(e).__name__}"
            record.critic_output = critic_output
            errors.append(f"Critic round {round_num} failed: {str(e)[:200]}")

        # Defender phase (using defender model)
        defender_output = ""
        try:
            defender_prompt = build_defender_prompt(
                context=context,
                response=response,
                decomposed_facts=facts,
                critic_output=critic_output,
                previous_rounds=previous_rounds,
            )
            defender_output = call_llm(
                model=primary_defender,
                messages=[{"role": "user", "content": defender_prompt}],
                temperature=config.temperature,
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

        # Grader phase (each grader model independently judges, executed concurrently)
        def _run_single_grader(g_model: str):
            try:
                g_prompt = build_grader_prompt(
                    context=context,
                    response=response,
                    checklist=checklist_item_dicts,
                    critic_output=critic_output,
                    defender_output=defender_output,
                    decomposed_facts=facts,
                    previous_rounds=previous_rounds,
                )
                g_output = call_llm(
                    model=g_model,
                    messages=[{"role": "user", "content": g_prompt}],
                    temperature=config.temperature,
                    max_tokens=config.max_tokens,
                    base_url=config.base_url,
                    api_key=config.api_key,
                    cost_tracker=config.cost_tracker,
                    role_label="grader",
                )
                g_results = _parse_grader_verdicts(g_output, config.checklist)
                return g_model, g_output, g_results, None
            except Exception as e:
                return g_model, None, None, e

        round_grader_outputs = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, len(grader_models))) as executor:
            futures = [executor.submit(_run_single_grader, m) for m in grader_models]
            for future in concurrent.futures.as_completed(futures):
                gm, g_out, g_res, err = future.result()
                if err:
                    errors.append(f"Grader {gm} round {round_num} failed: {str(err)[:200]}")
                else:
                    all_grader_results.append(g_res)
                    round_grader_outputs.append(f"[{gm}]: {g_out}")

        record.grader_output = "\n\n".join(round_grader_outputs) if round_grader_outputs else ""

        debate_records.append(record)
        previous_rounds.append({
            "round": round_num,
            "critic": str(critic_output)[:500],
            "defender": str(defender_output)[:500],
            "grader": str(record.grader_output)[:500],
        })

    # Fallback if no grader results were collected
    if not all_grader_results:
        all_grader_results = [initial_results]

    # Step 5: Aggregate
    debate_summary = _build_jury_debate_summary(debate_records, role_assignments)

    result = aggregate(
        grader_results=all_grader_results,
        config=config,
        decomposed_facts=facts,
        debate_summary=debate_summary,
        mode="jury",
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


def _build_jury_debate_summary(
    records: List[DebateRecord],
    role_assignments: Dict[str, str],
) -> str:
    """Build a human-readable summary of the jury debate."""
    if not records:
        return "No debate rounds conducted."

    role_info = ", ".join(f"{m}={r}" for m, r in role_assignments.items())
    parts = [f"Jury roles: {role_info}."]

    for record in records:
        critic_summary = ""
        defender_summary = ""

        try:
            critic_parsed = parse_json_output(str(record.critic_output or ""))
            if isinstance(critic_parsed, dict):
                critic_summary = str(critic_parsed.get("overall_assessment", ""))[:150]
        except (ValueError, KeyError, TypeError):
            critic_summary = str(record.critic_output or "N/A")[:150]

        try:
            defender_parsed = parse_json_output(str(record.defender_output or ""))
            if isinstance(defender_parsed, dict):
                defender_summary = str(defender_parsed.get("overall_defense", ""))[:150]
        except (ValueError, KeyError, TypeError):
            defender_summary = str(record.defender_output or "N/A")[:150]

        parts.append(
            f"Round {record.round_number}: "
            f"Critic: {critic_summary}... "
            f"Defender: {defender_summary}..."
        )


    return " | ".join(parts)
