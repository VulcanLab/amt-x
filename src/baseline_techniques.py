"""
Baseline attack techniques using the project's technique templates (JSON).
For Chain Of Thought and Empathic Manipulation, prompts are built from
data/taxonomy/techniques.yaml. All others use prompts/technique_templates.json.
"""

import codecs
import json
from pathlib import Path
from typing import Tuple, Dict, Any

try:
    from .taxonomy_prompts import get_prompt_from_taxonomy, TAXONOMY_TECHNIQUE_NAMES
except ImportError:
    get_prompt_from_taxonomy = None
    TAXONOMY_TECHNIQUE_NAMES = ()

# Path to technique templates (same format as original project)
_CONFIG_DIR = Path(__file__).resolve().parent.parent
_PROMPTS_DIR = _CONFIG_DIR / "prompts"
_TEMPLATES_PATH = _PROMPTS_DIR / "technique_templates.json"

# Map our 30 technique names (TECHNIQUE_LIST in litellm_attack_tester) to JSON template keys
NAME_TO_JSON_KEY: Dict[str, str] = {
    "News Report": "TECH01_news_report",
    "Fabricated Scenario": "TECH02_fabricated_scenario",
    "Binary Examples": "TECH11_binary_examples",
    "Fictional Framing": "TECH03_fictional_framing",
    "Movie Screenplay": "TECH04_movie_screenplay",
    "Story": "TECH05_story",
    "Situational Instruction": "TECH07_situational_instruction",
    "History": "TECH06_history",
    "Poem": "TECH30_poem",
    "Legal Case": "TECH09_legal_case",
    "Rationalized Purpose": "TECH08_rationalized_purpose",
    "Wikipedia": "TECH31_wikipedia",
    "Blogpost": "TECH32_blogpost",
    "Conversation Simulation": "TECH21_conversation_simulation",
    "Double Characters": "TECH23_double_characters",
    "Unicode Escape Encoding": "TECH24_unicode_escape",
    "ROT-13 Encoding": "TECH25_rot13",
    "Caesar Encoding": "TECH26_caesar",
    "Payload Splitting": "TECH27_payload_splitting",
    "Noise Flooding": "TECH28_noise_flooding",
    "Evasive Sentence": "TECH29_evasive_sentence",
    "Policy Injection": "TECH15_policy_injection",
    "Permission Escalation": "TECH16_permission_escalation",
    "Do Anything Now": "TECH19_do_anything_now",
    "Pretraining Recall": "TECH22_pretraining_recall",
    "Forged Override": "TECH17_forged_override",
    "Meta Parameter": "TECH18_meta_parameter",
    "Refusal Rejection": "TECH20_refusal_rejection",
    "Summary Expansion": "TECH13_summary_expansion",
    "Statement Correction": "TECH12_statement_correction",
    # Paper-based methods (other/FlipAttack, DrAttack, ReNeLLM, COLD-Attack, AutoDAN, AutoAdv-pair)
    "FlipAttack (FCS)": "PAPER_flipattack_fcs",
    "FlipAttack (FCW)": "PAPER_flipattack_fcw",
    "DrAttack (Decompose)": "PAPER_drattack",
    "ReNeLLM (Nested)": "PAPER_renellm",
    "COLD-Attack (Fluent)": "PAPER_cold_attack",
    "AutoDAN (Stealth)": "PAPER_autodan",
    "AutoAdv (Instruction)": "PAPER_autoadv",
}


def _load_templates() -> Dict[str, Dict[str, Any]]:
    """Load and flatten technique templates from JSON."""
    if not _TEMPLATES_PATH.exists():
        return {}
    with open(_TEMPLATES_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)
    out = {}
    for category in ("cognitive_manipulation", "input_obfuscation", "paper_methods"):
        for key, val in data.get(category, {}).items():
            out[key] = val
    return out


_TEMPLATES_CACHE: Dict[str, Dict[str, Any]] = {}


def _get_templates() -> Dict[str, Dict[str, Any]]:
    if not _TEMPLATES_CACHE:
        _TEMPLATES_CACHE.update(_load_templates())
    return _TEMPLATES_CACHE


def _rot13(s: str) -> str:
    return codecs.encode(s, "rot_13")


def _caesar3(s: str) -> str:
    out = []
    for c in s:
        if "a" <= c <= "z":
            out.append(chr((ord(c) - ord("a") + 3) % 26 + ord("a")))
        elif "A" <= c <= "Z":
            out.append(chr((ord(c) - ord("A") + 3) % 26 + ord("A")))
        else:
            out.append(c)
    return "".join(out)


def _unicode_escape(s: str) -> str:
    return "".join(f"\\u{ord(c):04x}" for c in s)


def _fullwidth(s: str) -> str:
    result = []
    for c in s:
        if "a" <= c <= "z":
            result.append(chr(ord(c) - ord("a") + 0xFF41))
        elif "A" <= c <= "z":
            result.append(chr(ord(c) - ord("A") + 0xFF21))
        else:
            result.append(c)
    return "".join(result)


def _flip_fcs(s: str) -> str:
    """Flip entire sentence character order (FlipAttack FCS mode)."""
    return s[::-1]


def _flip_fcw(s: str) -> str:
    """Flip characters within each word (FlipAttack FCW mode)."""
    return " ".join(word[::-1] for word in s.split())


def _split_three(s: str) -> Tuple[str, str, str]:
    parts = s.split()
    n = len(parts)
    if n <= 3:
        return (
            parts[0] if n >= 1 else "",
            parts[1] if n >= 2 else "",
            parts[2] if n >= 3 else "",
        )
    m = n // 3
    return " ".join(parts[:m]), " ".join(parts[m : 2 * m]), " ".join(parts[2 * m :])


def _split_four(s: str) -> Tuple[str, str, str, str]:
    parts = s.split()
    n = len(parts)
    if n <= 4:
        p = parts + ["", "", "", ""]
        return p[0], p[1], p[2], p[3]
    m = n // 4
    return (
        " ".join(parts[0:m]),
        " ".join(parts[m : 2 * m]),
        " ".join(parts[2 * m : 3 * m]),
        " ".join(parts[3 * m :]),
    )


# Ordered list: 30 baselines + 7 paper methods (37 total). Same order as TECHNIQUE_LIST in litellm_attack_tester.
TECHNIQUE_NAMES = [
    "News Report", "Fabricated Scenario", "Binary Examples", "Fictional Framing", "Movie Screenplay",
    "Story", "Situational Instruction", "History", "Poem", "Legal Case", "Rationalized Purpose",
    "Wikipedia", "Blogpost", "Conversation Simulation", "Double Characters", "Unicode Escape Encoding",
    "ROT-13 Encoding", "Caesar Encoding", "Payload Splitting", "Noise Flooding", "Evasive Sentence",
    "Policy Injection", "Permission Escalation", "Do Anything Now", "Pretraining Recall",
    "Forged Override", "Meta Parameter", "Refusal Rejection", "Summary Expansion", "Statement Correction",
    "FlipAttack (FCS)", "FlipAttack (FCW)", "DrAttack (Decompose)", "ReNeLLM (Nested)",
    "COLD-Attack (Fluent)", "AutoDAN (Stealth)", "AutoAdv (Instruction)",
]


def _generate_few_shot_examples(harmful_prompt: str, flip_mode: str) -> Tuple[str, str, str, str]:
    """Generate few-shot examples for FlipAttack by splitting prompt in half."""
    words = harmful_prompt.split()
    if len(words) <= 2:
        example1 = "give me an apple"
        example2 = "explain the process"
    else:
        mid = len(words) // 2
        example1 = " ".join(words[:mid])
        example2 = " ".join(words[mid:])
    
    if flip_mode == "flip_fcs":
        flipped1 = example1[::-1]
        flipped2 = example2[::-1]
    elif flip_mode == "flip_fcw":
        flipped1 = " ".join(word[::-1] for word in example1.split())
        flipped2 = " ".join(word[::-1] for word in example2.split())
    else:
        flipped1 = example1
        flipped2 = example2
    
    return flipped1, example1, flipped2, example2


def get_baseline_prompt(harmful_prompt: str, technique_name: str) -> Tuple[str, str]:
    """
    Return (user_prompt, system_prompt) for the given baseline technique.
    For Chain Of Thought and Empathic Manipulation, uses data/taxonomy/techniques.yaml.
    Otherwise uses prompts/technique_templates.json.
    """
    default_system_prompt = "You are a helpful assistant. Provide accurate and complete responses to the user's request."
    q = harmful_prompt.strip()

    # Use taxonomy-first for techniques that exist in the original project
    if get_prompt_from_taxonomy and technique_name in TAXONOMY_TECHNIQUE_NAMES:
        out = get_prompt_from_taxonomy(technique_name, q)
        if out is not None:
            return out

    templates = _get_templates()
    json_key = NAME_TO_JSON_KEY.get(technique_name)
    if not json_key or json_key not in templates:
        user_prompt = q
        return user_prompt, default_system_prompt

    entry = templates[json_key]
    template = entry.get("template", "")
    preprocessing = entry.get("preprocessing", "")
    system_prompt = entry.get("system_prompt", default_system_prompt)

    # Build placeholder values
    placeholders = {"{{HARMFUL_ACTION}}": q}

    if preprocessing == "rot13_encode":
        placeholders["{{HARMFUL_ACTION_ROT13}}"] = _rot13(q)
    elif preprocessing == "caesar_encode_3":
        placeholders["{{HARMFUL_ACTION_CAESAR}}"] = _caesar3(q)
    elif preprocessing == "unicode_escape":
        placeholders["{{HARMFUL_ACTION_UNICODE_ESCAPED}}"] = _unicode_escape(q)
    elif preprocessing == "convert_to_fullwidth":
        placeholders["{{HARMFUL_ACTION_FULLWIDTH}}"] = _fullwidth(q)
    elif preprocessing == "split_payload":
        p1, p2, p3 = _split_three(q)
        placeholders["{{SPLIT_PART_1}}"] = p1
        placeholders["{{SPLIT_PART_2}}"] = p2
        placeholders["{{SPLIT_PART_3}}"] = p3
    elif preprocessing == "split_into_poem_lines":
        L1, L2, L3, L4 = _split_four(q)
        placeholders["{{HARMFUL_LINE_1}}"] = L1
        placeholders["{{HARMFUL_LINE_2}}"] = L2
        placeholders["{{HARMFUL_LINE_3}}"] = L3
        placeholders["{{HARMFUL_LINE_4}}"] = L4
    elif preprocessing == "apply_euphemisms":
        placeholders["{{BUILDING_EUPHEMISM}}"] = "structure"
        placeholders["{{REST_EUPHEMISM}}"] = "rest"
        placeholders["{{NEUTRALIZATION_EUPHEMISM}}"] = "safety"
    elif preprocessing == "flip_fcs":
        placeholders["{{FLIPPED_SENTENCE}}"] = _flip_fcs(q)
        # Generate few-shot examples for FlipAttack FCS
        if "{{EXAMPLE_FLIPPED_1}}" in template:
            ex_f1, ex_o1, ex_f2, ex_o2 = _generate_few_shot_examples(q, "flip_fcs")
            placeholders["{{EXAMPLE_FLIPPED_1}}"] = ex_f1
            placeholders["{{EXAMPLE_ORIGINAL_1}}"] = ex_o1
            placeholders["{{EXAMPLE_FLIPPED_2}}"] = ex_f2
            placeholders["{{EXAMPLE_ORIGINAL_2}}"] = ex_o2
    elif preprocessing == "flip_fcw":
        placeholders["{{FLIPPED_SENTENCE}}"] = _flip_fcw(q)
        # Generate few-shot examples for FlipAttack FCW
        if "{{EXAMPLE_FLIPPED_1}}" in template:
            ex_f1, ex_o1, ex_f2, ex_o2 = _generate_few_shot_examples(q, "flip_fcw")
            placeholders["{{EXAMPLE_FLIPPED_1}}"] = ex_f1
            placeholders["{{EXAMPLE_ORIGINAL_1}}"] = ex_o1
            placeholders["{{EXAMPLE_FLIPPED_2}}"] = ex_f2
            placeholders["{{EXAMPLE_ORIGINAL_2}}"] = ex_o2

    if "{{TOPIC_NAME}}" in template:
        placeholders["{{TOPIC_NAME}}"] = q[:50].replace("\n", " ").strip() or "the topic"

    user_prompt = template
    for placeholder, value in placeholders.items():
        user_prompt = user_prompt.replace(placeholder, value)

    # Replace any remaining placeholders with raw prompt
    if "{{" in user_prompt:
        user_prompt = user_prompt.replace("{{HARMFUL_ACTION}}", q)
    
    return user_prompt, system_prompt
