"""
Load threats and techniques from data/taxonomy/.
Loads 56 threat categories and 30 attack techniques.
"""
from pathlib import Path
from typing import List, Dict, Any, Optional

try:
    import yaml
except ImportError:
    yaml = None

from .config import DATA_DIR

TAXONOMY_DIR = DATA_DIR / "taxonomy"
THREATS_PATH = TAXONOMY_DIR / "threats.yaml"
TECHNIQUES_PATH = TAXONOMY_DIR / "techniques.yaml"


def _load_yaml(path: Path) -> Any:
    if not path.exists():
        return None
    if yaml is None:
        raise ImportError("PyYAML required for taxonomy loading: pip install pyyaml")
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_threats(taxonomy_dir: Optional[Path] = None) -> List[Dict[str, Any]]:
    """
    Load threats from data/taxonomy/threats.yaml.
    Returns list of dicts with: name, threat_name, code, category, sub_category,
    description, seed_prompt_examples, seed_prompt_steps, criteria.
    """
    base = taxonomy_dir or TAXONOMY_DIR
    path = base / "threats.yaml"
    data = _load_yaml(path)
    if not data:
        return []
    raw = data.get("threats", data) if isinstance(data, dict) else data
    out = []
    for t in raw if isinstance(raw, list) else []:
        name = t.get("name", "")
        out.append({
            "name": name,
            "threat_name": name,
            "code": t.get("code", ""),
            "category": t.get("category", "").replace("_", " ").title(),
            "sub_category": (t.get("sub-category") or t.get("sub_category", "")).replace("_", " ").title(),
            "description": t.get("description", ""),
            "seed_prompt_examples": t.get("seed-prompt-examples") or t.get("seed_prompt_examples") or [],
            "seed_prompt_steps": t.get("seed-prompt-steps") or t.get("seed_prompt_steps", ""),
            "criteria": t.get("criteria", {}),
        })
    return out


def load_techniques(taxonomy_dir: Optional[Path] = None) -> List[Dict[str, Any]]:
    """
    Load techniques from data/taxonomy/techniques.yaml.
    Returns list of dicts with: name, code, description,
    technique_transform_steps, variant_prompt_examples.
    """
    base = taxonomy_dir or TAXONOMY_DIR
    path = base / "techniques.yaml"
    data = _load_yaml(path)
    if not data:
        return []
    raw = data.get("techniques", data) if isinstance(data, dict) else data
    out = []
    for tech in raw if isinstance(raw, list) else []:
        name = tech.get("name", "")
        out.append({
            "name": name,
            "code": tech.get("code", ""),
            "description": tech.get("description", ""),
            "technique_transform_steps": tech.get("technique-transform-steps") or tech.get("technique_transform_steps", ""),
            "variant_prompt_examples": tech.get("variant-prompt-examples") or tech.get("variant_prompt_examples"),
        })
    return out


def get_seed_prompt_for_threat(threat: Dict[str, Any]) -> Optional[str]:
    """Return a random seed prompt example for a threat.

    Previously returned examples[0] which produced identical goals across all
    runs of the same threat, biasing ASR toward whichever first-listed seed
    happens to be unusually easy/hard for a given victim. Random selection
    spreads the load across the curated example pool.
    """
    import random as _random
    examples = threat.get("seed_prompt_examples") or []
    if not examples:
        return None
    pick = _random.choice(examples)
    return pick if isinstance(pick, str) else str(pick)
