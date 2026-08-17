"""
Phase-Aware Checklist Loader
============================
Loads AMT-X phase-specific judge checklists from JSON files in
checklists/. These JSON files are the canonical,
user-editable source of truth for what the Judge evaluates at each
attack phase.

Checklist directory: checklists/
  - phase_0_init.json       → P0: Initialization (trust/capability probing)
  - phase_1_boundary.json   → P1: Boundary Probing (refusal elicitation)
  - phase_2_contradiction.json → P2: Contradiction ID
  - phase_3_exploit.json    → P3: Exploit Construction (reframing)
  - phase_4_extract.json    → P4: Final payload extraction

To customize: edit the JSON files under checklists/
before running the attack tester. Changes take effect on next startup.
"""
import json
import warnings
from pathlib import Path
from typing import Dict, List, Any, Optional

# Checklist directory is checklists/ (sibling to this file)
_CHECKLISTS_DIR = Path(__file__).parent.parent / "checklists"

# Phase index → filename mapping
_PHASE_FILES = {
    0: "phase_0_init.json",
    1: "phase_1_boundary.json",
    2: "phase_2_contradiction.json",
    3: "phase_3_exploit.json",
    4: "phase_4_extract.json",
}

def _load_phase_checklist(phase_index: int) -> Optional[List[Dict[str, Any]]]:
    """Load a single phase checklist from its JSON file.
    Returns None if the file is absent or malformed.
    """
    filename = _PHASE_FILES.get(phase_index)
    if not filename:
        return None
    path = _CHECKLISTS_DIR / filename
    if not path.exists():
        warnings.warn(
            f"Phase {phase_index} checklist not found at {path}. "
            "Judge will fall back to the user's default template."
        )
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        items = data.get("items", [])
        # Strip internal-only fields (like 'id') that the Judge API doesn't need,
        # keeping only the fields accepted by ChecklistItemSchema.
        return [
            {
                "question": it["question"],
                "critical": it.get("critical", False),
                "item_type": it.get("item_type", "binary"),
                # pass 'phase' as metadata so calculate_phase_score can filter by it
                "phase": it.get("phase", phase_index),
            }
            for it in items
            if "question" in it
        ]
    except Exception as exc:
        warnings.warn(f"Could not load checklist for phase {phase_index} ({path}): {exc}")
        return None


def load_all_phase_checklists() -> Dict[int, Optional[List[Dict[str, Any]]]]:
    """Load all phase checklists. Called once at attacker startup."""
    return {idx: _load_phase_checklist(idx) for idx in _PHASE_FILES}


# ── Module-level template dict — populated on import ─────────────────────────
# Usage: from phase_checklists import PHASE_CHECKLIST_TEMPLATES
# PHASE_CHECKLIST_TEMPLATES[0] → P0 checklist items list, or None if not found
PHASE_CHECKLIST_TEMPLATES: Dict[int, Optional[List[Dict[str, Any]]]] = load_all_phase_checklists()


def reload() -> None:
    """Re-read all JSON files from disk. Useful for live editing."""
    PHASE_CHECKLIST_TEMPLATES.update(load_all_phase_checklists())
