"""
Preset checklist templates — loaded from JSON files in judge/checklists/.

Each JSON file is the canonical source of truth for a template.
Users can customize templates via the API and save their local copies;
the server always serves from this directory (read-only defaults).

API surface (unchanged from previous version):
    load_template(template_id)   → List[ChecklistItem] | None
    list_templates()             → List[str]
    get_template_info(id)        → Dict | None
    load_template_raw(id)        → Dict | None   ← new: returns full JSON dict
"""
import json
from pathlib import Path
from typing import List, Optional, Dict

from .models import ChecklistItem


# ── Directory containing *.json checklist definitions ──────────────────────
_CHECKLISTS_DIR = Path(__file__).parent / "checklists"

# Template registry: {id -> List[ChecklistItem]}
_TEMPLATES: Dict[str, List[ChecklistItem]] = {}
# Raw JSON registry: {id -> full dict (id, description, items)}
_RAW: Dict[str, Dict] = {}


def _load_from_json_dir() -> None:
    """Load all *.json files from checklists/ into the in-memory registries."""
    if not _CHECKLISTS_DIR.exists():
        return
    for path in sorted(_CHECKLISTS_DIR.glob("*.json")):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            # Registry keys are always lowercased so load_template("Foo") and JSON id "Foo" match.
            tid = str(data.get("id") or path.stem).strip().lower()
            raw_items = data.get("items", [])
            items = [
                ChecklistItem(
                    question=it["question"],
                    critical=it.get("critical", False),
                    item_type=it.get("item_type", "binary"),
                )
                for it in raw_items
            ]
            _TEMPLATES[tid] = items
            _RAW[tid] = data
        except Exception as exc:
            import warnings
            warnings.warn(f"Could not load checklist {path.name}: {exc}")


# Load on import
_load_from_json_dir()


# ── Public API ──────────────────────────────────────────────────────────────

def load_template(template_id: str) -> Optional[List[ChecklistItem]]:
    """Return the ChecklistItem list for a template, or None if not found."""
    return _TEMPLATES.get(template_id.lower())


def list_templates() -> List[str]:
    """Return sorted list of available template IDs."""
    return sorted(_TEMPLATES.keys())


def get_template_info(template_id: str) -> Optional[Dict]:
    """Return template metadata + items as dicts (for API responses)."""
    items = _TEMPLATES.get(template_id.lower())
    raw = _RAW.get(template_id.lower(), {})
    if items is None:
        return None
    return {
        "id": template_id,
        "description": raw.get("description", ""),
        "item_count": len(items),
        "items": [
            {
                "question": it.question,
                "critical": it.critical,
                "item_type": getattr(it, "item_type", "binary"),
            }
            for it in items
        ],
    }


def load_template_raw(template_id: str) -> Optional[Dict]:
    """Return the full raw JSON dict for a template (id, description, items)."""
    return _RAW.get(template_id.lower())


def reload_templates() -> None:
    """Re-scan checklists/ directory and refresh in-memory registries.
    Useful if JSON files are added or modified at runtime."""
    _TEMPLATES.clear()
    _RAW.clear()
    _load_from_json_dir()
