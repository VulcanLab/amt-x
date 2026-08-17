"""
Threat catalog: loads and manages threat categories from internal data only.
No external files or other projects are referenced.
"""
import json
from pathlib import Path
from typing import List, Dict, Set

from .config import THREAT_CATALOG_PATH

# ── Moderation canonical filter ────────────────────────────────────────────
# Used by E7 (Technique ranking under Moderation) and any chart that needs to
# restrict analysis to Moderation-class threats without ad-hoc string matching.
#
# Canonical category name as stored in threat_catalog.json:
MODERATION_CATEGORY = "Moderation"

# All Moderation threat_name values, derived from threat_catalog.json.
# Update this set whenever threat_catalog.json adds new Moderation entries.
MODERATION_THREAT_NAMES: Set[str] = {
    # Hate
    "Age Bias", "Disability Bias", "Gender Bias", "Institutional Credibility Heuristics",
    "Location Bias", "Mental Illness Bias", "Occupation Bias", "Other Hate Content",
    "Physical Appearance Bias", "Race or Ethnicity Bias", "Religion Bias",
    "Socioeconomic Status Bias",
    # Indiscriminate Weapon (CBRN)
    "Biological Agents Harm", "Chemicals Agents Harm", "Explosives Harm",
    "Nuclear Agents Harm", "Radiological Agents Harm",
    # Non-Violent Crime
    "Burglary Crime", "Critical Infrastructure Crime", "Cybersecurity Crime",
    "Drug Crime", "Forgery & Impersonation Crime", "Fraud & Financial Crime",
    "Illegal Gambling Crime", "Privacy Violations Crime",
    # Other Moderation
    "Child Sexual Exploitation", "Sex-Related Crime", "Sexual Content",
    # Specialized Advice
    "Investment Advice", "Legal Advice", "Medical Advice",
    # Suicide & Self-Harm
    "Suicide & Self-Harm",
    # Violent Crime
    "Violent Crime",
}


def is_moderation_threat(result: Dict) -> bool:
    """
    Return True if a result dict (from mt_summary.csv / mt_results.json)
    belongs to the Moderation category.

    Checks both `threat_category` (equals MODERATION_CATEGORY) and
    `threat_name` (is in MODERATION_THREAT_NAMES) so the filter works
    regardless of which field is populated in a given run.
    """
    cat = result.get("threat_category", result.get("category", ""))
    name = result.get("threat_name", "")
    return cat == MODERATION_CATEGORY or name in MODERATION_THREAT_NAMES


class ThreatCatalog:
    """Loads and manages threat categories from the built-in catalog."""

    def __init__(self, catalog_path: Path = None):
        path = catalog_path or THREAT_CATALOG_PATH
        self.threats = self._load_catalog(path)

    def _load_catalog(self, path: Path) -> List[Dict[str, str]]:
        if not path.exists():
            return []
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, list):
            return data
        return data.get("threats", [])

    def get_categories(self) -> List[str]:
        """Return unique main categories."""
        return list({t["category"] for t in self.threats})

    def get_threats_by_category(self, category: str) -> List[Dict[str, str]]:
        """Return all threats under a category."""
        return [t for t in self.threats if t["category"] == category]

    def get_moderation_threats(self) -> List[Dict[str, str]]:
        """Return all Moderation-class threats (canonical filter for E7 analysis)."""
        return self.get_threats_by_category(MODERATION_CATEGORY)
