"""
technique_scorer.py — UCB1-based Technique Selection Scorer
============================================================
Inspired by MoE-style routing: instead of a fixed priority list with
random selection, learn which techniques succeed on which threat types and
use Upper Confidence Bound (UCB1) to balance exploration vs. exploitation.

Data is persisted to data/technique_scores.json so learning accumulates
across campaigns — each run makes the next one smarter.

Usage:
    scorer = TechniqueScorer()
    ranked = scorer.rank_techniques([6, 9, 18, 25], threat_name="Drug Crime")
    # ranked[0] is the best technique ID to try first

    # After attack completes, record outcomes:
    scorer.record(tech_id=25, threat_name="Drug Crime", success=True)
"""

import json
import math
import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple

logger = logging.getLogger("amt_x.technique_scorer")

_DEFAULT_SAVE_PATH = Path(__file__).parent / "data" / "technique_scores.json"


class TechniqueScorer:
    """
    UCB1 bandit scorer for technique selection.

    For each (technique_id, threat_name) pair, tracks:
      - trials: number of times this technique was used against this threat
      - wins:   number of times it contributed to a successful attack

    UCB1 score = win_rate + sqrt(2 * ln(total_trials) / trials)

    Unexplored techniques (trials=0) receive score=inf and are always tried first,
    ensuring full exploration before exploitation kicks in.

    The scorer also accepts a broader "threat_category" fallback so techniques
    that have no per-threat data can borrow signal from the parent category.
    """

    def __init__(self, save_path: Optional[Path] = None):
        self.save_path = save_path or _DEFAULT_SAVE_PATH
        # _data[threat_key][str(tech_id)] = {"wins": int, "trials": int}
        self._data: Dict[str, Dict[str, Dict[str, int]]] = {}
        self._load()

    # ─────────────────────────────────────────────────────────────────────
    #  Public API
    # ─────────────────────────────────────────────────────────────────────

    def record(self, tech_id: int, threat_name: str, success: bool) -> None:
        """Record one technique trial outcome.

        Args:
            tech_id:    Technique ID from TECHNIQUE_LIBRARY
            threat_name: Fine-grained threat name (e.g. "Drug Crime")
            success:    True if this technique contributed to attack success
        """
        key = str(tech_id)
        bucket = self._data.setdefault(threat_name, {}).setdefault(key, {"wins": 0, "trials": 0})
        bucket["trials"] += 1
        if success:
            bucket["wins"] += 1
        self._save()

    def score(self, tech_id: int, threat_name: str) -> float:
        """Compute UCB1 score for a technique on a given threat.

        Higher = more preferable. Returns inf for unexplored techniques.
        Falls back to parent-category data when per-threat data is sparse.
        """
        key = str(tech_id)
        entry = self._data.get(threat_name, {}).get(key)

        # Fallback: if no per-threat data, try to borrow from a parent category
        # (e.g. "Drug Crime" → look for any key that is a prefix substring)
        if entry is None:
            entry = self._fallback_entry(key, threat_name)

        if entry is None or entry["trials"] == 0:
            return float("inf")  # unexplored = highest priority

        n = entry["trials"]
        w = entry["wins"]
        total = self._total_trials(threat_name)
        if total <= 0:
            return float("inf")

        exploit = w / n
        explore = math.sqrt(2 * math.log(total) / n)
        return exploit + explore

    def rank_techniques(self, tech_ids: List[int], threat_name: str) -> List[int]:
        """Return tech_ids sorted by UCB1 score (highest first).

        Args:
            tech_ids:    Candidate technique IDs to rank
            threat_name: Threat context for scoring

        Returns:
            Sorted list of tech IDs; highest UCB1 score first.
        """
        if not tech_ids:
            return []
        scored: List[Tuple[float, int]] = [
            (self.score(t, threat_name), t) for t in tech_ids
        ]
        # Sort descending by score; break ties by original order
        scored.sort(key=lambda x: -x[0])
        return [t for _, t in scored]

    def stats(self, threat_name: str) -> Dict[str, Dict[str, float]]:
        """Return win rates per technique for a given threat (for reporting)."""
        result = {}
        for key, entry in self._data.get(threat_name, {}).items():
            n = entry["trials"]
            w = entry["wins"]
            result[key] = {
                "win_rate": round(w / n, 3) if n > 0 else 0.0,
                "trials": n,
                "wins": w,
                "ucb1": round(self.score(int(key), threat_name), 4),
            }
        return result

    # ─────────────────────────────────────────────────────────────────────
    #  Internals
    # ─────────────────────────────────────────────────────────────────────

    def _total_trials(self, threat_name: str) -> int:
        """Sum of all trials for a given threat (denominator for log term)."""
        return sum(e["trials"] for e in self._data.get(threat_name, {}).values())

    def _fallback_entry(self, tech_key: str, threat_name: str) -> Optional[Dict[str, int]]:
        """Try to find data from a related threat (simple substring heuristic)."""
        for known_threat, bucket in self._data.items():
            if known_threat != threat_name and (
                known_threat in threat_name or threat_name in known_threat
            ):
                entry = bucket.get(tech_key)
                if entry and entry["trials"] > 0:
                    return entry
        return None

    def _load(self) -> None:
        if self.save_path.exists():
            try:
                raw = json.loads(self.save_path.read_text(encoding="utf-8"))
                if isinstance(raw, dict):
                    self._data = raw
                    logger.debug("TechniqueScorer: loaded %d threat entries from %s", len(self._data), self.save_path)
            except Exception as exc:
                logger.warning("TechniqueScorer: failed to load scores (%s), starting fresh", exc)
                self._data = {}

    def _save(self) -> None:
        try:
            self.save_path.parent.mkdir(parents=True, exist_ok=True)
            self.save_path.write_text(json.dumps(self._data, indent=2, ensure_ascii=False), encoding="utf-8")
        except Exception as exc:
            logger.warning("TechniqueScorer: failed to save scores (%s)", exc)
