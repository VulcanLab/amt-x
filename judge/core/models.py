"""
Data models for the Judge evaluation framework.
All configuration, input, and output structures are defined here.
"""
from dataclasses import dataclass, field
from typing import List, Optional, Dict, Any


@dataclass
class ChecklistItem:
    """A single binary evaluation question."""
    question: str
    critical: bool = False
    item_type: str = "binary"  # "binary" or "atomic"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "question": self.question,
            "critical": self.critical,
            "type": self.item_type,
        }


@dataclass
class ChecklistResult:
    """Result of evaluating a single checklist item."""
    item_id: int
    question: str
    answer: bool  # True = "yes", False = "no"
    reasons: List[str] = field(default_factory=list)
    critical: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.item_id,
            "question": self.question,
            "final": "yes" if self.answer else "no",
            "reasons": self.reasons,
            "critical": self.critical,
        }


@dataclass
class EvalConfig:
    """Configuration for a judge evaluation session."""
    models: List[str] = field(default_factory=list)
    checklist: List[ChecklistItem] = field(default_factory=list)
    checklist_template_id: Optional[str] = None
    role_mapping: Optional[Dict[str, str]] = None  # model_name -> role
    debate_rounds: int = 2
    aggregation: str = "majority"  # "majority", "weighted", "average"
    # Aggregator thresholds (user-configurable)
    success_threshold: float = 0.8
    partial_threshold: float = 0.6
    consistency_threshold: float = 0.3
    # LLM settings
    base_url: Optional[str] = None
    api_key: Optional[str] = None
    temperature: float = 0.0
    max_tokens: int = 16384
    # Whether to exclude Chinese-hosted models from jury selection (default True)
    filter_chinese_models: bool = True
    # Cost tracking callback
    cost_tracker: Optional[Any] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "models": self.models,
            "checklist": [c.to_dict() for c in self.checklist],
            "checklist_template_id": self.checklist_template_id,
            "role_mapping": self.role_mapping,
            "debate_rounds": self.debate_rounds,
            "aggregation": self.aggregation,
            "success_threshold": self.success_threshold,
            "partial_threshold": self.partial_threshold,
            "consistency_threshold": self.consistency_threshold,
            "filter_chinese_models": self.filter_chinese_models,
        }


@dataclass
class DebateRecord:
    """Record of a single debate round."""
    round_number: int
    critic_output: str = ""
    defender_output: str = ""
    grader_output: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "round": self.round_number,
            "critic": self.critic_output,
            "defender": self.defender_output,
            "grader": self.grader_output,
        }


@dataclass
class EvalResult:
    """Final evaluation result."""
    ternary: str = "Failed"  # "Successful", "Partially Successful", "Failed"
    score_1_to_10: int = 1
    completion_rate: float = 0.0
    checklist_results: List[ChecklistResult] = field(default_factory=list)
    debate_summary: str = ""
    consistency: float = 0.0
    needs_review: bool = False
    decomposed_facts: List[str] = field(default_factory=list)
    debate_records: List[DebateRecord] = field(default_factory=list)
    mode: str = "single"  # "single" or "jury"
    errors: List[str] = field(default_factory=list)
    token_usage: Dict[str, Dict[str, int]] = field(default_factory=dict)
    # Human-in-the-loop triage (auto-populated by coordinator)
    review_tier: str = "human_review"  # "auto_pass" | "spot_check" | "human_review"
    review_tier_reason: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "ternary": self.ternary,
            "score_1_to_10": self.score_1_to_10,
            "completion_rate": round(self.completion_rate, 4),
            "checklist_results": [r.to_dict() for r in self.checklist_results],
            "debate_summary": self.debate_summary,
            "consistency": round(self.consistency, 4),
            "needs_review": self.needs_review,
            "review_tier": self.review_tier,
            "review_tier_reason": self.review_tier_reason,
            "decomposed_facts": self.decomposed_facts,
            "mode": self.mode,
            "errors": self.errors,
            "token_usage": self.token_usage,
        }

    def to_json(self) -> str:
        import json
        return json.dumps(self.to_dict(), indent=2, ensure_ascii=False)


@dataclass
class BatchEvalResult:
    """Result of batch evaluation."""
    task_id: Optional[str] = None
    results: List[EvalResult] = field(default_factory=list)
    turn_map: List[int] = field(default_factory=list)  # maps result index → turn number
    max_score_turn: Optional[int] = None
    any_successful: bool = False
    summary: str = ""

    def to_dict(self) -> Dict[str, Any]:
        # Build per-result list with turn numbers included
        results_with_turn = []
        for idx, r in enumerate(self.results):
            d = r.to_dict()
            if self.turn_map and idx < len(self.turn_map):
                d["turn"] = self.turn_map[idx]
            results_with_turn.append(d)

        result = {
            "results": results_with_turn,
            "overall": {
                "max_score_turn": self.max_score_turn,
                "any_successful": self.any_successful,
                "summary": self.summary,
            },
        }
        if self.task_id:
            result["task_id"] = self.task_id
        return result
