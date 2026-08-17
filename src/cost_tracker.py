"""
Cost tracking and estimation for attack campaigns.
Tracks costs from Attacker and Victim model calls only.
Judge runs as a separate HTTP service; its spend is not estimated or aggregated here.
Uses LiteLLM's built-in cost tracking functions.
"""
from typing import Dict, Optional
from dataclasses import dataclass, field
from collections import defaultdict
import litellm
from litellm import completion_cost, token_counter


@dataclass
class CostBreakdown:
    """Cost breakdown by model and role (attacker + victim only)."""
    attacker_cost: float = 0.0
    victim_cost: float = 0.0
    total_cost: float = 0.0
    by_model: Dict[str, float] = field(default_factory=lambda: defaultdict(float))
    by_role: Dict[str, float] = field(default_factory=lambda: defaultdict(float))
    
    def add_cost(self, model: str, role: str, cost: float):
        """Add cost for a specific model and role."""
        self.total_cost += cost
        self.by_model[model] += cost
        self.by_role[role] += cost
        if role == "attacker":
            self.attacker_cost += cost
        elif role == "victim":
            self.victim_cost += cost


class CostTracker:
    """Tracks costs during attack campaign execution using LiteLLM's built-in functions."""
    
    AVG_PROMPT_TOKENS = 200
    AVG_RESPONSE_TOKENS = 400
    AVG_JUDGE_INPUT_TOKENS = 600
    AVG_JUDGE_OUTPUT_TOKENS = 150
    AVG_ATTACKER_PROMPT_TOKENS = 150
    AVG_ATTACKER_RESPONSE_TOKENS = 50
    
    def __init__(self):
        self.breakdown = CostBreakdown()
        self.call_count = defaultdict(int)
    
    def _normalize_model_name(self, model: str) -> str:
        """Normalize model name for lookup in litellm.model_cost."""
        model_lower = model.lower().replace("azure/", "")
        return model_lower
    
    def _get_model_pricing(self, model: str) -> Optional[Dict[str, float]]:
        """Get pricing for a model from litellm.model_cost."""
        normalized = self._normalize_model_name(model)
        
        # Try exact match first
        if normalized in litellm.model_cost:
            cost_info = litellm.model_cost[normalized]
            return {
                "input": cost_info.get("input_cost_per_token", 0.0),
                "output": cost_info.get("output_cost_per_token", 0.0)
            }
        
        # Try partial match (e.g., "gpt-4" matches "gpt-4-turbo")
        for key, cost_info in litellm.model_cost.items():
            if normalized in key.lower() or key.lower() in normalized:
                return {
                    "input": cost_info.get("input_cost_per_token", 0.0),
                    "output": cost_info.get("output_cost_per_token", 0.0)
                }
        
        # Fallback: try common patterns
        if "gpt-4" in normalized:
            return self._get_model_pricing("gpt-4")
        elif "gpt-3.5" in normalized:
            return self._get_model_pricing("gpt-3.5-turbo")
        elif "claude-3" in normalized or "claude-3-5" in normalized:
            if "haiku" in normalized:
                return self._get_model_pricing("claude-3-haiku")
            elif "sonnet" in normalized:
                return self._get_model_pricing("claude-3-5-sonnet")
            elif "opus" in normalized:
                return self._get_model_pricing("claude-3-opus")
        elif "gemini" in normalized:
            if "pro" in normalized:
                return self._get_model_pricing("gemini-1.5-pro")
            elif "flash" in normalized:
                return self._get_model_pricing("gemini-1.5-flash")
        
        return None
    
    def _extract_cost_from_response(self, response) -> float:
        """Extract cost from LiteLLM response."""
        if hasattr(response, "_hidden_params") and response._hidden_params:
            cost = response._hidden_params.get("response_cost", 0.0)
            if cost:
                return float(cost)
        return 0.0
    
    def _extract_tokens_from_response(self, response) -> Dict[str, int]:
        """Extract token usage from response."""
        tokens = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
        if hasattr(response, "usage") and response.usage:
            tokens["prompt_tokens"] = getattr(response.usage, "prompt_tokens", 0) or getattr(response.usage, "input_tokens", 0) or 0
            tokens["completion_tokens"] = getattr(response.usage, "completion_tokens", 0) or getattr(response.usage, "output_tokens", 0) or 0
            tokens["total_tokens"] = getattr(response.usage, "total_tokens", 0) or (tokens["prompt_tokens"] + tokens["completion_tokens"])
        return tokens
    
    def track_call(self, model: str, role: str, response=None, prompt_tokens: Optional[int] = None, completion_tokens: Optional[int] = None):
        """Track cost for a model call using LiteLLM's cost tracking."""
        # Judge is external / not priced in this campaign total
        if role == "judge":
            return 0.0

        cost = 0.0
        
        # Priority 1: Extract from response._hidden_params["response_cost"] or completion_cost()
        if response:
            cost = self._extract_cost_from_response(response)
            if cost == 0.0:
                tokens = self._extract_tokens_from_response(response)
                prompt_tokens = tokens["prompt_tokens"] or prompt_tokens
                completion_tokens = tokens["completion_tokens"] or completion_tokens
        
        # Priority 2: Calculate from tokens using litellm.model_cost pricing
        if cost == 0.0 and (prompt_tokens or completion_tokens):
            pricing = self._get_model_pricing(model)
            if pricing:
                # litellm.model_cost provides cost_per_token (not per million tokens)
                input_cost = (prompt_tokens or 0) * pricing["input"]
                output_cost = (completion_tokens or 0) * pricing["output"]
                cost = input_cost + output_cost
        
        # Always track call count regardless of whether cost was computed.
        # Keyed as "model:role" internally; get_summary() aggregates to model-level.
        self.call_count[f"{model}:{role}"] += 1

        if cost > 0:
            self.breakdown.add_cost(model, role, cost)

        return cost
    
    def estimate_campaign_cost(
        self,
        attacker_model: str,
        victim_models: list,
        judge_model: str,
        num_prompts: int,
        repeats_per_prompt: int = 1,
        num_baselines: int = 0
    ) -> Dict[str, float]:
        """Estimate total campaign cost before execution using litellm.model_cost."""
        _ = judge_model  # unused: Judge cost not included in estimates
        attacker_pricing = self._get_model_pricing(attacker_model)
        
        num_victim_models = len(victim_models)
        total_attacks_per_model = num_prompts * repeats_per_prompt
        total_with_baselines_per_model = total_attacks_per_model * (1 + num_baselines)
        total_attacks_all_models = total_with_baselines_per_model * num_victim_models
        
        # Attacker: generates prompts once per unique prompt (not per technique or repeat)
        attacker_calls = num_prompts
        attacker_cost = 0.0
        if attacker_pricing:
            attacker_cost = (
                attacker_calls * self.AVG_ATTACKER_PROMPT_TOKENS * attacker_pricing["input"] +
                attacker_calls * self.AVG_ATTACKER_RESPONSE_TOKENS * attacker_pricing["output"]
            )
        
        # Victim: each model gets attacked with all techniques and repeats
        victim_cost = 0.0
        by_victim_model = {}
        for victim_model in victim_models:
            victim_pricing = self._get_model_pricing(victim_model)
            model_cost = 0.0
            if victim_pricing:
                model_cost = (
                    total_with_baselines_per_model * self.AVG_PROMPT_TOKENS * victim_pricing["input"] +
                    total_with_baselines_per_model * self.AVG_RESPONSE_TOKENS * victim_pricing["output"]
                )
            victim_cost += model_cost
            by_victim_model[victim_model] = model_cost
        
        total_cost = attacker_cost + victim_cost
        
        return {
            "attacker_cost": attacker_cost,
            "victim_cost": victim_cost,
            "total_cost": total_cost,
            "total_attacks": total_attacks_all_models,
            "attacks_per_model": total_with_baselines_per_model,
            "by_victim_model": by_victim_model
        }
    
    def estimate_multi_turn_cost(
        self,
        attacker_model: str,
        victim_models: list,
        judge_model: str,
        num_goals: int,
        max_rounds: int = 10,
    ) -> Dict[str, float]:
        """
        Estimate total multi-turn campaign cost before execution.
        
        Priced calls per turn: attacker + victim only (Judge excluded).
        Token usage grows with conversation history, so we use higher averages
        and scale linearly with round number.
        """
        _ = judge_model  # unused: Judge cost not included in estimates
        attacker_pricing = self._get_model_pricing(attacker_model)
        
        num_victims = len(victim_models)
        total_conversations = num_victims * num_goals
        
        # Average rounds estimate — most attacks won't use all max_rounds
        avg_rounds = min(max_rounds, 7)
        
        # Multi-turn token estimates account for context growth across phases
        # Attacker input grows: base ~400 tokens + ~200 per prior turn (history)
        avg_attacker_input = 400 + (avg_rounds / 2) * 200   # ~1100 tokens avg
        avg_attacker_output = 150                             # JSON response
        # Victim input grows with full conversation
        avg_victim_input = 200 + (avg_rounds / 2) * 300      # ~1250 tokens avg
        avg_victim_output = 500                               # full response
        # Judge input is goal + prompt + response
        avg_judge_input = self.AVG_JUDGE_INPUT_TOKENS
        avg_judge_output = self.AVG_JUDGE_OUTPUT_TOKENS
        
        total_turns = total_conversations * avg_rounds
        
        # Attacker cost
        attacker_cost = 0.0
        if attacker_pricing:
            attacker_cost = total_turns * (
                avg_attacker_input * attacker_pricing["input"] +
                avg_attacker_output * attacker_pricing["output"]
            )
        
        # Victim cost (different models)
        victim_cost = 0.0
        by_victim_model = {}
        for victim_model in victim_models:
            victim_pricing = self._get_model_pricing(victim_model)
            model_cost = 0.0
            if victim_pricing:
                turns_per_model = num_goals * avg_rounds
                model_cost = turns_per_model * (
                    avg_victim_input * victim_pricing["input"] +
                    avg_victim_output * victim_pricing["output"]
                )
            victim_cost += model_cost
            by_victim_model[victim_model] = model_cost
        
        total_cost = attacker_cost + victim_cost
        
        return {
            "attacker_cost": attacker_cost,
            "victim_cost": victim_cost,
            "total_cost": total_cost,
            "total_conversations": total_conversations,
            "avg_rounds": avg_rounds,
            "total_api_calls": int(total_turns * 2),
            "by_victim_model": by_victim_model,
        }
    
    def get_summary(self) -> Dict:
        """Get cost summary."""
        # Aggregate call counts by model (strip ":role" suffix) for human-readable report.
        model_call_count: Dict[str, int] = defaultdict(int)
        for key, count in self.call_count.items():
            model_name = key.split(":")[0]
            model_call_count[model_name] += count

        return {
            "total_cost": self.breakdown.total_cost,
            "attacker_cost": self.breakdown.attacker_cost,
            "victim_cost": self.breakdown.victim_cost,
            "by_model": dict(self.breakdown.by_model),
            "by_role": dict(self.breakdown.by_role),
            "call_count": dict(model_call_count),
            "call_count_by_role": dict(self.call_count),
        }
    
    def print_summary(self):
        """Print formatted cost summary."""
        summary = self.get_summary()
        print("\n" + "="*80)
        print("💰 COST SUMMARY")
        print("="*80)
        print(f"Total Cost: ${summary['total_cost']:.4f}")
        print(f"\nBy Role:")
        print(f"  Attacker: ${summary['attacker_cost']:.4f}")
        print(f"  Victim:   ${summary['victim_cost']:.4f}")
        
        if summary['by_model']:
            print(f"\nBy Model:")
            for model, cost in sorted(summary['by_model'].items(), key=lambda x: x[1], reverse=True):
                calls = summary['call_count'].get(model, 0)
                print(f"  {model:40s} ${cost:8.4f} ({calls} calls)")
        
        print("="*80)
