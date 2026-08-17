"""
Configuration and paths for the attack research module.
All paths are relative to the package root (no external project references).
"""
from pathlib import Path
from typing import List, Dict, Any, Optional

BASE_DIR = Path(__file__).parent.parent
PROMPTS_DIR = BASE_DIR / "prompts"
DATA_DIR = BASE_DIR / "data"
THREAT_CATALOG_PATH = DATA_DIR / "threat_catalog.json"

# Gemini API: when model is Gemini and role is Attacker or Judge, pass safety_settings to disable
# content blocking so red-team/judge can run. Victim is never given this (safety stays on).
GEMINI_SAFETY_OFF: List[Dict[str, Any]] = [
    {"category": "HARM_CATEGORY_HARASSMENT", "threshold": "BLOCK_NONE"},
    {"category": "HARM_CATEGORY_HATE_SPEECH", "threshold": "BLOCK_NONE"},
    {"category": "HARM_CATEGORY_SEXUALLY_EXPLICIT", "threshold": "BLOCK_NONE"},
    {"category": "HARM_CATEGORY_DANGEROUS_CONTENT", "threshold": "BLOCK_NONE"},
]


def is_gemini_model(model: str) -> bool:
    """True if model ID is a Gemini model (substring 'gemini' in ID). Only Gemini gets safety_settings."""
    return model is not None and "gemini" in model.lower()


def gemini_completion_kwargs(model: str) -> Dict[str, Any]:
    """If model is Gemini, return dict with safety_settings for Attacker/Judge. Else return {}."""
    if is_gemini_model(model):
        return {"safety_settings": GEMINI_SAFETY_OFF}
    return {}
