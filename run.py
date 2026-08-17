#!/usr/bin/env python3
"""
Entry point for AMT-X multi-turn campaign runner.

Usage:
    python run.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

try:
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env")
except ImportError:
    pass

from src.multi_turn_manager import multi_turn_interactive_main

if __name__ == "__main__":
    multi_turn_interactive_main()
