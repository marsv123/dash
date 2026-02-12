"""Preference Tracker — learns user routing preferences from overrides, feedback, and verification."""

import asyncio
import json
import logging
from collections import OrderedDict
from pathlib import Path

logger = logging.getLogger(__name__)

PREFERENCES_FILE = Path("/data/preferences.json")

# Simple intent inference for fast-path overrides (no LLM call available)
_INTENT_KEYWORDS: dict[str, list[str]] = {
    "code": ["code", "debug", "function", "implement", "refactor", "bug", "class", "api", "endpoint", "script"],
    "analysis": ["compare", "versus", " vs ", "pros and cons", "should i", "which is better", "analyze", "evaluate"],
    "research": ["research", "investigate", "comprehensive", "report", "deep dive"],
    "factual_current": ["search", "find", "latest", "current", "news", "today", "recent", "what is the"],
    "x_twitter": ["twitter", "tweet", "x.com", "trending"],
    "creative": ["write a story", "poem", "draft", "compose", "creative"],
    "math_logic": ["calculate", "solve", "math", "equation", "proof"],
}


def infer_intent(message: str) -> str:
    """Lightweight keyword-based intent inference. Used when task analysis is unavailable."""
    msg_lower = message.lower()
    for intent, keywords in _INTENT_KEYWORDS.items():
        if any(kw in msg_lower for kw in keywords):
            return intent
    return ""


class PreferenceTracker:
    """Tracks and learns user model preferences from multiple signals."""

    def __init__(self):
        self._data: OrderedDict = OrderedDict()
        self._lock = asyncio.Lock()
        self._load()

    def _load(self):
        """Load preferences from disk."""
        try:
            if PREFERENCES_FILE.exists():
                self._data = OrderedDict(json.loads(PREFERENCES_FILE.read_text()))
                logger.info(f"Loaded preferences: {len(self._data)} intents tracked")
        except Exception as e:
            logger.warning(f"Failed to load preferences: {e}")
            self._data = {}

    async def _save(self):
        """Persist preferences to disk atomically via temp file + rename."""
        import os
        import tempfile

        try:
            dir_path = str(PREFERENCES_FILE.parent)
            os.makedirs(dir_path, exist_ok=True)
            fd, temp_path = tempfile.mkstemp(dir=dir_path, suffix=".tmp")
            try:
                with os.fdopen(fd, "w") as f:
                    json.dump(self._data, f, indent=2)
                    f.flush()
                    os.fsync(f.fileno())
                os.replace(temp_path, str(PREFERENCES_FILE))
            except Exception:
                try:
                    os.unlink(temp_path)
                except OSError:
                    pass
                raise
        except Exception as e:
            logger.warning(f"Failed to save preferences: {e}")

    _MAX_TRACKED_INTENTS = 50
    _MAX_MODELS_PER_INTENT = 20

    def _ensure_entry(self, intent: str, model: str):
        """Ensure the nested dict structure exists, with LRU eviction (M14)."""
        if intent not in self._data:
            if len(self._data) >= self._MAX_TRACKED_INTENTS:
                # Evict least-recently-used intent
                self._data.popitem(last=False)
            self._data[intent] = OrderedDict()
        else:
            # Move accessed intent to end (most recently used)
            self._data.move_to_end(intent)
        if model not in self._data[intent]:
            if len(self._data[intent]) >= self._MAX_MODELS_PER_INTENT:
                self._data[intent].popitem(last=False)
            self._data[intent][model] = {
                "overrides": 0,
                "thumbs_up": 0,
                "thumbs_down": 0,
                "verifications_passed": 0,
                "verifications_failed": 0,
            }

    async def record_override(self, message_intent: str, override_model: str):
        """User chose this model for this type of task."""
        if not message_intent or not override_model:
            return
        async with self._lock:
            self._ensure_entry(message_intent, override_model)
            self._data[message_intent][override_model]["overrides"] += 1
            count = self._data[message_intent][override_model]["overrides"]
            logger.info(f"Preference: override {override_model} for {message_intent} (count={count})")
            await self._save()

    async def record_feedback(self, message_intent: str, model_used: str, thumbs_up: bool):
        """User gave feedback on this response."""
        if not message_intent or not model_used:
            return
        async with self._lock:
            self._ensure_entry(message_intent, model_used)
            key = "thumbs_up" if thumbs_up else "thumbs_down"
            self._data[message_intent][model_used][key] += 1
            logger.info(f"Preference: {'thumbs_up' if thumbs_up else 'thumbs_down'} for {model_used}/{message_intent}")
            await self._save()

    async def record_verification(self, message_intent: str, model_used: str, passed: bool):
        """Verification result for this model on this task type.
        
        Q4: Add time-decay to old results (half-life ~14 records).
        """
        if not message_intent or not model_used:
            return
        async with self._lock:
            self._ensure_entry(message_intent, model_used)
            
            # Q4: Apply decay - reduce existing counts by 5% before adding new data
            stats = self._data[message_intent][model_used]
            decay = 0.95
            stats["verifications_passed"] = stats.get("verifications_passed", 0) * decay
            stats["verifications_failed"] = stats.get("verifications_failed", 0) * decay
            
            key = "verifications_passed" if passed else "verifications_failed"
            stats[key] = stats.get(key, 0) + 1
            await self._save()

    async def get_preferred_model(self, intent: str) -> str | None:
        """Check if user has a learned preference for this task type.

        Q4: Returns a model route name only if evidence is statistically meaningful.
        Uses Wilson score lower bound (95% CI) to penalize small samples.
        """
        import math
        
        intent_prefs = self._data.get(intent, {})
        if not intent_prefs:
            return None

        best_model = None
        best_score = 0.0

        for model, stats in intent_prefs.items():
            # Calculate total signals from all sources
            overrides = stats.get("overrides", 0)
            thumbs_up = stats.get("thumbs_up", 0)
            thumbs_down = stats.get("thumbs_down", 0)
            verif_passed = stats.get("verifications_passed", 0)
            verif_failed = stats.get("verifications_failed", 0)
            
            total_signals = overrides + thumbs_up + thumbs_down + verif_passed + verif_failed
            
            # Q4: Require minimum 10 samples before overriding routing
            if total_signals < 10:
                continue
            
            # Calculate success rate weighted by signal importance
            # Overrides count as 1, thumbs as 1, verifications as 0.5
            successful = overrides + thumbs_up + verif_passed * 0.5
            failed = thumbs_down + verif_failed * 0.5
            
            n = total_signals
            p_hat = successful / n if n > 0 else 0.5
            
            # Wilson score lower bound (95% confidence)
            z = 1.96
            denominator = 1 + z**2 / n
            center = (p_hat + z**2 / (2 * n)) / denominator
            spread = z * math.sqrt((p_hat * (1 - p_hat) + z**2 / (4 * n)) / n) / denominator
            lower_bound = center - spread
            
            if lower_bound > best_score:
                best_score = lower_bound
                best_model = model

        # Q4: Only override if best model's lower bound is significantly better than baseline (0.75)
        return best_model if best_score > 0.75 else None


# Singleton
preference_tracker = PreferenceTracker()
