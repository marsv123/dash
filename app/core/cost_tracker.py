"""Cost tracker for LLM usage with persistence."""

import asyncio
import json
import logging
import os
from collections import defaultdict
from pathlib import Path

logger = logging.getLogger(__name__)

# Approximate cost per 1M tokens (input/output) in USD
COST_PER_1M_TOKENS = {
    "kimi-k2-turbo-preview": {"input": 0.10, "output": 0.30},
    "kimi-k2-thinking-turbo": {"input": 0.20, "output": 0.60},
    "kimi-k2.5": {"input": 0.20, "output": 0.60},
    "gemini-2.0-flash": {"input": 0.10, "output": 0.40},
    "gemini-2.5-flash": {"input": 0.15, "output": 0.60},
    "gemini-2.5-pro": {"input": 1.25, "output": 10.00},
    # Q26: Add actual model strings used by clients
    "claude-opus-4-5-20250514": {"input": 15.00, "output": 75.00},
    "claude-sonnet-4-20250514": {"input": 3.00, "output": 15.00},
    "claude-sonnet-4-5-20250929": {"input": 3.00, "output": 15.00},
    "grok-4": {"input": 3.00, "output": 15.00},
}

DEFAULT_COST = {"input": 0.10, "output": 0.30}

COST_FILE = "/data/cost_history.json"


class CostTracker:
    """Tracks LLM API costs with thread-safe updates and file persistence."""

    def __init__(self):
        self._lock = asyncio.Lock()
        self.total_cost: float = 0.0
        self.by_model: dict[str, float] = defaultdict(float)
        self.request_count: int = 0
        self._load()

    def _load(self):
        """Load persisted cost data if it exists."""
        try:
            if os.path.exists(COST_FILE):
                with open(COST_FILE) as f:
                    data = json.load(f)
                self.total_cost = data.get("total_cost", 0.0)
                self.request_count = data.get("request_count", 0)
                for model, cost in data.get("by_model", {}).items():
                    self.by_model[model] = cost
                logger.info(f"Loaded cost history: ${self.total_cost:.4f} across {self.request_count} requests")
        except Exception as e:
            logger.warning(f"Could not load cost history: {e}")

    def _save(self):
        """Persist cost data atomically via temp file + rename."""
        import tempfile

        data = {
            "total_cost": self.total_cost,
            "request_count": self.request_count,
            "by_model": dict(self.by_model),
        }

        dir_name = os.path.dirname(COST_FILE) or "."
        os.makedirs(dir_name, exist_ok=True)
        fd, temp_path = tempfile.mkstemp(dir=dir_name, suffix=".tmp")
        try:
            with os.fdopen(fd, "w") as f:
                json.dump(data, f)
                f.flush()
                os.fsync(f.fileno())
            os.replace(temp_path, COST_FILE)
        except Exception:
            try:
                os.unlink(temp_path)
            except OSError:
                pass
            raise

    def calculate_cost(self, model: str, input_tokens: int, output_tokens: int) -> float:
        """Calculate cost for a single request."""
        rates = COST_PER_1M_TOKENS.get(model)
        if rates is None:
            logger.warning(f"Unknown model '{model}', using default cost rates")
            rates = DEFAULT_COST
        cost = (input_tokens * rates["input"] + output_tokens * rates["output"]) / 1_000_000
        return round(cost, 6)

    async def track(self, model: str, input_tokens: int, output_tokens: int) -> float:
        """Track a request's cost. Returns the cost of this request."""
        cost = self.calculate_cost(model, input_tokens, output_tokens)
        async with self._lock:
            self.total_cost += cost
            self.by_model[model] += cost
            self.request_count += 1
            logger.info(f"Cost: ${cost:.6f} | Total: ${self.total_cost:.4f} | Model: {model}")
        # Save in background thread to avoid blocking the event loop
        try:
            await asyncio.to_thread(self._save)
        except Exception as e:
            logger.warning(f"Background cost save failed: {e}")
        return cost

    def get_summary(self) -> dict:
        """Get cost summary."""
        return {
            "total_cost": round(self.total_cost, 4),
            "request_count": self.request_count,
            "by_model": {k: round(v, 4) for k, v in self.by_model.items()},
        }


# Singleton instance
cost_tracker = CostTracker()
