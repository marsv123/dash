"""Provider Strength Map — data-driven model of each provider's capabilities."""

from dataclasses import dataclass


@dataclass
class ProviderProfile:
    route_name: str
    best_at: list[str]
    unique_capability: str | None  # What ONLY this provider can do
    context_window: int
    speed: str  # "fastest" | "fast" | "medium" | "slow"
    cost_tier: str  # "lowest" | "low" | "medium" | "high"


PROVIDERS: dict[str, ProviderProfile] = {
    "claude-code": ProviderProfile(
        route_name="claude-code",
        best_at=["code_generation", "code_review", "complex_reasoning", "long_analysis", "creative_writing", "synthesis"],
        unique_capability=None,
        context_window=200000,
        speed="slow",
        cost_tier="high",
    ),
    "gemini-flash": ProviderProfile(
        route_name="gemini-flash",
        best_at=["quick_factual", "current_info", "summarization", "web_search"],
        unique_capability="google_search_grounding",
        context_window=1048576,
        speed="fast",
        cost_tier="low",
    ),
    "gemini-pro": ProviderProfile(
        route_name="gemini-pro",
        best_at=["deep_research", "multimodal", "video_understanding", "long_context"],
        unique_capability="google_search_grounding",
        context_window=1048576,
        speed="medium",
        cost_tier="medium",
    ),
    "grok-regular": ProviderProfile(
        route_name="grok-regular",
        best_at=["x_twitter_search", "real_time_social", "current_events_social"],
        unique_capability="x_search",
        context_window=262144,
        speed="medium",
        cost_tier="medium",
    ),
    "grok-deep": ProviderProfile(
        route_name="grok-deep",
        best_at=["x_twitter_research", "social_media_analysis", "trend_analysis"],
        unique_capability="x_search",
        context_window=262144,
        speed="slow",
        cost_tier="high",
    ),
    "kimi-instant": ProviderProfile(
        route_name="kimi-instant",
        best_at=["quick_answers", "classification", "simple_tasks", "json_extraction", "casual_chat"],
        unique_capability=None,
        context_window=131072,
        speed="fastest",
        cost_tier="lowest",
    ),
    "kimi-thinking": ProviderProfile(
        route_name="kimi-thinking",
        best_at=["step_by_step_reasoning", "math", "logic_puzzles", "planning"],
        unique_capability="chain_of_thought",
        context_window=131072,
        speed="medium",
        cost_tier="low",
    ),
    "kimi-vision": ProviderProfile(
        route_name="kimi-vision",
        best_at=["image_understanding", "visual_qa"],
        unique_capability="vision",
        context_window=131072,
        speed="medium",
        cost_tier="low",
    ),
}


def get_providers_with_capability(capability: str) -> list[ProviderProfile]:
    """Find providers that have a specific unique capability."""
    return [p for p in PROVIDERS.values() if p.unique_capability == capability]


def get_best_provider_for(task_type: str) -> ProviderProfile | None:
    """Find the best provider for a given task type."""
    for p in PROVIDERS.values():
        if task_type in p.best_at:
            return p
    return None
