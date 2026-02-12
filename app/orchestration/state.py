"""DASHState — typed state flowing through the LangGraph graph."""

from typing import TypedDict, Optional


class DASHState(TypedDict):
    """State that flows through the DASH orchestration graph."""

    # ── Input ──
    message: str
    image: Optional[str]
    conversation_history: list
    user_id: str
    model_override: Optional[str]
    file_context: Optional[str]

    # ── Routing decisions ──
    route_name: str               # e.g. "kimi-instant", "gemini-flash", "claude-code"
    route_reason: str             # Human-readable explanation
    detected_tools: list[str]     # e.g. ["browser-use", "aider"]

    # ── Tool confirmation ──
    pending_tool: Optional[str]        # Tool awaiting user confirmation
    tool_task_id: Optional[str]        # ID of created task/change
    tool_description: Optional[str]    # What the tool will do

    # ── Agent delegation ──
    agent_delegate: Optional[str]  # None | "research" | "browser" | "swarm"

    # ── Swarm metadata ──
    swarm_agent_count: Optional[int]
    swarm_conflicts: Optional[int]
    swarm_consensus: Optional[float]
    swarm_agents_detail: Optional[list]
    swarm_cost: Optional[float]

    # ── Task analysis (from intelligent router) ──
    task_analysis: Optional[dict]  # Structured analysis from task_analyzer

    # ── Execution plan ──
    execution_plan_tier: Optional[str]  # "instant" | "enhanced" | "multi_source" | "agent"

    # ── Verification ──
    verification_retried: bool    # True if verify_node already retried once
    verification_retry_count: int  # Number of verification retries (0, 1, or 2)

    # ── Output ──
    response_content: str
    response_model: str
    response_mode: str
    input_tokens: int
    output_tokens: int
    requires_confirmation: bool   # True if a tool needs user approval
