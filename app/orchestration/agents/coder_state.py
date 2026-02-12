"""State for the Coder Agent sub-graph."""

from typing import Optional, TypedDict


class CoderState(TypedDict):
    message: str                          # original user request
    analysis: str                         # from analyze_request
    implementation_plan: list[str]        # step-by-step plan
    requires_confirmation: bool           # True = waiting for user
    pending_tool: Optional[str]           # "aider" when confirmation needed
    tool_description: Optional[str]       # plan summary for UI
    code_result: Optional[str]            # aider output or direct LLM code
    evaluation: str                       # quality assessment
    evaluation_passed: bool               # True if result is good
    retry_count: int                      # 0 or 1
    used_aider: bool                      # whether aider was actually used
    input_tokens: int
    output_tokens: int
