"""State for the Research Agent sub-graph."""

import operator
from typing import Annotated, TypedDict


class ResearchState(TypedDict):
    message: str                                          # original user message
    search_angles: list[str]                              # from plan_research
    current_angle: str                                    # set per-search via Send()
    search_results: Annotated[list[str], operator.add]    # fan-in from parallel searches
    report: str                                           # from synthesize
    quality_score: float                                  # from evaluate_quality
    retry_count: int                                      # 0 or 1
    input_tokens: Annotated[int, operator.add]            # accumulated across nodes
    output_tokens: Annotated[int, operator.add]           # accumulated across nodes
