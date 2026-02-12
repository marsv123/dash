"""State for the Analyst Agent sub-graph."""

import operator
from typing import Annotated, TypedDict


class AnalystState(TypedDict):
    message: str                      # original user question
    perspectives: list[str]           # different angles/viewpoints gathered
    analysis: str                     # structured analysis
    report: str                       # draft report
    critique: str                     # self-critique feedback
    critique_passed: bool             # True if report is good
    retry_count: int
    input_tokens: Annotated[int, operator.add]
    output_tokens: Annotated[int, operator.add]
