"""
Inter-agent communication schemas.

AgentMessage  — typed envelope passed between agents.
AgentTrace    — full execution record for one agent (tool calls, timing, mode).
ToolCallRecord — one tool invocation with inputs, output, and duration.

Every agent produces an AgentTrace so the API caller can see exactly what
each agent did, which tools it called, and how long it took.
"""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class ToolCallRecord:
    tool_name: str
    inputs: Dict[str, Any]
    output: Any
    duration_ms: int
    output_summary: str = ""

    def to_dict(self) -> dict:
        safe_inputs = {
            k: (v[:300] + "...") if isinstance(v, str) and len(v) > 300 else v
            for k, v in self.inputs.items()
        }
        return {
            "tool_name": self.tool_name,
            "inputs": safe_inputs,
            "output_summary": self.output_summary or str(self.output)[:300],
            "duration_ms": self.duration_ms,
        }


@dataclass
class AgentTrace:
    agent_name: str
    role: str
    status: str           # "completed" | "failed"
    input_summary: str
    output_summary: str
    tool_calls: List[ToolCallRecord] = field(default_factory=list)
    duration_ms: int = 0
    ai_call_made: bool = False
    mode: str = "live"
    error: Optional[str] = None

    def to_dict(self) -> dict:
        return {
            "agent_name": self.agent_name,
            "role": self.role,
            "status": self.status,
            "mode": self.mode,
            "input_summary": self.input_summary,
            "output_summary": self.output_summary,
            "total_tool_calls": len(self.tool_calls),
            "tool_calls": [tc.to_dict() for tc in self.tool_calls],
            "ai_call_made": self.ai_call_made,
            "duration_ms": self.duration_ms,
            **({"error": self.error} if self.error else {}),
        }


@dataclass
class AgentMessage:
    """Typed envelope passed between agents in the pipeline."""
    sender: str
    recipient: str
    payload: Dict[str, Any]
    trace: Optional[AgentTrace] = None

    def to_dict(self) -> dict:
        return {
            "sender": self.sender,
            "recipient": self.recipient,
            "payload_keys": list(self.payload.keys()),
            "trace": self.trace.to_dict() if self.trace else None,
        }
