"""
BaseAgent
=========
Every agent inherits from this. Two execution modes:

  LIVE  — runs Claude's tool-use loop (messages → tool_use blocks →
           execute → feed back → repeat until text-only stop).

Tool calls are recorded identically in both modes so the trace is always
a complete, reviewable record of what each agent did.

Subclasses must implement:
  name, role, system_prompt, tool_definitions  (class attrs)
  _register_tools()   → {name: callable}
  _get_user_message() → str sent to Claude
  _extract_output()   → outgoing payload dict
"""
from __future__ import annotations
import json, logging, time
from abc import ABC, abstractmethod
from typing import Any, Dict, List, Tuple

from ..ai_client import AIClient, MODEL_NAME
from .schemas import AgentMessage, AgentTrace, ToolCallRecord

logger = logging.getLogger("backlog_assistant.agents")
MAX_TOOL_ROUNDS = 8


class BaseAgent(ABC):
    name: str = "BaseAgent"
    role: str = "Base"
    system_prompt: str = "You are a helpful assistant."
    tool_definitions: List[dict] = []

    def __init__(self, ai_client: AIClient):
        self.ai_client = ai_client
        self._tools: Dict[str, Any] = self._register_tools()

    @abstractmethod
    def _register_tools(self) -> Dict[str, Any]: ...
    @abstractmethod
    def _get_user_message(self, payload: dict) -> str: ...
    @abstractmethod
    def _extract_output(self, tool_calls: List[ToolCallRecord], claude_text: str, incoming: dict) -> dict: ...

    def run(self, message: AgentMessage) -> AgentMessage:
        t0 = time.time()
        tool_calls: List[ToolCallRecord] = []
        ai_call_made = False
        error_msg = None
        output_payload: dict = {}
        try:
            if self.ai_client.live and self.ai_client._client:
                output_payload, tool_calls, _ = self._live_run(message.payload)
                ai_call_made = True
        except Exception as exc:
            logger.error("[%s] run() failed: %s", self.name, exc)
            error_msg = str(exc)

        duration_ms = int((time.time() - t0) * 1000)
        trace = AgentTrace(
            agent_name=self.name, role=self.role,
            status="failed" if error_msg else "completed",
            input_summary=self._summarise(message.payload),
            output_summary=self._summarise(output_payload),
            tool_calls=tool_calls, duration_ms=duration_ms,
            ai_call_made=ai_call_made,
            mode="live",
            error=error_msg,
        )
        logger.info("[%s] %s | tools=%d | %dms | mode=%s",
                    self.name, trace.status, len(tool_calls), duration_ms, trace.mode)
        return AgentMessage(sender=self.name, recipient=message.recipient,
                            payload=output_payload, trace=trace)

    def _live_run(self, payload: dict) -> Tuple[dict, List[ToolCallRecord], str]:
        messages = [{"role": "user", "content": self._get_user_message(payload)}]
        all_tool_calls: List[ToolCallRecord] = []
        claude_text = ""
        for _ in range(MAX_TOOL_ROUNDS):
            resp = self.ai_client._client.messages.create(
                model=MODEL_NAME, max_tokens=2000,
                system=self.system_prompt,
                tools=self.tool_definitions or [],
                messages=messages,
            )
            tool_blocks = [b for b in resp.content if b.type == "tool_use"]
            if self.name == "ContextAgent":
                logger.info("AgentName:%s", self.name)
                logger.info(self.system_prompt)
                logger.info(self.tool_definitions)
                logger.info("messages:")
                logger.info(messages)
                logger.info("response:")
                logger.info(resp.content)
            claude_text = " ".join(b.text for b in resp.content if b.type == "text").strip()
            if not tool_blocks:
                break
            tool_results = []
            for block in tool_blocks:
                t0 = time.time()
                try:
                    result = self._execute_tool(block.name, block.input)
                except Exception as exc:
                    result = {"error": str(exc)}
                t_ms = int((time.time() - t0) * 1000)
                summary = result.get("_summary", "") if isinstance(result, dict) else ""
                all_tool_calls.append(ToolCallRecord(
                    tool_name=block.name, inputs=block.input,
                    output=result, duration_ms=t_ms,
                    output_summary=summary or str(result)[:200],
                ))
                tool_results.append({
                    "type": "tool_result", "tool_use_id": block.id,
                    "content": json.dumps(result, default=str),
                })
            messages.append({"role": "assistant", "content": resp.content})
            messages.append({"role": "user", "content": tool_results})
        return self._extract_output(all_tool_calls, claude_text, payload), all_tool_calls, claude_text

    def _execute_tool(self, name: str, inputs: dict) -> Any:
        fn = self._tools.get(name)
        if fn is None:
            raise ValueError(f"[{self.name}] Unknown tool: '{name}'")
        return fn(**inputs)

    def _call_tool(self, name: str, **kwargs) -> Tuple[Any, ToolCallRecord]:
        """Helper for execute a tool and return (result, record)."""
        t0 = time.time()
        result = self._execute_tool(name, kwargs)
        t_ms = int((time.time() - t0) * 1000)
        summary = result.get("_summary", "") if isinstance(result, dict) else ""
        return result, ToolCallRecord(
            tool_name=name, inputs=kwargs, output=result,
            duration_ms=t_ms, output_summary=summary or str(result)[:200],
        )

    def _summarise(self, payload: dict) -> str:
        parts = []
        for k, v in payload.items():
            if isinstance(v, str):   parts.append(f"{k}={len(v)}chars")
            elif isinstance(v, list):parts.append(f"{k}=[{len(v)}]")
            else:                     parts.append(f"{k}={type(v).__name__}")
        return ", ".join(parts) or "(empty)"
