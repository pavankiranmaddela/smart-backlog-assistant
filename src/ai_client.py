import os, json, logging, re
logger = logging.getLogger("backlog_assistant.ai_client")
MODEL_NAME = "claude-haiku-4-5"
MAX_TOKENS = 2000

class AIClientUnavailable(Exception):
    pass

class AIClient:
    def __init__(self, api_key: str = None):
        self.api_key = api_key or os.getenv("ANTHROPIC_API_KEY")
        self._client = None
        self.live = False
        if self.api_key:
            try:
                import anthropic
                self._client = anthropic.Anthropic(api_key=self.api_key)
                self.live = True
                logger.info("AIClient: LIVE mode (model=%s).", MODEL_NAME)
            except ImportError:
                logger.warning("anthropic package not installed;")
            except Exception as exc:
                logger.warning("Could not init Anthropic client (%s);", exc)
        else:
            logger.warning("No ANTHROPIC_API_KEY; Stopping process.")

    def complete(self, system_prompt: str, user_prompt: str) -> str:
        if not self.live:
            raise AIClientUnavailable("Live AI client is not configured.")
        try:
            response = self._client.messages.create(
                model=MODEL_NAME, max_tokens=MAX_TOKENS,
                system=system_prompt,
                messages=[{"role": "user", "content": user_prompt}],
            )
            return "\n".join(b.text for b in response.content if b.type == "text")
        except Exception as exc:
            logger.error("Anthropic API call failed: %s", exc)
            raise AIClientUnavailable(str(exc)) from exc

def extract_json(raw_text: str):
    cleaned = raw_text.strip()
    cleaned = re.sub(r"^```(json)?", "", cleaned).strip()
    cleaned = re.sub(r"```$", "", cleaned).strip()
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        pass
    match = re.search(r"(\[.*\]|\{.*\})", cleaned, re.DOTALL)
    if match:
        try:
            return json.loads(match.group(1))
        except json.JSONDecodeError:
            pass
    raise ValueError("Could not parse JSON from AI response.")
