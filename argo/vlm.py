"""The agents' VLM session: one tool-using conversation over the Anthropic Messages API.

The history is append-only, with cache breakpoints on the system prompt, the tools and the last user block. Images are
aged into text stubs after ``IMAGE_ROUNDS_KEEP`` rounds and every round is logged to a JSONL file. The key comes from
``ANTHROPIC_API_KEY``, in the environment or in ``.env`` at the repository root.
"""

from __future__ import annotations

import base64
import json
import logging
import os
import time
from pathlib import Path

from argo.env import setting

log = logging.getLogger("argo.agent.vlm")

DEFAULT_MODEL = os.environ.get("ARGO_VLM_MODEL", "claude-opus-5-5")
MAX_TOKENS = 2048    #: output tokens per model call
MAX_ROUNDS = 18            #: tool rounds of one generator session, the same for every agent
IMAGE_ROUNDS_KEEP = 4      #: tool results of the last n rounds keep their images
AGE_BLOCK = 4              #: images are aged every n rounds (block-aligned, so the prefix stays stable in between)
RETRIES = 5    #: retries of a failed model call


def load_key() -> str:
    key = setting("ANTHROPIC_API_KEY")
    if key:
        return key
    raise RuntimeError("no Anthropic key: export ANTHROPIC_API_KEY, or write ANTHROPIC_API_KEY=<key> in .env at the repository root")


def image_block(path: str | Path) -> dict:
    data = base64.standard_b64encode(Path(path).read_bytes()).decode()
    ext = Path(path).suffix.lower()
    media = {"jpg": "image/jpeg", "jpeg": "image/jpeg", "png": "image/png"}[ext.lstrip(".")]
    return {"type": "image", "source": {"type": "base64", "media_type": media, "data": data}}


class Session:
    """One agent conversation. ``tools`` are Anthropic tool definitions (name, description, input_schema)."""

    def __init__(self, system: str, tools: list, log_path: Path, model: str = DEFAULT_MODEL, max_tokens: int = MAX_TOKENS):
        import anthropic
        self.client = anthropic.Anthropic(api_key=load_key())
        self.model, self.max_tokens = model, max_tokens
        self.system = [{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}]
        self.tools = [dict(t) for t in tools]
        if self.tools:
            self.tools[-1]["cache_control"] = {"type": "ephemeral"}
        self.rounds: list = []          # [{"user": [blocks], "assistant": [blocks], "images": [paths]}]
        self.log_path = Path(log_path)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self.usage = {"input": 0, "output": 0, "cache_read": 0, "cache_write": 0, "calls": 0}
        self.pending_user: list = []    # blocks for the next user turn

    # ------------------------------------------------------------------ building the next turn
    def add_text(self, text: str) -> None:
        self.pending_user.append({"type": "text", "text": text})

    def add_image(self, path: str | Path, caption: str | None = None) -> None:
        if caption:
            self.pending_user.append({"type": "text", "text": caption})
        self.pending_user.append(image_block(path))
        self.pending_user[-1]["_path"] = str(path)

    def add_tool_result(self, tool_use_id: str, text: str, images: list | None = None, is_error: bool = False) -> None:
        content = [{"type": "text", "text": text}]
        for cap, path in images or []:
            content.append({"type": "text", "text": cap})
            blk = image_block(path)
            blk["_path"] = str(path)
            content.append(blk)
        self.pending_user.append({"type": "tool_result", "tool_use_id": tool_use_id, "content": content, "is_error": is_error})

    # ------------------------------------------------------------------ the call
    def step(self) -> tuple[str, list]:
        """Send the pending user turn. Returns (assistant text, [tool_use blocks])."""
        if not self.pending_user:
            self.pending_user.append({"type": "text", "text": "(continue)"})
        self.rounds.append({"user": self.pending_user, "assistant": [], "images": self._paths(self.pending_user)})
        self.pending_user = []
        if len(self.rounds) % AGE_BLOCK == 0:
            self._age_images()
        kw = {"model": self.model, "max_tokens": self.max_tokens, "system": self.system, "messages": self._messages()}
        if self.tools:
            kw["tools"] = self.tools
            kw["tool_choice"] = {"type": "auto"}      # Opus 5.5 rejects forced tool use
        resp = self._call(kw)
        blocks = [b.model_dump() for b in resp.content]
        self.rounds[-1]["assistant"] = blocks
        self.rounds[-1]["stop_reason"] = resp.stop_reason
        u = resp.usage
        self.usage["input"] += u.input_tokens
        self.usage["output"] += u.output_tokens
        self.usage["cache_read"] += getattr(u, "cache_read_input_tokens", 0) or 0
        self.usage["cache_write"] += getattr(u, "cache_creation_input_tokens", 0) or 0
        self.usage["calls"] += 1
        text = "\n".join(b["text"] for b in blocks if b["type"] == "text")
        calls = [b for b in blocks if b["type"] == "tool_use"]
        self._log(text, calls)
        return text, calls

    def _call(self, kw: dict):
        import anthropic
        delay = 5.0
        for attempt in range(RETRIES):
            try:
                return self.client.messages.create(**kw)
            except (anthropic.RateLimitError, anthropic.APIConnectionError, anthropic.InternalServerError, anthropic.APITimeoutError) as exc:
                log.warning("model call failed (%s), retry %d/%d in %.0f s", type(exc).__name__, attempt + 1, RETRIES, delay)
                time.sleep(delay)
                delay = min(delay * 2, 60.0)
        raise RuntimeError("the model did not answer after retries")

    # ------------------------------------------------------------------ history
    def _messages(self) -> list:
        """The history as API messages, with a cache breakpoint on the last user block."""
        msgs = []
        for r in self.rounds:
            msgs.append({"role": "user", "content": [self._strip(b) for b in r["user"]]})
            if r["assistant"]:
                msgs.append({"role": "assistant", "content": r["assistant"]})
        if msgs and msgs[-1]["role"] == "user" and msgs[-1]["content"]:
            last = dict(msgs[-1]["content"][-1])
            if last.get("type") == "tool_result" and last.get("content"):
                last["content"] = list(last["content"][:-1]) + [dict(last["content"][-1], cache_control={"type": "ephemeral"})]
            else:
                last["cache_control"] = {"type": "ephemeral"}
            msgs[-1] = {"role": "user", "content": list(msgs[-1]["content"][:-1]) + [last]}
        return msgs

    @staticmethod
    def _strip(block: dict) -> dict:
        if block.get("type") == "tool_result":
            return {k: v for k, v in block.items()} | {"content": [{k: v for k, v in c.items() if k != "_path"} for c in block["content"]]}
        return {k: v for k, v in block.items() if k != "_path"}

    @staticmethod
    def _paths(blocks: list) -> list:
        out = []
        for b in blocks:
            if b.get("type") == "tool_result":
                out += [c["_path"] for c in b["content"] if "_path" in c]
            elif "_path" in b:
                out.append(b["_path"])
        return out

    def _age_images(self) -> None:
        """Images of rounds older than ``IMAGE_ROUNDS_KEEP`` become text stubs (the file names stay in the log)."""
        for r in self.rounds[:-IMAGE_ROUNDS_KEEP]:
            for b in r["user"]:
                if b.get("type") == "tool_result":
                    b["content"] = [self._stub(c) for c in b["content"]]
            r["user"] = [self._stub(b) for b in r["user"]]

    @staticmethod
    def _stub(block: dict) -> dict:
        if block.get("type") == "image":
            return {"type": "text", "text": f"[earlier image removed: {Path(block.get('_path', '?')).name}]"}
        return block

    def _log(self, text: str, calls: list) -> None:
        r = self.rounds[-1]
        rec = {"round": len(self.rounds), "time": time.strftime("%H:%M:%S"),
               "user_text": [b["text"] for b in r["user"] if b.get("type") == "text"][:4],
               "tool_results": [c["text"][:2000] for b in r["user"] if b.get("type") == "tool_result" for c in b["content"] if c.get("type") == "text"],
               "images": r["images"], "assistant": text, "calls": [{"name": c["name"], "input": c["input"]} for c in calls],
               "stop_reason": r.get("stop_reason"), "usage": dict(self.usage)}
        with open(self.log_path, "a") as f:
            f.write(json.dumps(rec) + "\n")


def json_block(text: str, keys: tuple = ()):
    """The first JSON object in ``text`` that has every key in ``keys`` (fences and prose around it tolerated)."""
    s = text.find("{")
    while s >= 0:
        depth = 0
        for i in range(s, len(text)):
            if text[i] == "{":
                depth += 1
            elif text[i] == "}":
                depth -= 1
                if depth == 0:
                    try:
                        obj = json.loads(text[s:i + 1])
                        if all(k in obj for k in keys):
                            return obj
                    except json.JSONDecodeError:
                        pass
                    break
        s = text.find("{", s + 1)
    raise ValueError("no JSON object with the expected keys in the reply")
