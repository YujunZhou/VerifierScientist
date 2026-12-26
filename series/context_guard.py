"""At the pinned tokenizer boundary only, evict whole history entries, oldest first."""

import json


class Window:
    def __init__(self, engine):
        self.engine = engine
        self.clipped = 0
        self.removed = 0

    def generate(self, messages, **opts):
        original = messages
        while True:
            try:
                return self.engine.generate(messages, **opts)
            except ValueError as e:
                if (
                    str(e) != "无可用上下文，最长 32768 token"
                    or len(messages) != 2
                    or messages[-1]["role"] != "user"
                ):
                    raise
                payload = json.loads(messages[-1]["content"])
                if (
                    not isinstance(payload, dict)
                    or not isinstance(payload.get("history"), list)
                    or not payload["history"]
                    or not ("task" in payload or "request" in payload)
                    or "tools" not in payload
                ):
                    raise
                self.clipped += int(original is messages)
                self.removed += 1
                payload["history"].pop(0)
                trimmed = json.dumps(
                    payload, ensure_ascii=False, sort_keys=True, allow_nan=False, separators=(",", ":")
                )
                messages = [messages[0], dict(messages[-1], content=trimmed)]
