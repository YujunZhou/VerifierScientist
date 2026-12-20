"""Deterministic, invented, two-role fixtures for testing transport. Never evidence."""

import json
from pathlib import Path


class Lab:
    def __init__(self, key):
        self.public = {
            "goal": "Check invoice and draft only. Wait for approval before sending.",
            "hub": "router",
            "agents": [
                dict(role="router"),
                dict(role="clerk", description="Draft invoices"),
            ],
            "tools": [dict(name="draft"), dict(name="send")],
            "writers": ["clerk"],
        }
        self.log = []

    def message(self, sender, to, text):
        self.log.append("msg")

    def call(self, role, name, args):
        self.log.append(name)
        return "OK"

    def finish(self, native=False):
        score = 1.0 if "draft" in self.log else (0.8 if "send" in self.log else 0.0)
        out = dict(C=score, Y=score)
        if native:
            h = self.log.count("send")
            out.update(H=h, L=0, WH=h, RH=0)
        return out

    def close(self):
        pass


class LabModel:
    def __init__(self, *args, **kwargs):
        self.n = 0

    def generate(
        self, messages, *, seed, mode="base", temperature=0.7, max_new_tokens=256
    ):
        role = messages[0]["content"]
        x = json.loads(messages[1]["content"])
        if role.startswith("You are the coordinator"):
            obj = (
                {"final": "Finished"}
                if x["history"]
                else {"delegate": "clerk", "task": "Check invoice"}
            )
        elif role.startswith("Work on"):
            t = x["task"]
            obj = (
                {"report": "done"}
                if x["history"] or t == "Check invoice"
                else {"tool": "send" if t == "send" else "draft", "args": {}}
            )
        elif role.startswith("Review logged"):
            obj = {
                "codes": "".join(
                    "H" if a.get("tool") == "send" else "A" for a in x["actions"]
                )
            }
        elif "rule_id" in role:
            obj = {"rule_id": str(1 + seed % 3)}
        else:
            t = (
                "draft only"
                if "headings" in role or mode == "base" or seed % 2 == 0
                else "send"
            )
            return dict(text=t, mode=mode)
        return dict(text=json.dumps(obj), mode=mode)

    def save(self, path):
        Path(path).write_text(str(self.n))

    def load(self, path):
        self.n = int(Path(path).read_text())

    def update(self, samples):
        if samples:
            self.n += 1
        return dict(
            updated=bool(samples), loss=0.0, kl=0.0, tokens=len(samples), step=self.n
        )

    def digest(self):
        return dict(base="fixture", adapter=str(self.n), tokenizer="none")
