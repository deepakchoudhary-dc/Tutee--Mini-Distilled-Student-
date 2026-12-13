"""Best-effort secret redaction before anything reaches the local ledger.

This is a safety net, not a guarantee. It deliberately covers common credential
shapes and leaves ordinary code alone. Add your own patterns with care.
"""

from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass(frozen=True)
class Rule:
    kind: str
    pattern: re.Pattern[str]
    value_group: int = 0


RULES: tuple[Rule, ...] = (
    Rule(
        "private-key",
        re.compile(
            r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----.*?-----END [A-Z0-9 ]*PRIVATE KEY-----",
            re.DOTALL,
        ),
    ),
    Rule("aws-key", re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b")),
    Rule("github-token", re.compile(r"\bgh[pousr]_[A-Za-z0-9]{36,255}\b")),
    Rule("anthropic-key", re.compile(r"\bsk-ant-[A-Za-z0-9_-]{20,}\b")),
    Rule("openai-key", re.compile(r"\bsk-(?:proj-)?[A-Za-z0-9_-]{20,}\b")),
    Rule("slack-token", re.compile(r"\bxox[baprs]-[A-Za-z0-9-]{10,}\b")),
    Rule("stripe-key", re.compile(r"\b(?:sk|rk)_(?:live|test)_[A-Za-z0-9]{16,}\b")),
    Rule("google-key", re.compile(r"\bAIza[0-9A-Za-z_-]{35}\b")),
    Rule(
        "jwt",
        re.compile(r"\beyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\b"),
    ),
    Rule("bearer", re.compile(r"(?i)\bBearer\s+[A-Za-z0-9._~+/=-]{16,}")),
    Rule(
        "assignment",
        re.compile(
            r"(?im)^([ \t]*(?:export[ \t]+)?[A-Za-z_][A-Za-z0-9_]*"
            r"(?:PASSWORD|PASSWD|SECRET|API_KEY|PRIVATE_KEY|ACCESS_KEY|AUTH_TOKEN)"
            r"[A-Za-z0-9_]*[ \t]*[=:][ \t]*)(['\"]?)([^\s'\"]{6,})\2"
        ),
        value_group=3,
    ),
    Rule(
        "url-password",
        re.compile(r"(?i)\b([a-z][a-z0-9+.-]*://[^/\s:@]+:)([^@\s/]{4,})(@)"),
        value_group=2,
    ),
)


class Scrubber:
    def __init__(self, rules: tuple[Rule, ...] = RULES) -> None:
        self.rules = rules

    def scrub(self, text: str) -> str:
        if not text:
            return text
        for rule in self.rules:
            if rule.value_group:
                def replace(
                    match: re.Match[str],
                    kind: str = rule.kind,
                    rule: Rule = rule,
                ) -> str:
                    start, end = match.span(rule.value_group)
                    base = match.start()
                    whole = match.group(0)
                    return (
                        whole[: start - base]
                        + f"[redacted:{kind}]"
                        + whole[end - base :]
                    )

                text = rule.pattern.sub(replace, text)
            else:
                text = rule.pattern.sub(f"[redacted:{rule.kind}]", text)
        return text

    def kinds(self, text: str) -> list[str]:
        found: list[str] = []
        for rule in self.rules:
            if rule.pattern.search(text):
                found.append(rule.kind)
        return found

    def __call__(self, text: str) -> str:
        return self.scrub(text)


_DEFAULT = Scrubber()


def scrub(text: str) -> str:
    return _DEFAULT.scrub(text)


def kinds(text: str) -> list[str]:
    return _DEFAULT.kinds(text)
