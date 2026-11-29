"""The prompt-cache rules of each vendor, and what a request's usage says about them.

A provider bills a cached prefix as a lease: written once (cache write, dearer than input), read back for a tenth of
input or less while it lives. The lease ends three ways that a harness can see in the usage of the next request: its
time runs out (the request came after the lease's lifetime), the request no longer starts with the same prefix
(something before the old breakpoint changed), or the read could not reach it (a vendor that looks back only so far
from a breakpoint). ACE folds rewrite the prefix on purpose; everything else is a lease lost for nothing.

RULES holds what each vendor documents. Only rules read from the vendor's own docs carry a source and a date; a
vendor that is not in the table gets GENERIC, which checks only what every prefix cache shares (a read that falls
short of what the request before held is a break) and names no cause it cannot know.

verdict() classifies one answered request against the one before it in the same chat:

    ok         the request read what the request before held (and wrote only what it added)
    cold       nothing to compare with: the first request of the chat, or of this engine object
    fold       ACE rewrote the context for this request: the write is the fold's cost, not a fault
    expired    the gap since the request before passed the longest lifetime the vendor offers: the lease ran out
    lapse5m    the gap passed the 5-minute tier but not the 1-hour one, and the tier written is not known: the lease
               ran out if the chat writes at 5 minutes (the default); at 1 hour the cause is a changed prefix
    lookback   the request added more blocks than the vendor looks back from a breakpoint, and the read stopped short
    prefix     the read fell short with no fold, no expiry and no lookback overrun: an earlier block changed (the
               system prompt, the tools, an image, a thinking or tool-choice setting)
    uncached   the prompt is past the vendor's minimum and the request neither read nor wrote: no breakpoint reached it

lost is the cached tokens that the request did not read back: what the request before held (its read + its write)
less what this one read.
"""

from dataclasses import dataclass

SLACK = 0.98  # a read at or above this share of what the request before held counts as the whole prefix


@dataclass(frozen=True)
class Rules:
    vendor: str
    breakpoints: int | None  # explicit cache_control markers a request may carry (None: automatic caching, no markers)
    lookback: int | None  # positions a breakpoint checks for an earlier entry, the breakpoint itself first
    ttls: tuple[int, ...]  # the lease lifetimes the vendor offers, in seconds, shortest first
    read_refreshes: bool  # a read restarts the lease
    min_tokens: int  # a prompt shorter than this is not cached (no error)
    source: str = ""  # where these rules were read, and when; "" for rules not read from the vendor


# Read on 2026-11-29 from https://platform.claude.com/docs/en/build-with-claude/prompt-caching (Claude API): "up to 4
# cache breakpoints"; "The system checks at most 20 positions for each breakpoint, counting the breakpoint itself as the
# first"; "Cache writes occur only at your breakpoint"; a 5-minute default lifetime and "ttl": "1h"; "The cache is
# refreshed for no additional cost each time the cached content is used". The minimum differs by model (512 tokens on
# Haiku 5.5); 512 is the smallest, so a prompt under it is never called uncached.
ANTHROPIC = Rules("anthropic", 4, 20, (300, 3600), True, 512,
                  "platform.claude.com/docs/en/build-with-claude/prompt-caching, read 2026-11-29")
GENERIC = Rules("generic", None, None, (), True, 0)

RULES = {"anthropic": ANTHROPIC}


def vendor_of(model="", provider=""):
    """The vendor whose cache serves this model: Claude on any route (Anthropic, Bedrock, Vertex, OpenRouter, a gateway)
    keeps Anthropic's cache spec; anything else is not in RULES yet."""
    text = ("%s %s" % (model or "", provider or "")).lower()
    return "anthropic" if ("claude" in text or "anthropic" in text) else "generic"


def rules_for(model="", provider=""):
    return RULES.get(vendor_of(model, provider), GENERIC)


@dataclass(frozen=True)
class Seen:
    """One answered request, as ACE saw it: when it was sent, the context units it held, what ACE did, and the
    provider's counts (input that no cache held, cache read, cache write)."""
    sent_at: float
    blocks: int
    act: str
    inp: int
    cr: int
    cw: int

    @property
    def held(self):
        return self.cr + self.cw


def verdict(before, now, rules=GENERIC, tier=None):
    """(cause, lost tokens) of the request ``now`` after ``before`` (Seen or None). ``tier``: the lease lifetime in
    seconds that the chat writes at, when known (the usage split by TTL, or a setting); None when it is not."""
    if before is None or before.held <= 0:
        if now.cr == 0 and now.cw == 0 and rules.min_tokens and now.inp >= rules.min_tokens:
            return "uncached", 0
        return "cold", 0
    lost = max(0, before.held - now.cr)
    if now.cr == 0 and now.cw == 0 and rules.min_tokens and now.inp >= rules.min_tokens:
        return "uncached", lost
    if now.cr >= SLACK * before.held:
        return "ok", 0
    if now.act == "fold":
        return "fold", lost
    gap = now.sent_at - before.sent_at
    if rules.ttls:
        longest = tier or rules.ttls[-1]
        if gap > longest:
            return "expired", lost
        if tier is None and gap > rules.ttls[0]:
            return "lapse5m", lost
    if rules.lookback and now.blocks - before.blocks >= rules.lookback:
        return "lookback", lost
    return "prefix", lost


def blocks_of(messages):
    """Context units of a request, as a prefix cache counts positions: one per content part (a string content is one),
    one per tool call. A close count, not the vendor's own."""
    n = 0
    for m in messages or ():
        if not isinstance(m, dict):
            continue
        content = m.get("content")
        n += len(content) if isinstance(content, list) else 1
        n += len(m.get("tool_calls") or ())
    return n
