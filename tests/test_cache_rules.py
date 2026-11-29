"""cache_rules: what a request's usage says about the vendor's cache lease, and the ace.log fields that carry it."""
import os
import tempfile
import unittest
from unittest import mock

from breadcrumbs import ace_core, cache_rules
from breadcrumbs.cache_rules import ANTHROPIC, GENERIC, Seen, blocks_of, rules_for, verdict


def seen(t, cr, cw, inp=100, act="keep", blocks=10):
    return Seen(t, blocks, act, inp, cr, cw)


class VerdictTest(unittest.TestCase):
    def test_a_whole_read_is_ok(self):
        self.assertEqual(verdict(seen(0, 90_000, 10_000), seen(60, 100_000, 3_000), ANTHROPIC), ("ok", 0))

    def test_the_first_request_is_cold(self):
        self.assertEqual(verdict(None, seen(0, 0, 50_000), ANTHROPIC), ("cold", 0))

    def test_a_fold_is_its_own_cause(self):
        self.assertEqual(verdict(seen(0, 400_000, 3_000), seen(30, 16_000, 404_000, act="fold"), ANTHROPIC),
                         ("fold", 387_000))

    def test_past_the_longest_lifetime_the_lease_expired(self):
        self.assertEqual(verdict(seen(0, 100_000, 0), seen(3_700, 0, 100_000), ANTHROPIC), ("expired", 100_000))

    def test_a_known_tier_decides_expiry(self):
        self.assertEqual(verdict(seen(0, 100_000, 0), seen(400, 0, 100_000), ANTHROPIC, tier=300)[0], "expired")
        self.assertEqual(verdict(seen(0, 100_000, 0), seen(400, 0, 100_000), ANTHROPIC, tier=3600)[0], "prefix")

    def test_between_the_tiers_with_no_known_tier_it_is_a_5m_lapse(self):
        self.assertEqual(verdict(seen(0, 100_000, 0), seen(900, 0, 100_000), ANTHROPIC)[0], "lapse5m")

    def test_twenty_new_blocks_overrun_the_lookback(self):
        before, now = seen(0, 100_000, 0, blocks=10), seen(30, 20_000, 90_000, blocks=30)
        self.assertEqual(verdict(before, now, ANTHROPIC), ("lookback", 80_000))

    def test_a_short_read_with_no_other_cause_is_a_changed_prefix(self):
        self.assertEqual(verdict(seen(0, 100_000, 0), seen(30, 16_000, 90_000), ANTHROPIC), ("prefix", 84_000))

    def test_no_read_and_no_write_past_the_minimum_is_uncached(self):
        self.assertEqual(verdict(seen(0, 100_000, 0), seen(30, 0, 0, inp=100_000), ANTHROPIC), ("uncached", 100_000))
        self.assertEqual(verdict(None, seen(0, 0, 0, inp=300), ANTHROPIC), ("cold", 0))  # under the minimum

    def test_a_vendor_with_no_rules_names_no_cause_it_cannot_know(self):
        before, now = seen(0, 100_000, 0, blocks=10), seen(9_000, 16_000, 90_000, blocks=40)
        self.assertEqual(verdict(before, now, GENERIC), ("prefix", 84_000))
        self.assertEqual(verdict(None, seen(0, 0, 0, inp=10**6), GENERIC), ("cold", 0))

    def test_claude_on_any_route_reads_by_anthropic_rules(self):
        for model, provider in (("claude-opus-5-5", "anthropic"), ("anthropic/claude-haiku-5-5", "openrouter"),
                                ("us.anthropic.claude-sonnet-5-5", "bedrock"), ("x", "anthropic")):
            self.assertIs(rules_for(model, provider), ANTHROPIC, (model, provider))
        self.assertIs(rules_for("gpt-5.6", "openai"), GENERIC)
        self.assertTrue(ANTHROPIC.source)

    def test_blocks_count_parts_and_tool_calls(self):
        messages = [{"role": "system", "content": "s"},
                    {"role": "user", "content": [{"type": "text", "text": "a"}, {"type": "text", "text": "b"}]},
                    {"role": "assistant", "content": None, "tool_calls": [{"id": "1"}, {"id": "2"}]},
                    {"role": "tool", "content": "r"}]
        self.assertEqual(blocks_of(messages), 1 + 2 + 1 + 2 + 1)


class EngineLogTest(unittest.TestCase):
    """The verdict of the request before rides on the next ace.log line, and status_lines shows a lost lease."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.engine = ace_core.Engine()
        self.engine.root, self.engine.session, self.engine.model = self.tmp.name, "s1", "claude-haiku-5-5"

    def tearDown(self):
        self.tmp.cleanup()

    def _lines(self):
        with open(os.path.join(self.tmp.name, "ace.log"), encoding="utf-8") as f:
            return f.read().splitlines()

    def _send(self, at, act="keep"):
        with mock.patch.object(ace_core.time, "time", return_value=at):
            self.engine._log(act, 1000)
            self.engine._sending(act, [{"role": "user", "content": "q"}])

    def test_the_next_line_carries_the_cause_and_the_lost_tokens(self):
        self._send(1_000)
        self.engine.cached(100, 0, 50_000)
        self._send(1_030)
        self.engine.cached(100, 50_000, 2_000)
        self._send(5_000)  # an hour and more later
        self.engine.cached(100, 0, 52_000)
        self._send(5_010)
        lines = self._lines()
        self.assertNotIn(" cache=", lines[0])
        self.assertTrue(lines[1].endswith(" cache=cold cr=0 cw=50000 lost=0 gap=0"), lines[1])
        self.assertTrue(lines[2].endswith(" cache=ok cr=50000 cw=2000 lost=0 gap=30"), lines[2])
        self.assertTrue(lines[3].endswith(" cache=expired cr=0 cw=52000 lost=52000 gap=3970"), lines[3])
        for line in lines:
            self.assertTrue(ace_core.LOG_RE.fullmatch(line), line)
        self.assertEqual(ace_core.LOG_RE.fullmatch(lines[3]).groups()[-5:], ("expired", "0", "52000", "52000", "3970"))
        self.assertIn("cache expired: 52,000 lost", ace_core.status_lines(self.tmp.name)[0])

    def test_a_fold_of_the_stored_history_counts_as_a_fold(self):
        self._send(0)
        self.engine.cached(100, 400_000, 0)
        self.engine._stored_fold = True  # what compress() sets when it folds
        self._send(10)
        self.engine.cached(100, 16_000, 300_000)
        self._send(20)
        self.assertIn(" cache=fold ", self._lines()[-1])

    def test_an_answer_with_no_request_sent_is_ignored(self):
        self.engine.cached(100, 5, 5)
        self._send(0)
        self.assertNotIn(" cache=", self._lines()[0])

    def test_a_new_session_forgets_the_last_answer(self):
        self._send(0)
        self.engine.cached(100, 400_000, 0)
        self.engine.start_session("s2")
        self.engine.root = self.tmp.name
        self._send(10)
        self.engine.cached(100, 0, 300_000)
        self._send(20)
        self.assertIn(" cache=cold ", self._lines()[-1])


if __name__ == "__main__":
    unittest.main()
