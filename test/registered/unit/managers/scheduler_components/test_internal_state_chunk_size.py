import unittest
from types import SimpleNamespace
from unittest.mock import patch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.managers.io_struct import SetInternalStateReq  # noqa: E402
from sglang.srt.managers.scheduler_components import internal_state  # noqa: E402
from sglang.srt.managers.scheduler_components.mixed_prefill_budget import (  # noqa: E402
    resolve_mixed_prefill_budget,
)

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

STARTUP_CHUNK = 2048


class TestRuntimeChunkedPrefillSize(CustomTestCase):
    def setUp(self):
        super().setUp()
        self.enterContext(
            patch.object(
                internal_state,
                "get_schedule",
                return_value=SimpleNamespace(chunked_prefill_size=STARTUP_CHUNK),
            )
        )
        self.scheduler = SimpleNamespace(chunked_prefill_size=STARTUP_CHUNK)
        self.controller = internal_state.SchedulerInternalStateController(
            scheduler=self.scheduler, record_step_time=False
        )

    def _set(self, value) -> bool:
        req = SetInternalStateReq(server_args={"chunked_prefill_size": value})
        return self.controller.set_internal_state(req).updated

    def test_lowering_and_restoring_the_chunk_reaches_the_scheduler(self):
        self.assertTrue(self._set(96))
        self.assertEqual(self.scheduler.chunked_prefill_size, 96)
        self.assertTrue(self._set(STARTUP_CHUNK))
        self.assertEqual(self.scheduler.chunked_prefill_size, STARTUP_CHUNK)

    def test_out_of_range_or_non_integer_values_leave_the_chunk_alone(self):
        for bad in (0, STARTUP_CHUNK + 1, 64.0, True, "128"):
            with self.subTest(value=bad):
                self.assertFalse(self._set(bad))
                self.assertEqual(self.scheduler.chunked_prefill_size, STARTUP_CHUNK)

    def test_rejected_when_chunked_prefill_is_disabled(self):
        self.scheduler.chunked_prefill_size = None
        self.assertFalse(self._set(128))
        self.assertIsNone(self.scheduler.chunked_prefill_size)


class TestRuntimeMixedPrefillTokens(CustomTestCase):
    def setUp(self):
        super().setUp()
        self.scheduler = SimpleNamespace(is_mixed_chunk=True, mixed_prefill_tokens=None)
        self.controller = internal_state.SchedulerInternalStateController(
            scheduler=self.scheduler, record_step_time=False
        )

    def _set(self, value) -> bool:
        req = SetInternalStateReq(server_args={"mixed_prefill_tokens": value})
        return self.controller.set_internal_state(req).updated

    def test_values_reach_the_scheduler(self):
        for value in (64, 0, -1):
            with self.subTest(value=value):
                self.assertTrue(self._set(value))
                self.assertEqual(self.scheduler.mixed_prefill_tokens, value)

    def test_rejected_without_mixed_chunk_or_for_non_integers(self):
        for bad in (64.0, True, "8", None):
            with self.subTest(value=bad):
                self.assertFalse(self._set(bad))
        self.scheduler.is_mixed_chunk = False
        self.assertFalse(self._set(64))
        self.assertIsNone(self.scheduler.mixed_prefill_tokens)


class TestResolveMixedPrefillBudget(CustomTestCase):
    def _resolve(self, *, p, running_bs=8, mixed=True, chunk=STARTUP_CHUNK):
        return resolve_mixed_prefill_budget(
            is_mixed_chunk=mixed,
            chunked_prefill_size=chunk,
            running_bs=running_bs,
            mixed_prefill_tokens=p,
        )

    def test_default_keeps_decode_rows_inside_the_chunk(self):
        budget = self._resolve(p=None)
        self.assertEqual(
            (budget.chunked_prefill_size, budget.mixed_decode_tokens, budget.mixes),
            (STARTUP_CHUNK, 8, True),
        )

    def test_fixed_p_leaves_exactly_p_prefill_tokens_capped_by_the_chunk(self):
        for p, prefill in ((1, 1), (100, 100), (STARTUP_CHUNK, STARTUP_CHUNK - 8)):
            with self.subTest(p=p):
                budget = self._resolve(p=p)
                self.assertTrue(budget.mixes)
                self.assertEqual(
                    budget.chunked_prefill_size - budget.mixed_decode_tokens, prefill
                )

    def test_p_of_a_whole_chunk_is_the_default_budget(self):
        self.assertEqual(self._resolve(p=STARTUP_CHUNK), self._resolve(p=None))

    def test_fixed_p_without_decode_rows_prefills_the_whole_chunk(self):
        budget = self._resolve(p=4, running_bs=0)
        self.assertEqual(budget.chunked_prefill_size, STARTUP_CHUNK)

    def test_non_positive_p_or_mixing_disabled_runs_prefill_alone(self):
        for kwargs in ({"p": 0}, {"p": -1}, {"p": 64, "mixed": False}):
            with self.subTest(**kwargs):
                budget = self._resolve(**kwargs)
                self.assertFalse(budget.mixes)
                self.assertEqual(budget.mixed_decode_tokens, 0)
                self.assertEqual(budget.chunked_prefill_size, STARTUP_CHUNK)


if __name__ == "__main__":
    unittest.main()
