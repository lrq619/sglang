import unittest
from types import SimpleNamespace
from unittest.mock import patch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.managers.io_struct import SetInternalStateReq  # noqa: E402
from sglang.srt.managers.scheduler_components import internal_state  # noqa: E402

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


if __name__ == "__main__":
    unittest.main()
