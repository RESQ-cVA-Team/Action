import asyncio
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from src.executors.orchestration import plan_executor


class ResultsInRequestOrderTests(unittest.TestCase):
    def test_results_keep_the_order_of_their_requests(self) -> None:
        async def finish_later_first(spec, **_):
            await asyncio.sleep(0.01 * (3 - spec))
            return spec

        progress = []
        context = SimpleNamespace(progress_cb=progress.append)
        with patch.object(plan_executor, "_execute_request_spec", side_effect=finish_later_first):
            results = asyncio.run(
                plan_executor._execute_specs_concurrent(
                    specs=[0, 1, 2],
                    request_failures=[],
                    request_warnings=[],
                    context=context,
                    trace_id="trace-1",
                    total_requests=3,
                )
            )
        self.assertEqual(results, [0, 1, 2])
        self.assertEqual(progress[-1], "Fetching data (3/3)")


if __name__ == "__main__":
    unittest.main()
