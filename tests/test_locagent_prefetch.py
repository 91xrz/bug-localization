"""Exercise the LocAgent gate and process cleanup with real Linux forks."""

import multiprocessing as mp
import os
from pathlib import Path
import signal
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from bug_localization.locagent_prefetch import MAX_WORKERS, OrderedPrefetch


@unittest.skipUnless(sys.platform == 'linux', 'requires Linux fork workers')
class OrderedPrefetchTests(unittest.TestCase):
    def setUp(self):
        self.context = mp.get_context('fork')

    def test_eight_cases_can_prepare_but_only_the_head_can_infer(self):
        positions = range(1, MAX_WORKERS + 2)
        prepared = {position: self.context.Event() for position in positions}
        inferred = {position: self.context.Event() for position in positions}
        release_head = self.context.Event()
        pids = self.context.Array('i', MAX_WORKERS + 1)

        def worker(position, wait_for_inference):
            index = {'worker_pid': os.getpid()}
            prepared[position].set()
            wait_for_inference()
            pids[position - 1] = index['worker_pid']
            inferred[position].set()
            if position == 1:
                release_head.wait()

        queue = OrderedPrefetch(MAX_WORKERS, worker)
        self.addCleanup(queue.stop_all)
        consumed = []

        def jobs():
            for position in positions:
                consumed.append(position)
                yield position, (position,)

        pending = jobs()
        queue.fill(pending)
        self.assertEqual(consumed, list(range(1, MAX_WORKERS + 1)))
        self.assertEqual(len(queue), MAX_WORKERS)
        for position in consumed:
            self.assertTrue(prepared[position].wait(5), position)
        self.assertFalse(any(event.is_set() for event in inferred.values()))
        with self.assertRaisesRegex(ValueError, 'is not the prefetch head'):
            queue.start_head(2)
        first_pid = queue.start_head(1)
        self.assertTrue(inferred[1].wait(5))
        self.assertIsNone(queue.wait_head(0.01))
        self.assertFalse(any(inferred[position].is_set() for position in list(positions)[1:]))
        release_head.set()
        self.assertEqual(queue.wait_head(5), 0)
        self.assertEqual(pids[0], first_pid)

        queue.fill(pending)
        self.assertEqual(consumed, list(positions))
        self.assertEqual(len(queue), MAX_WORKERS)
        self.assertTrue(prepared[MAX_WORKERS + 1].wait(5))
        for position in list(positions)[1:]:
            self.assertFalse(inferred[position].is_set())
            pid = queue.start_head(position)
            self.assertEqual(queue.wait_head(5), 0)
            self.assertTrue(inferred[position].is_set())
            self.assertEqual(pids[position - 1], pid)
        self.assertEqual(len(set(pids)), len(positions))
        self.assertEqual(len(queue), 0)

    def test_prefetch_failure_is_reported_when_its_position_reaches_head(self):
        second_waiting = self.context.Event()
        second_inferred = self.context.Event()

        def worker(position, wait_for_inference):
            if position == 1:
                raise SystemExit(7)
            second_waiting.set()
            wait_for_inference()
            second_inferred.set()

        queue = OrderedPrefetch(2, worker)
        self.addCleanup(queue.stop_all)
        queue.fill(iter([(1, (1,)), (2, (2,))]))
        self.assertTrue(second_waiting.wait(5))
        pid = queue.start_head(1)
        self.assertEqual(queue.wait_head(5), 7)
        self.assertFalse(second_inferred.is_set())
        with self.assertRaises(ProcessLookupError):
            os.kill(pid, 0)

    def test_stop_reaps_a_timed_out_head_and_gated_worker(self):
        head_running = self.context.Event()
        next_prepared = self.context.Event()
        pids = self.context.Array('i', 2)

        def worker(position, wait_for_inference):
            pids[position - 1] = os.getpid()
            if position == 2:
                next_prepared.set()
            wait_for_inference()
            signal.signal(signal.SIGTERM, signal.SIG_IGN)
            head_running.set()
            signal.pause()

        queue = OrderedPrefetch(2, worker)
        self.addCleanup(queue.stop_all)
        queue.fill(iter([(1, (1,)), (2, (2,))]))
        queue.start_head(1)
        self.assertTrue(head_running.wait(5))
        self.assertTrue(next_prepared.wait(5))
        self.assertIsNone(queue.wait_head(0.01))
        queue.stop_all(terminate_timeout=0.01, kill_timeout=5)
        self.assertEqual(len(queue), 0)
        for pid in pids:
            with self.assertRaises(ProcessLookupError):
                os.kill(pid, 0)


if __name__ == '__main__':
    unittest.main()
