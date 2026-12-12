"""Bounded preparation workers with one ordered inference slot."""

from collections import deque
import ctypes
from dataclasses import dataclass
import multiprocessing as mp
from multiprocessing.connection import Connection
from multiprocessing.process import BaseProcess
import os
import signal
import sys
import time


MAX_WORKERS = 8
_STOP_SIGNALS = {signal.SIGINT, signal.SIGTERM}
_PR_SET_PDEATHSIG = 1


def _run_worker(worker, args, receiver, inherited_senders, parent_pid, signal_mask):
    # The parent may have installed a handler that writes its own checkpoints.
    signal.signal(signal.SIGTERM, signal.SIG_DFL)
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.prctl(_PR_SET_PDEATHSIG, signal.SIGTERM, 0, 0, 0) != 0:
        errno = ctypes.get_errno()
        raise OSError(errno, os.strerror(errno))
    if os.getppid() != parent_pid:
        return
    for sender in inherited_senders:
        sender.close()
    signal.pthread_sigmask(signal.SIG_SETMASK, signal_mask - _STOP_SIGNALS)

    def wait_for_inference():
        with receiver:
            receiver.recv_bytes()

    with receiver:
        worker(*args, wait_for_inference)
        if not receiver.closed:
            raise RuntimeError('LocAgent worker finished without waiting for its inference turn')


@dataclass
class _Worker:
    position: int
    process: BaseProcess
    sender: Connection


class OrderedPrefetch:
    """Use from the runner's main thread on Linux.

    ``worker(*args, wait_for_inference)`` prepares one case, calls the gate,
    and performs inference using the state it prepared in the same process.
    The caller validates cases before yielding them to ``fill`` and audits
    each completed head before releasing the next one.
    """

    def __init__(self, limit, worker):
        if sys.platform != 'linux':
            raise RuntimeError('LocAgent prefetch requires Linux fork workers')
        if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= MAX_WORKERS:
            raise ValueError(f'LocAgent prefetch requires between 1 and {MAX_WORKERS} workers')
        self._limit = limit
        self._worker = worker
        self._context = mp.get_context('fork')
        self._workers = deque()
        self._last_position = 0

    def __len__(self):
        return len(self._workers)

    def fill(self, jobs):
        """Start up to the available slots from an iterator of (position, args)."""
        jobs = iter(jobs)
        for _ in range(self._limit - len(self)):
            try:
                position, args = next(jobs)
            except StopIteration:
                break
            if position <= self._last_position:
                raise ValueError('LocAgent prefetch positions must increase')
            self._spawn(position, args)

    def _spawn(self, position, args):
        # Register the new process before a stop handler can interrupt the parent.
        original_mask = signal.pthread_sigmask(signal.SIG_BLOCK, _STOP_SIGNALS)
        try:
            receiver, sender = self._context.Pipe(duplex=False)
            with receiver:
                try:
                    inherited = [job.sender for job in self._workers if not job.sender.closed]
                    process = self._context.Process(
                        target=_run_worker,
                        args=(self._worker, args, receiver, [*inherited, sender],
                              os.getpid(), original_mask),
                        name=f'locagent-case-{position}',
                    )
                    process.start()
                except BaseException:
                    sender.close()
                    raise
                self._workers.append(_Worker(position, process, sender))
                self._last_position = position
        finally:
            signal.pthread_sigmask(signal.SIG_SETMASK, original_mask)

    def start_head(self, position):
        """Release the expected head's gate and return its PID."""
        if not self._workers or self._workers[0].position != position:
            raise ValueError(f'LocAgent position {position} is not the prefetch head')
        head = self._workers[0]
        if head.sender.closed:
            raise RuntimeError('LocAgent prefetch head already released')
        with head.sender:
            try:
                head.sender.send_bytes(b'\x01')
            except BrokenPipeError:
                # Preparation failed before the gate. Report its worker exit in wait_head.
                pass
        return head.process.pid

    def wait_head(self, timeout):
        """Wait once for the released head. Return its exit code or None on timeout."""
        if not self._workers or not self._workers[0].sender.closed:
            raise RuntimeError('LocAgent prefetch head has not been released')
        head = self._workers[0]
        head.process.join(timeout)
        code = head.process.exitcode
        if code is not None:
            original_mask = signal.pthread_sigmask(signal.SIG_BLOCK, _STOP_SIGNALS)
            try:
                head.process.close()
                self._workers.popleft()
            finally:
                signal.pthread_sigmask(signal.SIG_SETMASK, original_mask)
        return code

    def stop_all(self, terminate_timeout=10, kill_timeout=5):
        """Stop and reap every queued worker within shared grace periods."""
        original_mask = signal.pthread_sigmask(signal.SIG_BLOCK, _STOP_SIGNALS)
        try:
            for job in self._workers:
                if job.process.is_alive():
                    job.process.terminate()
                job.sender.close()
            self._reap(terminate_timeout)
            for job in self._workers:
                job.process.kill()
            self._reap(kill_timeout)
            if self._workers:
                pids = [job.process.pid for job in self._workers]
                raise RuntimeError(f'Could not reap LocAgent workers: {pids}')
        finally:
            signal.pthread_sigmask(signal.SIG_SETMASK, original_mask)

    def _reap(self, timeout):
        deadline = time.monotonic() + timeout
        for _ in range(len(self._workers)):
            job = self._workers[0]
            job.process.join(max(0, deadline - time.monotonic()))
            if job.process.exitcode is None:
                self._workers.rotate(-1)
            else:
                job.process.close()
                self._workers.popleft()
