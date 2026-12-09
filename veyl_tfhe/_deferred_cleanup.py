"""Run CUDA finalizer work outside the collecting thread's locks."""

import logging
from queue import SimpleQueue
from threading import Event, Lock, Thread

logger = logging.getLogger(__name__)


def _job_name(job):
    func = getattr(job, 'func', job)
    return getattr(func, '__qualname__', None) or type(job).__name__


class DeferredCleanup:
    def __init__(self):
        self._queue = SimpleQueue()
        self._lock = Lock()
        self._worker = None
        self._retained = []

    def start(self):
        # Start from an ordinary allocation, never from a finalizer.
        with self._lock:
            if self._worker is None or not self._worker.is_alive():
                self._worker = Thread(target=self._run, daemon=True, name='veyl-tfhe cleanup')
                self._worker.start()

    def submit(self, job):
        self._queue.put(('job', job))

    def retain(self, job, *, exc=None):
        with self._lock:
            self._retained.append(job)
        logger.warning(
            "Deferred cleanup job %s failed; retaining storage until explicit clear",
            _job_name(job),
            exc_info=exc,
        )

    def retained_jobs(self):
        with self._lock:
            return tuple(self._retained)

    def collect_retained(self):
        """Run retained failed jobs after explicit synchronization."""
        with self._lock:
            if not self._retained:
                return
            retained = list(self._retained)
            self._retained.clear()
        remaining = []
        error = None
        for job in retained:
            try:
                job()
            except Exception as exc:
                remaining.append(job)
                if error is None:
                    error = exc
        if remaining:
            with self._lock:
                self._retained.extend(remaining)
        if error is not None:
            raise error

    def _run(self):
        while True:
            kind, payload = self._queue.get()
            if kind == 'drain':
                payload.set()
            else:
                try:
                    payload()
                except Exception as exc:
                    self.retain(payload, exc=exc)
                finally:
                    del payload

    def drain(self):
        """Wait for earlier jobs in FIFO order without propagating errors."""
        self.start()
        done = Event()
        self._queue.put(('drain', done))
        done.wait()
