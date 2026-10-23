import atexit
from collections import deque
from concurrent.futures import ProcessPoolExecutor, TimeoutError as FutureTimeoutError
import math
import multiprocessing
from multiprocessing.util import Finalize
from numbers import Integral
import os
import random
import threading
import warnings


_WORKER_H5 = None


def _close_worker_file():
    """Close this process's file handle; safe to call from both exit hooks."""
    global _WORKER_H5
    handle, _WORKER_H5 = _WORKER_H5, None
    if handle is not None:
        try:
            handle.close()
        except Exception:
            # The process is already exiting; never mask the original failure.
            pass


def _init_worker(cache_path):
    """Initialize one CPU-only worker with its own PyTables file object."""
    global _WORKER_H5
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    import tables

    _close_worker_file()
    _WORKER_H5 = tables.open_file(cache_path, mode="r")
    # multiprocessing children do not always execute ordinary atexit callbacks.
    Finalize(None, _close_worker_file, exitpriority=10)
    atexit.register(_close_worker_file)


def _prepare_batch(indices, options, seed):
    """Read and augment one batch using the existing serial implementation."""
    import numpy as np
    from .generator import add_data, convert_data

    if _WORKER_H5 is None:
        raise RuntimeError("The prefetch worker has no open HDF5 cache")
    random.seed(seed)
    np.random.seed(seed)
    x_list, y_list = [], []
    for index in indices:
        add_data(
            x_list, y_list, _WORKER_H5, index,
            augment=options["augment"],
            augment_flip=options["augment_flip"],
            augment_distortion_factor=options["augment_distortion_factor"],
            patch_shape=None, skip_blank=False, permute=options["permute"],
        )
    return convert_data(x_list, y_list, n_labels=options["n_labels"],
                        labels=options["labels"])


def _positive_integer(value, name):
    if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
        raise ValueError("{} must be a positive integer".format(name))
    return int(value)


def _signal_live_processes(processes, method):
    for process in processes:
        try:
        
            getattr(process, method)()
        except (OSError, ValueError, AttributeError):
            pass


class SpawnBatchGenerator:

    def __init__(self, cache_path, index_list, batch_size=1, n_labels=3,
                 labels=(1, 2, 4), augment=False, augment_flip=False,
                 augment_distortion_factor=0.25, permute=False,
                 shuffle_index_list=True, workers=2, prefetch_batches=4,
                 timeout_seconds=180, seed=None):
        self._executor = None
        self._closed = False
        self._force_stop = False
        self._pending = deque()
        self._in_next = False
        self.cache_path = os.path.abspath(os.fspath(cache_path))
        self.batch_size = _positive_integer(batch_size, "batch_size")
        self.workers = _positive_integer(workers, "workers")
        self.prefetch_batches = _positive_integer(prefetch_batches, "prefetch_batches")
        self.timeout_seconds = float(timeout_seconds)
        if not math.isfinite(self.timeout_seconds) or self.timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be finite and positive")
        indices = tuple(index_list)
        if not indices or any(isinstance(i, bool) or not isinstance(i, Integral)
                              or i < 0 for i in indices):
            raise ValueError("index_list must contain nonnegative integer case indices")
        self.index_list = tuple(int(i) for i in indices)
        if len(set(self.index_list)) != len(self.index_list):
            raise ValueError("index_list must contain each case index only once")
        self.steps_per_epoch = (len(self.index_list) + self.batch_size - 1) // self.batch_size
        self._options = {
            "n_labels": n_labels,
            "labels": None if labels is None else tuple(labels),
            "augment": augment,
            "augment_flip": augment_flip,
            "augment_distortion_factor": augment_distortion_factor,
            "permute": permute,
        }
        self._shuffle = shuffle_index_list
        self._rng = random.Random(seed)
        self._epoch = 0
        self._batches = ()
        self._submitted = 0
        self._returned = 0

    @property
    def pending_count(self):
        return len(self._pending)

    @property
    def closed(self):
        return self._closed

    def __iter__(self):
        return self

    def _begin_epoch(self):
        indices = list(self.index_list)
        if self._shuffle:
            self._rng.shuffle(indices)
        # The original data_generator consumes its copied list with pop().
        indices.reverse()
        self._batches = tuple(tuple(indices[start:start + self.batch_size])
                              for start in range(0, len(indices), self.batch_size))
        self._epoch += 1
        self._submitted = self._returned = 0

    def _fill_queue(self):
        while (len(self._pending) < self.prefetch_batches and
               self._submitted < len(self._batches)):
            indices = self._batches[self._submitted]
            try:
                future = self._executor.submit(
                    _prepare_batch, indices, self._options, self._rng.getrandbits(32))
            except Exception as error:
                raise RuntimeError(
                    "Could not submit prefetch epoch {} case indices {}: {}".format(
                        self._epoch, indices, error)) from error
            self._pending.append((indices, future))
            self._submitted += 1

    def __next__(self):
        if self._closed:
            raise StopIteration
        if self._in_next:
            raise RuntimeError("SpawnBatchGenerator requires a single consumer (Keras workers=0)")
        self._in_next = True
        try:
            if self._executor is None:
                self._executor = ProcessPoolExecutor(
                    max_workers=self.workers,
                    mp_context=multiprocessing.get_context("spawn"),
                    initializer=_init_worker,
                    initargs=(self.cache_path,),
                )
            if not self._batches or self._returned == len(self._batches):
                self._begin_epoch()
            self._fill_queue()
            indices, future = self._pending[0]
            try:
                batch = future.result(timeout=self.timeout_seconds)
            except FutureTimeoutError as error:
                raise RuntimeError(
                    "Prefetch timeout after {} seconds waiting for epoch {} case indices {}".format(
                        self.timeout_seconds, self._epoch, indices)) from error
            except Exception as error:
                raise RuntimeError(
                    "Prefetch failed in epoch {} for case indices {}: {}".format(
                        self._epoch, indices, error)) from error
            self._pending.popleft()
            self._returned += 1
            self._fill_queue()
            return batch
        except BaseException:
            self._force_stop = True
            self.close()
            raise
        finally:
            self._in_next = False

    def close(self):
        if self._closed:
            return
        self._closed = True
        had_pending = bool(self._pending)
        for _, future in self._pending:
            future.cancel()
        self._pending.clear()
        executor, self._executor = self._executor, None
        if executor is None:
            return

       
        processes = list((getattr(executor, "_processes", None) or {}).values())
        shutdown_errors = []

        def finish_shutdown():
            try:
                executor.shutdown(wait=True)
            except Exception as error:
                shutdown_errors.append(error)

        shutdown_thread = threading.Thread(
            target=finish_shutdown, name="AGMLPrefetchShutdown", daemon=True)
        shutdown_thread.start()
        if not self._force_stop:
            shutdown_thread.join(5.0 if had_pending else 2.0)
        if shutdown_thread.is_alive():
            _signal_live_processes(processes, "terminate")
            shutdown_thread.join(1.0)
        if shutdown_thread.is_alive():
            _signal_live_processes(processes, "kill")
            shutdown_thread.join(1.0)
        if shutdown_thread.is_alive() or shutdown_errors:
            warnings.warn("AGML prefetch executor cleanup did not finish normally: {}".format(
                shutdown_errors or "shutdown deadline exceeded"), RuntimeWarning)

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()

    def __del__(self):
        try:
            self.close()
        except Exception:
            # Explicit close()/the context manager is preferred. Destruction
            # during interpreter shutdown may find partially cleared modules.
            pass
