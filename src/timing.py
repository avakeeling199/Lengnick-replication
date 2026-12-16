import time
from contextlib import contextmanager

class MonthTimer:
    """"""
    def __init__(self):
        self.rows = []
        self._phases = {}
        self._t0 = None

    def start_month(self):
        self._phases = {}
        self._t0 = time.perf_counter()

    @contextmanager
    def phase(self, name):
        start = time.perf_counter()
        try:
            yield
        finally:
            elapsed = time.perf_counter() - start
            self._phases[name] = self._phases.get(name, 0) + elapsed

    def end_month(self, month):
        if self._t0 is None:
            raise RuntimeError("end_month() called before start_month()")
        total = time.perf_counter() - self._t0

        row = {'month': month, "month_wall_s": total}
        for name, secs in self._phases.items():
            row[f"{name}_wall_s"] = secs
        row["other_s"] = total - sum(self._phases.values())
        self.rows.append(row)
