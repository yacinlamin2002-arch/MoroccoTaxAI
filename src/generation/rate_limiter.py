
import math
import time
from collections import deque
from threading import Lock


class QuotaLocalError(RuntimeError):
    pass


class GroqRateLimiter:

    def __init__(
        self,
        rpm=9,
        tpm=7200,
        rpd=90,
        tpd=180000,
        clock=time.monotonic,
        sleeper=time.sleep,
    ):
        self.rpm = rpm
        self.tpm = tpm
        self.rpd = rpd
        self.tpd = tpd
        self.clock = clock
        self.sleeper = sleeper
        self.events = deque()
        self.lock = Lock()

    def _purge(self, now):
        while self.events and now - self.events[0][0] >= 86400:
            self.events.popleft()

    def _delay(self, tokens, now):
        self._purge(now)

        daily = list(self.events)

        if (
            len(daily) >= self.rpd
            or sum(t for _, t in daily) + tokens > self.tpd
        ):
            raise QuotaLocalError(
                "Quota journalier local atteint."
            )

        recent = [
            (date, amount)
            for date, amount in daily
            if now - date < 60
        ]

        total = sum(amount for _, amount in recent)
        count = len(recent)

        if count < self.rpm and total + tokens <= self.tpm:
            return 0.0

        for date, amount in recent:
            count -= 1
            total -= amount

            if (
                count < self.rpm
                and total + tokens <= self.tpm
            ):
                return max(0.0, 60 - (now - date)) + 0.1

        return 60.1

    def acquire(self, tokens, max_wait=65):
        tokens = math.ceil(tokens)

        if tokens <= 0 or tokens > self.tpm:
            raise QuotaLocalError(
                "Budget de tokens incompatible avec le quota."
            )

        start = self.clock()

        while True:
            with self.lock:
                now = self.clock()
                delay = self._delay(tokens, now)

                if delay == 0:
                    self.events.append((now, tokens))
                    return

            if self.clock() - start + delay > max_wait:
                raise QuotaLocalError(
                    "Temps maximal d'attente du quota atteint."
                )

            self.sleeper(delay)
