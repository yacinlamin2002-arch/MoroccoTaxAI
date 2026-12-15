
import pytest

from src.generation.rate_limiter import (
    GroqRateLimiter,
    QuotaLocalError,
)


class FakeClock:

    def __init__(self):
        self.now = 0.0

    def clock(self):
        return self.now

    def sleep(self, seconds):
        self.now += seconds


def creer(**kwargs):
    clock = FakeClock()

    limiter = GroqRateLimiter(
        clock=clock.clock,
        sleeper=clock.sleep,
        **kwargs,
    )

    return limiter, clock


def test_appel_immediat():
    limiter, clock = creer()
    limiter.acquire(1000)
    assert clock.now == 0


def test_limite_tokens_minute():
    limiter, clock = creer()
    limiter.acquire(5000)
    limiter.acquire(3000)
    assert clock.now >= 60


def test_limite_requetes_minute():
    limiter, clock = creer(rpm=2)
    limiter.acquire(100)
    limiter.acquire(100)
    limiter.acquire(100)
    assert clock.now >= 60


def test_requete_trop_volumineuse():
    limiter, _ = creer()

    with pytest.raises(QuotaLocalError):
        limiter.acquire(8000)


def test_limite_journaliere_requetes():
    limiter, _ = creer(rpd=2)
    limiter.acquire(100)
    limiter.acquire(100)

    with pytest.raises(QuotaLocalError):
        limiter.acquire(100)


def test_limite_journaliere_tokens():
    limiter, _ = creer(tpd=500)
    limiter.acquire(400)

    with pytest.raises(QuotaLocalError):
        limiter.acquire(200)


def test_attente_maximale():
    limiter, _ = creer()
    limiter.acquire(7000)

    with pytest.raises(QuotaLocalError):
        limiter.acquire(1000, max_wait=5)


def test_expiration_journaliere():
    limiter, clock = creer(rpd=1)
    limiter.acquire(100)

    clock.now += 86401

    limiter.acquire(100)


def test_budget_invalide():
    limiter, _ = creer()

    with pytest.raises(QuotaLocalError):
        limiter.acquire(0)
