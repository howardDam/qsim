import numpy as np
import pytest

@pytest.fixture
def rng():
    # Random number generator with a fixed seed for reproducibility
    return np.random.default_rng(1234)

def random_state(n, rng):
    v = rng.normal(size=2**n) + 1j * rng.normal(size=2**n)
    return v / np.linalg.norm(v)