import numpy as np
from . import gates
from .apply import apply_gate
from .measure import sample_counts
from .state import zero_state
class Circuit:
    def __init__(self, n):
        self.n = n
        self.ops = []
