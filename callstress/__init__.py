"""callstress - earnings-call stress detection and return attribution.

Hard invariant: the stress-scoring path NEVER reads market data. Scores are
produced blind to returns so that the predictive test downstream is honest.
See callstress.guard for the enforcement.
"""

__version__ = "0.1.0"
