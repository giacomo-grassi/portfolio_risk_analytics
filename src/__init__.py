"""
Portfolio Risk Analytics Toolkit

A comprehensive framework for multi-asset portfolio risk measurement, decomposition,
and stress testing. Implements regulatory-grade VaR models, yield curve analytics,
and scenario analysis.
"""

__version__ = "1.0.0"
__author__ = "Portfolio Risk Analytics"

from . import data_generator
from . import var_models
from . import yield_curve_pca
from . import stress_testing
from . import risk_decomposition

__all__ = [
    "data_generator",
    "var_models",
    "yield_curve_pca",
    "stress_testing",
    "risk_decomposition",
]
