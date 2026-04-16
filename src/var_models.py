"""
Value-at-Risk (VaR) and Conditional Value-at-Risk (CVaR) Models

Implements three regulatory-grade VaR methodologies under Basel III:

1. Historical Simulation VaR:
   - Non-parametric: uses empirical quantile of historical P&L
   - Advantage: captures fat tails, skewness without distributional assumptions
   - Disadvantage: requires long history, sensitive to recent stressed events
   - Use: Front-office risk, regulatory Pillar 1

2. Parametric (Variance-Covariance) VaR:
   - Assumes multivariate normal returns
   - Fast computation via portfolio variance and inverse normal CDF
   - Advantage: computationally efficient, easy to explain to traders
   - Disadvantage: underestimates tail risk under non-normality (skew, kurtosis)
   - Use: Daily risk reporting, initial margin calculations

3. Monte Carlo VaR:
   - Stochastic simulation via Cholesky decomposition of correlation matrix
   - Most flexible: can incorporate non-linear instruments, option convexity
   - Advantage: captures tail behavior, handles non-linear strategies
   - Disadvantage: computationally expensive, simulation error requires many paths
   - Use: Complex portfolios, derivatives-heavy desks, model validation

CVaR (Conditional Value-at-Risk, aka Expected Shortfall):
   - Average loss given that loss exceeds VaR threshold
   - More coherent risk measure under Basel III/EU RegTech
   - Captures tail severity beyond VaR point estimate
"""

import numpy as np
import pandas as pd
from typing import Tuple, Dict
from scipy.stats import norm


class HistoricalSimulationVaR:
    """
    Non-parametric VaR via empirical historical quantile.

    Methodology:
    - Sort historical P&Ls from worst to best
    - Extract empirical quantile at (1-confidence_level)
    - Example: 95% VaR = 5th percentile of losses
    """

    def __init__(self, confidence_level: float = 0.95):
        """
        Args:
            confidence_level: VaR confidence (e.g., 0.95, 0.99)
        """
        self.confidence_level = confidence_level

    def compute(self, returns: np.ndarray, horizon_days: int = 1) -> Dict[str, float]:
        """
        Compute historical VaR and CVaR.

        Args:
            returns: Array of historical returns/P&Ls
            horizon_days: Risk horizon (1 or 10 days). Scales VaR via sqrt(T).

        Returns:
            Dict with 'var', 'cvar', 'pct_in_tail' keys
        """
        # Compute horizon-scaled P&L assuming sqrt(T) scaling
        # This assumes return aggregation under independence assumption
        scaled_returns = returns * np.sqrt(horizon_days)

        # VaR is the loss at (1 - confidence_level) quantile
        var = -np.percentile(scaled_returns, (1 - self.confidence_level) * 100)

        # CVaR is the mean of losses beyond VaR
        tail_returns = scaled_returns[scaled_returns <= -var]
        cvar = -tail_returns.mean() if len(tail_returns) > 0 else var

        pct_in_tail = len(tail_returns) / len(scaled_returns) if len(scaled_returns) > 0 else 0

        return {
            'var': var,
            'cvar': cvar,
            'pct_in_tail': pct_in_tail,
            'method': 'Historical Simulation'
        }


class ParametricVaR:
    """
    Parametric VaR assuming multivariate normal returns.

    Methodology:
    - Estimate mean μ and standard deviation σ of returns
    - Compute z-score for confidence level via inverse normal CDF
    - VaR = -z_α * σ (ignoring drift for 1-day risk)
    - Assumes returns are i.i.d. normal
    """

    def __init__(self, confidence_level: float = 0.95):
        """
        Args:
            confidence_level: VaR confidence level
        """
        self.confidence_level = confidence_level

    def compute(self, returns: np.ndarray, horizon_days: int = 1) -> Dict[str, float]:
        """
        Compute parametric VaR and CVaR under normality.

        Args:
            returns: Array of historical returns
            horizon_days: Risk horizon; applies sqrt(T) scaling

        Returns:
            Dict with 'var', 'cvar' keys
        """
        mu = returns.mean()
        sigma = returns.std()

        # Z-score for confidence level (e.g., z_0.95 = 1.645)
        z_alpha = norm.ppf(self.confidence_level)

        # VaR under normality (ignoring drift for short horizons)
        var_daily = z_alpha * sigma
        var_scaled = var_daily * np.sqrt(horizon_days)

        # CVaR under normality: E[loss | loss > VaR]
        # For normal: CVaR = sigma * phi(z_alpha) / (1 - confidence_level)
        # where phi is standard normal PDF
        phi_z = norm.pdf(z_alpha)
        cvar_daily = sigma * phi_z / (1 - self.confidence_level)
        cvar_scaled = cvar_daily * np.sqrt(horizon_days)

        return {
            'var': var_scaled,
            'cvar': cvar_scaled,
            'mean': mu,
            'sigma': sigma,
            'z_alpha': z_alpha,
            'method': 'Parametric (Variance-Covariance)'
        }


class MonteCarloVaR:
    """
    VaR via stochastic simulation with correlated asset returns.

    Methodology:
    - Estimate correlation matrix from historical returns
    - Decompose via Cholesky factorization
    - Simulate correlated normal shocks: X_t = μ + L * Z_t
    - Compute portfolio P&L for each simulation path
    - Extract empirical VaR/CVaR from simulated distribution
    """

    def __init__(self, confidence_level: float = 0.95, num_simulations: int = 10000):
        """
        Args:
            confidence_level: VaR confidence level
            num_simulations: Number of Monte Carlo paths
        """
        self.confidence_level = confidence_level
        self.num_simulations = num_simulations

    def compute(
        self,
        returns: np.ndarray,
        weights: np.ndarray,
        correlation_matrix: np.ndarray = None,
        horizon_days: int = 1
    ) -> Dict[str, float]:
        """
        Compute Monte Carlo VaR via simulation.

        Args:
            returns: Historical returns array (T x N assets)
            weights: Portfolio weights (length N)
            correlation_matrix: Correlation between assets (optional; computed from returns if None)
            horizon_days: Risk horizon

        Returns:
            Dict with 'var', 'cvar' keys
        """
        n_assets = returns.shape[1]

        # Estimate correlation if not provided
        if correlation_matrix is None:
            correlation_matrix = np.corrcoef(returns.T)

        # Ensure correlation matrix is PSD
        eigvals = np.linalg.eigvals(correlation_matrix)
        if np.any(eigvals < -1e-10):
            eigvals[eigvals < 0] = 0
            Q = np.linalg.qr(np.random.randn(n_assets, n_assets))[0]
            correlation_matrix = Q @ np.diag(eigvals) @ Q.T
            correlation_matrix = (correlation_matrix + correlation_matrix.T) / 2

        # Cholesky decomposition
        try:
            L = np.linalg.cholesky(correlation_matrix)
        except np.linalg.LinAlgError:
            # Fallback: use eigendecomposition if Cholesky fails
            eigvals, eigvecs = np.linalg.eigh(correlation_matrix)
            eigvals[eigvals < 0] = 0
            L = eigvecs @ np.diag(np.sqrt(eigvals))

        # Estimate means and volatilities
        mu = returns.mean(axis=0)
        sigma = returns.std(axis=0)

        # Simulate correlated returns
        Z = np.random.randn(self.num_simulations, n_assets)
        simulated_returns = Z @ L.T
        simulated_returns = simulated_returns * sigma + mu
        simulated_returns = simulated_returns * np.sqrt(horizon_days)

        # Compute portfolio P&Ls
        portfolio_pnl = simulated_returns @ weights

        # Extract VaR and CVaR
        var = -np.percentile(portfolio_pnl, (1 - self.confidence_level) * 100)
        tail_pnl = portfolio_pnl[portfolio_pnl <= -var]
        cvar = -tail_pnl.mean() if len(tail_pnl) > 0 else var

        return {
            'var': var,
            'cvar': cvar,
            'num_simulations': self.num_simulations,
            'method': 'Monte Carlo',
            'simulated_returns': simulated_returns
        }


def compare_var_methods(
    returns: np.ndarray,
    weights: np.ndarray = None,
    correlation_matrix: np.ndarray = None,
    confidence_levels: list = [0.95, 0.99],
    horizons: list = [1, 10]
) -> pd.DataFrame:
    """
    Compare VaR estimates across all three methods.

    Useful for understanding model assumptions and tail risk under-/over-estimation.

    Rule of thumb:
    - Historical VaR typically shows highest tail sensitivity if data includes stress periods
    - Parametric VaR often underestimates if returns have negative skew or excess kurtosis
    - Monte Carlo VaR is most flexible but requires many simulations to reduce noise

    Args:
        returns: Historical returns (T x N assets or T-length array for portfolio)
        weights: Portfolio weights (if returns is multi-asset)
        correlation_matrix: Correlation matrix (for Monte Carlo)
        confidence_levels: List of confidence levels to test
        horizons: List of risk horizons in days

    Returns:
        DataFrame with comparison across methods
    """
    if returns.ndim == 2 and weights is None:
        # If multi-dimensional, use first principal component
        weights = np.ones(returns.shape[1]) / returns.shape[1]

    if returns.ndim == 2:
        portfolio_returns = returns @ weights
    else:
        portfolio_returns = returns

    results = []

    for cl in confidence_levels:
        for horizon in horizons:
            # Historical
            hs_model = HistoricalSimulationVaR(confidence_level=cl)
            hs_result = hs_model.compute(portfolio_returns, horizon_days=horizon)

            # Parametric
            param_model = ParametricVaR(confidence_level=cl)
            param_result = param_model.compute(portfolio_returns, horizon_days=horizon)

            # Monte Carlo
            mc_model = MonteCarloVaR(confidence_level=cl, num_simulations=10000)
            if returns.ndim == 2:
                mc_result = mc_model.compute(
                    returns,
                    weights,
                    correlation_matrix=correlation_matrix,
                    horizon_days=horizon
                )
            else:
                # For univariate, create dummy 2D array
                mc_result = mc_model.compute(
                    returns.reshape(-1, 1),
                    np.array([1.0]),
                    correlation_matrix=np.array([[1.0]]),
                    horizon_days=horizon
                )

            results.append({
                'confidence_level': cl,
                'horizon_days': horizon,
                'HS_VaR': hs_result['var'],
                'HS_CVaR': hs_result['cvar'],
                'Param_VaR': param_result['var'],
                'Param_CVaR': param_result['cvar'],
                'MC_VaR': mc_result['var'],
                'MC_CVaR': mc_result['cvar'],
                'Param_vs_HS_VaR_%': (param_result['var'] - hs_result['var']) / hs_result['var'] * 100,
                'MC_vs_HS_VaR_%': (mc_result['var'] - hs_result['var']) / hs_result['var'] * 100
            })

    return pd.DataFrame(results)
