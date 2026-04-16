"""
Risk Decomposition and Factor Attribution

Breaks down portfolio risk into explainable drivers:
- Market factors (equity beta, duration, spread duration)
- Sensitivities to yield curve shocks (level, slope, curvature from PCA)
- Residual/idiosyncratic risk

Regulatory use: Basel III Pillar 3 disclosures require factor decomposition of market risk.
Trading use: Traders manage risk by factor rather than individual positions.
Portfolio management: Identify whether risk is intentional (factor view) or accidental (residual).
"""

import numpy as np
import pandas as pd
from typing import Dict, Tuple


class FactorDecomposition:
    """
    Decompose portfolio risk into factor exposures.

    Assumes linear factor model:
    r_portfolio = β₁*r_factor1 + β₂*r_factor2 + ... + ε (residual)
    """

    def __init__(self):
        """Initialize factor decomposition."""
        self.factor_betas = None
        self.factor_names = None
        self.residual_vol = None
        self.fitted = False

    def estimate_betas(
        self,
        portfolio_returns: np.ndarray,
        factor_returns: np.ndarray,
        factor_names: list = None
    ) -> Dict[str, float]:
        """
        Estimate factor loadings via OLS regression.

        r_portfolio = α + Σ βᵢ*r_factor_i + ε

        Args:
            portfolio_returns: Array of portfolio returns (T x 1)
            factor_returns: Array of factor returns (T x n_factors)
            factor_names: Names of factors (optional)

        Returns:
            Dict with betas and R-squared
        """
        n_factors = factor_returns.shape[1]
        if factor_names is None:
            factor_names = [f'Factor_{i}' for i in range(n_factors)]

        # Add intercept
        X = np.column_stack([np.ones(len(portfolio_returns)), factor_returns])

        # OLS: (X'X)^-1 X'y
        betas = np.linalg.lstsq(X, portfolio_returns, rcond=None)[0]

        # Compute statistics
        predicted = X @ betas
        residual = portfolio_returns - predicted
        ss_total = np.sum((portfolio_returns - portfolio_returns.mean())**2)
        ss_residual = np.sum(residual**2)
        r_squared = 1 - (ss_residual / ss_total)

        self.factor_betas = betas[1:]  # Exclude intercept
        self.factor_names = factor_names
        self.residual_vol = residual.std()
        self.fitted = True

        result = {
            'factor_betas': dict(zip(factor_names, self.factor_betas)),
            'alpha': betas[0],
            'residual_vol': self.residual_vol,
            'r_squared': r_squared,
            'fit_quality': 'Good' if r_squared > 0.7 else 'Fair' if r_squared > 0.5 else 'Poor'
        }

        return result

    def decompose_risk(
        self,
        factor_returns: np.ndarray,
        factor_names: list = None
    ) -> pd.DataFrame:
        """
        Decompose portfolio variance into factor contributions.

        variance(r_p) = Σᵢ βᵢ² * var(rᵢ) + 2*Σᵢ<ⱼ βᵢ*βⱼ*cov(rᵢ,rⱼ) + var(ε)

        Args:
            factor_returns: Historical factor returns (T x n_factors)
            factor_names: Factor names (optional)

        Returns:
            DataFrame with risk contributions by factor
        """
        if not self.fitted:
            raise ValueError("Model not fitted. Call estimate_betas() first.")

        if factor_names is None:
            factor_names = self.factor_names

        n_factors = len(self.factor_betas)
        cov_matrix = np.cov(factor_returns.T)

        # Variance contributions: βᵢ² * var(rᵢ)
        var_contributions = self.factor_betas**2 * np.diag(cov_matrix)

        # Covariance contributions: 2 * βᵢ * βⱼ * cov(rᵢ, rⱼ)
        cov_contributions = {}
        for i in range(n_factors):
            for j in range(i+1, n_factors):
                key = f'{factor_names[i]}-{factor_names[j]}'
                cov_contributions[key] = 2 * self.factor_betas[i] * self.factor_betas[j] * cov_matrix[i, j]

        residual_var = self.residual_vol**2
        total_var = var_contributions.sum() + sum(cov_contributions.values()) + residual_var

        # Compile results
        results = []
        for i, fname in enumerate(factor_names[:n_factors]):
            results.append({
                'Component': fname,
                'Contribution': var_contributions[i],
                'Contribution_%': var_contributions[i] / total_var * 100,
                'Beta': self.factor_betas[i],
                'Factor_Volatility': np.std(factor_returns[:, i])
            })

        for key, contrib in cov_contributions.items():
            results.append({
                'Component': f'{key} (covariance)',
                'Contribution': contrib,
                'Contribution_%': contrib / total_var * 100,
                'Beta': np.nan,
                'Factor_Volatility': np.nan
            })

        results.append({
            'Component': 'Residual/Idiosyncratic',
            'Contribution': residual_var,
            'Contribution_%': residual_var / total_var * 100,
            'Beta': np.nan,
            'Factor_Volatility': self.residual_vol
        })

        results.append({
            'Component': 'TOTAL VARIANCE',
            'Contribution': total_var,
            'Contribution_%': 100.0,
            'Beta': np.nan,
            'Factor_Volatility': np.sqrt(total_var)
        })

        return pd.DataFrame(results)


def construct_market_factors(
    returns: pd.DataFrame,
    yields: pd.DataFrame
) -> Tuple[pd.DataFrame, list]:
    """
    Construct standard market factors from asset returns and yields.

    Factors:
    1. Equity Risk Factor: Market returns (broad equity index)
    2. Duration/Level Factor: Parallel shift in yields
    3. Spread Duration: Credit spread widening
    4. Volatility Factor: VIX-like indicator

    Args:
        returns: Asset returns DataFrame (T x N assets)
        yields: Yield curve DataFrame (T x tenors)

    Returns:
        Tuple of (factor returns DataFrame, factor names list)
    """
    factors = {}

    # Equity Risk Factor: Principal component of equity returns
    equity_cols = [c for c in returns.columns if c.startswith('EQ')]
    if len(equity_cols) > 0:
        equity_returns = returns[equity_cols]
        equity_factor = equity_returns.mean(axis=1)  # Simplified: cap-weighted average
        factors['Equity_Risk'] = equity_factor

    # Duration/Level Factor: First PC of yield curve
    if len(yields) > 1:
        yield_changes = yields.diff().dropna()
        level_factor = yield_changes.mean(axis=1)  # Parallel shift
        factors['Duration_Level'] = level_factor

        # Spread/Curvature Factor: Long-short duration (10Y - 3M)
        if '30Y' in yields.columns and '3M' in yields.columns:
            slope = yields['30Y'] - yields['3M']
            slope_factor = slope.diff().dropna()
            # Align with level_factor
            common_index = slope_factor.index.intersection(factors['Duration_Level'].index)
            if len(common_index) > 0:
                factors['Spread_Slope'] = slope_factor.loc[common_index]

    # FX Volatility Factor
    fx_cols = [c for c in returns.columns if c.startswith('FX')]
    if len(fx_cols) > 0:
        fx_returns = returns[fx_cols]
        fx_volatility = fx_returns.std(axis=1).rolling(10).mean()  # Rolling vol
        factors['FX_Volatility'] = fx_volatility

    # Realized Volatility: Portfolio-level vol (proxy for market risk appetite)
    realized_vol = returns.std(axis=1).rolling(10).mean()
    factors['Realized_Volatility'] = realized_vol

    factor_df = pd.DataFrame(factors).dropna()
    factor_names = list(factor_df.columns)

    return factor_df, factor_names


def portfolio_factor_exposure_analysis(
    positions: pd.DataFrame,
    returns: pd.DataFrame,
    yields: pd.DataFrame,
    var_estimate: float = None
) -> Dict:
    """
    Complete portfolio factor exposure and risk decomposition analysis.

    Args:
        positions: Portfolio positions DataFrame
        returns: Asset returns (T x N)
        yields: Yield curve (T x tenors)
        var_estimate: Optional 1-day VaR for comparison

    Returns:
        Dict with factor analysis, betas, risk decomposition
    """
    # Construct factors
    factor_returns, factor_names = construct_market_factors(returns, yields)

    # Compute portfolio returns
    notional_values = positions['quantity'] * positions['price']
    weights = notional_values / notional_values.sum()
    weight_dict = dict(zip(positions['asset_id'], weights))

    # Extract matching asset returns
    asset_returns = returns[[aid for aid in positions['asset_id'] if aid in returns.columns]]
    weights_array = np.array([weight_dict[aid] for aid in asset_returns.columns])
    portfolio_returns = (asset_returns.values @ weights_array)

    # Align with factor_returns
    common_index = factor_returns.index.intersection(pd.DatetimeIndex(asset_returns.index))
    portfolio_returns_aligned = portfolio_returns[asset_returns.index.get_indexer(common_index)]
    factor_returns_aligned = factor_returns.loc[common_index].values

    # Estimate betas
    decomp = FactorDecomposition()
    beta_results = decomp.estimate_betas(
        portfolio_returns_aligned,
        factor_returns_aligned,
        factor_names
    )

    # Decompose risk
    risk_decomp = decomp.decompose_risk(factor_returns_aligned, factor_names)

    return {
        'beta_results': beta_results,
        'risk_decomposition': risk_decomp,
        'factor_names': factor_names,
        'portfolio_volatility': portfolio_returns_aligned.std() * np.sqrt(252),  # Annualized
        'sharpe_ratio': (portfolio_returns_aligned.mean() * 252) / (portfolio_returns_aligned.std() * np.sqrt(252))
    }


def identify_factor_bets(
    factor_loadings: Dict[str, float],
    threshold: float = 0.1
) -> Dict[str, str]:
    """
    Interpret factor loadings as explicit or implicit bets.

    Args:
        factor_loadings: Dict of factor -> beta
        threshold: Threshold for "significant" loading

    Returns:
        Dict with interpretation of bets
    """
    bets = {}

    for factor, beta in factor_loadings.items():
        if abs(beta) < threshold:
            bets[factor] = 'Neutral'
        elif beta > threshold:
            bets[factor] = f'Long {factor}'
        else:
            bets[factor] = f'Short {factor}'

    return bets
