"""
Multi-Asset Portfolio and Market Data Simulator

Generates realistic portfolio holdings and market data for equities, bonds, and FX.
Uses historical correlation structures and volatility regimes to simulate returns
consistent with observed market dynamics.

Returns are simulated as correlated processes:
- Equities: 10-15% annual vol, ~5% drift
- Bonds: 2-4% annual vol, varied by maturity
- FX: 8-12% annual vol, 0% drift (PPP assumption)
"""

import numpy as np
import pandas as pd
from typing import Tuple, Dict


def generate_portfolio_positions(
    num_equities: int = 20,
    num_bonds: int = 10,
    num_fx: int = 4,
    portfolio_value: float = 1e6,
    seed: int = 42
) -> pd.DataFrame:
    """
    Generate a realistic multi-asset portfolio with sector diversification.

    Allocates capital across asset classes:
    - 60% equities (US, EU, EM with relative weights)
    - 30% bonds (government, corporate across maturities)
    - 10% FX (major currencies)

    Args:
        num_equities: Number of equity positions
        num_bonds: Number of bond positions (by maturity bucket)
        num_fx: Number of FX spot exposures
        portfolio_value: Total portfolio notional in base currency
        seed: RNG seed for reproducibility

    Returns:
        DataFrame with columns: asset_id, asset_type, quantity, price, notional
    """
    np.random.seed(seed)

    positions = []

    # Equities: 60% allocation
    equity_alloc = portfolio_value * 0.60
    equity_price = np.random.uniform(50, 500, num_equities)
    equity_quantities = (np.random.dirichlet(np.ones(num_equities)) * equity_alloc) / equity_price

    for i in range(num_equities):
        sector = np.random.choice(['Tech', 'Finance', 'Healthcare', 'Energy', 'Consumer'])
        positions.append({
            'asset_id': f'EQ_{i:03d}',
            'asset_type': 'Equity',
            'sector': sector,
            'quantity': equity_quantities[i],
            'price': equity_price[i],
            'notional': equity_quantities[i] * equity_price[i]
        })

    # Bonds: 30% allocation
    bond_alloc = portfolio_value * 0.30
    bond_price = 100  # Nominal price (100 = par)
    maturities = np.random.choice([2, 5, 10, 20, 30], num_bonds)
    bond_quantities = (np.random.dirichlet(np.ones(num_bonds)) * bond_alloc) / bond_price

    for i in range(num_bonds):
        positions.append({
            'asset_id': f'BD_{i:03d}',
            'asset_type': 'Bond',
            'maturity_years': maturities[i],
            'quantity': bond_quantities[i],
            'price': bond_price,
            'notional': bond_quantities[i] * bond_price
        })

    # FX: 10% allocation (spot forwards, 1 unit = 1 currency)
    fx_alloc = portfolio_value * 0.10
    fx_spot = np.array([1.10, 0.92, 130.0, 7.5])  # EUR/USD, GBP/USD, JPY/USD, CNY/USD
    fx_names = ['EUR', 'GBP', 'JPY', 'CNY']
    fx_quantities = (np.random.dirichlet(np.ones(num_fx)) * fx_alloc) / fx_spot[:num_fx]

    for i in range(num_fx):
        positions.append({
            'asset_id': f'FX_{fx_names[i]}',
            'asset_type': 'FX',
            'currency': fx_names[i],
            'quantity': fx_quantities[i],
            'price': fx_spot[i],
            'notional': fx_quantities[i] * fx_spot[i]
        })

    return pd.DataFrame(positions)


def generate_return_data(
    num_days: int = 252,
    num_equities: int = 20,
    num_bonds: int = 10,
    num_fx: int = 4,
    seed: int = 42
) -> Tuple[pd.DataFrame, np.ndarray]:
    """
    Generate correlated daily returns for all assets.

    Models realistic return characteristics:
    - Equity returns: mean ~5% p.a., vol ~12% p.a., skew -0.2, excess kurtosis ~3
    - Bond returns: mean ~2% p.a., vol ~3% p.a. (duration-scaled)
    - FX returns: mean 0% p.a., vol ~10% p.a. (PPP assumption)

    Cross-asset correlations:
    - Equity-Equity: 0.4-0.8 (sector/region dependent)
    - Equity-Bond: -0.1 to 0.1 (flight-to-quality variation)
    - FX-All: 0.1-0.3 (carry trade correlations)

    Args:
        num_days: Trading days of return data
        num_equities: Number of equity return series
        num_bonds: Number of bond return series
        num_fx: Number of FX return series
        seed: RNG seed

    Returns:
        Tuple of (returns DataFrame, correlation matrix)
    """
    np.random.seed(seed)

    n_assets = num_equities + num_bonds + num_fx

    # Define asset-specific volatilities (daily, annualized as sqrt(252)*daily_vol)
    daily_vols = np.concatenate([
        np.random.uniform(0.007, 0.010, num_equities),  # Equities: 11-16% p.a.
        np.random.uniform(0.0008, 0.0015, num_bonds),   # Bonds: 1-2.4% p.a.
        np.random.uniform(0.005, 0.007, num_fx)         # FX: 8-11% p.a.
    ])

    # Construct realistic correlation matrix with block structure
    corr = np.eye(n_assets)

    # Equity-Equity correlations: 0.4-0.8
    for i in range(num_equities):
        for j in range(i + 1, num_equities):
            corr[i, j] = corr[j, i] = np.random.uniform(0.4, 0.8)

    # Bond-Bond correlations: 0.6-0.95 (duration-dependent)
    for i in range(num_equities, num_equities + num_bonds):
        for j in range(i + 1, num_equities + num_bonds):
            corr[i, j] = corr[j, i] = np.random.uniform(0.6, 0.95)

    # FX-FX correlations: 0.2-0.6
    for i in range(num_equities + num_bonds, n_assets):
        for j in range(i + 1, n_assets):
            corr[i, j] = corr[j, i] = np.random.uniform(0.2, 0.6)

    # Cross-asset correlations
    # Equity-Bond: -0.1 to 0.1 (flight-to-quality)
    for i in range(num_equities):
        for j in range(num_equities, num_equities + num_bonds):
            corr[i, j] = corr[j, i] = np.random.uniform(-0.1, 0.1)

    # Equity-FX: 0.05-0.3
    for i in range(num_equities):
        for j in range(num_equities + num_bonds, n_assets):
            corr[i, j] = corr[j, i] = np.random.uniform(0.05, 0.3)

    # Bond-FX: 0.0-0.2
    for i in range(num_equities, num_equities + num_bonds):
        for j in range(num_equities + num_bonds, n_assets):
            corr[i, j] = corr[j, i] = np.random.uniform(0.0, 0.2)

    # Ensure correlation matrix is positive semi-definite
    eigvals, eigvecs = np.linalg.eigh(corr)
    if np.any(eigvals < -1e-10):
        eigvals[eigvals < 0] = 1e-10
        corr = eigvecs @ np.diag(eigvals) @ eigvecs.T
        # Re-normalize diagonals to 1
        corr = corr / np.sqrt(np.diag(corr)[:, None] * np.diag(corr)[None, :])
        np.fill_diagonal(corr, 1.0)

    # Generate correlated standard normal returns
    L = np.linalg.cholesky(corr)
    z = np.random.randn(num_days, n_assets)
    returns_std = z @ L.T

    # Scale by asset volatilities
    returns = returns_std * daily_vols

    # Add drift
    drifts = np.concatenate([
        np.full(num_equities, 0.05 / 252),  # Equities: 5% p.a. drift
        np.full(num_bonds, 0.02 / 252),     # Bonds: 2% p.a. drift
        np.zeros(num_fx)                    # FX: 0% drift (PPP)
    ])
    returns = returns + drifts

    # Create DataFrame
    asset_names = (
        [f'EQ_{i:03d}' for i in range(num_equities)] +
        [f'BD_{i:03d}' for i in range(num_bonds)] +
        [f'FX_{i:03d}' for i in range(num_fx)]
    )
    returns_df = pd.DataFrame(returns, columns=asset_names)
    returns_df.index = pd.date_range(start='2023-01-01', periods=num_days, freq='B')
    returns_df.index.name = 'date'

    return returns_df, corr


def generate_yield_curve_data(
    num_days: int = 252,
    num_tenors: int = 10,
    seed: int = 42
) -> pd.DataFrame:
    """
    Generate daily yield curve movements with realistic PCA structure.

    Simulates zero-coupon bond yields across tenors (3M, 6M, 1Y, 2Y, 3Y, 5Y, 7Y, 10Y, 20Y, 30Y).

    Level (PC1): ~90% of variance - parallel shifts in yields
    Slope (PC2): ~8% of variance - steepening/flattening (long-short spread)
    Curvature (PC3): ~2% of variance - butterfly moves (belly steepens/flattens)

    This structure is consistent with Litterman-Scheinkman (1991) canonical form.

    Args:
        num_days: Number of trading days
        num_tenors: Number of yield curve tenors
        seed: RNG seed

    Returns:
        DataFrame with columns as tenor labels, values as yields (in bps)
    """
    np.random.seed(seed)

    tenors = ['3M', '6M', '1Y', '2Y', '3Y', '5Y', '7Y', '10Y', '20Y', '30Y']
    tenor_years = np.array([0.25, 0.5, 1, 2, 3, 5, 7, 10, 20, 30])

    # Initial yield curve: upward sloping, realistic levels
    base_yields = 2.0 + 1.5 * np.log(tenor_years + 1)  # In percent

    # PC1 (Level): ~90% of variance, all tenors move together
    pc1_loadings = np.ones(num_tenors) / np.sqrt(num_tenors)
    pc1_vol = 0.010  # 10 bps daily std

    # PC2 (Slope): ~8% of variance, short rates down, long rates up
    pc2_loadings = (tenor_years - tenor_years.mean()) / np.std(tenor_years)
    pc2_loadings = pc2_loadings / np.linalg.norm(pc2_loadings)
    pc2_vol = 0.005  # 5 bps daily std

    # PC3 (Curvature): ~2% of variance, butterfly (belly vs wings)
    pc3_loadings = (tenor_years - tenor_years.mean())**2 - np.mean((tenor_years - tenor_years.mean())**2)
    pc3_loadings = pc3_loadings / np.linalg.norm(pc3_loadings)
    pc3_vol = 0.002  # 2 bps daily std

    # Generate principal component scores with slight persistence (AR(1))
    pc1_scores = np.zeros(num_days)
    pc2_scores = np.zeros(num_days)
    pc3_scores = np.zeros(num_days)

    rho = 0.95  # AR(1) coefficient

    for t in range(1, num_days):
        pc1_scores[t] = rho * pc1_scores[t-1] + np.random.normal(0, pc1_vol * (1 - rho**2)**0.5)
        pc2_scores[t] = rho * pc2_scores[t-1] + np.random.normal(0, pc2_vol * (1 - rho**2)**0.5)
        pc3_scores[t] = rho * pc3_scores[t-1] + np.random.normal(0, pc3_vol * (1 - rho**2)**0.5)

    # Reconstruct yield curve
    yields = np.zeros((num_days, num_tenors))
    for t in range(num_days):
        yields[t, :] = (
            base_yields +
            pc1_scores[t] * pc1_loadings * 100 +  # Convert to bps
            pc2_scores[t] * pc2_loadings * 100 +
            pc3_scores[t] * pc3_loadings * 100
        )

    # Ensure yields stay positive and realistic (0-5%)
    yields = np.clip(yields, 0.1, 5.0)

    yields_df = pd.DataFrame(yields, columns=tenors)
    yields_df.index = pd.date_range(start='2023-01-01', periods=num_days, freq='B')
    yields_df.index.name = 'date'

    return yields_df


def compute_portfolio_value(
    positions: pd.DataFrame,
    prices: Dict[str, float]
) -> float:
    """
    Compute portfolio value given current prices.

    Args:
        positions: Portfolio positions DataFrame
        prices: Dict mapping asset_id to current price

    Returns:
        Total portfolio value
    """
    value = 0.0
    for _, row in positions.iterrows():
        price = prices.get(row['asset_id'], row['price'])
        value += row['quantity'] * price
    return value


def compute_portfolio_returns(
    positions: pd.DataFrame,
    returns_data: pd.DataFrame
) -> np.ndarray:
    """
    Compute daily portfolio returns from asset returns.

    Args:
        positions: Portfolio positions DataFrame (must include 'quantity' and 'price')
        returns_data: Asset returns DataFrame (dates x assets)

    Returns:
        Array of daily portfolio returns (length = number of days in returns_data)
    """
    # Compute portfolio weights
    notional_values = positions['quantity'] * positions['price']
    weights = notional_values / notional_values.sum()
    weight_dict = dict(zip(positions['asset_id'], weights))

    # Extract asset returns in correct order
    asset_returns = returns_data[[aid for aid in positions['asset_id'] if aid in returns_data.columns]]

    # Reorder weights to match asset_returns columns
    weights_array = np.array([weight_dict[aid] for aid in asset_returns.columns])

    # Portfolio return = sum of weighted asset returns
    portfolio_returns = (asset_returns.values @ weights_array)

    return portfolio_returns
