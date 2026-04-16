"""
Scenario Analysis and Stress Testing Framework

Historical scenarios are applied to the portfolio to assess tail risk and model adequacy.
Used for:
- Regulatory capital requirements (Basel III, Dodd-Frank)
- Board risk reporting (VaR + stress to show tail scenarios)
- Strategy validation (backtest against known stress periods)
- Liquidity planning (understand portfolio impact under severe moves)

Standard scenarios:
1. COVID Crash (Mar 2020): Equities -35%, Credit spread +300bps, VIX spike
2. Rate Shock (2022): Yields +250bps, high duration loss
3. FX Crisis (2015): EM currencies -15-20%, risk-off spillovers
4. Combined: Multiple simultaneous shocks testing correlation breakdown
"""

import numpy as np
import pandas as pd
from typing import Dict, Tuple
from dataclasses import dataclass


@dataclass
class ScenarioResult:
    """Result of a single scenario application."""
    scenario_name: str
    portfolio_pnl: float
    portfolio_return: float
    asset_pnls: Dict[str, float]
    description: str


class ScenarioAnalyzer:
    """
    Apply historical stress scenarios to portfolio and compute impact.
    """

    def __init__(self):
        """Initialize scenario definitions."""
        self.scenarios = self._define_scenarios()

    @staticmethod
    def _define_scenarios() -> Dict[str, Dict]:
        """
        Define historical stress scenarios.

        Each scenario specifies:
        - asset_type_shocks: shocks by asset class (pct return shock)
        - description: what triggered this scenario
        - severity: relative severity (1-10)
        """
        return {
            'COVID_Crash': {
                'shocks': {
                    'Equity': -0.35,          # -35% (worst hit Mar 2020)
                    'Bond': 0.02,             # Flight-to-quality
                    'FX': -0.08               # Risk-off currency weakness
                },
                'description': 'COVID-19 pandemic shock (March 2020)',
                'severity': 8,
                'rationale': 'Equities crashed, bonds rallied, broad currency weakness'
            },
            'Rate_Shock_Up': {
                'shocks': {
                    'Equity': -0.12,          # Duration/growth sensitivity
                    'Bond': -0.15,            # Direct yield shock impact
                    'FX': 0.05                # High-yield currencies strengthen
                },
                'description': 'Rapid rate increase (+250 bps yield move)',
                'severity': 7,
                'rationale': 'Simulates 2022 Fed tightening cycle'
            },
            'FX_Crisis': {
                'shocks': {
                    'Equity': -0.18,          # EM exposure weakness
                    'Bond': -0.08,            # Credit spread widening
                    'FX': -0.15               # EM currencies depreciate sharply
                },
                'description': 'FX/EM currency crisis',
                'severity': 7,
                'rationale': 'Simulates 2015 EM devaluation shock'
            },
            'Equity_Crash_20pct': {
                'shocks': {
                    'Equity': -0.20,          # -20% (1-day moves: Oct 1987, Feb 2018)
                    'Bond': 0.03,             # Mild flight-to-quality
                    'FX': 0.01                # Stable currencies strengthen
                },
                'description': 'Sharp equity market decline (-20%)',
                'severity': 6,
                'rationale': 'Tail equity event; historical precedent in Oct 1987, Feb 2018'
            },
            'Perfect_Storm': {
                'shocks': {
                    'Equity': -0.25,          # Equities tank
                    'Bond': -0.08,            # Credit spreads widen despite safe-haven
                    'FX': -0.12               # Broad risk-off
                },
                'description': 'Combined crisis: equity crash + rate shock + FX weakness',
                'severity': 10,
                'rationale': 'Correlation breakdown in risk-off; seen in 2008 financial crisis'
            }
        }

    def apply_scenario(
        self,
        positions: pd.DataFrame,
        scenario_name: str
    ) -> ScenarioResult:
        """
        Apply scenario shocks to portfolio.

        Args:
            positions: Portfolio positions DataFrame (must include 'asset_type' and 'notional')
            scenario_name: Name of scenario to apply

        Returns:
            ScenarioResult with impact analysis
        """
        if scenario_name not in self.scenarios:
            raise ValueError(f"Unknown scenario: {scenario_name}")

        scenario = self.scenarios[scenario_name]
        shocks = scenario['shocks']

        # Compute P&L by asset type
        asset_pnls = {}
        total_pnl = 0.0

        for asset_type in ['Equity', 'Bond', 'FX']:
            type_positions = positions[positions['asset_type'] == asset_type]
            if len(type_positions) == 0:
                continue

            shock = shocks.get(asset_type, 0.0)
            type_notional = type_positions['notional'].sum()
            type_pnl = type_notional * shock
            asset_pnls[asset_type] = type_pnl
            total_pnl += type_pnl

        portfolio_notional = positions['notional'].sum()
        portfolio_return = total_pnl / portfolio_notional

        return ScenarioResult(
            scenario_name=scenario_name,
            portfolio_pnl=total_pnl,
            portfolio_return=portfolio_return,
            asset_pnls=asset_pnls,
            description=scenario['description']
        )

    def run_all_scenarios(self, positions: pd.DataFrame) -> pd.DataFrame:
        """
        Run all defined scenarios on portfolio.

        Returns:
            DataFrame with scenario results
        """
        results = []

        for scenario_name in self.scenarios.keys():
            result = self.apply_scenario(positions, scenario_name)
            scenario_meta = self.scenarios[scenario_name]

            results.append({
                'Scenario': scenario_name,
                'Description': result.description,
                'Portfolio_PnL': result.portfolio_pnl,
                'Portfolio_Return_%': result.portfolio_return * 100,
                'Equity_PnL': result.asset_pnls.get('Equity', 0),
                'Bond_PnL': result.asset_pnls.get('Bond', 0),
                'FX_PnL': result.asset_pnls.get('FX', 0),
                'Severity_1to10': scenario_meta['severity']
            })

        return pd.DataFrame(results).sort_values('Portfolio_Return_%')

    def get_scenario_description(self, scenario_name: str) -> str:
        """Get detailed description of scenario."""
        if scenario_name not in self.scenarios:
            return "Unknown scenario"

        s = self.scenarios[scenario_name]
        return f"{s['description']}\n  Rationale: {s['rationale']}"


def stress_test_portfolio(
    positions: pd.DataFrame,
    var_estimate: float = None
) -> Dict:
    """
    Run comprehensive stress test on portfolio.

    Compares scenario losses to VaR estimate to assess VaR adequacy.
    If VaR < multiple scenarios, either:
    - VaR model is underestimating tail risk (most likely)
    - Scenarios are artificially severe (less likely)

    Args:
        positions: Portfolio positions DataFrame
        var_estimate: 1-day 99% VaR (optional, for comparison)

    Returns:
        Dict with scenario results and analysis
    """
    analyzer = ScenarioAnalyzer()
    scenario_results = analyzer.run_all_scenarios(positions)

    # Analysis vs VaR
    analysis = {
        'scenario_results': scenario_results,
        'worst_case_scenario': scenario_results.iloc[0],
        'worst_loss': scenario_results['Portfolio_Return_%'].min(),
        'num_scenarios': len(scenario_results),
    }

    if var_estimate is not None:
        portfolio_notional = positions['notional'].sum()
        var_loss_pct = var_estimate / portfolio_notional
        n_scenarios_exceed_var = (scenario_results['Portfolio_Return_%'] < -var_loss_pct * 100).sum()
        analysis['var_estimate_pct'] = var_loss_pct * 100
        analysis['num_scenarios_exceed_var'] = n_scenarios_exceed_var
        analysis['var_adequate'] = n_scenarios_exceed_var <= 1  # At most 1 scenario should exceed

    return analysis


def monte_carlo_scenario_analysis(
    returns: np.ndarray,
    positions: pd.DataFrame,
    num_simulations: int = 10000,
    percentile: float = 0.01
) -> Dict:
    """
    Simulate tail scenarios via Monte Carlo to identify extreme P&Ls.

    Methodology:
    - Simulate correlated returns from historical distribution
    - Extract worst simulated paths (bottom 1-5 percentile)
    - Identify stylized patterns (e.g., "crisis cluster" with multiple simultaneous shocks)

    Args:
        returns: Historical asset returns (T x N)
        positions: Portfolio positions
        num_simulations: Number of Monte Carlo paths
        percentile: Percentile threshold for tail (e.g., 0.01 = bottom 1%)

    Returns:
        Dict with tail scenario characteristics
    """
    # Estimate correlation
    correlation = np.corrcoef(returns.T)

    # Cholesky decomposition
    try:
        L = np.linalg.cholesky(correlation)
    except np.linalg.LinAlgError:
        eigvals, eigvecs = np.linalg.eigh(correlation)
        eigvals[eigvals < 0] = 0
        L = eigvecs @ np.diag(np.sqrt(eigvals))

    # Simulate returns
    mu = returns.mean(axis=0)
    sigma = returns.std(axis=0)
    Z = np.random.randn(num_simulations, returns.shape[1])
    simulated_returns = Z @ L.T * sigma + mu

    # Map positions to returns
    asset_ids = positions['asset_id'].values
    asset_notionals = (positions['quantity'] * positions['price']).values

    # Compute portfolio P&Ls
    portfolio_pnls = simulated_returns @ asset_notionals

    # Extract tail
    threshold = np.percentile(portfolio_pnls, percentile * 100)
    tail_indices = np.where(portfolio_pnls < threshold)[0]

    # Characterize tail scenarios
    tail_returns = simulated_returns[tail_indices]
    tail_correlations = np.corrcoef(tail_returns.T)

    result = {
        'num_tail_scenarios': len(tail_indices),
        'tail_threshold_pnl': threshold,
        'worst_simulated_pnl': portfolio_pnls.min(),
        'tail_mean_pnl': portfolio_pnls[tail_indices].mean(),
        'tail_return_correlations': tail_correlations,  # Correlation in tail regime
        'tail_asset_returns': tail_returns,
        'insight': 'Tail correlations approaching 1 indicate regime shift in crisis'
    }

    return result
