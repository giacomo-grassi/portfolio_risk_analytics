"""
Yield Curve Principal Component Analysis

Decomposes daily yield curve moves into uncorrelated factors with clear financial meaning.

Canonical Litterman-Scheinkman (1991) decomposition:
  PC1 (Level):      ~90% variance - parallel shifts (Fed policy, risk appetite)
  PC2 (Slope):      ~8% variance  - steepening/flattening (growth expectations, term premium)
  PC3 (Curvature):  ~2% variance  - butterfly moves (supply-demand at specific maturities)

This structure is robust across yield curves (US Treasury, swap curves, corp curves)
and is the basis for fixed income risk reporting and duration management.

Applications:
- Risk decomposition: attribute portfolio yield risk to level/slope/curvature
- Hedging: construct curve-neutral strategies using factor loadings
- Scenario analysis: stress level/slope/curvature independently
- Model validation: PCA structure consistency indicates model quality
"""

import numpy as np
import pandas as pd
from typing import Tuple, Dict
from sklearn.decomposition import PCA


class YieldCurvePCA:
    """
    Principal Component Analysis of yield curve changes.
    """

    def __init__(self, n_components: int = 3):
        """
        Args:
            n_components: Number of principal components to extract (typically 3)
        """
        self.n_components = n_components
        self.pca = PCA(n_components=n_components)
        self.fitted = False
        self.component_names = ['Level', 'Slope', 'Curvature']

    def fit(self, yields: pd.DataFrame) -> Dict[str, float]:
        """
        Fit PCA to yield curve changes.

        Args:
            yields: DataFrame of yields (dates x tenors), values in percent

        Returns:
            Dict with explained variance by component
        """
        # Compute daily changes in yields (in basis points)
        yield_changes = yields.diff().dropna() * 100  # Convert to bps

        # Standardize: each tenor normalized by its historical std
        # Handle division by zero and NaNs
        yield_stds = yield_changes.std()
        yield_stds[yield_stds == 0] = 1.0  # Avoid division by zero
        yield_changes_std = yield_changes / yield_stds
        yield_changes_std = yield_changes_std.fillna(0)  # Handle any remaining NaNs

        # Fit PCA
        self.pca.fit(yield_changes_std)
        self.fitted = True

        # Store metadata
        self.tenor_labels = yields.columns.tolist()
        self.explained_var = self.pca.explained_variance_ratio_
        self.cumsum_var = np.cumsum(self.explained_var)

        return {
            'PC1_explained_var_%': self.explained_var[0] * 100,
            'PC2_explained_var_%': self.explained_var[1] * 100 if len(self.explained_var) > 1 else 0,
            'PC3_explained_var_%': self.explained_var[2] * 100 if len(self.explained_var) > 2 else 0,
            'cumsum_var_%': self.cumsum_var * 100
        }

    def transform(self, yields: pd.DataFrame) -> pd.DataFrame:
        """
        Project yield curves onto principal components.

        Args:
            yields: DataFrame of yields (dates x tenors)

        Returns:
            DataFrame of principal component scores (dates x n_components)
        """
        if not self.fitted:
            raise ValueError("Model not fitted. Call fit() first.")

        yield_changes = yields.diff().dropna() * 100
        yield_stds = yield_changes.std()
        yield_stds[yield_stds == 0] = 1.0
        yield_changes_std = yield_changes / yield_stds
        yield_changes_std = yield_changes_std.fillna(0)

        # Project onto PCs
        pc_scores = self.pca.transform(yield_changes_std)
        pc_df = pd.DataFrame(
            pc_scores,
            columns=[f'PC{i+1}_{name}' for i, name in enumerate(self.component_names[:self.n_components])],
            index=yield_changes.index
        )

        return pc_df

    def get_loadings(self) -> pd.DataFrame:
        """
        Get principal component loadings (tenor sensitivities).

        Each column is a PC, each row is a tenor.
        High positive/negative loading = tenor moves strongly with this factor.

        Returns:
            DataFrame of loadings (tenors x n_components)
        """
        if not self.fitted:
            raise ValueError("Model not fitted. Call fit() first.")

        loadings = pd.DataFrame(
            self.pca.components_.T,
            index=self.tenor_labels,
            columns=[f'PC{i+1}_{name}' for i, name in enumerate(self.component_names[:self.n_components])]
        )

        return loadings

    def reconstruct(self, yields: pd.DataFrame, use_components: int = None) -> pd.DataFrame:
        """
        Reconstruct yield curve using selected principal components.

        Useful for denoising or understanding which PCs drive the observed curve shape.

        Args:
            yields: Original yields DataFrame
            use_components: Number of components to use in reconstruction (default: all fitted)

        Returns:
            Reconstructed yield changes DataFrame
        """
        if not self.fitted:
            raise ValueError("Model not fitted. Call fit() first.")

        if use_components is None:
            use_components = self.n_components

        yield_changes = yields.diff().dropna() * 100
        yield_changes_std = yield_changes / yield_changes.std()

        # Project and reconstruct
        pc_scores = self.pca.transform(yield_changes_std)
        if use_components < self.n_components:
            pc_scores[:, use_components:] = 0

        reconstructed_std = pc_scores @ self.pca.components_
        reconstructed = reconstructed_std * yield_changes.std()

        reconstructed_df = pd.DataFrame(
            reconstructed,
            columns=self.tenor_labels,
            index=yield_changes.index
        )

        return reconstructed_df / 100  # Convert back to percent


def analyze_yield_curve_pca(yields: pd.DataFrame) -> Dict:
    """
    Complete PCA analysis of yield curve with interpretation.

    Args:
        yields: DataFrame of yields (dates x tenors)

    Returns:
        Dict with fit results, loadings, statistics, and key insights
    """
    pca_model = YieldCurvePCA(n_components=3)
    var_info = pca_model.fit(yields)
    loadings = pca_model.get_loadings()
    pc_scores = pca_model.transform(yields)

    # Compute statistics
    stats = {
        'num_observations': len(yields),
        'num_tenors': len(yields.columns),
        'date_range': f"{yields.index[0].date()} to {yields.index[-1].date()}"
    }

    # Interpret loadings
    insights = {
        'PC1_Level': {
            'description': 'Parallel shift (Fed policy, risk appetite)',
            'mean_loading': loadings.iloc[:, 0].mean(),
            'interpretation': 'All tenors move together; positive = yield increase'
        },
        'PC2_Slope': {
            'description': 'Steepening/flattening (growth/recession expectations)',
            'short_vs_long': loadings.iloc[0, 1] - loadings.iloc[-1, 1],  # Short tenor - long tenor
            'interpretation': 'Positive = flattening (short up more), Negative = steepening'
        },
        'PC3_Curvature': {
            'description': 'Butterfly (belly steepens/flattens)',
            'mid_vs_wings': loadings.iloc[len(loadings)//2, 2] - loadings.iloc[0, 2],
            'interpretation': 'Positive = belly steepens, Negative = belly flattens'
        }
    }

    return {
        'explained_variance': var_info,
        'loadings': loadings,
        'pc_scores': pc_scores,
        'statistics': stats,
        'insights': insights,
        'pca_model': pca_model
    }


def stress_yield_curve(
    base_yields: pd.DataFrame,
    scenarios: Dict[str, Dict[str, float]] = None
) -> pd.DataFrame:
    """
    Apply yield curve stress scenarios using PCA factors.

    Example scenarios:
    - Level: +200 bps (Fed hiking cycle)
    - Slope: Flatten by 100 bps (recession signal)
    - Curvature: Butterfly +50 bps (supply/demand shift)

    Args:
        base_yields: Base yield curve (1 x n_tenors)
        scenarios: Dict mapping scenario name to {factor: shock_value}
                  e.g., {'Fed_Hike_200bps': {'Level': 200}, 'Recession': {'Slope': -100}}

    Returns:
        DataFrame with stressed yield curves
    """
    # Fit PCA on a longer history (use base_yields to infer tenors)
    # For demo: use synthetic historical data
    np.random.seed(42)
    n_days = 252
    n_tenors = len(base_yields.columns)

    synthetic_history = pd.DataFrame(
        np.random.randn(n_days, n_tenors).cumsum(axis=0) * 0.02 +
        base_yields.values[0],
        columns=base_yields.columns
    )

    pca_model = YieldCurvePCA(n_components=3)
    pca_model.fit(synthetic_history)
    loadings = pca_model.get_loadings()

    # Default scenarios if not provided
    if scenarios is None:
        scenarios = {
            'Base': {},
            'Fed_Hike_200bps': {'PC1_Level': 200},
            'Recession': {'PC2_Slope': -100},
            'Butterfly': {'PC3_Curvature': 50}
        }

    stressed_curves = {}
    stressed_curves['Base'] = base_yields.values[0]

    for scenario_name, factors in scenarios.items():
        if scenario_name == 'Base':
            continue

        # Start with base
        stressed_curve = base_yields.values[0].copy()

        # Apply each factor shock
        pc1_shock = factors.get('PC1_Level', 0) / 100  # Convert bps to pct
        pc2_shock = factors.get('PC2_Slope', 0) / 100
        pc3_shock = factors.get('PC3_Curvature', 0) / 100

        stressed_curve += (
            pc1_shock * loadings.iloc[:, 0].values +
            pc2_shock * loadings.iloc[:, 1].values +
            pc3_shock * loadings.iloc[:, 2].values
        )

        stressed_curves[scenario_name] = stressed_curve

    result_df = pd.DataFrame(
        stressed_curves,
        index=base_yields.columns
    ).T

    return result_df
