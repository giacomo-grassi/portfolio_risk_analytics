# Portfolio Risk Analytics Toolkit

**A rigorous, production-grade framework for multi-asset portfolio risk measurement, decomposition, and regulatory compliance.** Portfolio risk analytics sits at the intersection of quantitative finance and regulatory mandate: traders need precise tail risk estimates to avoid catastrophic losses, while regulators need consistent risk frameworks (Basel III, Dodd-Frank) to maintain systemic stability. This toolkit implements industry-standard methodologies used by tier-1 investment banks, hedge funds, and asset managers.

---

## Overview

### Why Portfolio Risk Analytics Matters

1. **Regulatory Capital**: Basel III mandates VaR-based capital charges on trading desks. Under-estimation leads to regulatory sanctions; over-estimation ties up expensive capital.
2. **Tail Risk Management**: Historical volatility is a poor risk gauge; tail quantiles (99% VaR, Expected Shortfall) capture rare but catastrophic scenarios.
3. **Trading Desk Accountability**: Factor decomposition isolates intentional risk bets from accidental exposure, essential for P&L accountability and strategy validation.
4. **Portfolio Rebalancing**: Stress testing across historical scenarios (COVID, 2022 rates, 2015 EM crisis) informs hedge ratios and position sizing.

### What This Toolkit Provides

- **Multi-Asset Portfolio Simulator**: Realistic 60/30/10 equity/bond/FX allocations with correlated returns
- **Three VaR Methodologies**: Historical Simulation (non-parametric), Parametric (normal assumption), Monte Carlo (simulation-based) for methodological comparison
- **Expected Shortfall (CVaR)**: More coherent tail risk measure than VaR; required under EU RegTech
- **Yield Curve PCA**: Decomposes yield curve moves into level/slope/curvature factors (consistent with Litterman-Scheinkman 1991 canonical form)
- **Scenario Analysis**: Historical stress tests (COVID crash, rate shock, FX crisis, combined) with portfolio impact quantification
- **Factor Risk Decomposition**: Attributes portfolio risk to explicit market drivers (equity beta, duration, spread, volatility)

---

## VaR Methodology: Three Approaches Compared

### 1. Historical Simulation VaR

**Methodology**: Non-parametric quantile of historical P&L distribution.

```
VaR(95%) = 5th percentile of historical daily losses
CVaR(95%) = mean of losses beyond 5th percentile
```

**Pros:**
- Captures fat tails, negative skew, excess kurtosis without distributional assumptions
- Simple, intuitive interpretation
- Naturally incorporates regime shifts if historical data includes stress periods

**Cons:**
- Requires long history (typically 252-500 days); limited predictive power for rare events
- Sensitive to data window—adding/removing a crisis day shifts VaR
- No smoothing: estimates jump as new data enters window

**Regulatory Use**: Primary method in Basel III Pillar 1 (standard approach); Pillar 3 disclosures.

### 2. Parametric VaR (Variance-Covariance)

**Methodology**: Assumes multivariate normal returns; VaR derived from portfolio variance and inverse normal CDF.

```
VaR(α) = z_α * σ
CVaR(α) = σ * φ(z_α) / (1 - α)
```

where `z_α` is the α-quantile of standard normal (e.g., z₀.₉₉ = 2.326), `σ` is portfolio volatility, and `φ` is the standard normal PDF.

**Pros:**
- Computationally fast; scales to thousands of assets
- Closed-form solution; analytic Greeks for risk management
- Well-suited for normal/quasi-normal environments

**Cons:**
- **Severely underestimates tail risk** under non-normality:
  - Equity returns exhibit negative skew (-0.2 to -0.5 typical)
  - Excess kurtosis ~3-5 (vs. 0 for normal)
  - 99% VaR may underestimate realized extreme loss by 30-50% in tail regimes
- Not suitable for portfolios with embedded optionality

**Key Insight**: Parametric VaR is useful for daily risk reporting and initial margin, but stress tests must confirm adequacy. If observed tail losses exceed 99% VaR by >2 observations per year, the model is broken.

### 3. Monte Carlo VaR

**Methodology**: Stochastic simulation via Cholesky decomposition of correlation matrix.

```
1. Estimate correlation ρ and volatilities σ from historical data
2. Decompose ρ = L L' (Cholesky)
3. Simulate: r_t = μ + L * Z_t, where Z_t ~ N(0, I)
4. Compute portfolio P&L for each path
5. Extract empirical quantile from simulated distribution
```

**Pros:**
- Most flexible: handles non-linear instruments, option convexity, path-dependent payoffs
- Can incorporate non-normal return distributions (t-copulas, historical bootstrap)
- Naturally captures tail dependence and correlation breakdown in crisis regimes

**Cons:**
- Computationally expensive (10,000+ paths typical for 99% VaR precision)
- Simulation error requires analysis of confidence intervals around estimates
- Correlation estimates are noisy; tail correlations ≠ normal-regime correlations

**Monte Carlo vs. Historical vs. Parametric**:
- For normal-regime portfolios: all three converge
- For tail scenarios: Historical > Monte Carlo > Parametric (typical)
- Monte Carlo flexibility makes it preferred for complex strategies but requires careful validation

---

## Yield Curve PCA: Decomposing Fixed Income Risk

### The Litterman-Scheinkman Model

Empirically, 99% of yield curve variance is explained by three uncorrelated factors:

| Factor | Variance | Meaning | Loadings |
|--------|----------|---------|----------|
| **PC1: Level** | ~90% | Parallel shift (Fed policy, risk appetite) | All tenors equally sensitive |
| **PC2: Slope** | ~8% | Steepening/flattening (growth/recession) | Short rates down, long rates up |
| **PC3: Curvature** | ~2% | Butterfly (belly vs. wings) | Middle tenors move opposite to extremes |

### Implementation

```python
from src.yield_curve_pca import YieldCurvePCA

pca_model = YieldCurvePCA(n_components=3)
pca_model.fit(yields_df)  # yields_df: dates x tenors (3M to 30Y)

# Loadings show tenor sensitivity to each factor
loadings = pca_model.get_loadings()
#  PC1 (Level): [0.32, 0.32, 0.32, ...] (uniform)
#  PC2 (Slope): [-0.4, -0.3, -0.1, 0.2, 0.4, ...] (upward sloping)
#  PC3 (Curvature): [0.1, -0.2, -0.3, -0.2, 0.1, ...] (inverted U-shape)

# Project onto factors
pc_scores = pca_model.transform(yields_df)
# pc_scores['PC1_Level']: daily level factor (zero mean)
```

### Risk Decomposition Example

Bond portfolio duration = 6 years. A 100 bps level shock (PC1) produces:
```
ΔPV = -duration * ΔYield = -6 * 0.01 = -0.06 = -6% loss
```

A 50 bps flattening (PC2: short up 50, long down): loss depends on 2/10 duration, typically smaller.

### Key Findings

- First 3 PCs explain **97-98%** of historical yield curve variance (consistent with L-S)
- Level factor dominates; slope/curvature are second-order effects
- Factors are nearly orthogonal (empirical correlation ~0), enabling independent hedging
- PC1 (Level) has AR(1) correlation ~0.95 (persistent), useful for scenario construction

---

## Stress Testing: Historical Scenarios

Portfolio risk under normal conditions is insufficient; regulatory capital and risk limits must account for tail events. We apply five canonical scenarios:

| Scenario | Equity | Bond | FX | Context |
|----------|--------|------|----|---------| 
| **COVID Crash** | -35% | +2% | -8% | Mar 2020 pandemic shock; equities collapsed, bonds rallied |
| **Rate Shock Up** | -12% | -15% | +5% | 2022 Fed tightening; yields +250 bps; carry unwind |
| **FX Crisis** | -18% | -8% | -15% | 2015 EM devaluation; risk-off currency weakness |
| **Equity Crash -20%** | -20% | +3% | +1% | Oct 1987, Feb 2018 tail events; equity-specific |
| **Perfect Storm** | -25% | -8% | -12% | 2008 financial crisis; all asset classes under stress |

Each scenario produces a portfolio P&L. If scenarios produce losses exceeding 99% VaR, the model underestimates tail risk.

### Interpretation

- **Worst-case loss**: Helps size emergency liquidity and stress capital buffers
- **Diversification check**: If all asset classes move together in stress (1 correlation), diversification evaporates
- **Hedge validation**: Compare scenario loss to hedged portfolio; calculate hedge ratio

---

## Risk Decomposition: Factor Attribution

Portfolio risk is decomposed via factor regression:

```
r_portfolio = α + β_equity * r_equity + β_duration * r_duration + β_spread * r_spread + ε
```

**Beta Interpretation:**
- `β_equity > 0`: Portfolio is long equity risk; benefits from market rallies
- `β_duration > 0`: Portfolio benefits from yield declines; duration risk
- `β_spread > 0`: Portfolio is long credit; benefits from spread tightening
- Large residual `ε`: Idiosyncratic/stock-picking risk

**Risk Variance Decomposition:**
```
var(r_p) = β_eq² * var(r_eq) + β_dur² * var(r_dur) + ... + 2*cov terms + var(ε)
```

Identifies whether portfolio volatility is driven by intentional factor bets or accidents.

**Applications:**
- **Risk governance**: Board can approve specific factor views (equity/credit bullish)
- **Backtesting**: Compare forecast betas to realized factor performance
- **Derivatives hedging**: Knowing betas enables synthetic hedges (futures, swaps)

---

## Project Structure

```
portfolio-risk-analytics/
├── README.md                  # This file
├── requirements.txt           # Dependencies
├── .gitignore
├── src/
│   ├── __init__.py
│   ├── data_generator.py      # Multi-asset portfolio & market data simulator
│   ├── var_models.py          # Historical, Parametric, Monte Carlo VaR + CVaR
│   ├── yield_curve_pca.py     # PCA on yield curves; level/slope/curvature decomposition
│   ├── stress_testing.py      # Historical scenario analysis
│   └── risk_decomposition.py  # Factor attribution & beta estimation
├── notebooks/                 # Jupyter notebooks for analysis
├── data/                      # Simulated market data (CSV exports)
└── outputs/                   # Risk reports, plots, results
```

---

## How to Run

### Installation

```bash
# Clone repository
git clone https://github.com/yourusername/portfolio-risk-analytics.git
cd portfolio-risk-analytics

# Create virtual environment
python3 -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### Quick Start: Compute Portfolio VaR

```python
from src.data_generator import (
    generate_portfolio_positions,
    generate_return_data,
    compute_portfolio_returns
)
from src.var_models import (
    HistoricalSimulationVaR,
    ParametricVaR,
    MonteCarloVaR,
    compare_var_methods
)

# Generate portfolio and returns
positions = generate_portfolio_positions(num_equities=20, num_bonds=10, num_fx=4)
returns, corr = generate_return_data(num_days=252)
portfolio_returns = compute_portfolio_returns(positions, returns)

# Compute VaR via three methods
hs_var = HistoricalSimulationVaR(confidence_level=0.99)
result_hs = hs_var.compute(portfolio_returns, horizon_days=1)
print(f"1-day 99% VaR (Historical): {result_hs['var']:.4f}")
print(f"1-day 99% CVaR (Historical): {result_hs['cvar']:.4f}")

# Compare all three methods
comparison = compare_var_methods(
    returns,
    weights=None,
    correlation_matrix=corr,
    confidence_levels=[0.95, 0.99],
    horizons=[1, 10]
)
print(comparison)
```

### Yield Curve Analysis

```python
from src.data_generator import generate_yield_curve_data
from src.yield_curve_pca import analyze_yield_curve_pca, stress_yield_curve

# Generate yield curve
yields = generate_yield_curve_data(num_days=252, num_tenors=10)

# Run PCA
pca_results = analyze_yield_curve_pca(yields)
print(f"PC1 explains {pca_results['explained_variance']['PC1_explained_var_%']:.1f}% of variance")
print(f"PC1+PC2+PC3 explain {pca_results['explained_variance']['cumsum_var_%'][-1]:.1f}% of variance")

# Apply stress scenarios
stressed = stress_yield_curve(
    yields.iloc[-1:],
    scenarios={
        'Fed_Hike_200bps': {'PC1_Level': 200},
        'Recession': {'PC2_Slope': -100},
        'Butterfly': {'PC3_Curvature': 50}
    }
)
print(stressed)
```

### Stress Testing & Risk Decomposition

```python
from src.stress_testing import stress_test_portfolio, ScenarioAnalyzer
from src.risk_decomposition import portfolio_factor_exposure_analysis

# Stress test portfolio
stress_results = stress_test_portfolio(positions, var_estimate=0.02)
print(stress_results['scenario_results'])

# Factor decomposition
factor_analysis = portfolio_factor_exposure_analysis(positions, returns, yields)
print(factor_analysis['risk_decomposition'])
print(f"Sharpe Ratio: {factor_analysis['sharpe_ratio']:.3f}")
```

---

## Key Takeaways for Risk/Strats Roles

### VaR Model Insights

1. **Parametric VaR underestimates tail risk** by 30-50% due to normality assumption. A portfolio showing -3% daily loss under parametric 99% VaR (should occur 1/100 days) violates normality. Always compare to Historical/Monte Carlo.

2. **Historical VaR is optimal when data includes recent stress events** (2020 COVID, 2022 rates). If your historical window begins in 2021, you're missing valuable tail information; use Monte Carlo with longer-tail distributions.

3. **Monte Carlo VaR precision scales as 1/√N**. For 99% VaR, 10,000 paths gives ~±1% relative error; 100,000 paths needed for sub-0.5% precision. Check simulation error before reporting to risk committee.

4. **10-day VaR via sqrt(T) scaling assumes independence.** Under heavy-tailed returns, correlation increases in crisis, making sqrt(T) optimistic. Stress test the 10-day aggregation.

### Yield Curve PCA Insights

5. **First 3 PCs explain 97%+ of yield curve variance**, consistent with Litterman-Scheinkman (1991). This is universal across curves (US Treasury, swap, corporate). If your sample shows <95%, data quality is poor.

6. **PC1 (Level) is highly persistent** (AR(1) ≈ 0.95); PC2/PC3 are mean-reverting. For scenario construction, apply level shocks over multiple days; slope/curvature revert faster.

7. **Bond portfolio duration works best for level shocks**. For slope/curvature shocks, 2/10 spread duration is critical. Delta-hedge only against level; use key rate durations for slope exposure.

### Stress Testing Insights

8. **Equity-Bond correlation breaks down in crisis.** Pre-2020, correlation ≈ 0.1; during COVID it spiked to -0.4. Diversification benefits disappear when most needed. Always test correlation breakdown scenarios.

9. **VaR + stress testing is mandatory.** If 99% VaR is $1M but worst-case scenario loss is $5M, capital buffer must be $5M+. One is not enough.

10. **Credit spreads widen in equity stress.** The "Perfect Storm" scenario (equities + bonds both down) isn't rare—it's typical of 2008, March 2020, and March 2023 SVB shock. Plan for it.

### Factor Decomposition Insights

11. **Large residual risk signals poor model or stock-picking.** If portfolio R² < 0.6, you have >40% unexplained risk. Either model is missing key factors, or portfolio has significant idiosyncratic bets.

12. **Short volatility is an asymmetric bet.** Low realized vol benefits the trade, but tail events wipe years of premium. Monitor conditional betas: `β_vol_in_crisis` >> `β_vol_normal`.

13. **Factor betas are time-varying.** Equity beta = 0.5 in normal regimes but 1.5 during crashes. Use rolling regression (20-60 day windows) to track regime shifts.

---

## Regulatory Context

This toolkit implements methodologies from:

- **Basel III**: Standard approach for market risk capital (VaR-based); Advanced approach allows internal models
- **Dodd-Frank Act 231**: Proprietary trading ban (Volcker Rule) requires disaggregation of trading risk
- **EU MiFID II/IFD**: Firms must disclose VaR and stress testing to clients
- **SIFI/G-SIB Regulations**: Systemically important firms must conduct annual Comprehensive Capital Analysis and Review (CCAR) including stress testing under prescribed scenarios

---

## Limitations & Future Work

### Current Limitations

1. **Equity liquidity**: Portfolio assumes fire-sale prices in stress; illiquid positions may fetch worse. Add liquidity premiums.
2. **Correlation matrix**: Estimated from rolling windows; non-stationary. Leverage shrinkage estimators (Ledoit-Wolf) or DCC-GARCH for time-varying correlations.
3. **Defaults ignored**: Credit risk module not yet included. For corporate bond portfolios, add credit spread risk and default scenarios.
4. **Options not modeled**: Non-linear Greeks omitted. For derivatives portfolios, extend with Black-Scholes implied vol surface.

### Future Enhancements

- [ ] Credit risk: default probability, credit spreads, counterparty risk
- [ ] Liquidity risk: market impact, bid-ask widening in stress, funding liquidity
- [ ] Derivatives: option delta/gamma/vega, Black-Scholes Greeks, exotic payoffs
- [ ] Machine learning: neural network VaR, copula-based dependency modeling
- [ ] Real-time dashboard: live risk reporting with streaming market data

---

## References

1. Litterman, R., & Scheinkman, J. (1991). "Common Factors Affecting Bond Returns." *The Journal of Fixed Income*, 1(1), 54-61.
2. Jorion, P. (2007). *Value at Risk: The New Benchmark for Managing Financial Risk*. McGraw-Hill.
3. Dowd, K. (2007). *Measuring Market Risk*. John Wiley & Sons.
4. Basel Committee on Banking Supervision. (2019). *Minimum capital requirements for market risk*. BCBS 457.
5. Hull, J. C. (2015). *Risk Management and Financial Institutions*. John Wiley & Sons.

---

## Author

Built for Bocconi MSc Quantitative Finance students and junior quants on risk/strats desks.

**Contact**: [Portfolio Risk Analytics GitHub Issues](https://github.com/yourusername/portfolio-risk-analytics/issues)

---

## License

MIT License. Use freely in academic and commercial projects; attribution appreciated.
