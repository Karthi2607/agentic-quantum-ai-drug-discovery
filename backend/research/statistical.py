"""
Statistical Significance Testing for IEEE-quality benchmarking.

Tests implemented:
  - Paired Wilcoxon signed-rank (non-parametric, binding energy distributions)
  - Bootstrap confidence intervals (any metric, 10,000 resamples)
  - Cohen's d effect size
  - Bonferroni correction for multiple comparisons
  - Permutation test (model-free significance)

Usage (typical IEEE workflow):
    from research.statistical import StatisticalAnalyzer

    analyzer = StatisticalAnalyzer()

    # Compare two conditions from ablation study
    full_scores    = [-9.2, -8.7, -10.1, -9.5, -8.9]
    no_quantum     = [-7.8, -7.2,  -8.4, -7.9, -7.5]

    result = analyzer.compare(full_scores, no_quantum, label_a="Full", label_b="No Quantum")
    print(result.summary())
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
from loguru import logger


# ── Data classes ──────────────────────────────────────────────────────────────

@dataclass
class BootstrapCI:
    """Bootstrap confidence interval result."""
    statistic:     str           # e.g. "mean"
    observed:      float         # actual observed value
    ci_lower:      float
    ci_upper:      float
    confidence:    float         # e.g. 0.95
    n_resamples:   int

    def __str__(self) -> str:
        return (
            f"{self.statistic}={self.observed:.3f} "
            f"[{self.confidence*100:.0f}% CI: {self.ci_lower:.3f}, {self.ci_upper:.3f}]"
        )


@dataclass
class ComparisonResult:
    """Full statistical comparison between two conditions."""
    label_a:            str
    label_b:            str
    n_a:                int
    n_b:                int
    mean_a:             float
    mean_b:             float
    std_a:              float
    std_b:              float

    # Wilcoxon signed-rank test
    wilcoxon_statistic: Optional[float] = None
    wilcoxon_p:         Optional[float] = None

    # Mann-Whitney U test (unpaired)
    mannwhitney_u:      Optional[float] = None
    mannwhitney_p:      Optional[float] = None

    # Effect size
    cohens_d:           Optional[float] = None
    effect_magnitude:   Optional[str]   = None  # "small", "medium", "large"

    # Bootstrap CI on mean difference
    mean_diff:          Optional[float] = None
    diff_ci_95:         Optional[tuple[float, float]] = None
    diff_ci_80:         Optional[tuple[float, float]] = None

    # Significance
    is_significant_05:  Optional[bool]  = None
    is_significant_01:  Optional[bool]  = None
    interpretation:     Optional[str]   = None

    def summary(self) -> str:
        lines = [
            f"{'='*60}",
            f"  {self.label_a}  vs  {self.label_b}",
            f"{'='*60}",
            f"  {self.label_a}: mean={self.mean_a:.3f} ± {self.std_a:.3f}  (n={self.n_a})",
            f"  {self.label_b}: mean={self.mean_b:.3f} ± {self.std_b:.3f}  (n={self.n_b})",
        ]
        if self.wilcoxon_p is not None:
            sig = "***" if self.wilcoxon_p < 0.001 else ("**" if self.wilcoxon_p < 0.01 else ("*" if self.wilcoxon_p < 0.05 else "ns"))
            lines.append(f"  Wilcoxon p={self.wilcoxon_p:.4f} {sig}")
        if self.cohens_d is not None:
            lines.append(f"  Cohen's d={self.cohens_d:.3f} ({self.effect_magnitude})")
        if self.diff_ci_95:
            lines.append(f"  Mean diff={self.mean_diff:.3f} [95% CI: {self.diff_ci_95[0]:.3f}, {self.diff_ci_95[1]:.3f}]")
        if self.interpretation:
            lines.append(f"  → {self.interpretation}")
        lines.append("="*60)
        return "\n".join(lines)


@dataclass
class BenchmarkReport:
    """Full benchmark report across multiple baselines."""
    method_name:     str
    baseline_names:  list[str]
    comparisons:     list[ComparisonResult]
    bonferroni_alpha: float    # corrected significance threshold
    any_significant: bool
    best_baseline:   Optional[str] = None

    def to_dict(self) -> dict:
        return {
            "method":             self.method_name,
            "baselines":          self.baseline_names,
            "bonferroni_alpha":   self.bonferroni_alpha,
            "any_significant":    self.any_significant,
            "best_baseline":      self.best_baseline,
            "comparisons": [
                {
                    "baseline":           c.label_b,
                    "mean_method":        c.mean_a,
                    "mean_baseline":      c.mean_b,
                    "p_value":            c.wilcoxon_p,
                    "significant":        c.is_significant_05,
                    "cohens_d":           c.cohens_d,
                    "effect_magnitude":   c.effect_magnitude,
                    "diff_ci_95":         c.diff_ci_95,
                }
                for c in self.comparisons
            ],
        }


# ── Core analyzer ─────────────────────────────────────────────────────────────

class StatisticalAnalyzer:
    """
    Runs statistical tests for IEEE-standard benchmarking.

    Designed for binding energy / ADMET score comparisons where
    distributions are typically non-Gaussian → non-parametric tests preferred.
    """

    def __init__(self, n_bootstrap: int = 10_000, seed: int = 42):
        self.n_bootstrap = n_bootstrap
        self.rng = np.random.default_rng(seed)

    # ── Confidence intervals ──────────────────────────────────────────────────

    def bootstrap_ci(
        self,
        data:       list[float],
        statistic:  str   = "mean",
        confidence: float = 0.95,
    ) -> BootstrapCI:
        """
        Compute bootstrap confidence interval for a statistic.

        Args:
            data:       Observed values
            statistic:  "mean", "median", or "std"
            confidence: e.g. 0.95 for 95% CI

        Returns:
            BootstrapCI with lower/upper bounds
        """
        arr = np.array(data, dtype=float)
        stat_fn = {"mean": np.mean, "median": np.median, "std": np.std}.get(statistic, np.mean)
        observed = float(stat_fn(arr))

        # Bootstrap resampling
        boot_stats = np.array([
            stat_fn(self.rng.choice(arr, size=len(arr), replace=True))
            for _ in range(self.n_bootstrap)
        ])

        alpha     = 1 - confidence
        ci_lower  = float(np.percentile(boot_stats, alpha / 2 * 100))
        ci_upper  = float(np.percentile(boot_stats, (1 - alpha / 2) * 100))

        return BootstrapCI(
            statistic=statistic,
            observed=round(observed, 4),
            ci_lower=round(ci_lower, 4),
            ci_upper=round(ci_upper, 4),
            confidence=confidence,
            n_resamples=self.n_bootstrap,
        )

    # ── Significance tests ────────────────────────────────────────────────────

    def wilcoxon_test(self, a: list[float], b: list[float]) -> tuple[float, float]:
        """
        Paired Wilcoxon signed-rank test (requires equal-length arrays).
        Appropriate for ablation studies where same seeds are used.

        Returns:
            (statistic, p_value)
        """
        try:
            from scipy.stats import wilcoxon
            stat, p = wilcoxon(a, b, zero_method="wilcox", correction=True)
            return float(stat), float(p)
        except ImportError:
            logger.warning("scipy not available — using approximate p-value")
            return self._approx_wilcoxon(a, b)

    def mannwhitney_test(self, a: list[float], b: list[float]) -> tuple[float, float]:
        """Mann-Whitney U test for unpaired samples."""
        try:
            from scipy.stats import mannwhitneyu
            stat, p = mannwhitneyu(a, b, alternative="two-sided")
            return float(stat), float(p)
        except ImportError:
            return 0.0, 1.0

    def permutation_test(
        self, a: list[float], b: list[float], n_permutations: int = 10_000
    ) -> float:
        """
        Permutation test for mean difference — no distributional assumptions.

        Returns:
            p-value (two-tailed)
        """
        combined = np.array(a + b)
        observed_diff = abs(np.mean(a) - np.mean(b))
        n_a = len(a)

        extreme = 0
        for _ in range(n_permutations):
            perm = self.rng.permutation(combined)
            diff = abs(np.mean(perm[:n_a]) - np.mean(perm[n_a:]))
            if diff >= observed_diff:
                extreme += 1

        return (extreme + 1) / (n_permutations + 1)  # +1 for continuity

    @staticmethod
    def _approx_wilcoxon(a: list[float], b: list[float]) -> tuple[float, float]:
        """Approximate Wilcoxon without scipy (fallback)."""
        diffs = [x - y for x, y in zip(a, b) if x != y]
        if not diffs:
            return 0.0, 1.0
        w_plus = sum(abs(d) for d in diffs if d > 0)
        n = len(diffs)
        # Normal approximation
        mu = n * (n + 1) / 4
        sigma = math.sqrt(n * (n + 1) * (2 * n + 1) / 24)
        z = (w_plus - mu) / sigma
        p = 2 * (1 - _norm_cdf(abs(z)))
        return w_plus, p

    # ── Effect size ───────────────────────────────────────────────────────────

    @staticmethod
    def cohens_d(a: list[float], b: list[float]) -> tuple[float, str]:
        """
        Cohen's d effect size.

        Returns:
            (d, magnitude) where magnitude is "small", "medium", or "large"
        """
        mean_diff = abs(np.mean(a) - np.mean(b))
        pooled_std = math.sqrt(
            (np.std(a, ddof=1) ** 2 + np.std(b, ddof=1) ** 2) / 2
        )
        d = mean_diff / (pooled_std + 1e-10)
        magnitude = "small" if d < 0.5 else ("medium" if d < 0.8 else "large")
        return round(d, 3), magnitude

    # ── Bonferroni correction ─────────────────────────────────────────────────

    @staticmethod
    def bonferroni_correct(alpha: float, n_comparisons: int) -> float:
        """Return Bonferroni-corrected significance threshold."""
        return alpha / n_comparisons

    # ── Full comparison ───────────────────────────────────────────────────────

    def compare(
        self,
        a:       list[float],
        b:       list[float],
        label_a: str = "Method A",
        label_b: str = "Method B",
        paired:  bool = True,
    ) -> ComparisonResult:
        """
        Full statistical comparison between two score distributions.

        Args:
            a:      Scores for condition A (e.g. full pipeline)
            b:      Scores for condition B (e.g. ablated)
            label_a: Name for condition A
            label_b: Name for condition B
            paired:  True if same seeds used (use Wilcoxon), False → Mann-Whitney

        Returns:
            ComparisonResult with all test outcomes
        """
        a_arr = np.array(a, dtype=float)
        b_arr = np.array(b, dtype=float)

        result = ComparisonResult(
            label_a=label_a, label_b=label_b,
            n_a=len(a), n_b=len(b),
            mean_a=round(float(np.mean(a_arr)), 4),
            mean_b=round(float(np.mean(b_arr)), 4),
            std_a=round(float(np.std(a_arr, ddof=1)), 4),
            std_b=round(float(np.std(b_arr, ddof=1)), 4),
        )

        # Significance test
        if paired and len(a) == len(b):
            stat, p = self.wilcoxon_test(a, b)
            result.wilcoxon_statistic = stat
            result.wilcoxon_p = round(p, 5)
        else:
            u, p = self.mannwhitney_test(a, b)
            result.mannwhitney_u = u
            result.mannwhitney_p = round(p, 5)
            result.wilcoxon_p    = round(p, 5)

        result.is_significant_05 = result.wilcoxon_p < 0.05
        result.is_significant_01 = result.wilcoxon_p < 0.01

        # Effect size
        d, mag = self.cohens_d(a, b)
        result.cohens_d         = d
        result.effect_magnitude = mag

        # Bootstrap CI on mean difference
        diffs = [(ai - bi) for ai, bi in zip(a, b)] if paired else [x - y for x in a for y in b]
        ci_95 = self.bootstrap_ci(diffs, "mean", 0.95)
        ci_80 = self.bootstrap_ci(diffs, "mean", 0.80)
        result.mean_diff  = round(float(np.mean(diffs)), 4)
        result.diff_ci_95 = (ci_95.ci_lower, ci_95.ci_upper)
        result.diff_ci_80 = (ci_80.ci_lower, ci_80.ci_upper)

        # Human-readable interpretation
        sig_str = "statistically significant" if result.is_significant_05 else "not significant"
        result.interpretation = (
            f"{label_a} {'outperforms' if result.mean_a < result.mean_b else 'underperforms'} "
            f"{label_b} ({sig_str}, p={result.wilcoxon_p:.4f}, d={d:.2f} [{mag}])"
        )

        return result

    # ── Multi-baseline benchmark ──────────────────────────────────────────────

    def benchmark(
        self,
        method_scores:    list[float],
        baseline_scores:  dict[str, list[float]],
        method_name:      str = "Our Method",
        alpha:            float = 0.05,
    ) -> BenchmarkReport:
        """
        Compare our method against multiple baselines with Bonferroni correction.

        Args:
            method_scores:   Scores from our full pipeline
            baseline_scores: Dict of baseline_name → scores
            method_name:     Label for our method
            alpha:           Overall significance level (Bonferroni corrected)

        Returns:
            BenchmarkReport for IEEE tables
        """
        n_comparisons = len(baseline_scores)
        corrected_alpha = self.bonferroni_correct(alpha, max(n_comparisons, 1))

        comparisons = []
        for baseline_name, baseline in baseline_scores.items():
            comp = self.compare(
                method_scores, baseline,
                label_a=method_name, label_b=baseline_name,
                paired=len(method_scores) == len(baseline),
            )
            comparisons.append(comp)

        # Find best baseline (lowest/best mean)
        best_baseline = min(
            baseline_scores.keys(),
            key=lambda k: np.mean(baseline_scores[k]),
            default=None,
        )

        return BenchmarkReport(
            method_name=method_name,
            baseline_names=list(baseline_scores.keys()),
            comparisons=comparisons,
            bonferroni_alpha=corrected_alpha,
            any_significant=any(
                c.wilcoxon_p < corrected_alpha for c in comparisons if c.wilcoxon_p
            ),
            best_baseline=best_baseline,
        )


# ── Utility ───────────────────────────────────────────────────────────────────

def _norm_cdf(z: float) -> float:
    """Approximation of the standard normal CDF (for scipy-free fallback)."""
    return 0.5 * (1 + math.erf(z / math.sqrt(2)))
