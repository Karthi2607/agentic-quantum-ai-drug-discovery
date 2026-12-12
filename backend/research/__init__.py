"""Research enhancements — uncertainty, active learning, ablation, statistics."""
from research.uncertainty import MCDropoutEstimator, EnsembleUncertaintyEstimator, UncertaintyResult
from research.active_learning import ActiveLearner, ActiveLearningRound
from research.ablation import AblationStudyRunner, AblationCondition, AblationStudyReport
from research.statistical import StatisticalAnalyzer, ComparisonResult, BenchmarkReport

__all__ = [
    "MCDropoutEstimator", "EnsembleUncertaintyEstimator", "UncertaintyResult",
    "ActiveLearner", "ActiveLearningRound",
    "AblationStudyRunner", "AblationCondition", "AblationStudyReport",
    "StatisticalAnalyzer", "ComparisonResult", "BenchmarkReport",
]
