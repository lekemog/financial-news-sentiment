"""Financial news sentiment: RSS headlines, finance-tuned scoring, and links to price moves."""
from .analysis import analyse
from .sentiment import FinBertScorer, LexiconScorer, get_scorer

__all__ = ["analyse", "get_scorer", "LexiconScorer", "FinBertScorer"]
