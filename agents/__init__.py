"""Агенты MAS: контракты, данные, детекторы, selector и реестр.

Тяжёлые torch-модули (`LSTMAgent`, `GroupedRunner`) импортируются лениво,
чтобы selector и контракты можно было использовать без загрузки torch.
"""

from agents.aggregator import (
    AggregationResult,
    Aggregator,
    DiscardedAgent,
    MaxAggregator,
    MeanAggregator,
    make_aggregator,
)
from agents.base import BaseAgent
from agents.budget import BudgetMatcher, BudgetPlan, parameter_count_lstm_autoencoder
from agents.contracts import AgentRequest, AgentResponse, AgentStatus
from agents.data import DatasetSplit, split_series
from agents.registry import AgentRegistry
from agents.selector import ChannelSelector, Grouping

__all__ = [
    "AgentRegistry",
    "AgentRequest",
    "AgentResponse",
    "AgentStatus",
    "AggregationResult",
    "Aggregator",
    "BaseAgent",
    "BudgetMatcher",
    "BudgetPlan",
    "ChannelSelector",
    "DatasetSplit",
    "DiscardedAgent",
    "GroupedRunner",
    "Grouping",
    "LSTMAgent",
    "MaxAggregator",
    "MeanAggregator",
    "make_aggregator",
    "parameter_count_lstm_autoencoder",
    "split_series",
]


def __getattr__(name: str):
    if name == "LSTMAgent":
        from agents.lstm_agent import LSTMAgent

        globals()[name] = LSTMAgent
        return LSTMAgent
    if name == "GroupedRunner":
        from agents.grouped_runner import GroupedRunner

        globals()[name] = GroupedRunner
        return GroupedRunner
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
