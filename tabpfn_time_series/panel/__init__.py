"""Panel featuriser: pooled (series, origin, lead) tables for TabPFN.

Public API (binding):

    from tabpfn_time_series.panel import (
        PanelSpec, PanelConfig, PanelFeaturizer, PanelForecaster,
    )

See ``core.py`` for the row layout and ``featurizer.py`` for the automatic plan.
"""

from tabpfn_time_series.panel.config import (
    PanelConfig,
    PanelPlan,
    PanelSpec,
    PanelTables,
)
from tabpfn_time_series.panel.core import build_columns, inverse_target
from tabpfn_time_series.panel.featurizer import PanelFeaturizer, season_from_freq

__all__ = [
    "PanelSpec",
    "PanelConfig",
    "PanelPlan",
    "PanelTables",
    "PanelFeaturizer",
    "PanelForecaster",
    "build_columns",
    "inverse_target",
    "season_from_freq",
]


def __getattr__(name):
    # Lazy: the forecaster imports tabpfn's regressor stack.
    if name == "PanelForecaster":
        from tabpfn_time_series.panel.forecaster import PanelForecaster

        return PanelForecaster
    raise AttributeError(name)
