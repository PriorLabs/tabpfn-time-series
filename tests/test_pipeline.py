import os
import sys

import numpy as np
import pandas as pd
import pytest

import tabpfn_client
import fev
import datasets

from tabpfn_time_series import (
    TabPFNMode,
    TabPFNTSPipeline,
    TimeSeriesDataFrame,
)
from tabpfn_time_series.data_preparation import generate_test_X


def create_context_tsdf():
    """Create a simple context TimeSeriesDataFrame for testing."""
    dates = pd.date_range(start="2023-01-01", periods=10, freq="D")
    item_ids = [0, 1]

    data = []
    for item in item_ids:
        for date in dates:
            data.append(
                {
                    "item_id": item,
                    "timestamp": date,
                    "target": np.random.rand(),
                }
            )

    return TimeSeriesDataFrame(
        pd.DataFrame(data),
        id_column="item_id",
        timestamp_column="timestamp",
    )


def create_context_df():
    """Create a simple context DataFrame for testing predict_df."""
    dates = pd.date_range(start="2023-01-01", periods=10, freq="D")
    return pd.DataFrame(
        {
            "item_id": [0] * 10 + [1] * 10,
            "timestamp": list(dates) * 2,
            "target": np.random.rand(20),
        }
    )


def maybe_setup_tabpfn_client_on_github_actions() -> None:
    if not os.getenv("GITHUB_ACTIONS"):
        return

    access_token = os.getenv("TABPFN_CLIENT_API_KEY")
    assert access_token is not None, "TABPFN_CLIENT_API_KEY is not set"

    tabpfn_client.set_access_token(access_token)


def create_toy_fev_task() -> fev.Task:
    # Create a toy dataset with a single time series
    ts = {
        "id": "A",
        "timestamp": pd.date_range("2025-01-01", freq="D", periods=10),
        "target": list(range(10)),
    }
    ds = datasets.Dataset.from_list([ts])
    dataset_path = "/tmp/toy_dataset.parquet"
    ds.to_parquet(dataset_path)

    return fev.Task(
        dataset_path=dataset_path,
        horizon=3,
        num_windows=2,
    )


class TestTabPFNTSPipeline:
    def test_predict_local_mode(self):
        """Test predict method with local TabPFN mode."""
        context_tsdf = create_context_tsdf()
        future_tsdf = generate_test_X(context_tsdf, prediction_length=3)

        pipeline = TabPFNTSPipeline(tabpfn_mode=TabPFNMode.LOCAL)
        result = pipeline.predict(context_tsdf, future_tsdf)

        assert result is not None
        assert len(result) == 6  # 2 items * 3 prediction steps
        assert "target" in result.columns

    @pytest.mark.uses_tabpfn_client
    def test_predict_client_mode(self):
        """Test predict method with client TabPFN mode."""
        maybe_setup_tabpfn_client_on_github_actions()

        context_tsdf = create_context_tsdf()
        future_tsdf = generate_test_X(context_tsdf, prediction_length=3)

        pipeline = TabPFNTSPipeline(tabpfn_mode=TabPFNMode.CLIENT)
        result = pipeline.predict(context_tsdf, future_tsdf)

        assert result is not None
        assert len(result) == 6
        assert "target" in result.columns

    @pytest.mark.uses_tabpfn_client
    def test_predict_client_mode_v4(self):
        """TabPFN v4 is served by the cloud API."""
        maybe_setup_tabpfn_client_on_github_actions()

        context_tsdf = create_context_tsdf()
        future_tsdf = generate_test_X(context_tsdf, prediction_length=3)

        pipeline = TabPFNTSPipeline(
            tabpfn_mode=TabPFNMode.CLIENT, tabpfn_model_version="v4"
        )
        adapter = pipeline.predictor.inference_routine.__self__
        assert adapter.model_config["model_path"] == "v4_default"
        result = pipeline.predict(context_tsdf, future_tsdf)

        assert len(result) == 6
        assert "target" in result.columns

    def test_predict_df_with_prediction_length(self):
        """Test predict_df using prediction_length parameter."""
        context_df = create_context_df()

        pipeline = TabPFNTSPipeline(tabpfn_mode=TabPFNMode.LOCAL)
        result = pipeline.predict_df(context_df, prediction_length=3)

        assert result is not None
        assert len(result) == 6  # 2 items * 3 prediction steps

    def test_predict_df_with_future_df(self):
        """Test predict_df using explicit future_df."""
        context_df = create_context_df()
        future_dates = pd.date_range(start="2023-01-11", periods=3, freq="D")
        future_df = pd.DataFrame(
            {
                "item_id": [0] * 3 + [1] * 3,
                "timestamp": list(future_dates) * 2,
            }
        )

        pipeline = TabPFNTSPipeline(tabpfn_mode=TabPFNMode.LOCAL)
        result = pipeline.predict_df(context_df, future_df=future_df)

        assert result is not None
        assert len(result) == 6

    def test_predict_df_single_series(self):
        """Test predict_df with a single time series (no item_id column)."""
        dates = pd.date_range(start="2023-01-01", periods=10, freq="D")
        context_df = pd.DataFrame(
            {
                "timestamp": dates,
                "target": np.random.rand(10),
            }
        )

        pipeline = TabPFNTSPipeline(tabpfn_mode=TabPFNMode.LOCAL)
        result = pipeline.predict_df(context_df, prediction_length=3)

        assert result is not None
        assert len(result) == 3

    def test_predict_df_mutually_exclusive_args(self):
        """Test that future_df and prediction_length are mutually exclusive."""
        context_df = create_context_df()
        future_dates = pd.date_range(start="2023-01-11", periods=3, freq="D")
        future_df = pd.DataFrame(
            {
                "item_id": [0] * 3,
                "timestamp": future_dates,
            }
        )

        pipeline = TabPFNTSPipeline(tabpfn_mode=TabPFNMode.LOCAL)

        # Both provided - should raise
        with pytest.raises(ValueError, match="exactly one"):
            pipeline.predict_df(context_df, future_df=future_df, prediction_length=3)

        # Neither provided - should raise
        with pytest.raises(ValueError, match="exactly one"):
            pipeline.predict_df(context_df)

    def test_custom_quantiles(self):
        """Test that custom quantiles are returned in the result."""
        context_tsdf = create_context_tsdf()
        future_tsdf = generate_test_X(context_tsdf, prediction_length=3)

        pipeline = TabPFNTSPipeline(tabpfn_mode=TabPFNMode.LOCAL)
        custom_quantiles = [0.1, 0.5, 0.9]
        result = pipeline.predict(context_tsdf, future_tsdf, quantiles=custom_quantiles)

        for q in custom_quantiles:
            assert q in result.columns, f"Quantile {q} not in result columns"

    def test_predict_fev(self):
        """Test predict_fev method with a real fev task."""
        task = create_toy_fev_task()
        pipeline = TabPFNTSPipeline(tabpfn_mode=TabPFNMode.LOCAL)

        predictions_per_window, inference_time_s = pipeline.predict_fev(task)

        # Verify results
        assert isinstance(predictions_per_window, list)
        assert len(predictions_per_window) == task.num_windows
        assert isinstance(inference_time_s, float)
        assert inference_time_s >= 0

        # Verify each prediction window has the expected structure
        for pred in predictions_per_window:
            assert isinstance(pred, datasets.DatasetDict)
            assert "target" in pred


def test__predict_fev__without_autogluon__passes_targets_and_known_covariates(
    monkeypatch, tmp_path
):
    """`fev` is a core dependency, so `predict_fev` must not need an extra."""
    # Importing a module that is None in sys.modules raises ModuleNotFoundError.
    monkeypatch.setitem(sys.modules, "autogluon.timeseries", None)
    path = tmp_path / "data.parquet"
    datasets.Dataset.from_list(
        [
            {
                "series": name,
                "date": pd.date_range("2025-01-01", freq="D", periods=10),
                "sales": [start + i for i in range(10)],
                "returns": [start - i for i in range(10)],
                "promo": [float(i % 2) for i in range(10)],
                "stock": [float(i) for i in range(10)],
                "region": "north",
            }
            for name, start in [("a", 0.0), ("b", 100.0)]
        ]
    ).to_parquet(path)
    task = fev.Task(
        dataset_path=str(path),
        horizon=3,
        id_column="series",
        timestamp_column="date",
        target=["sales", "returns"],
        known_dynamic_columns=["promo"],
        past_dynamic_columns=["stock"],
        static_columns=["region"],
        quantile_levels=[0.5],
        eval_metric="WQL",
    )
    seen = []

    def predict(self, context_tsdf, future_tsdf, quantiles):
        """Repeat the last value of each series."""
        seen.append((context_tsdf, future_tsdf))
        last = context_tsdf["target"].groupby(level=0).last()
        items = future_tsdf.index.get_level_values(0)
        values = last.loc[items].to_numpy()
        return TimeSeriesDataFrame(
            pd.DataFrame({"target": values, 0.5: values}, index=future_tsdf.index)
        )

    monkeypatch.setattr(TabPFNTSPipeline, "predict", predict)
    pipeline = TabPFNTSPipeline(tabpfn_mode=TabPFNMode.LOCAL)
    (prediction,), _ = pipeline.predict_fev(task)

    ((past, future),) = seen
    assert isinstance(past, TimeSeriesDataFrame)
    assert isinstance(future, TimeSeriesDataFrame)
    assert past.static_features["region"].tolist() == ["north"] * 4
    assert set(past.columns) == {"target", "promo"}
    assert list(future.columns) == ["promo"]
    assert past.loc["b_sales", "target"].tolist() == [100.0 + i for i in range(7)]
    assert future.loc["a_sales", "promo"].tolist() == [1.0, 0.0, 1.0]
    assert prediction["sales"]["predictions"] == [[6.0] * 3, [106.0] * 3]
    assert prediction["returns"]["predictions"] == [[-6.0] * 3, [94.0] * 3]


def test_default_pipeline_config_pins_model_versions():
    """Guard against accidental regressions of the ship defaults.

    Catches future maintainers who might lower `max_context_length` or
    `max_top_k`, or move the pinned model version by accident.
    """
    import inspect
    from pathlib import Path

    from tabpfn_time_series import TabPFNTSPipeline
    from tabpfn_time_series.defaults import (
        TABPFN_CLIENT_MODEL_VERSION,
        TABPFN_MODEL_VERSION,
        resolve_default_model_path,
    )
    from tabpfn_time_series.pipeline import TABPFN_TS_DEFAULT_FEATURES

    sig = inspect.signature(TabPFNTSPipeline.__init__)
    assert sig.parameters["max_context_length"].default == 32768
    assert TABPFN_MODEL_VERSION == "v3.5"
    assert TABPFN_CLIENT_MODEL_VERSION == "v4"
    assert resolve_default_model_path({}, client=True) == {"model_path": "v4_default"}
    assert resolve_default_model_path({}, client=True, model_version="v3.5") == {
        "model_path": "v3.5_default"
    }
    local_path = resolve_default_model_path({}, client=False)["model_path"]
    assert "v3.5" in Path(local_path).name
    custom = {"model_path": "my.ckpt"}
    assert resolve_default_model_path(custom, client=False) == custom

    from tabpfn_time_series.features import AutoSeasonalFeature

    (autoseason,) = [
        f for f in TABPFN_TS_DEFAULT_FEATURES if isinstance(f, AutoSeasonalFeature)
    ]
    assert autoseason.config["max_top_k"] == 12


def test_model_version_v4_is_client_only():
    """v4 maps to the API's `v4_default` alias and is rejected in LOCAL mode."""
    from tabpfn_time_series.defaults import resolve_default_model_path

    assert resolve_default_model_path({}, client=True, model_version="v4") == {
        "model_path": "v4_default"
    }
    with pytest.raises(ValueError, match="only available through the API"):
        resolve_default_model_path({}, client=False, model_version="v4")
    with pytest.raises(ValueError, match="only available through the API"):
        TabPFNTSPipeline(tabpfn_mode=TabPFNMode.LOCAL, tabpfn_model_version="v4")
    with pytest.raises(ValueError, match="not both"):
        resolve_default_model_path(
            {"model_path": "v3.5_default"}, client=True, model_version="v4"
        )


def test_v4_resolves_to_its_own_client_model_name():
    """The client parses model names by substring; v4 must not map to another one."""
    from tabpfn_time_series.worker.model_adapters.tabpfn_adapter import (
        parse_tabpfn_client_model_name,
    )

    assert parse_tabpfn_client_model_name("v4_default") == "v4_default"
    assert parse_tabpfn_client_model_name("v3.5_default") == "v3.5_default"


@pytest.mark.parametrize("cuda", [True, False])
def test_compile_on_cuda_by_default(monkeypatch, cuda):
    import torch

    monkeypatch.setattr(torch.cuda, "is_available", lambda: cuda)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    for kwargs, expected in [({}, cuda), ({"compile": False}, False)]:
        adapter = TabPFNTSPipeline(**kwargs).predictor.inference_routine.__self__
        assert adapter.model_config.get("enable_torch_compile", False) is expected
