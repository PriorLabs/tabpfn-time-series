"""
TabPFN-TS Forecasting Pipeline.

This module provides the main user-facing API for TabPFN-TS.

Key Components:
    TabPFNTSPipeline: Main forecasting interface that handles the entire
        prediction pipeline from data preprocessing to forecast generation.
"""

from __future__ import annotations

import time
import logging
import warnings
from typing import TYPE_CHECKING, Literal

import numpy as np
import pandas as pd
import datasets
import torch

from tabpfn_time_series import (
    TabPFNMode,
    FeatureTransformer,
    TimeSeriesDataFrame,
)
from tabpfn_time_series.data_preparation import generate_test_X
from tabpfn_time_series.defaults import (
    DEFAULT_QUANTILE_CONFIG,
    TABPFN_DEFAULT_CONFIG,
    resolve_default_model_path,
)
from tabpfn_time_series.features import (
    AutoSeasonalFeature,
    CalendarFeature,
    KnownCovariateLagFeature,
    RunningIndexFeature,
)
from tabpfn_time_series.predictor import TimeSeriesPredictor

if TYPE_CHECKING:
    import fev
    from tabpfn_time_series.features.feature_generator_base import FeatureGenerator


"""
Default temporal feature generators for TabPFN-TS.

These features are automatically applied to time series data:
- KnownCovariateLagFeature: Lags {1, season} and a trailing mean of known covariates
  (no-op without covariates; runs first so it only sees the input columns)
- RunningIndexFeature: Timestep index
- CalendarFeature: Temporal patterns (hour-of-the-day, day-of-the-week, etc.)
- AutoSeasonalFeature: Automatic detection and encoding of seasonal patterns
"""
TABPFN_TS_DEFAULT_FEATURES = [
    KnownCovariateLagFeature(),
    RunningIndexFeature(),
    CalendarFeature(),
    AutoSeasonalFeature(),
]


logger = logging.getLogger(__name__)


def _handle_missing_values(tsdf: TimeSeriesDataFrame) -> TimeSeriesDataFrame:
    """
    Handle missing values in a TimeSeriesDataFrame.

    Strategy:
    - If a series has ≤1 valid values: fill NaNs with 0
    - Otherwise: drop rows with NaN targets

    Args:
        tsdf: TimeSeriesDataFrame with potential NaN values in 'target'

    Returns:
        TimeSeriesDataFrame with NaNs handled
    """
    # 1. Count valid targets per item_id
    valid_counts = tsdf["target"].notna().groupby(level="item_id").sum()
    invalid_items = valid_counts[valid_counts <= 1].index

    # 2. Create a copy to avoid mutating the original
    result = tsdf.copy()

    # 3. Fill NaNs with 0 ONLY for item_ids that have <= 1 valid targets
    if len(invalid_items) > 0:
        mask_to_fill = (
            result.index.get_level_values("item_id").isin(invalid_items)
            & result["target"].isna()
        )
        result.loc[mask_to_fill, "target"] = 0

    # 4. For all other items, drop rows where target is still NaN
    result = result[result["target"].notna()]

    return result


def _preprocess_context(
    context_tsdf: TimeSeriesDataFrame,
    max_context_length: int,
) -> TimeSeriesDataFrame:
    # Handle missing target values in context
    context_tsdf = _handle_missing_values(context_tsdf)
    assert not context_tsdf.target.isnull().any()

    # Slice context to the last max_context_length timesteps
    return context_tsdf.slice_by_timestep(-max_context_length, None)


def _preprocess_future(
    future_tsdf: TimeSeriesDataFrame,
) -> TimeSeriesDataFrame:
    future_tsdf = future_tsdf.copy()

    # If "target" column exists, assert all values are NaN; otherwise, add it as all NaN
    # (TimeSeriesPredictor and Featurization assume "target" to be NaN in future_tsdf)
    if "target" in future_tsdf.columns and future_tsdf["target"].notna().any():
        raise ValueError(
            "future_tsdf: All entries in 'target' must be NaN for the prediction horizon. "
            "Got at least one non-NaN in 'target'."
        )

    future_tsdf["target"] = np.nan

    return future_tsdf


def _preprocess_covariates(
    context_tsdf: TimeSeriesDataFrame,
    future_tsdf: TimeSeriesDataFrame,
) -> tuple[TimeSeriesDataFrame, TimeSeriesDataFrame]:
    # Get valid covariates
    # (only use covariates that are present in both context_tsdf and future_tsdf)
    valid_covariates = (
        context_tsdf.columns.intersection(future_tsdf.columns).drop("target").tolist()
    )
    logger.info(f"Valid covariates: {valid_covariates}")

    # Impute missing covariates values with NaN in context
    # This implementation assumes all target values are present in context_tsdf
    if not context_tsdf.target.notna().all():
        raise ValueError(
            "All target values in context_tsdf must be present (no missing values)."
        )
    context_tsdf = context_tsdf.fill_missing_values(
        method="constant",
        value=np.nan,
    )

    # Warn if there are missing covariate values in future
    if future_tsdf[valid_covariates].isnull().any().any():
        warnings.warn(
            "Some covariate values in future_tsdf are missing (NaN). "
            "This may affect prediction quality.",
            UserWarning,
            stacklevel=2,
        )

    return context_tsdf, future_tsdf


def _featurize_context_future(
    context_tsdf: TimeSeriesDataFrame,
    future_tsdf: TimeSeriesDataFrame,
    feature_transformer: FeatureTransformer,
    max_context_length: int,
) -> tuple[TimeSeriesDataFrame, TimeSeriesDataFrame]:
    """Preprocess and featurize a (context, future) pair into model-ready tsdfs.

    Single source of truth for the preprocessing + featurization that precedes
    every TabPFN-TS prediction. ``TabPFNTSPipeline.predict`` and the explainability
    tools both route through it so they always see identical features.
    """
    context_tsdf = _preprocess_context(context_tsdf, max_context_length)
    future_tsdf = _preprocess_future(future_tsdf)
    context_tsdf, future_tsdf = _preprocess_covariates(context_tsdf, future_tsdf)
    return feature_transformer.transform(context_tsdf, future_tsdf)


def _add_dummy_item_id(df: pd.DataFrame, item_id_column: str) -> pd.DataFrame:
    """
    Add a dummy item_id column for single time series.

    When users provide a DataFrame without an item_id column, this method
    adds a dummy column with value 0 to enable uniform processing.

    Args:
        df: DataFrame without item_id column
        item_id_column: Name of the item_id column to add

    Returns:
        DataFrame with added item_id column
    """
    df = df.copy()
    df[item_id_column] = 0
    return df


class TabPFNTSPipeline:
    """
    TabPFN-TS forecasting pipeline.

    This is the main interface for TabPFN-TS. The pipeline handles data preprocessing,
    feature engineering, and prediction.

    Key Features:
        - Zero-shot - simply feed in your data and get forecasts
        - Probabilistic predictions with customizable quantiles
        - Support for forecasting with known covariates
        - Flexible inference: local GPU or cloud API (via tabpfn-client)

    Basic Usage:
        >>> from tabpfn_time_series import TabPFNTSPipeline
        >>> import pandas as pd
        >>>
        >>> # Initialize the pipeline
        >>> pipeline = TabPFNTSPipeline()
        >>>
        >>> # Prepare your data (with columns: item_id, timestamp, target)
        >>> context_df = pd.DataFrame({
        ...     'item_id': ['A'] * 100,
        ...     'timestamp': pd.date_range('2024-01-01', periods=100, freq='h'),
        ...     'target': [1.0, 2.0, 3.0, ...]  # your historical values
        ... })
        >>>
        >>> # Generate forecasts
        >>> predictions = pipeline.predict_df(context_df, prediction_length=24)
    """

    # Default ceiling on the number of (context) rows whose features are materialized
    # at once. Featurization builds the full featurized frame for a batch of series in
    # host RAM before the per-series GPU loop runs, so for datasets with very many
    # series (e.g. m5_1D from fev-bench: ~30k series, ~48M rows) the full frame can
    # exceed host RAM and OOM. Series are featurized and predicted independently, so
    # splitting them into row-bounded batches is numerically identical and caps peak
    # host memory. Datasets below this threshold are processed in a single batch
    # (no behavioural change). None disables batching entirely.
    DEFAULT_MAX_FEATURIZE_ROWS: int = 10_000_000

    def __init__(
        self,
        max_context_length: int = 32768,
        temporal_features: list[FeatureGenerator] = TABPFN_TS_DEFAULT_FEATURES,
        tabpfn_mode: TabPFNMode = TabPFNMode.LOCAL,
        tabpfn_output_selection: Literal["mean", "median", "mode"] = "median",
        tabpfn_model_config: dict = TABPFN_DEFAULT_CONFIG,
        tabpfn_model_version: str | None = None,
        max_featurize_rows: int | None = DEFAULT_MAX_FEATURIZE_ROWS,
        num_workers_per_gpu: int = 1,
        compile: bool = True,
    ):
        """
        Initialize the TabPFN-TS forecasting pipeline.

        Args:
            max_context_length: Maximum number of historical timesteps to use for context.
                The pipeline will automatically slice to the last `max_context_length` timesteps
                if the historical data is longer. Default: 32768 (matches the TabPFN-TS-3 ship
                config; lower to 4096 for fastest inference at a small accuracy cost). The
                practical memory ceiling is ~65536 for sub-hourly long-history tasks.
            temporal_features: List of feature generators to apply to the time series.
                These generate temporal features like calendar features, seasonal patterns, etc.
                Default: [RunningIndexFeature(), CalendarFeature(), AutoSeasonalFeature()].
            tabpfn_mode: Inference mode for TabPFN.
                - TabPFNMode.CLIENT: Use the cloud API (recommended, no GPU needed)
                - TabPFNMode.LOCAL: Run locally on your machine (requires GPU for speed)
                Default: TabPFNMode.LOCAL.
            tabpfn_output_selection: Method to aggregate TabPFN ensemble predictions.
                Options: "mean", "median", "mode". Default: "median".
            tabpfn_model_config: Configuration dictionary for the TabPFN model.
                Local model_path accepts a checkpoint path or tabpfn.base.ModelSpecs.
                ModelSpecs shares the supplied weights and processes series sequentially
                on the configured device. See TABPFN_DEFAULT_CONFIG for defaults.
            tabpfn_model_version: TabPFN model version, used when `tabpfn_model_config`
                has no `model_path`. Default: None, which pins "v4" in CLIENT mode
                (TABPFN_CLIENT_MODEL_VERSION) and "v3.5" in LOCAL mode
                (TABPFN_MODEL_VERSION). "v4" is only served by the cloud API, so
                it raises a ValueError in LOCAL mode. Cannot be
                combined with a `model_path`.
            max_featurize_rows: Maximum number of context rows whose features are
                materialized in host memory at once. When a dataset has more rows than
                this, series are processed in row-bounded batches to cap peak host RAM
                (results are identical, since series are featurized/predicted
                independently). Default: 10_000_000. Set to None to disable batching.
            num_workers_per_gpu: Number of processes that share each GPU, each predicting
                a subset of the series. A single process leaves the GPU idle while it
                preprocesses each series on CPU; 4 workers cut runtime by ~40-70% on an
                A100 (most for short contexts) with identical predictions. Each worker
                is capped at 1/num_workers_per_gpu of the GPU memory. Only used with
                local CUDA inference. Default: 1.
            compile: Compile TabPFN's attention/MLP blocks with torch.compile, once
                per process (~1 min). Speeds up GPU-bound runs, e.g. another ~25% with
                4 workers per A100; forecasts can shift by float rounding. Applies to
                local CUDA inference only. Default: True.

        Note:
            - When using TabPFNMode.CLIENT, you'll be prompted to login or create an account
              on the first run.
            - For time series with irregular timestamps, we recommend opting out of AutoSeasonalFeature.
        """
        from tabpfn import TabPFNRegressor
        from tabpfn_client import TabPFNRegressor as TabPFNClientRegressor

        self.max_context_length = max_context_length
        self.max_featurize_rows = max_featurize_rows

        is_client = tabpfn_mode == TabPFNMode.CLIENT
        if compile and not is_client and torch.cuda.is_available():
            tabpfn_model_config = {**tabpfn_model_config, "enable_torch_compile": True}
        self.predictor = TimeSeriesPredictor.from_tabpfn_family(
            tabpfn_class=TabPFNClientRegressor if is_client else TabPFNRegressor,
            tabpfn_config=resolve_default_model_path(
                tabpfn_model_config,
                client=is_client,
                model_version=tabpfn_model_version,
            ),
            tabpfn_output_selection=tabpfn_output_selection,
            num_workers_per_gpu=num_workers_per_gpu,
        )
        self.feature_transformer = FeatureTransformer(temporal_features)

    def featurize(
        self,
        context_tsdf: TimeSeriesDataFrame,
        future_tsdf: TimeSeriesDataFrame,
    ) -> tuple[TimeSeriesDataFrame, TimeSeriesDataFrame]:
        """Preprocess and featurize a (context, future) pair into model-ready tsdfs.

        Exposes the exact preprocessing + featurization used by ``predict`` so that
        downstream tooling (e.g. explainability) reuses it instead of reimplementing.
        """
        return _featurize_context_future(
            context_tsdf,
            future_tsdf,
            self.feature_transformer,
            self.max_context_length,
        )

    def predict(
        self,
        context_tsdf: TimeSeriesDataFrame,
        future_tsdf: TimeSeriesDataFrame,
        quantiles: list[float] = DEFAULT_QUANTILE_CONFIG,
    ) -> TimeSeriesDataFrame:
        """
        Generate forecasts using TimeSeriesDataFrame objects.

        This is the core prediction method that works with TimeSeriesDataFrame objects.
        For a simpler pandas DataFrame interface, see `predict_df()`.

        Args:
            context_tsdf: Historical time series data used as context for prediction.
                Must contain a 'target' column with historical values.
                May contain additional covariate columns.
            future_tsdf: Future timestamps for which to generate predictions.
                Should contain the same covariate columns as context_tsdf.
                The 'target' column should be NaN (will be filled with predictions).
            quantiles: List of quantiles to predict for probabilistic forecasting.
                Default: [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9].

        Returns:
            TimeSeriesDataFrame with predictions. Contains:
                - 'target': Point predictions (median by default)
                - Columns for each quantile (e.g., '0.1', '0.9' for prediction intervals)

        Note:
            - Only covariates present in both context_tsdf and future_tsdf will be used
            - Context will be automatically sliced to max_context_length if longer
            - Missing values in context are handled automatically
        """
        # Preprocessing, featurization and prediction are per-series independent, so
        # splitting into row-bounded batches to cap peak host memory gives the same
        # result as processing everything at once.
        if not self._needs_batching(context_tsdf):
            # Featurize the frame directly: a single-batch loop would gather it back
            # through a per-item loc, reindexing the whole MultiIndex for nothing.
            train_tsdf, test_tsdf = self.featurize(context_tsdf, future_tsdf)
            return self.predictor.predict(
                train_tsdf=train_tsdf,
                test_tsdf=test_tsdf,
                quantiles=quantiles,
            )

        logger.info(
            f"Featurizing+predicting {len(context_tsdf.item_ids)} series in "
            f"row-bounded batches (max_featurize_rows={self.max_featurize_rows})"
        )
        predictions = []
        # Iterate lazily so only one batch of features exists at a time; each is freed
        # before the next.
        for batch_ids in self._iter_item_batches(context_tsdf):
            train_tsdf, test_tsdf = self.featurize(
                context_tsdf.loc[batch_ids], future_tsdf.loc[batch_ids]
            )
            predictions.append(
                self.predictor.predict(
                    train_tsdf=train_tsdf,
                    test_tsdf=test_tsdf,
                    quantiles=quantiles,
                )
            )
            del train_tsdf, test_tsdf

        # Batches follow the original item order, so a plain concat is already ordered.
        return TimeSeriesDataFrame(pd.concat(predictions))

    def _rows_per_item(self, context_tsdf: TimeSeriesDataFrame) -> pd.Series:
        # Context is sliced to max_context_length before featurization, so cap each
        # series' count there to match the rows actually materialized.
        return context_tsdf.num_timesteps_per_item().clip(upper=self.max_context_length)

    def _needs_batching(self, context_tsdf: TimeSeriesDataFrame) -> bool:
        """Whether the dataset is large enough to need splitting into batches."""
        if self.max_featurize_rows is None:
            return False
        rows_per_item = self._rows_per_item(context_tsdf)
        if len(rows_per_item) <= 1:
            return False
        return int(rows_per_item.sum()) > self.max_featurize_rows

    def _iter_item_batches(self, context_tsdf: TimeSeriesDataFrame):
        """Yield item_id batches whose capped context rows stay under the budget."""
        # rows_per_item is indexed by item_id in original order, so iterating it keeps
        # batches (and the concatenated predictions) in that order.
        current: list = []
        current_rows = 0
        for iid, n in self._rows_per_item(context_tsdf).items():
            n = int(n)
            if current and current_rows + n > self.max_featurize_rows:
                yield current
                current, current_rows = [], 0
            current.append(iid)
            current_rows += n
        if current:
            yield current

    def predict_df(
        self,
        context_df: pd.DataFrame,
        future_df: pd.DataFrame | None = None,
        prediction_length: int | None = None,
        quantiles: list[float] = DEFAULT_QUANTILE_CONFIG,
    ) -> pd.DataFrame:
        """
        Generate forecasts from pandas DataFrames (recommended method for most users).

        This is the main user-facing API. It accepts standard pandas DataFrames
        and returns predictions as a DataFrame.

        Args:
            context_df: Historical time series data. Required columns:
                - 'timestamp': Timestamps for each observation (datetime)
                - 'target': Historical values to forecast from (numeric)
                - 'item_id' (optional): Identifier for multiple time series. If omitted,
                  assumes a single time series.
                - Additional columns are treated as known covariates (e.g., temperature,
                  holidays, promotional flags). These can improve forecast accuracy when
                  their future values are known. Else, they are treated as unknown covariates
                  and will be ignored.

            future_df: Future timestamps for prediction. Required columns:
                - 'timestamp': Future timestamps to forecast (datetime)
                - 'item_id' (optional): Must match item_ids in context_df if used
                - Covariate columns: Must include all covariates you want to use from context_df

                Mutually exclusive with `prediction_length`. Use this when you have known
                future covariate values or irregular timestamps.

            prediction_length: Number of time steps to forecast into the future.
                Mutually exclusive with `future_df`. Use this for simple forecasting when
                you don't have future covariates.

                Example: If context_df has hourly data, prediction_length=24 forecasts
                the next 24 hours.

            quantiles: List of quantiles to predict for uncertainty estimation.
                Default: [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9].

                Common patterns:
                - [0.5]: Point forecast only (median)
                - [0.1, 0.5, 0.9]: 80% prediction interval
                - [0.025, 0.5, 0.975]: 95% prediction interval

        Returns:
            DataFrame with forecasts indexed by (item_id, timestamp). Contains:
                - 'target': Point predictions (median by default)
                - One column per quantile (e.g., '0.1', '0.9') for prediction intervals

        Raises:
            ValueError: If both or neither of future_df and prediction_length are provided.

        Examples:
            Single time series, simple forecast:
                >>> context = pd.DataFrame({
                ...     'timestamp': pd.date_range('2024-01-01', periods=100, freq='h'),
                ...     'target': np.random.randn(100)
                ... })
                >>> predictions = pipeline.predict_df(context, prediction_length=24)

            Multiple time series with item_id:
                >>> context = pd.DataFrame({
                ...     'item_id': ['A']*50 + ['B']*50,
                ...     'timestamp': pd.date_range('2024-01-01', periods=50, freq='h').tolist() * 2,
                ...     'target': np.random.randn(100)
                ... })
                >>> predictions = pipeline.predict_df(context, prediction_length=24)

            With known future covariates:
                >>> context = pd.DataFrame({
                ...     'timestamp': pd.date_range('2024-01-01', periods=100, freq='h'),
                ...     'target': np.random.randn(100),
                ...     'temperature': np.random.uniform(15, 25, 100),
                ...     'is_weekend': [0, 0, 0, 0, 0, 1, 1] * 14 + [0, 0]
                ... })
                >>> future = pd.DataFrame({
                ...     'timestamp': pd.date_range('2024-01-01', periods=24, freq='h') + pd.Timedelta(days=100),
                ...     'temperature': np.random.uniform(15, 25, 24),  # known future temp
                ...     'is_weekend': [1, 1, 0, 0, 0, 0, 0] * 3 + [1, 1, 0]
                ... })
                >>> predictions = pipeline.predict_df(context, future_df=future)

        Note:
            - Only covariates present in both context_df and future_df will be used
            - Missing values in context are handled automatically
            - The context is automatically limited to the last max_context_length timesteps
        """
        if (future_df is None) == (prediction_length is None):
            raise ValueError("Provide exactly one of future_df or prediction_length")

        # Handle single-series case (no item_id column)
        if "item_id" not in context_df.columns:
            context_df = _add_dummy_item_id(context_df, "item_id")

        context_tsdf = TimeSeriesDataFrame.from_data_frame(context_df)

        if prediction_length is not None:
            future_tsdf = generate_test_X(
                context_tsdf, prediction_length=prediction_length
            )
        else:
            if "item_id" not in future_df.columns:
                future_df = _add_dummy_item_id(future_df, "item_id")
            future_tsdf = TimeSeriesDataFrame.from_data_frame(future_df)

        pred = self.predict(context_tsdf, future_tsdf, quantiles=quantiles)
        result = pred.to_data_frame()

        return result

    def predict_fev(
        self,
        task: "fev.Task",
        use_covariates: bool = True,
    ) -> tuple[list["datasets.DatasetDict"], float]:
        """Generate predictions for a fev benchmarking task.

        Args:
            task: A fev.Task containing the evaluation windows to predict.
            use_covariates: Whether to use known dynamic covariates. Defaults to True.

        Returns:
            A tuple of (predictions_per_window, inference_time_s) where:
            - predictions_per_window: List of DatasetDict predictions for each window
            - inference_time_s: Total inference time in seconds (excludes data conversion)
        """
        import fev

        quantiles = task.quantile_levels or DEFAULT_QUANTILE_CONFIG
        predictions_per_window = []
        inference_time_s = 0.0

        for window in task.iter_windows():
            # Not the "autogluon" adapter: it needs autogluon.timeseries, which is only
            # installed with the `benchmarking` extra.
            past_df, future_df, static_df = fev.convert_input_data(
                window, adapter="pandas", as_univariate=True
            )
            columns = {
                "id_column": task.id_column,
                "timestamp_column": task.timestamp_column,
            }
            past_data = TimeSeriesDataFrame.from_data_frame(
                past_df, static_features_df=static_df, **columns
            )
            future_data = TimeSeriesDataFrame.from_data_frame(future_df, **columns)

            # Keep only target and known dynamic columns (if use_covariates=True)
            cols_to_keep = ["target"]
            if use_covariates and task.known_dynamic_columns:
                cols_to_keep += task.known_dynamic_columns
            past_data = past_data[past_data.columns.intersection(cols_to_keep)]
            future_data = future_data[future_data.columns.intersection(cols_to_keep)]

            start_time = time.monotonic()

            window_pred = self.predict(past_data, future_data, quantiles=quantiles)
            window_pred_in_dataset_format = datasets.Dataset.from_pandas(
                window_pred.rename(columns={"target": "predictions"})
                .groupby(level=0)
                .agg(list)
                .rename(columns=str),
                preserve_index=False,
            )

            predictions_per_window.append(
                fev.utils.combine_univariate_predictions_to_multivariate(
                    window_pred_in_dataset_format,
                    target_columns=task.target_columns,
                )
            )

            inference_time_s += time.monotonic() - start_time

        return predictions_per_window, inference_time_s
