DEFAULT_QUANTILE_CONFIG = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]

# Pinned per mode, so a new tabpfn or cloud default cannot change forecasts
# under a released tabpfn-time-series version. LOCAL stays on v3.5 because the
# open-source `tabpfn` package does not ship v4 weights.
TABPFN_MODEL_VERSION = "v3.5"  # LOCAL mode default
TABPFN_CLIENT_MODEL_VERSION = "v4"  # CLIENT mode default

# Versions that the cloud API serves but the open-source `tabpfn` package does
# not ship. They can only be selected in CLIENT mode.
CLIENT_ONLY_MODEL_VERSIONS = ("v4",)

# Empty by default: `resolve_default_model_path` fills in the pinned version.
TABPFN_DEFAULT_CONFIG: dict = {}


def resolve_default_model_path(
    tabpfn_config: dict,
    *,
    client: bool,
    model_version: str | None = None,
) -> dict:
    """Default `model_path` to a model version's default checkpoint when absent.

    `model_version` defaults to `TABPFN_CLIENT_MODEL_VERSION` ("v4") in CLIENT
    mode and to `TABPFN_MODEL_VERSION` ("v3.5") in LOCAL mode. LOCAL mode pins
    that version's default checkpoint in tabpfn's cache dir; CLIENT mode pins the
    server-side `<version>_default` alias. A user-supplied path passes through
    unchanged and cannot be combined with `model_version`.

    Raises:
        ValueError: If both `model_path` and `model_version` are given, or if a
            CLIENT-only version (e.g. "v4") is requested in LOCAL mode.
    """
    config = {**tabpfn_config}
    if config.get("model_path") is not None:
        if model_version is not None:
            raise ValueError(
                "Pass either `model_version` or `model_path` in the TabPFN config, "
                "not both."
            )
        return config

    if model_version is not None:
        version = model_version
    elif client:
        version = TABPFN_CLIENT_MODEL_VERSION
    else:
        version = TABPFN_MODEL_VERSION
    if client:
        config["model_path"] = f"{version}_default"
        return config

    if version in CLIENT_ONLY_MODEL_VERSIONS:
        raise ValueError(
            f"TabPFN {version} is only available through the API. "
            "Use tabpfn_mode=TabPFNMode.CLIENT."
        )
    from tabpfn import TabPFNRegressor
    from tabpfn.constants import ModelVersion

    config["model_path"] = TabPFNRegressor.create_default_for_version(
        ModelVersion(version)
    ).model_path
    return config
