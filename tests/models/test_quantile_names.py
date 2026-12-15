import pytest
from utilsforecast.data import generate_series

from timecopilot.models.ensembles.median import MedianEnsemble
from timecopilot.models.prophet import Prophet
from timecopilot.models.stats import AutoETS, HistoricAverage, SeasonalNaive


@pytest.mark.parametrize(
    "model",
    [
        Prophet(),
        MedianEnsemble(models=[SeasonalNaive(), AutoETS(), HistoricAverage()]),
    ],
    ids=lambda m: m.alias,
)
def test_odd_levels_and_off_centile_quantiles(model):
    # level 95 maps to quantiles 0.025 / 0.975, and 0.57 * 100 is 56.99...
    # in floating point, so both need the same -q- names foundationforecast
    # gives its models (quantile_column_name)
    df = generate_series(n_series=1, freq="D", min_length=60, max_length=60)
    fcst_df = model.forecast(df=df, h=3, freq="D", level=[80, 95])
    for lv in (80, 95):
        assert f"{model.alias}-lo-{lv}" in fcst_df.columns
        assert f"{model.alias}-hi-{lv}" in fcst_df.columns
    assert (fcst_df[f"{model.alias}-lo-95"] <= fcst_df[f"{model.alias}-lo-80"]).all()
    assert (fcst_df[f"{model.alias}-hi-80"] <= fcst_df[f"{model.alias}-hi-95"]).all()
    fcst_df = model.forecast(df=df, h=3, freq="D", quantiles=[0.56, 0.57])
    for suffix in ("56", "57"):
        assert f"{model.alias}-q-{suffix}" in fcst_df.columns
