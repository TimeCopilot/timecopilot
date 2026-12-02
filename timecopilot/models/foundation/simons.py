from foundationforecast.models.simons import Simons as _Simons

from ..utils.forecaster import Forecaster


class Simons(_Simons, Forecaster):
    pass


__all__ = ["Simons"]
