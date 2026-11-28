"""Görselleştirme: eksen→koordinat eşleme ve folium harita üretici."""
from .geo import AxisMapper, CellShape

__all__ = ["AxisMapper", "CellShape", "build_map"]


def build_map(*args, **kwargs):
    """Folium'u yalnızca gerektiğinde içe aktaran ince sarmalayıcı."""
    from .map import build_map as _bm
    return _bm(*args, **kwargs)
