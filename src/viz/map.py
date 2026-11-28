"""
Folium ile interaktif İstanbul Boğazı haritası (tek dosyalık HTML, mobil uyumlu).

Arayüz
------
* Sol üstte katlanabilir bilgi paneli + **Gösterim** menüsü: renkli kanal katmanları
  (akıntı hızı, her tür için enerji maliyeti, habitat uygunluğu) birbirini dışlar;
  aynı anda yalnızca biri çizilir ve lejant buna göre değişir.
* Sağ üstte katlanmış katman kontrolü: altlık haritası (Esri uydu / Esri gri /
  OpenStreetMap) ve işaret katmanları (sığınaklar, kesit adları, istasyonlar).

Katman görünürlüğü folium'un ``show`` bayrağına bırakılmaz; sayfa yüklenince
küçük bir JS betiği tarafından ayarlanır. Böylece farklı HTML görüntüleyicilerde
(ör. mobil uygulama içi önizleme) aynı davranış elde edilir. Font-ikon
kullanılmaz (CDN'den ikon fontu yüklenemeyen ortamlarda kutucuk görünmesin diye).
"""
from __future__ import annotations

import html
import json
import math
from typing import Dict, List, Optional

import numpy as np

try:
    import folium
    from branca.colormap import LinearColormap
except ImportError as exc:  # pragma: no cover
    raise ImportError("Harita için 'folium' gerekli: pip install folium") from exc

from ecology.habitat import HabitatResult
from solver.swe1d import SimulationResult

from .geo import AxisMapper

SPEED_COLORS = ["#2c7bb6", "#abd9e9", "#ffffbf", "#fdae61", "#d7191c"]
COST_COLORS = ["#1a9850", "#a6d96a", "#fee08b", "#f46d43", "#a50026"]
HSI_COLORS = ["#a50026", "#f46d43", "#fee08b", "#a6d96a", "#1a9850"]

ESRI_IMAGERY = ("https://server.arcgisonline.com/ArcGIS/rest/services/"
                "World_Imagery/MapServer/tile/{z}/{y}/{x}")
ESRI_GRAY = ("https://server.arcgisonline.com/ArcGIS/rest/services/"
             "Canvas/World_Light_Gray_Base/MapServer/tile/{z}/{y}/{x}")
ESRI_ATTR = "© Esri, Maxar"


def _polygons(layer, shapes, values, cmap, tooltip_fn, opacity=0.8):
    for s, v in zip(shapes, values):
        folium.Polygon(locations=s.polygon, color=None, weight=0, fill=True,
                       fill_color=cmap(float(v)), fill_opacity=opacity,
                       tooltip=folium.Tooltip(tooltip_fn(s.index), sticky=True)).add_to(layer)


def _local_maxima(a: np.ndarray, threshold: float, min_sep: int) -> List[int]:
    idx: List[int] = []
    for i in np.argsort(-a):
        if a[i] < threshold:
            break
        if all(abs(i - j) >= min_sep for j in idx):
            idx.append(int(i))
    return sorted(idx)


def _add_tiles(m: folium.Map, default: str) -> None:
    tiles = [("Uydu (Esri)", ESRI_IMAGERY, ESRI_ATTR),
             ("Açık gri (Esri)", ESRI_GRAY, ESRI_ATTR),
             ("OpenStreetMap", "OpenStreetMap", None)]
    # varsayılan altlık en son eklenir → Leaflet'te etkin olan o olur
    tiles.sort(key=lambda t: t[0] != default)
    for name, url, attr in tiles:
        folium.TileLayer(url, attr=attr, name=name, max_zoom=18,
                         show=(name == default)).add_to(m)


def build_map(sim: SimulationResult, habitats: Dict[str, HabitatResult],
              selected_species: str, conditions=None,
              out_path: Optional[str] = None, shelter_threshold: float = 20.0,
              basemap: str = "Uydu (Esri)") -> folium.Map:
    geo = sim.geometry
    f = sim.final()
    u, h = f["u"], f["h"]
    mapper = AxisMapper()
    shapes = mapper.cell_shapes(geo)
    center = mapper.latlon_at(0.5)
    m = folium.Map(location=[float(center[0]), float(center[1])], zoom_start=12,
                   tiles=None, control_scale=True, zoom_control=False)
    _add_tiles(m, basemap)
    # işaretler, her zaman renkli kanal poligonlarının üstünde çizilsin
    folium.map.CustomPane("isaretler", z_index=620).add_to(m)

    def base_tip(i):
        return (f"<b>{geo.x_centers[i] / 1000:.1f} km</b> (hücre {i})<br>"
                f"u = {u[i]:+.2f} m/s<br>h = {h[i]:.0f} m, B = {geo.width_cells[i]:.0f} m")

    # (id, etiket, FeatureGroup, renkler, vmin, vmax, lejant başlığı)
    views = []

    # --- akıntı hızı (+ yön okları)
    vmax = max(float(np.abs(u).max()), 0.1)
    cm_speed = LinearColormap(SPEED_COLORS, vmin=0, vmax=vmax)
    g = folium.FeatureGroup(name="Akıntı hızı", control=False)
    _polygons(g, shapes, np.abs(u), cm_speed, base_tip)
    step = max(1, geo.n_cells // 18)
    for i in range(step // 2, geo.n_cells, step):
        (a_lat, a_lon), (b_lat, b_lon) = shapes[i].segment
        bearing = math.degrees(math.atan2((b_lon - a_lon) * math.cos(math.radians(a_lat)),
                                          b_lat - a_lat)) + (180 if u[i] < 0 else 0)
        size = 12 + 12 * min(abs(u[i]) / vmax, 1)
        folium.Marker(shapes[i].center, icon=folium.DivIcon(
            icon_size=(24, 24), icon_anchor=(12, 12),
            html=(f'<div style="transform:rotate({bearing:.0f}deg);font:bold {size:.0f}px/24px '
                  f'sans-serif;color:#fff;text-shadow:0 0 3px #000;width:24px;'
                  f'text-align:center">&#8593;</div>')),
            tooltip=f"{u[i]:+.2f} m/s").add_to(g)
    g.add_to(m)
    views.append(("speed", "Akıntı hızı |u|", g, SPEED_COLORS, 0, vmax,
                  "Akıntı hızı |u| [m/s]"))

    # --- enerji maliyeti (tüm türler; seçili tür listede önce)
    order = [selected_species] + [k for k in habitats if k != selected_species]
    cm_cost = LinearColormap(COST_COLORS, vmin=0, vmax=100)
    for key in order:
        res = habitats[key]
        ec = res.array("energy_cost")
        g = folium.FeatureGroup(name=f"Enerji — {res.species.name_tr}", control=False)
        _polygons(g, shapes, ec, cm_cost,
                  lambda i, r=res, e=ec: base_tip(i) +
                  f"<br><b>{r.species.name_tr}</b>: maliyet {e[i]:.0f}/100"
                  + ("" if r.cells[i].passable else " ⛔ geçilemez"))
        g.add_to(m)
        views.append((f"cost_{key}", f"Enerji maliyeti — {res.species.name_tr}", g,
                      COST_COLORS, 0, 100, f"Enerji maliyeti — {res.species.name_tr}"))

    # --- HUS (seçili tür)
    sel = habitats[selected_species]
    hsi = sel.array("hsi")
    cm_hsi = LinearColormap(HSI_COLORS, vmin=0, vmax=100)
    g = folium.FeatureGroup(name="HUS", control=False)
    _polygons(g, shapes, hsi, cm_hsi,
              lambda i: base_tip(i) + f"<br>T = {sel.cells[i].temperature_c:.1f} °C"
              f"<br>HUS = <b>{hsi[i]:.0f}</b>/100")
    g.add_to(m)
    views.append(("hsi", f"Habitat uygunluğu — {sel.species.name_tr}", g, HSI_COLORS,
                  0, 100, f"Habitat uygunluk skoru — {sel.species.name_tr}"))

    # --- işaret katmanları (katman kontrolünde)
    sh = sel.array("shelter")
    lyr_sh = folium.FeatureGroup(name="Sığınak / dinlenme noktaları", show=True)
    for i in _local_maxima(sh, shelter_threshold, min_sep=max(3, geo.n_cells // 15))[:8]:
        folium.CircleMarker(
            shapes[i].center, radius=7 + sh[i] / 8, color="#fff", weight=2,
            fill=True, fill_color="#7b3294", fill_opacity=0.9, pane="isaretler",
            tooltip=f"Sığınak {sh[i]:.0f}/100",
            popup=folium.Popup(
                f"<b>Sığınak potansiyeli {sh[i]:.0f}/100</b><br>{base_tip(i)}<br>"
                f"{sel.species.name_tr} enerji maliyeti: {sel.cells[i].energy_cost:.0f}",
                max_width=240)).add_to(lyr_sh)
    lyr_sh.add_to(m)

    lyr_lbl = folium.FeatureGroup(name="Kesit adları", show=True)
    for x0, name in geo.labels:
        lat, lon = mapper.latlon_at(x0 / geo.length)
        folium.CircleMarker([float(lat), float(lon)], radius=3, color="#222", weight=1,
                            fill=True, fill_color="#fff", fill_opacity=1, pane="isaretler",
                            tooltip=html.escape(name)).add_to(lyr_lbl)
    lyr_lbl.add_to(m)

    if conditions is not None:
        from adapters.stations import STATION_BY_KEY
        lyr_st = folium.FeatureGroup(name="Veri istasyonları", show=True)
        for k, o in conditions.stations.items():
            st = STATION_BY_KEY.get(k)
            if not st:
                continue
            rows = "".join(f"<tr><td>{fname}</td><td>{getattr(o, fname)}</td></tr>"
                           for fname in o.FIELDS if getattr(o, fname) is not None)
            folium.CircleMarker(
                [st.lat, st.lon], radius=8, color="#fff", weight=2, fill=True,
                fill_color="#1565c0", fill_opacity=1, pane="isaretler", tooltip=html.escape(st.name),
                popup=folium.Popup(f"<b>{html.escape(st.name)}</b>"
                                   f"<table style='font-size:12px'>{rows}</table>",
                                   max_width=260)).add_to(lyr_st)
        lyr_st.add_to(m)

    folium.LayerControl(position="topright", collapsed=True).add_to(m)

    # --- bilgi paneli + gösterim seçici + lejant
    info = ""
    if conditions is not None:
        fc = conditions.forcing
        src = {"live": "Canlı (Open-Meteo)", "offline": "Çevrimdışı senaryo",
               "offline-fallback": "Çevrimdışı (otomatik fallback)"}[conditions.source]
        scen = f" — {conditions.scenario}" if conditions.scenario else ""
        info = (f"<div><b>Veri:</b> {src}{html.escape(scen)}</div>"
                f"<div><b>Zorlama:</b> {html.escape(fc.explanation)}</div>")
    options = "".join(f'<option value="{v[0]}">{html.escape(v[1])}</option>' for v in views)
    panel = f"""
<style>
 #bz-panel{{position:fixed;top:10px;left:10px;z-index:1000;width:min(330px,calc(100vw - 80px));
   background:rgba(255,255,255,.95);border-radius:10px;box-shadow:0 2px 10px rgba(0,0,0,.3);
   font:13px/1.4 system-ui,-apple-system,sans-serif;color:#222}}
 #bz-panel summary{{cursor:pointer;padding:9px 12px;font-weight:700;font-size:14px;list-style:none}}
 #bz-panel summary::-webkit-details-marker{{display:none}}
 #bz-panel summary:after{{content:" ▾";color:#888}}
 #bz-panel details[open] summary:after{{content:" ▴"}}
 #bz-body{{padding:0 12px 10px}}
 #bz-body div{{margin-top:4px}}
 #bz-view{{width:100%;margin:6px 0 2px;padding:6px;font-size:14px;border-radius:6px;border:1px solid #bbb}}
 #bz-note{{color:#666;font-size:11px}}
 #bz-legend{{position:fixed;bottom:48px;left:10px;z-index:1000;background:rgba(255,255,255,.95);
   border-radius:8px;padding:6px 10px;box-shadow:0 1px 6px rgba(0,0,0,.3);
   font:12px system-ui,sans-serif;width:min(240px,60vw)}}
 #bz-bar{{height:10px;border-radius:3px;margin:4px 0 2px}}
 #bz-ticks{{display:flex;justify-content:space-between;color:#444}}
 .leaflet-control-attribution{{font-size:9px!important;max-width:55vw;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}}
 .leaflet-bottom.leaflet-left .leaflet-control-scale{{margin-bottom:6px}}
</style>
<div id="bz-panel"><details open>
 <summary>İstanbul Boğazı — akıntı & habitat</summary>
 <div id="bz-body">
  <label for="bz-view"><b>Gösterim</b></label>
  <select id="bz-view">{options}</select>
  <div>Seçili tür: <b>{html.escape(sel.species.name_tr)}</b> (<i>{html.escape(sel.species.latin)}</i>),
       davranış: {html.escape(sel.behaviour)}</div>
  {info}
  <div id="bz-note">Kesit ortalamalı tek katmanlı model; alt (kuzeye) akıntı temsil edilmez.
   Batimetri ve tür parametreleri yaklaşıktır. Mor daireler: sığınak noktaları,
   mavi daireler: veri istasyonları.</div>
 </div></details></div>
<div id="bz-legend"><div id="bz-title"></div><div id="bz-bar"></div><div id="bz-ticks"></div></div>
"""
    m.get_root().html.add_child(folium.Element(panel))

    view_js = {v[0]: {"layer": v[2].get_name(), "colors": v[3], "vmin": v[4],
                      "vmax": v[5], "title": v[6]} for v in views}
    script = f"""
document.addEventListener("DOMContentLoaded", function() {{
  var map = {m.get_name()};
  var views = {json.dumps(view_js, ensure_ascii=False)};
  var layers = {{}};
  for (var k in views) {{ layers[k] = eval(views[k].layer); }}
  function fmt(v) {{ return (Math.abs(v) >= 10 ? v.toFixed(0) : v.toFixed(1)); }}
  function show(id) {{
    for (var k in layers) {{
      if (k === id) {{ if (!map.hasLayer(layers[k])) map.addLayer(layers[k]); }}
      else if (map.hasLayer(layers[k])) map.removeLayer(layers[k]);
    }}
    var v = views[id];
    document.getElementById('bz-title').textContent = v.title;
    document.getElementById('bz-bar').style.background =
      'linear-gradient(to right,' + v.colors.join(',') + ')';
    var t = '';
    for (var i = 0; i <= 4; i++) t += '<span>' + fmt(v.vmin + (v.vmax - v.vmin) * i / 4) + '</span>';
    document.getElementById('bz-ticks').innerHTML = t;
  }}
  var sel = document.getElementById('bz-view');
  sel.addEventListener('change', function() {{ show(sel.value); }});
  ['bz-panel','bz-legend'].forEach(function(id) {{
    var el = document.getElementById(id);
    L.DomEvent.disableClickPropagation(el); L.DomEvent.disableScrollPropagation(el);
  }});
  if (window.innerWidth < 600) document.querySelector('#bz-panel details').removeAttribute('open');
  L.control.zoom({{position: 'bottomright'}}).addTo(map);
  show('speed');
  map.fitBounds({json.dumps([[40.995, 28.985], [41.235, 29.135]])});
}});
"""
    m.get_root().script.add_child(folium.Element(script))
    if out_path:
        m.save(out_path)
    return m
