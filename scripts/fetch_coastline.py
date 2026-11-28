"""
OpenStreetMap kıyı çizgisini (natural=coastline) İstanbul Boğazı için Overpass API'den çeker.

Çıktı: src/bogazdeney/data/bosphorus_coastline.json
  {"source": "...", "retrieved_at": "...", "bbox": [...], "ways": [[[lat, lon], ...], ...]}

OSM kuralı: kıyı yolu boyunca ilerlerken kara SOLDA, su SAĞDA kalır.
Veri © OpenStreetMap katkıcıları, ODbL 1.0.

Kullanım: python scripts/fetch_coastline.py
"""
import json
import os
import sys
import time
import urllib.parse
import urllib.request
from datetime import datetime, timezone

BBOX = (40.985, 28.94, 41.265, 29.19)   # güney, batı, kuzey, doğu
ENDPOINTS = ["https://overpass-api.de/api/interpreter",
             "https://overpass.kumi.systems/api/interpreter",
             "https://overpass.private.coffee/api/interpreter"]
QUERY = f'[out:json][timeout:90];way["natural"="coastline"]({",".join(map(str, BBOX))});out geom;'
OUT = os.path.join(os.path.dirname(__file__), "..", "src", "bogazdeney", "data",
                   "bosphorus_coastline.json")


def main() -> int:
    body = urllib.parse.urlencode({"data": QUERY}).encode()
    last = None
    for url in ENDPOINTS:
        for attempt in range(2):
            try:
                req = urllib.request.Request(url, data=body,
                                             headers={"User-Agent": "bogazdeney/0.3 (github.com/fizkall/bogazdeney)"})
                with urllib.request.urlopen(req, timeout=120) as r:
                    data = json.loads(r.read().decode("utf-8"))
                ways = [[[round(p["lat"], 6), round(p["lon"], 6)] for p in el["geometry"]]
                        for el in data.get("elements", []) if el.get("type") == "way" and el.get("geometry")]
                if not ways:
                    raise RuntimeError("boş yanıt")
                out = {"source": "OpenStreetMap natural=coastline via Overpass API",
                       "endpoint": url, "license": "ODbL 1.0 — © OpenStreetMap katkıcıları",
                       "osm_base": data.get("osm3s", {}).get("timestamp_osm_base"),
                       "retrieved_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                       "bbox": list(BBOX), "ways": ways}
                with open(OUT, "w", encoding="utf-8") as fh:
                    json.dump(out, fh, separators=(",", ":"))
                print(f"{len(ways)} yol, {sum(map(len, ways))} nokta → {OUT}")
                return 0
            except Exception as exc:  # noqa: BLE001
                last = exc
                print(f"{url} deneme {attempt + 1}: {exc}", file=sys.stderr)
                time.sleep(5)
    print(f"Kıyı verisi alınamadı: {last}", file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(main())
