"""
Live data connectors for LogiCrisis.

Sources
  1. Open-Meteo        no key        weather for the 10 cities
  2. OpenWeatherMap    optional key  OPENWEATHERMAP_API_KEY, replaces Open-Meteo
  3. Frankfurter/ECB   no key        USD/INR vs its 90-day average
  4. GDELT             no key        Indian freight and port news (rate limited)
  5. NewsAPI           optional key  NEWS_API_KEY, backs up GDELT
  6. GDACS (UN/EC)     no key        floods, cyclones, earthquakes
  7. FRED              no key        Brent crude, a proxy for fuel cost

A source that fails never blocks an episode and never yields invented values;
it contributes nothing and is listed with its error in LiveContext.source_status.
"""
from __future__ import annotations
import math
import os
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Optional

try:
    import requests
    _REQUESTS_OK = True
except ImportError:
    _REQUESTS_OK = False

from .models import Disruption, DisruptionType

# ── City topology (matches world.py) ─────────────────────────────────────────

_CITIES = [
    "Mumbai", "Delhi", "Kolkata", "Chennai", "Bangalore",
    "Hyderabad", "Pune", "Ahmedabad", "Jaipur", "Surat",
]

# Open-Meteo / lat-lon for each city
_CITY_COORDS: dict[str, tuple[float, float]] = {
    "Mumbai":    (19.0760, 72.8777),
    "Delhi":     (28.6139, 77.2090),
    "Kolkata":   (22.5726, 88.3639),
    "Chennai":   (13.0827, 80.2707),
    "Bangalore": (12.9716, 77.5946),
    "Hyderabad": (17.3850, 78.4867),
    "Pune":      (18.5204, 73.8567),
    "Ahmedabad": (23.0225, 72.5714),
    "Jaipur":    (26.9124, 75.7873),
    "Surat":     (21.1702, 72.8311),
}

_CITY_ROUTES: dict[str, list[str]] = {
    "Mumbai":    ["Mumbai-Pune", "Mumbai-Ahmedabad", "Mumbai-Surat"],
    "Delhi":     ["Delhi-Jaipur", "Delhi-Ahmedabad"],
    "Kolkata":   ["Kolkata-Hyderabad"],
    "Chennai":   ["Chennai-Bangalore", "Chennai-Hyderabad"],
    "Bangalore": ["Chennai-Bangalore", "Bangalore-Hyderabad", "Bangalore-Pune"],
    "Hyderabad": ["Chennai-Hyderabad", "Bangalore-Hyderabad", "Pune-Hyderabad"],
    "Pune":      ["Mumbai-Pune", "Bangalore-Pune", "Pune-Hyderabad"],
    "Ahmedabad": ["Mumbai-Ahmedabad", "Delhi-Ahmedabad", "Ahmedabad-Surat", "Ahmedabad-Jaipur"],
    "Jaipur":    ["Delhi-Jaipur", "Ahmedabad-Jaipur"],
    "Surat":     ["Mumbai-Surat", "Ahmedabad-Surat"],
}

# Regions for each city
_CITY_REGION: dict[str, str] = {
    "Mumbai": "West", "Pune": "West", "Surat": "West", "Ahmedabad": "West",
    "Delhi": "North", "Jaipur": "North",
    "Kolkata": "East",
    "Chennai": "South", "Bangalore": "South", "Hyderabad": "South",
}


# ── Typed result objects ──────────────────────────────────────────────────────

@dataclass
class WeatherAlert:
    city: str
    region: str
    condition: str          # e.g. "Heavy Rain", "Thunderstorm"
    severity: int           # 1-5
    temp_celsius: float
    humidity_pct: int
    wind_kmh: float
    disrupts_routes: list[str]
    source: str             # "open_meteo" or "openweathermap"
    description: str        # human-readable for agent prompt

    def to_disruption(self) -> Disruption:
        dtype = DisruptionType.FLOOD if any(
            w in self.condition.lower() for w in ("rain", "flood", "cyclone")) else DisruptionType.ROAD_CLOSURE
        return Disruption(
            disruption_type=dtype,
            severity=self.severity,
            affected_nodes=[self.city],
            affected_routes=self.disrupts_routes[:2],
            turns_remaining=self.severity,
        )


@dataclass
class CurrencySignal:
    pair: str               # e.g. "USD/INR"
    rate: float
    baseline: float
    swing_pct: float
    severity: int           # 1-5
    affected_ports: list[str]
    description: str        # human-readable for agent prompt
    shock_active: bool

    def to_disruption(self) -> Optional[Disruption]:
        if not self.shock_active:
            return None
        return Disruption(
            disruption_type=DisruptionType.PORT_STRIKE,
            severity=self.severity,
            affected_nodes=self.affected_ports,
            affected_routes=[],
            turns_remaining=self.severity + 1,
        )


@dataclass
class ConflictSignal:
    source: str             # "gdelt" or "newsapi"
    affected_cities: list[str]
    severity: int           # 1-5
    keywords_found: list[str]
    description: str        # human-readable for agent prompt

    def to_disruption(self) -> Optional[Disruption]:
        if not self.affected_cities:
            return None
        return Disruption(
            disruption_type=DisruptionType.ROAD_CLOSURE,
            severity=self.severity,
            affected_nodes=self.affected_cities,
            affected_routes=[],
            turns_remaining=3,
        )


@dataclass
class CommoditySignal:
    commodity: str          # e.g. "Crude Oil"
    price_usd: float
    baseline_usd: float
    change_pct: float
    impact: str             # "transport_cost_up" / "transport_cost_down"
    description: str        # human-readable for agent prompt


@dataclass
class LiveContext:
    """
    Aggregated API data passed directly into agent observation text.
    Agents read this and reason about it in their actions.
    """
    weather_alerts: list[WeatherAlert] = field(default_factory=list)
    currency_signal: Optional[CurrencySignal] = None
    conflict_signal: Optional[ConflictSignal] = None
    commodity_signal: Optional[CommoditySignal] = None
    fetch_timestamp: str = ""
    source_status: list["SourceStatus"] = field(default_factory=list)

    def to_prompt_lines(self) -> list[str]:
        """Convert live data into human-readable lines for agent observation."""
        lines = []
        if self.weather_alerts:
            lines.append(f"LIVE WEATHER ALERTS ({len(self.weather_alerts)} cities affected):")
            for a in self.weather_alerts[:4]:   # cap to 4 to avoid prompt bloat
                lines.append(f"  - {a.city} ({a.region}): {a.description}")

        if self.currency_signal and self.currency_signal.shock_active:
            lines.append(f"LIVE CURRENCY SIGNAL: {self.currency_signal.description}")

        if self.conflict_signal and self.conflict_signal.affected_cities:
            lines.append(f"LIVE CONFLICT SIGNAL: {self.conflict_signal.description}")

        if self.commodity_signal:
            lines.append(f"LIVE COMMODITY SIGNAL: {self.commodity_signal.description}")

        return lines

    def is_empty(self) -> bool:
        return (not self.weather_alerts
                and (self.currency_signal is None or not self.currency_signal.shock_active)
                and (self.conflict_signal is None or not self.conflict_signal.affected_cities)
                and self.commodity_signal is None)


# ── Shared plumbing: HTTP, per-source status, cache ──────────────────────────

_WINDOW_DAYS = 90          # rolling baseline window for currency and oil
_CACHE_TTL_SEC = int(os.environ.get("LIVE_DATA_TTL_SEC") or 600)


def _get(url: str, params: dict | None = None, timeout: float = 6.0):
    if not _REQUESTS_OK:
        raise RuntimeError("the 'requests' package is not installed")
    resp = requests.get(url, params=params, timeout=timeout)
    resp.raise_for_status()
    return resp


def _short_error(exc: Exception) -> str:
    """One-line reason that never echoes the URL (query strings can hold API keys)."""
    status = getattr(getattr(exc, "response", None), "status_code", None)
    if status == 429:
        return "rate limited (HTTP 429)"
    if status in (401, 403):
        return f"key rejected or access denied (HTTP {status})"
    if status:
        return f"HTTP {status}"
    name = type(exc).__name__
    if "Timeout" in name:
        return "timed out"
    if "Connection" in name:
        return "connection failed"
    return name if not isinstance(exc, RuntimeError) else str(exc)


@dataclass
class SourceStatus:
    """What actually happened when a source was called — shown in the UI as-is."""
    name: str
    state: str          # "ok" | "error" | "no_key"
    detail: str
    latency_ms: int = 0

    def to_dict(self) -> dict:
        return {"name": self.name, "state": self.state,
                "detail": self.detail, "latency_ms": self.latency_ms}


def _bounded(value: float, steps: tuple[float, ...]) -> int:
    """Map a magnitude onto severity 1..5 using ascending thresholds."""
    return min(5, 1 + sum(1 for s in steps if value >= s))


# ── 1. Open-Meteo (no key) ───────────────────────────────────────────────────

class OpenMeteoConnector:
    """Current weather for all 10 cities in a single batched request."""

    name = "Open-Meteo (weather)"
    _URL = "https://api.open-meteo.com/v1/forecast"

    # WMO weather code → (condition, severity, disrupts_routes)
    _WMO_CODES = {
        45: ("Dense Fog", 2, True),          48: ("Thick Fog", 3, True),
        53: ("Moderate Drizzle", 1, False),  55: ("Heavy Drizzle", 2, True),
        61: ("Light Rain", 1, False),        63: ("Moderate Rain", 2, True),
        65: ("Heavy Rain", 3, True),         67: ("Heavy Freezing Rain", 4, True),
        73: ("Moderate Snow", 3, True),      75: ("Heavy Snow", 4, True),
        # Rain showers — how monsoon rain is usually reported
        80: ("Light Rain Showers", 1, False), 81: ("Moderate Rain Showers", 2, True),
        82: ("Violent Rain Showers", 4, True),
        95: ("Thunderstorm", 4, True),       96: ("Hail Storm", 4, True),
        99: ("Heavy Thunderstorm with Hail", 5, True),
    }

    def fetch(self) -> tuple[list[WeatherAlert], str]:
        data = _get(self._URL, {
            "latitude":  ",".join(str(_CITY_COORDS[c][0]) for c in _CITIES),
            "longitude": ",".join(str(_CITY_COORDS[c][1]) for c in _CITIES),
            "current": "temperature_2m,relative_humidity_2m,wind_speed_10m,weather_code",
            "wind_speed_unit": "kmh", "timezone": "Asia/Kolkata", "forecast_days": 1,
        }).json()
        rows = data if isinstance(data, list) else [data]
        alerts = [a for city, row in zip(_CITIES, rows) if (a := self._parse(city, row))]
        temps = ", ".join(f"{c} {r['current']['temperature_2m']:.0f}°C"
                          for c, r in list(zip(_CITIES, rows))[:3])
        return alerts, f"{len(rows)} cities, {len(alerts)} weather alerts ({temps}, …)"

    def _parse(self, city: str, data: dict) -> Optional[WeatherAlert]:
        current = data.get("current", {})
        condition, severity, disrupts = self._WMO_CODES.get(
            current.get("weather_code", 0), ("Clear", 0, False))
        if not disrupts:
            return None
        temp = current.get("temperature_2m", 25.0)
        wind = current.get("wind_speed_10m", 0.0)
        routes = _CITY_ROUTES.get(city, [])
        return WeatherAlert(
            city=city, region=_CITY_REGION.get(city, "Unknown"),
            condition=condition, severity=severity, temp_celsius=temp,
            humidity_pct=int(current.get("relative_humidity_2m", 60)), wind_kmh=wind,
            disrupts_routes=routes, source="open_meteo",
            description=(f"{condition} (severity={severity}) — temp {temp:.0f}C, "
                         f"wind {wind:.0f}km/h. Routes at risk: {routes[:2]}"),
        )


# ── 2. OpenWeatherMap (optional free key) ────────────────────────────────────

class OpenWeatherMapConnector:
    """Used instead of Open-Meteo when OPENWEATHERMAP_API_KEY is set."""

    name = "OpenWeatherMap (weather)"
    _URL = "https://api.openweathermap.org/data/2.5/weather"

    def __init__(self) -> None:
        # 'scaler_weather' is the older name for the same key
        self.api_key = (os.environ.get("OPENWEATHERMAP_API_KEY")
                        or os.environ.get("scaler_weather", ""))

    def is_available(self) -> bool:
        return bool(self.api_key) and not self.api_key.startswith("your_")

    def fetch(self) -> tuple[list[WeatherAlert], str]:
        def one(city: str):
            return city, _get(self._URL, {"q": f"{city},IN", "appid": self.api_key,
                                          "units": "metric"}).json()
        with ThreadPoolExecutor(max_workers=5) as pool:
            rows = list(pool.map(one, _CITIES))
        alerts = [a for city, row in rows if (a := self._parse(city, row))]
        return alerts, f"{len(rows)} cities, {len(alerts)} weather alerts"

    def _parse(self, city: str, data: dict) -> Optional[WeatherAlert]:
        w = (data.get("weather") or [{}])[0]
        wid = w.get("id", 800)
        if 200 <= wid <= 232:
            condition, severity = "Thunderstorm", 4
        elif 502 <= wid <= 531:
            condition, severity = "Heavy Rain", 3
        elif 500 <= wid <= 501:
            condition, severity = "Moderate Rain", 2
        elif wid == 781:
            condition, severity = "Tornado", 5
        elif wid in (741, 762, 771):       # fog, ash, squall (plain haze is not a disruption)
            condition, severity = "Dense Fog", 2
        else:
            return None
        main, wind = data.get("main", {}), data.get("wind", {})
        temp = main.get("temp", 25.0)
        routes = _CITY_ROUTES.get(city, [])
        return WeatherAlert(
            city=city, region=_CITY_REGION.get(city, "Unknown"),
            condition=condition, severity=severity, temp_celsius=temp,
            humidity_pct=main.get("humidity", 60), wind_kmh=wind.get("speed", 0) * 3.6,
            disrupts_routes=routes, source="openweathermap",
            description=(f"{condition} ({w.get('description', '')}, severity={severity}) — "
                         f"temp {temp:.0f}C. Routes at risk: {routes[:2]}"),
        )


# ── 3. Frankfurter / ECB (no key) ────────────────────────────────────────────

class ExchangeRateConnector:
    """
    USD/INR against its own 90-day average. A fixed baseline goes stale (83.5 was
    right in 2024 and would report a permanent 'shock' today), a rolling one does not.
    """

    name = "Frankfurter / ECB (USD-INR)"
    _URL = "https://api.frankfurter.dev/v1"
    _SHOCK_PCT = 3.0

    def fetch(self) -> tuple[CurrencySignal, str]:
        start = (datetime.now(timezone.utc) - timedelta(days=_WINDOW_DAYS)).date()
        rates = _get(f"{self._URL}/{start}..", {"base": "USD", "symbols": "INR"}).json()["rates"]
        series = [rates[d]["INR"] for d in sorted(rates)]
        signal = self._parse(series[-1], sum(series) / len(series))
        return signal, f"₹{signal.rate:.2f} per $ ({signal.swing_pct:+.1f}% vs 90-day average)"

    def _parse(self, rate: float, baseline: float) -> CurrencySignal:
        swing = (rate - baseline) / baseline * 100
        shock = abs(swing) >= self._SHOCK_PCT
        desc = f"INR at {rate:.2f}/USD ({swing:+.1f}% vs 90-day average)"
        if shock:
            direction = "depreciation" if swing > 0 else "appreciation"
            desc += (f". INR {direction} → import tariff pressure on port cargo. "
                     "Customs Broker: consider a bypass.")
        else:
            desc += " — stable, no tariff shock."
        return CurrencySignal(
            pair="USD/INR", rate=rate, baseline=round(baseline, 2),
            swing_pct=round(swing, 2),
            severity=_bounded(abs(swing), (4, 6, 8, 12)) if shock else 0,
            affected_ports=["Mumbai", "Chennai", "Kolkata"] if shock else [],
            description=desc, shock_active=shock,
        )


# ── 4. GDELT (no key) and NewsAPI (optional free key) ────────────────────────

_NEWS_KEYWORDS = ["strike", "protest", "blockade", "riot", "clash",
                  "flood", "landslide", "accident", "closure"]
_NEWS_SEVERITY = {4: ["riot", "violence", "blockade"],
                  3: ["strike", "protest", "closure"],
                  2: ["flood", "accident", "landslide"]}


def _signal_from_headlines(source: str, titles: list[str]) -> ConflictSignal:
    """
    A city counts as affected only when the SAME headline names the city and a
    disruption keyword. Matching over all headlines joined together would tag
    Mumbai because of an unrelated story about a strike elsewhere.
    """
    affected: list[str] = []
    keywords: list[str] = []
    for title in (t.lower() for t in titles if t):
        hits = [k for k in _NEWS_KEYWORDS if re.search(rf"\b{k}", title)]
        if not hits:
            continue
        cities = [c for c in _CITIES if c.lower() in title
                  or (c == "Bangalore" and "bengaluru" in title)]
        if cities:
            affected += [c for c in cities if c not in affected]
            keywords += [k for k in hits if k not in keywords]
    severity = max((s for s, kws in _NEWS_SEVERITY.items()
                    if any(k in keywords for k in kws)), default=1) if affected else 0
    desc = (f"{source.upper()}: {len(titles)} headlines; disruption reported near "
            f"{affected[:4]} ({keywords[:4]}), severity={severity}."
            if affected else f"{source.upper()}: {len(titles)} headlines, no city disruption.")
    return ConflictSignal(source=source, affected_cities=affected[:4], severity=severity,
                          keywords_found=keywords[:5], description=desc)


class GDELTConnector:
    """Global news index. Allows about one request every 5 s per IP, hence the cache."""

    name = "GDELT (news)"
    _URL = "https://api.gdeltproject.org/api/v2/doc/doc"

    def fetch(self) -> tuple[ConflictSignal, str]:
        data = _get(self._URL, {
            "query": '(strike OR blockade OR flood OR closure) (port OR highway OR freight) sourcecountry:IN',
            "mode": "artlist", "maxrecords": "50", "format": "json", "timespan": "2d",
        }, timeout=12).json()
        signal = _signal_from_headlines("gdelt", [a.get("title", "") for a in data.get("articles", [])])
        return signal, signal.description


class NewsAPIConnector:
    name = "NewsAPI (news)"
    _URL = "https://newsapi.org/v2/everything"

    def __init__(self) -> None:
        self.api_key = os.environ.get("NEWS_API_KEY", "")

    def is_available(self) -> bool:
        return bool(self.api_key) and not self.api_key.startswith("your_")

    def fetch(self) -> tuple[ConflictSignal, str]:
        data = _get(self._URL, {
            "q": "India AND (strike OR blockade OR flood OR closure) AND (port OR freight OR highway)",
            "language": "en", "sortBy": "publishedAt", "pageSize": 50, "apiKey": self.api_key,
        }, timeout=8).json()
        signal = _signal_from_headlines("newsapi", [a.get("title") or "" for a in data.get("articles", [])])
        return signal, signal.description


# ── 5. GDACS — UN/EC disaster alerts (no key) ────────────────────────────────

class GDACSConnector:
    """Floods, cyclones and earthquakes currently affecting India."""

    name = "GDACS (disasters)"
    _URL = "https://www.gdacs.org/gdacsapi/api/events/geteventlist/SEARCH"
    _TYPES = {"FL": "Flood", "TC": "Tropical Cyclone", "EQ": "Earthquake"}
    _SEVERITY = {"green": 2, "orange": 4, "red": 5}
    _RADIUS_KM = 300

    def fetch(self) -> tuple[list[WeatherAlert], str]:
        today = datetime.now(timezone.utc).date()
        resp = _get(self._URL, {
            "country": "India", "eventlist": ";".join(self._TYPES),
            "fromDate": str(today - timedelta(days=14)), "toDate": str(today + timedelta(days=1)),
        }, timeout=15)
        features = resp.json().get("features", []) if resp.content else []
        current = [f for f in features
                   if str(f.get("properties", {}).get("iscurrent")).lower() == "true"]
        alerts = [a for f in current for a in self._parse(f)]
        return alerts, f"{len(current)} active India event(s), {len(alerts)} near network cities"

    def _parse(self, feature: dict) -> list[WeatherAlert]:
        props = feature.get("properties", {})
        coords = feature.get("geometry", {}).get("coordinates") or []
        if len(coords) < 2 or not isinstance(coords[0], (int, float)):
            return []
        lon, lat = coords[:2]
        kind = self._TYPES.get(props.get("eventtype"), "Disaster")
        severity = self._SEVERITY.get(str(props.get("alertlevel")).lower(), 2)
        out = []
        for city, (clat, clon) in _CITY_COORDS.items():
            dist = _distance_km(lat, lon, clat, clon)
            if dist > self._RADIUS_KM:
                continue
            out.append(WeatherAlert(
                city=city, region=_CITY_REGION.get(city, "Unknown"), condition=kind,
                severity=severity, temp_celsius=0.0, humidity_pct=0, wind_kmh=0.0,
                disrupts_routes=_CITY_ROUTES.get(city, []), source="gdacs",
                description=f"GDACS {props.get('alertlevel')} alert: {kind} {dist:.0f} km from {city}.",
            ))
        return out


def _distance_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    p1, p2 = math.radians(lat1), math.radians(lat2)
    h = (math.sin((p2 - p1) / 2) ** 2
         + math.cos(p1) * math.cos(p2) * math.sin(math.radians(lon2 - lon1) / 2) ** 2)
    return 2 * 6371 * math.asin(math.sqrt(h))


# ── 6. FRED — Brent crude (no key) ───────────────────────────────────────────

class OilPriceConnector:
    """
    Daily Brent crude from the St. Louis Fed. Replaces the World Bank PLOGORE
    indicator, which the World Bank API rejects as an invalid value.
    """

    name = "FRED (Brent crude)"
    _URL = "https://fred.stlouisfed.org/graph/fredgraph.csv"

    def fetch(self) -> tuple[CommoditySignal, str]:
        start = (datetime.now(timezone.utc) - timedelta(days=_WINDOW_DAYS)).date()
        text = _get(self._URL, {"id": "DCOILBRENTEU", "cosd": str(start)}, timeout=8).text
        series = []
        for line in text.splitlines()[1:]:
            day, _, value = line.partition(",")
            try:
                series.append((day, float(value)))
            except ValueError:
                continue                       # FRED leaves holidays blank
        if not series:
            raise RuntimeError("no price rows returned")
        day, price = series[-1]
        signal = self._parse(price, sum(v for _, v in series) / len(series))
        return signal, (f"Brent ${price:.2f}/bbl on {day} "
                        f"({signal.change_pct:+.1f}% vs 90-day average)")

    def _parse(self, price: float, baseline: float) -> CommoditySignal:
        change = (price - baseline) / baseline * 100
        impact = ("transport_cost_up" if change > 5
                  else "transport_cost_down" if change < -5 else "stable")
        advice = {"transport_cost_up": "Fuel costs rising — factor a surcharge into bids.",
                  "transport_cost_down": "Fuel costs falling — room for lower bids.",
                  "stable": "Fuel costs stable."}[impact]
        return CommoditySignal(
            commodity="Brent Crude", price_usd=price, baseline_usd=round(baseline, 2),
            change_pct=round(change, 1), impact=impact,
            description=f"Brent at ${price:.1f}/bbl ({change:+.1f}% vs 90-day average). {advice}",
        )


# ── Aggregator ───────────────────────────────────────────────────────────────

_cache_lock = threading.Lock()
_cached: tuple[float, "LiveContext"] | None = None


class LiveDataConnector:
    """
    Calls every source in parallel and returns one LiveContext.

    A failed source contributes no signal and is reported in `source_status`;
    nothing is ever replaced with made-up values. Results are cached for
    LIVE_DATA_TTL_SEC so an episode start never hammers the upstream APIs.
    """

    def __init__(self) -> None:
        self.open_meteo = OpenMeteoConnector()
        self.owm        = OpenWeatherMapConnector()
        self.exchange   = ExchangeRateConnector()
        self.gdelt      = GDELTConnector()
        self.newsapi    = NewsAPIConnector()
        self.gdacs      = GDACSConnector()
        self.commodity  = OilPriceConnector()

    def get_live_context(self, refresh: bool = False) -> LiveContext:
        global _cached
        if _cached and not refresh:
            failed = any(s.state == "error" for s in _cached[1].source_status)
            ttl = min(60, _CACHE_TTL_SEC) if failed else _CACHE_TTL_SEC   # retry failures sooner
            if time.monotonic() - _cached[0] >= ttl and not _cache_lock.locked():
                # Serve the last snapshot now and refresh behind it (GDELT can take 15 s)
                threading.Thread(target=self.get_live_context, args=(True,), daemon=True).start()
            return _cached[1]
        with _cache_lock:          # concurrent first callers wait for one fetch, then share it
            if _cached and not refresh:
                return _cached[1]
            ctx = self._fetch_all()
            _cached = (time.monotonic(), ctx)
            return ctx

    def _fetch_all(self) -> LiveContext:
        sources = [self.open_meteo, self.exchange, self.gdacs, self.gdelt, self.commodity]
        keyed = [self.owm, self.newsapi]
        sources += [s for s in keyed if s.is_available()]

        with ThreadPoolExecutor(max_workers=len(sources)) as pool:
            results = dict(zip((s.name for s in sources), pool.map(self._call, sources)))

        def value(source, default=None):
            return results.get(source.name, (None, None))[0] or default

        status = [results[s.name][1] for s in sources]
        status += [SourceStatus(s.name, "no_key", "optional key not set")
                   for s in keyed if not s.is_available()]

        # OpenWeatherMap wins when it answered, otherwise the keyless source
        weather = value(self.owm) if results.get(self.owm.name, (None,))[0] is not None \
            else value(self.open_meteo)
        best: dict[str, WeatherAlert] = {}
        for alert in (weather or []) + value(self.gdacs, []):
            if alert.city not in best or alert.severity > best[alert.city].severity:
                best[alert.city] = alert

        conflicts = [c for c in (value(self.gdelt), value(self.newsapi)) if c]
        return LiveContext(
            weather_alerts=list(best.values()),
            currency_signal=value(self.exchange),
            conflict_signal=max(conflicts, key=lambda c: len(c.affected_cities), default=None),
            commodity_signal=value(self.commodity),
            fetch_timestamp=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            source_status=status,
        )

    @staticmethod
    def _call(source):
        start = time.monotonic()
        try:
            value, detail = source.fetch()
            state = "ok"
        except Exception as exc:
            value, detail, state = None, _short_error(exc), "error"
        ms = int((time.monotonic() - start) * 1000)
        return value, SourceStatus(source.name, state, detail, ms)

    def get_all_disruptions(self) -> dict:
        ctx = self.get_live_context()
        cur, con, oil = ctx.currency_signal, ctx.conflict_signal, ctx.commodity_signal
        return {
            "weather_alerts": [
                {"city": a.city, "condition": a.condition, "severity": a.severity,
                 "routes_at_risk": a.disrupts_routes, "source": a.source}
                for a in ctx.weather_alerts
            ],
            "currency": {
                "pair": cur.pair, "rate": cur.rate, "swing_pct": cur.swing_pct,
                "shock_active": cur.shock_active, "severity": cur.severity,
            } if cur else None,
            "conflict": {
                "source": con.source, "affected_cities": con.affected_cities,
                "severity": con.severity, "keywords": con.keywords_found,
            } if con else None,
            "commodity": {
                "name": oil.commodity, "price_usd": oil.price_usd,
                "change_pct": oil.change_pct, "impact": oil.impact,
            } if oil else None,
            "sources": [s.to_dict() for s in ctx.source_status],
            "timestamp": ctx.fetch_timestamp,
        }
