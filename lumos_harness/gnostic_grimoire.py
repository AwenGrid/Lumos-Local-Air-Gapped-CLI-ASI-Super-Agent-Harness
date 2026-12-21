"""
gnostic_grimoire.py — v1.9 Gnostic Grimoire (Y Darlleniad o'r Tir: Sky · Sun · Sea · Stone).

Air-Gap-First integration of the Awen Grid Gnostic Grimoire v7.1 engine:
  - DEFAULT MODE (`live=False`, Air-Gapped / Zero Network):
      100% offline local computation via `ephem` (with pure-math fallback if `ephem` unavailable):
        * True solar-day Chaldean Planetary Hours (anchored on previous sunrise) + harmonic tones (105-216 Hz)
        * Lunar phase, zodiac sign, Earth-Moon distance, syzygy & perigee tidal factors
        * 5 Fixed Stars (Regulus, Spica, Aldebaran, Antares, Sirius), Regulus meridian transit,
          live ANCHOR WINDOW (+-1h), Sun->Regulus Cazimi countdown, visible planets, Local Sidereal Time
        * RHC Seismic Engine: GridLoad = 100 * (CME_I * Atm_P * Crustal_S)^(1/3)
          (uses cached live telemetry if available, else pure offline lunar-tidal baseline)
        * Append-only self-scoring prediction ledger (`rhc_seismic_ledger.jsonl`) &
          Awen Grid Open Predictions Board (`predictions.json`, including live solstice countdown)
        * Daily chronology timeline + optional Obsidian Vault ritual card export
  - OPT-IN HUMAN-ONLY LIVE MODE (`live=True`, `caller_context="human_cli"` ONLY):
      Explicit operator invocation (`grimoire --live`) fetches read-only GET telemetry from a
      strictly allowlisted set of public scientific HTTPS endpoints (NOAA SWPC, USGS, NASA NeoWs/DONKI,
      GDACS, Open-Meteo Weather/Marine, Schumann Resonance, BGS Hartland, optional UKHO Admiralty)
      with TTL disk cache & stale-cache fallback.
  - SECURITY GATE S15 (AI Air-Gap Lockout):
      AI agents, `/auto`, Code Mode (`import lumos`), MCP server, and background dream threads are
      HARD-BLOCKED from invoking `live=True` and may only read offline ephemeris or cached `latest.json`.
      Zero hardcoded API keys or personal emails.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import time as time_mod
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta, timezone
from math import degrees, radians
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import urlparse
from zoneinfo import ZoneInfo

try:
    import ephem
except Exception:  # pragma: no cover
    ephem = None

try:
    import requests
except Exception:  # pragma: no cover
    requests = None


GRIMOIRE_ALLOWED_HOSTS = frozenset({
    "services.swpc.noaa.gov",
    "earthquake.usgs.gov",
    "api.nasa.gov",
    "eonet.gsfc.nasa.gov",
    "firms.modaps.eosdis.nasa.gov",
    "celestrak.org",
    "live.ariss.org",
    "api.wheretheiss.at",
    "www.gdacs.org",
    "api.open-meteo.com",
    "marine-api.open-meteo.com",
    "imag-data.bgs.ac.uk",
    "schumannresonance.app",
    "admiraltyapi.azure-api.net",
})

GRIMOIRE_HEADERS = {
    "User-Agent": "LumosGrimoire/2.4 (Awen Grid Sovereign Scientific Client)",
    "Accept": "application/json, text/plain;q=0.9, text/html;q=0.8",
}

DEFAULT_GRIMOIRE_CONFIG: Dict[str, Any] = {
    "location": {"name": "Great Sphinx of Giza", "lat": 29.97526, "lon": 31.13758, "tz": "Africa/Cairo"},
    "marine_point": {"lat": 31.25, "lon": 29.90},
    "home_radius_km": 500,
    "min_mag": 4.5,
    "watch_threshold": 70,
    "criterion_mag": 6.5,
    "nasa_api_key": "",  # Reads env NASA_API_KEY, else DEMO_KEY (never hardcode personal keys)
    "firms_map_key": "",  # Optional NASA FIRMS MAP_KEY (reads env FIRMS_MAP_KEY; keyless EONET wildfires always active)
    "geomagnetic_lat": 27.0,
    "rain_normals_mm": [20, 15, 10, 5, 2, 1, 1, 1, 2, 5, 12, 18],
    "schumann_url": "https://schumannresonance.app",
    "schumann_amp_quiet": 2.0,
    "schumann_amp_loaded": 20.0,
    "admiralty_api_key": "",
    "admiralty_station": "",
}

DEFAULT_PREDICTIONS: List[Dict[str, Any]] = [
    {
        "id": "jwst-rotation-asymmetry",
        "title": "JWST galaxy rotation asymmetry",
        "value": "66% CW vs 33% CCW; parent spin parameter a/M ~ 0.33",
        "observe": "Clockwise/counterclockwise galaxy rotation asymmetry in high-redshift samples.",
        "falsifies_if": "No asymmetry in samples > 10^4 galaxies, or 3-sigma angular inconsistency.",
        "scale": "Cosmological",
        "status": "open",
    },
    {
        "id": "cmb-cold-spot-alignment",
        "title": "CMB cold-spot alignment",
        "value": "Angular alignment within uncertainty",
        "observe": "Alignment of galaxy rotation spin axis with CMB cold-spot dipole axis.",
        "falsifies_if": "3-sigma statistical inconsistency between the two axes.",
        "scale": "Cosmological",
        "status": "open",
    },
    {
        "id": "michelson-solstice-phase-jump",
        "title": "Michelson phase jump at solstice",
        "value": "DeltaPhi = -pi/3 (-60 deg)",
        "observe": "Quantized phase jump in Earth-based Michelson interferometers during solstice.",
        "falsifies_if": "No phase jump in coordinated multi-site measurement at solstice 2026 or 2027.",
        "scale": "~1 km arm length",
        "status": "open",
        "countdown": "next_solstice",
    },
    {
        "id": "attosecond-entanglement-tick",
        "title": "Attosecond entanglement tick stability",
        "value": "232 +/- 5 attoseconds",
        "observe": "Universal lower bound on quantum entanglement formation timing.",
        "falsifies_if": "Substrate-dependent variation > 10% across materials.",
        "scale": "Attosecond / ~70 nm",
        "status": "partial",
    },
    {
        "id": "hierarchy-ratio-constancy",
        "title": "Hierarchy-ratio constancy",
        "value": "Variation < 10^-7 per Hubble time",
        "observe": "Stability of the EM-to-gravitational force ratio across cosmic epochs.",
        "falsifies_if": "Coupled alpha-G drift exceeds bound at 3-sigma in high-redshift probes.",
        "scale": "Hubble time",
        "status": "open",
    },
]

PLANETS = ["Saturn", "Jupiter", "Mars", "Sun", "Venus", "Mercury", "Moon"]
WEEKDAY_RULERS = {0: "Moon", 1: "Mars", 2: "Mercury", 3: "Jupiter", 4: "Venus", 5: "Saturn", 6: "Sun"}
PLANET_GLYPHS = {
    "Saturn": "♄", "Jupiter": "♃", "Mars": "♂", "Sun": "☉",
    "Venus": "♀", "Mercury": "☿", "Moon": "☽", "unknown": "?",
}
PLANETARY_TONES_HZ = {
    "Saturn": 147.0, "Jupiter": 183.0, "Mars": 105.0, "Sun": 126.0,
    "Venus": 216.0, "Mercury": 192.0, "Moon": 174.0, "unknown": 0.0,
}
ZODIAC_SIGNS = [
    ("Aries", "♈"), ("Taurus", "♉"), ("Gemini", "♊"), ("Cancer", "♋"),
    ("Leo", "♌"), ("Virgo", "♍"), ("Libra", "♎"), ("Scorpio", "♏"),
    ("Sagittarius", "♐"), ("Capricorn", "♑"), ("Aquarius", "♒"), ("Pisces", "♓"),
]
FIXED_STARS = ["Regulus", "Spica", "Aldebaran", "Antares", "Sirius"]

AU_KM = 149_597_870.7
SYNODIC_DAYS = 29.53058867
MOON_PERIGEE_KM = 356_500.0
MOON_APOGEE_KM = 406_700.0

XRAY_CLASS_WEIGHT = {"A": 0.05, "B": 0.15, "C": 0.40, "M": 0.70, "X": 1.00}
WIND_QUIET, WIND_SPAN = 300.0, 500.0
BZ_SPAN = 15.0
SYZYGY_HALFWIDTH_D = 3.7
WEEK_RATE_NORM = 60.0
SHALLOW_NORM = 25.0

WMO_CODES = {
    0: "clear sky", 1: "mainly clear", 2: "partly cloudy", 3: "overcast",
    45: "fog", 48: "rime fog", 51: "light drizzle", 53: "drizzle", 55: "heavy drizzle",
    56: "freezing drizzle", 57: "freezing drizzle", 61: "light rain", 63: "rain",
    65: "heavy rain", 66: "freezing rain", 67: "freezing rain", 71: "light snow",
    73: "snow", 75: "heavy snow", 77: "snow grains", 80: "light showers", 81: "showers",
    82: "violent showers", 85: "snow showers", 86: "snow showers", 95: "thunderstorm",
    96: "thunderstorm w/ hail", 99: "thunderstorm w/ hail",
}
GDACS_TYPES = {
    "EQ": "earthquake", "TC": "cyclone", "FL": "flood", "VO": "volcano",
    "WF": "wildfire", "DR": "drought", "TS": "tsunami",
}


def clip(x: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, float(x)))


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    p1, p2 = radians(lat1), radians(lat2)
    dp, dl = radians(lat2 - lat1), radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 6371.0 * 2.0 * math.asin(math.sqrt(a))


def compass(deg: float) -> str:
    dirs = [
        "N", "NNE", "NE", "ENE", "E", "ESE", "SE", "SSE",
        "S", "SSW", "SW", "WSW", "W", "WNW", "NW", "NNW",
    ]
    return dirs[int((deg + 11.25) // 22.5) % 16]


def bar(x: Optional[float], width: int = 10) -> str:
    if x is None:
        return "·" * width
    n = int(round(clip(x) * width))
    return "█" * n + "░" * (width - n)


def fnum(v: Any, spec: str = ".1f", na: str = "—") -> str:
    if v is None:
        return na
    try:
        return format(float(v), spec)
    except (TypeError, ValueError):
        return na


def validate_grimoire_url(url: str) -> str:
    """
    Gate S15 Air-Gap Allowlist Guard:
      - Permits ONLY `https://` URLs targeting `GRIMOIRE_ALLOWED_HOSTS`.
      - Rejects credentials in URL (`user@host`), non-HTTPS schemes, metadata IPs,
        loopback SSRF, and any unlisted domain.
    """
    raw = str(url or "").strip()
    parsed = urlparse(raw)
    if parsed.scheme.lower() != "https":
        raise PermissionError(f"S15 GRIMOIRE URL BLOCK: Non-HTTPS scheme rejected ({parsed.scheme!r}).")
    if parsed.username or parsed.password or "@" in (parsed.netloc or ""):
        raise PermissionError("S15 GRIMOIRE URL BLOCK: Embedded credentials in URL rejected.")
    host = (parsed.hostname or "").strip().lower()
    if host not in GRIMOIRE_ALLOWED_HOSTS:
        raise PermissionError(f"S15 GRIMOIRE URL BLOCK: Host {host!r} not in pinned scientific allowlist.")
    return raw


def compute_gutenberg_richter_b(mags: List[float], min_mag: float = 4.5) -> Optional[float]:
    """Aki maximum-likelihood Gutenberg-Richter b-value."""
    n = len(mags)
    if n < 30:
        return None
    mean_mag = sum(mags) / n
    if mean_mag <= min_mag:
        return None
    return round(math.log10(math.e) / (mean_mag - (min_mag - 0.05)), 2)


def compute_iss_pass_from_tle(
    tle_text: str,
    lat: float,
    lon: float,
    now_utc: Optional[datetime] = None,
) -> Dict[str, Any]:
    """
    v2.4.0 Pure Offline Orbital Pass & Sub-Point Solver from a CelesTrak 2/3-line TLE (0 network calls).
    Uses `ephem.readtle()` when available, with pure-Python TLE orbital-element parsing fallback.
    """
    lines = [ln.strip() for ln in str(tle_text or "").splitlines() if ln.strip()]
    l1 = next((ln for ln in lines if ln.startswith("1 ")), "")
    l2 = next((ln for ln in lines if ln.startswith("2 ")), "")
    if not l1 or not l2:
        return {"status": "error", "error": "invalid TLE lines"}
    name = lines[0] if not lines[0].startswith("1 ") else "ISS (ZARYA)"

    incl_deg = None
    mean_motion = None
    period_min = None
    try:
        incl_deg = round(float(l2[8:16].strip()), 2)
        mean_motion = float(l2[52:63].strip())
        if mean_motion > 0:
            period_min = round(1440.0 / mean_motion, 2)
    except Exception:
        pass

    now_dt = now_utc or datetime.now(timezone.utc)
    out: Dict[str, Any] = {
        "status": "ok",
        "name": name,
        "norad_id": 25544,
        "inclination_deg": incl_deg,
        "mean_motion_rev_day": round(mean_motion, 5) if mean_motion else None,
        "period_min": period_min,
        "network_calls": 0,
    }
    if ephem is not None:
        try:
            obs = ephem.Observer()
            obs.lat, obs.lon = str(lat), str(lon)
            obs.pressure = 0
            obs.date = _to_edate(now_dt)
            sat = ephem.readtle(name, l1, l2)
            sat.compute(obs)
            out.update({
                "sublat_deg": round(degrees(sat.sublat), 2),
                "sublon_deg": round(degrees(sat.sublong), 2),
                "elevation_km": round(float(sat.elevation) / 1000.0, 1),
                "alt_deg": round(degrees(sat.alt), 1),
                "az_deg": round(degrees(sat.az), 1),
                "az_compass": compass(degrees(sat.az)),
                "above_horizon": bool(sat.alt > 0),
                "range_km": round(float(sat.range) / 1000.0, 1),
            })
            try:
                rt, raz, mt, malt, st, saz = obs.next_pass(sat)
                out["next_pass"] = {
                    "rise_utc": _safe_dt(rt).isoformat() if rt else None,
                    "max_utc": _safe_dt(mt).isoformat() if mt else None,
                    "set_utc": _safe_dt(st).isoformat() if st else None,
                    "max_alt_deg": round(degrees(malt), 1) if malt is not None else None,
                    "rise_az_compass": compass(degrees(raz)) if raz is not None else None,
                }
            except Exception:
                out["next_pass"] = None
        except Exception as exc:
            out["ephem_note"] = str(exc)[:100]
    return out


def compute_rhc_seismic_engine(
    wind: Dict[str, Any],
    mag: Dict[str, Any],
    xray: Dict[str, Any],
    kp: Dict[str, Any],
    moon: Dict[str, Any],
    usgs: Dict[str, Any],
    schumann: Dict[str, Any],
) -> Dict[str, Any]:
    """
    RHC Seismic Engine: SeismicRisk = f(CME_I * Atm_P * Crustal_S).
    Pure deterministic math — runs identically offline or over live telemetry.
    """
    assumed: List[str] = []

    speed = wind.get("speed")
    if speed is None:
        speed = 350.0
        assumed.append("wind=350")
    bz = mag.get("bz")
    if bz is None:
        bz = 0.0
        assumed.append("bz=0")
    xcls = str(xray.get("cls") or "A0.0")[0].upper()
    if xray.get("cls") is None:
        assumed.append("xray=A")

    wind_n = clip((float(speed) - WIND_QUIET) / WIND_SPAN)
    bz_n = clip(-float(bz) / BZ_SPAN)
    xray_n = XRAY_CLASS_WEIGHT.get(xcls, 0.05)
    cme_i = 0.45 * wind_n + 0.35 * bz_n + 0.20 * xray_n

    kp_v = kp.get("kp")
    if kp_v is None:
        kp_v = 1.5
        assumed.append("kp=1.5")
    kp_n = clip(float(kp_v) / 9.0)
    sch_n = schumann.get("norm") if schumann.get("status") == "ok" else None
    if sch_n is not None:
        atm_p = 0.6 * kp_n + 0.4 * float(sch_n)
        atm_mode = "kp+schumann"
    else:
        atm_p = kp_n
        atm_mode = "kp-proxy"

    tidal = 0.6 * float(moon.get("syzygy_n", 0.5)) + 0.4 * float(moon.get("perigee_n", 0.5))
    wk = usgs.get("count")
    shallow = usgs.get("shallow_sig")
    if wk is None:
        wk = 45
        assumed.append("wk_count=45")
    if shallow is None:
        shallow = 12
        assumed.append("shallow=12")
    rate_n = clip(float(wk) / WEEK_RATE_NORM)
    shallow_n = clip(float(shallow) / SHALLOW_NORM)
    crustal_s = 0.5 * tidal + 0.3 * rate_n + 0.2 * shallow_n

    product = cme_i * atm_p * crustal_s
    gridload = round(100.0 * (product ** (1.0 / 3.0)), 1) if product > 0 else 0.0
    band = (
        "GROUNDED" if gridload < 25
        else "CHARGING" if gridload < 50
        else "LOADED" if gridload < 70
        else "DISCHARGE WATCH"
    )
    return {
        "cme_i": round(cme_i, 3),
        "atm_p": round(atm_p, 3),
        "crustal_s": round(crustal_s, 3),
        "wind_n": round(wind_n, 2),
        "bz_n": round(bz_n, 2),
        "xray_n": round(xray_n, 2),
        "kp_n": round(kp_n, 2),
        "sch_n": round(float(sch_n), 2) if sch_n is not None else None,
        "atm_mode": atm_mode,
        "tidal_n": round(tidal, 2),
        "rate_n": round(rate_n, 2),
        "shallow_n": round(shallow_n, 2),
        "gridload": gridload,
        "band": band,
        "assumed": assumed,
    }


def _to_edate(dt: datetime) -> Any:
    return ephem.Date(dt.astimezone(timezone.utc).replace(tzinfo=None))


def _safe_dt(value: Any) -> datetime:
    if isinstance(value, datetime):
        return value.replace(tzinfo=timezone.utc) if value.tzinfo is None else value.astimezone(timezone.utc)
    return value.datetime().replace(tzinfo=timezone.utc)


def _rowval(row: Any, *keys: str, idx: Optional[int] = None) -> Any:
    if isinstance(row, dict):
        for k in keys:
            if k in row and row[k] is not None:
                return row[k]
        return None
    if idx is not None and isinstance(row, (list, tuple)) and len(row) > idx:
        return row[idx]
    return None


def _xray_class(flux: float) -> str:
    for thresh, cls, mult in ((1e-4, "X", 1e4), (1e-5, "M", 1e5), (1e-6, "C", 1e6), (1e-7, "B", 1e7)):
        if flux >= thresh:
            return f"{cls}{flux * mult:.1f}"
    return f"A{flux * 1e8:.1f}"


class GnosticGrimoireEngine:
    """
    v1.9 Air-Gap-First Gnostic Grimoire Engine.
    Stores all local config, predictions, cache, ledger, and latest snapshot inside
    `sandbox_workspace/grimoire/`.
    """

    def __init__(self, base_dir: str | Path, default_config_override: Optional[Dict[str, Any]] = None):
        self.base_dir = Path(base_dir)
        self.base_dir.mkdir(parents=True, exist_ok=True)
        self.config_path = self.base_dir / "grimoire_config.json"
        self.predictions_path = self.base_dir / "predictions.json"
        self.cache_dir = self.base_dir / "cache"
        self.ledger_path = self.base_dir / "rhc_seismic_ledger.jsonl"
        self.latest_path = self.base_dir / "latest.json"
        self.rituals_dir = self.base_dir / "rituals"
        self._default_override = default_config_override or {}
        self._ensure_seed_files()

    def _ensure_seed_files(self) -> None:
        if not self.predictions_path.exists():
            try:
                self.predictions_path.write_text(
                    json.dumps({"predictions": DEFAULT_PREDICTIONS}, indent=2, ensure_ascii=False),
                    encoding="utf-8",
                )
            except Exception:
                pass

    def load_config(self) -> Dict[str, Any]:
        cfg = json.loads(json.dumps(DEFAULT_GRIMOIRE_CONFIG))
        for k, v in self._default_override.items():
            if isinstance(v, dict) and isinstance(cfg.get(k), dict):
                cfg[k].update(v)
            else:
                cfg[k] = v
        if self.config_path.exists():
            try:
                user = json.loads(self.config_path.read_text(encoding="utf-8"))
                for k, v in user.items():
                    if isinstance(v, dict) and isinstance(cfg.get(k), dict):
                        cfg[k].update(v)
                    else:
                        cfg[k] = v
            except Exception:
                pass
        return cfg

    def load_predictions(self) -> List[Dict[str, Any]]:
        if not self.predictions_path.exists():
            return list(DEFAULT_PREDICTIONS)
        try:
            data = json.loads(self.predictions_path.read_text(encoding="utf-8"))
            preds = data.get("predictions", [])
            return preds if isinstance(preds, list) else list(DEFAULT_PREDICTIONS)
        except Exception:
            return list(DEFAULT_PREDICTIONS)

    def load_latest_snapshot(self) -> Optional[Dict[str, Any]]:
        if not self.latest_path.exists():
            return None
        try:
            return json.loads(self.latest_path.read_text(encoding="utf-8"))
        except Exception:
            return None

    # ---------- HTTP + TTL Disk Cache (STRICTLY Gate S15 allowlisted, human-CLI only) ----------

    def _get_cached_http(
        self,
        url: str,
        as_json: bool = True,
        ttl: int = 600,
        timeout: int = 12,
        tries: int = 2,
        fresh: bool = False,
        extra_headers: Optional[Dict[str, str]] = None,
    ) -> Tuple[Any, Optional[str], bool]:
        safe_url = validate_grimoire_url(url)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        prefix = "json:" if as_json else "text:"
        key = hashlib.sha256((prefix + safe_url).encode("utf-8")).hexdigest()[:24]
        cpath = self.cache_dir / f"{key}.json"
        if not fresh and cpath.exists():
            try:
                blob = json.loads(cpath.read_text(encoding="utf-8"))
                if time_mod.time() - float(blob.get("at", 0.0)) < ttl:
                    return blob.get("data"), None, True
            except Exception:
                pass
        if requests is None:
            return None, "requests package unavailable", False
        hdrs = dict(GRIMOIRE_HEADERS)
        if extra_headers:
            hdrs.update(extra_headers)
        last_err: Optional[str] = None
        for attempt in range(tries):
            try:
                r = requests.get(safe_url, timeout=timeout, headers=hdrs)
                r.raise_for_status()
                payload = r.json() if as_json else r.text
                try:
                    cpath.write_text(
                        json.dumps({"at": time_mod.time(), "data": payload}),
                        encoding="utf-8",
                    )
                except Exception:
                    pass
                return payload, None, False
            except Exception as exc:
                last_err = str(exc)[:140]
                if attempt + 1 < tries:
                    time_mod.sleep(1.0)
        if cpath.exists():
            try:
                blob = json.loads(cpath.read_text(encoding="utf-8"))
                return blob.get("data"), f"stale cache ({last_err})", True
            except Exception:
                pass
        return None, last_err, False

    # ---------- 100% Offline Astronomical Engine ----------

    def _build_observer(self, lat: float, lon: float, date_utc: Optional[datetime] = None) -> Any:
        obs = ephem.Observer()
        obs.lat, obs.lon = str(lat), str(lon)
        obs.pressure, obs.horizon = 0, "-0:34"
        if date_utc is not None:
            obs.date = _to_edate(date_utc)
        return obs

    def _get_solar_day(self, now_utc: datetime, lat: float, lon: float) -> Tuple[Any, Any, Any, Any]:
        if ephem is None:
            return None, None, None, None
        sun = ephem.Sun()
        obs = self._build_observer(lat, lon, now_utc)
        try:
            sr_prev = _safe_dt(obs.previous_rising(sun, use_center=True))
            sr_next = _safe_dt(obs.next_rising(sun, use_center=True))
            ss = _safe_dt(obs.next_setting(sun, start=_to_edate(sr_prev + timedelta(minutes=1)), use_center=True))
            noon = _safe_dt(obs.next_transit(sun, start=_to_edate(sr_prev)))
            return sr_prev, noon, ss, sr_next
        except Exception:
            return None, None, None, None

    def _planetary_hours(self, sr_prev: Any, ss: Any, sr_next: Any, tz: ZoneInfo) -> List[Dict[str, Any]]:
        if not (sr_prev and ss and sr_next):
            return []
        ruler_day = WEEKDAY_RULERS[sr_prev.astimezone(tz).weekday()]
        base = PLANETS.index(ruler_day)
        day_step = (ss - sr_prev) / 12
        night_step = (sr_next - ss) / 12
        hours: List[Dict[str, Any]] = []
        for i in range(24):
            if i < 12:
                start, end, phase, num = sr_prev + i * day_step, sr_prev + (i + 1) * day_step, "day", i + 1
            else:
                j = i - 12
                start, end, phase, num = ss + j * night_step, ss + (j + 1) * night_step, "night", j + 1
            ruler = PLANETS[(base + i) % 7]
            hours.append({
                "start": start,
                "end": end,
                "phase": phase,
                "num": num,
                "ruler": ruler,
                "glyph": PLANET_GLYPHS[ruler],
                "tone_hz": PLANETARY_TONES_HZ[ruler],
                "day_ruler": ruler_day,
            })
        return hours

    def _zodiac_of(self, body: Any) -> Tuple[str, str, float]:
        lon = degrees(ephem.Ecliptic(body).lon) % 360.0
        idx = int(lon // 30) % 12
        name, glyph = ZODIAC_SIGNS[idx]
        return name, glyph, lon % 30.0

    def _get_moon(self, now_utc: datetime) -> Dict[str, Any]:
        if ephem is None:
            # Pure-math synodic fallback anchored on 2000-01-06 18:14 UTC new moon
            epoch = datetime(2000, 1, 6, 18, 14, tzinfo=timezone.utc)
            age = ((now_utc - epoch).total_seconds() / 86400.0) % SYNODIC_DAYS
            phase_pct = round(50.0 * (1.0 - math.cos(2.0 * math.pi * age / SYNODIC_DAYS)), 1)
            d_syz = min(age, abs(age - SYNODIC_DAYS / 2.0), SYNODIC_DAYS - age)
            return {
                "phase_pct": phase_pct, "age_days": round(age, 2), "name": "Lunar Cycle",
                "dist_km": 384400, "days_to_syzygy": round(d_syz, 2),
                "next_full": now_utc + timedelta(days=max(0.0, SYNODIC_DAYS / 2.0 - age)),
                "next_new": now_utc + timedelta(days=SYNODIC_DAYS - age),
                "sign": "Leo", "sign_glyph": "♌", "sign_deg": 0.0,
                "syzygy_n": clip(1.0 - d_syz / SYZYGY_HALFWIDTH_D), "perigee_n": 0.5,
            }
        moon = ephem.Moon()
        ed = _to_edate(now_utc)
        moon.compute(ed)
        prev_new = _safe_dt(ephem.previous_new_moon(ed))
        next_new = _safe_dt(ephem.next_new_moon(ed))
        prev_full = _safe_dt(ephem.previous_full_moon(ed))
        next_full = _safe_dt(ephem.next_full_moon(ed))
        age = (now_utc - prev_new).total_seconds() / 86400.0
        a = age % SYNODIC_DAYS
        if a < 1.5 or a > SYNODIC_DAYS - 1.5:
            name = "New Moon"
        elif a < 6.5:
            name = "Waxing Crescent"
        elif a < 8.5:
            name = "First Quarter"
        elif a < 13.5:
            name = "Waxing Gibbous"
        elif a < 16.5:
            name = "Full Moon"
        elif a < 21.5:
            name = "Waning Gibbous"
        elif a < 23.5:
            name = "Last Quarter"
        else:
            name = "Waning Crescent"
        dist_km = moon.earth_distance * AU_KM
        days_to_syzygy = min(abs((now_utc - t).total_seconds()) for t in (prev_new, next_new, prev_full, next_full)) / 86400.0
        sign, sglyph, sdeg = self._zodiac_of(moon)
        return {
            "phase_pct": round(float(moon.phase), 1),
            "age_days": round(age, 2),
            "name": name,
            "dist_km": round(dist_km),
            "days_to_syzygy": round(days_to_syzygy, 2),
            "next_full": next_full,
            "next_new": next_new,
            "sign": sign,
            "sign_glyph": sglyph,
            "sign_deg": round(sdeg, 1),
            "syzygy_n": round(clip(1.0 - days_to_syzygy / SYZYGY_HALFWIDTH_D), 3),
            "perigee_n": round(clip((MOON_APOGEE_KM - dist_km) / (MOON_APOGEE_KM - MOON_PERIGEE_KM)), 3),
        }

    def _get_stars(self, now_utc: datetime, lat: float, lon: float) -> Dict[str, Dict[str, Any]]:
        if ephem is None:
            return {n: {"alt": 0.0, "az": 0.0, "mag": 1.0, "up": False, "sep_moon": 0.0, "transit": None, "transit_alt": None, "anchor_window": False} for n in FIXED_STARS}
        obs = self._build_observer(lat, lon, now_utc)
        moon = ephem.Moon()
        moon.compute(obs)
        out: Dict[str, Dict[str, Any]] = {}
        for name in FIXED_STARS:
            star = ephem.star(name)
            star.compute(obs)
            info: Dict[str, Any] = {
                "alt": round(degrees(star.alt), 2),
                "az": round(degrees(star.az), 2),
                "mag": getattr(star, "mag", None),
                "up": bool(star.alt > 0),
                "sep_moon": round(degrees(ephem.separation(moon, star)), 1),
            }
            try:
                tr_next = _safe_dt(obs.next_transit(star))
                tr_prev = _safe_dt(obs.previous_transit(star))
                obs_t = self._build_observer(lat, lon, tr_next)
                star_t = ephem.star(name)
                star_t.compute(obs_t)
                info["transit"] = tr_next
                info["transit_alt"] = round(degrees(star_t.alt), 1)
                near_s = min((tr_next - now_utc).total_seconds(), (now_utc - tr_prev).total_seconds())
                info["anchor_window"] = bool(near_s <= 3600)
            except Exception:
                info["transit"], info["transit_alt"], info["anchor_window"] = None, None, False
            out[name] = info
        return out

    def _get_visible_planets(self, now_utc: datetime, lat: float, lon: float) -> List[Dict[str, Any]]:
        if ephem is None:
            return []
        obs = self._build_observer(lat, lon, now_utc)
        vis: List[Dict[str, Any]] = []
        for name in ("Saturn", "Jupiter", "Mars", "Venus", "Mercury", "Moon"):
            body = getattr(ephem, name)()
            body.compute(obs)
            if body.alt > 0:
                vis.append({
                    "name": name,
                    "glyph": PLANET_GLYPHS[name],
                    "alt": round(degrees(body.alt), 1),
                    "az": round(degrees(body.az), 1),
                })
        return vis

    def _get_moon_rise_set(self, now_utc: datetime, lat: float, lon: float) -> Tuple[Any, Any]:
        if ephem is None:
            return None, None
        obs = self._build_observer(lat, lon, now_utc)
        moon = ephem.Moon()
        try:
            return _safe_dt(obs.next_rising(moon)), _safe_dt(obs.next_setting(moon))
        except Exception:
            return None, None

    # ---------- Opt-In Human-CLI Live Scientific Fetchers ----------

    def _nasa_key(self, cfg: Dict[str, Any]) -> str:
        return str(cfg.get("nasa_api_key") or os.environ.get("NASA_API_KEY") or "DEMO_KEY").strip()

    def _fetch_kp(self, fresh: bool) -> Dict[str, Any]:
        data, err, cached = self._get_cached_http(
            "https://services.swpc.noaa.gov/products/noaa-planetary-k-index.json", fresh=fresh
        )
        if not data:
            return {"status": "error", "error": err}
        for row in reversed(data):
            v = _rowval(row, "Kp", "kp", "kp_index", idx=1)
            try:
                kp = float(v)
            except (TypeError, ValueError):
                continue
            label = "quiet" if kp < 4 else "active" if kp < 5 else f"G{min(5, int(kp) - 4)} storm"
            return {"status": "ok", "kp": kp, "label": label, "cached": cached}
        return {"status": "error", "error": "no parsable rows"}

    def _fetch_kp_forecast(self, fresh: bool) -> Dict[str, Any]:
        data, err, cached = self._get_cached_http(
            "https://services.swpc.noaa.gov/products/noaa-planetary-k-index-forecast.json", fresh=fresh
        )
        if not data:
            return {"status": "error", "error": err}
        now = datetime.now(timezone.utc)
        peak, peak_t = None, None
        for row in data:
            if not isinstance(row, dict) or row.get("observed") != "predicted":
                continue
            try:
                t = datetime.fromisoformat(row["time_tag"]).replace(tzinfo=timezone.utc)
                kp = float(row["kp"])
            except (KeyError, TypeError, ValueError):
                continue
            if now <= t <= now + timedelta(hours=72) and (peak is None or kp > peak):
                peak, peak_t = kp, t
        return {"status": "ok", "peak_kp": peak, "peak_time": peak_t, "cached": cached}

    def _fetch_solar_wind(self, fresh: bool) -> Dict[str, Any]:
        data, err, cached = self._get_cached_http(
            "https://services.swpc.noaa.gov/products/summary/solar-wind-speed.json", fresh=fresh
        )
        if not data:
            return {"status": "error", "error": err}
        row = data[-1] if isinstance(data, list) else data
        v = _rowval(row, "proton_speed", "WindSpeed", idx=1)
        try:
            return {"status": "ok", "speed": float(v), "cached": cached}
        except (TypeError, ValueError):
            return {"status": "error", "error": "no speed value"}

    def _fetch_mag_field(self, fresh: bool) -> Dict[str, Any]:
        data, err, cached = self._get_cached_http(
            "https://services.swpc.noaa.gov/products/summary/solar-wind-mag-field.json", fresh=fresh
        )
        if not data:
            return {"status": "error", "error": err}
        row = data[-1] if isinstance(data, list) else data
        bz, bt = _rowval(row, "bz_gsm", "Bz"), _rowval(row, "bt", "Bt")
        try:
            return {"status": "ok", "bz": float(bz), "bt": float(bt) if bt is not None else None, "cached": cached}
        except (TypeError, ValueError):
            return {"status": "error", "error": "no bz value"}

    def _fetch_xray(self, fresh: bool) -> Dict[str, Any]:
        data, err, cached = self._get_cached_http(
            "https://services.swpc.noaa.gov/json/goes/primary/xrays-1-day.json", fresh=fresh
        )
        if not data:
            return {"status": "error", "error": err}
        for entry in reversed(data):
            if not isinstance(entry, dict) or entry.get("energy") != "0.1-0.8nm":
                continue
            flux = entry.get("flux")
            if flux is None:
                continue
            try:
                f = float(flux)
            except (TypeError, ValueError):
                continue
            return {"status": "ok", "cls": _xray_class(f), "flux": f, "cached": cached}
        return {"status": "error", "error": "no long-channel flux"}

    def _fetch_flare_latest(self, fresh: bool) -> Dict[str, Any]:
        data, err, cached = self._get_cached_http(
            "https://services.swpc.noaa.gov/json/goes/primary/xray-flares-latest.json", fresh=fresh
        )
        if not data or not isinstance(data, list):
            return {"status": "error", "error": err or "empty"}
        d = data[0]
        return {
            "status": "ok",
            "max_class": d.get("max_class"),
            "max_time": d.get("max_time"),
            "begin_time": d.get("begin_time"),
            "cached": cached,
        }

    def _fetch_protons(self, fresh: bool) -> Dict[str, Any]:
        data, err, cached = self._get_cached_http(
            "https://services.swpc.noaa.gov/json/goes/primary/integral-protons-1-day.json", fresh=fresh
        )
        if not data:
            return {"status": "error", "error": err}
        flux = None
        for entry in reversed(data):
            if isinstance(entry, dict) and entry.get("energy") == ">=10 MeV" and entry.get("flux") is not None:
                flux = float(entry["flux"])
                break
        if flux is None:
            return {"status": "error", "error": "no >=10MeV rows"}
        s = 0
        for i, t in enumerate((10, 100, 1000, 10000, 100000), start=1):
            if flux >= t:
                s = i
        return {"status": "ok", "flux": flux, "s_scale": s, "cached": cached}

    def _fetch_scales(self, fresh: bool) -> Dict[str, Any]:
        data, err, cached = self._get_cached_http(
            "https://services.swpc.noaa.gov/products/noaa-scales.json", fresh=fresh
        )
        if not isinstance(data, dict):
            return {"status": "error", "error": err or "bad shape"}
        out: Dict[str, Any] = {"status": "ok", "cached": cached}
        cur = data.get("0", {})
        for k in ("R", "S", "G"):
            blk = cur.get(k, {}) or {}
            out[f"{k}_now"] = blk.get("Scale")
            out[f"{k}_text"] = blk.get("Text")
        fc = data.get("1", {})
        out["R_prob"] = (fc.get("R", {}) or {}).get("MinorProb")
        out["S_prob"] = (fc.get("S", {}) or {}).get("Prob")
        out["G_forecast"] = (fc.get("G", {}) or {}).get("Scale")
        return out

    def _fetch_f107(self, fresh: bool) -> Dict[str, Any]:
        data, err, cached = self._get_cached_http(
            "https://services.swpc.noaa.gov/products/summary/10cm-flux.json", fresh=fresh
        )
        if not data:
            return {"status": "error", "error": err}
        row = data[-1] if isinstance(data, list) else data
        v = _rowval(row, "flux", "Flux", idx=1)
        try:
            f = float(v)
        except (TypeError, ValueError):
            return {"status": "error", "error": "no flux"}
        label = "low" if f < 100 else "moderate" if f < 150 else "elevated" if f < 200 else "high"
        return {"status": "ok", "flux": f, "label": label, "cached": cached}

    def _fetch_schumann(self, cfg: Dict[str, Any], fresh: bool) -> Dict[str, Any]:
        url = str(cfg.get("schumann_url") or "https://schumannresonance.app")
        body, err, cached = self._get_cached_http(url, as_json=False, ttl=300, fresh=fresh)
        if body is None:
            return {"status": "error", "error": err}
        amp = freq = q = activity = extracted = None
        clean = str(body).replace('\\"', '"')
        m = re.search(
            r'"reading":\{"f1":([\d.]+),"amp_f1":([\d.]+),"q_f1":([\d.]+)(?:,"extracted_at":"([^"]+)")?',
            clean,
        )
        if m:
            freq, amp, q, extracted = m.group(1), m.group(2), m.group(3), m.group(4)
        else:
            m2 = re.search(r"F1 ([\d.]+) Hz with Amp F1 ([\d.]+)", str(body))
            if m2:
                freq, amp = m2.group(1), m2.group(2)
        am = re.search(r'"overall_activity_level":"(\w+)"', clean)
        if am:
            activity = am.group(1)
        if amp is None and freq is None:
            return {"status": "error", "error": "no reading found"}
        try:
            amp = float(amp) if amp is not None else None
            freq = float(freq) if freq is not None else None
            q = float(q) if q is not None else None
        except (TypeError, ValueError):
            pass
        quiet = float(cfg.get("schumann_amp_quiet", 2.0))
        loaded = float(cfg.get("schumann_amp_loaded", 20.0))
        norm = clip((amp - quiet) / (loaded - quiet)) if isinstance(amp, float) else None
        return {
            "status": "ok", "frequency": freq, "amplitude": amp, "q": q,
            "activity": activity, "extracted_at": extracted, "norm": norm,
            "source": url, "cached": cached,
        }

    def _fetch_hartland(self, fresh: bool) -> Dict[str, Any]:
        start = (datetime.now(timezone.utc) - timedelta(days=1)).strftime("%Y-%m-%d")
        url = (
            "https://imag-data.bgs.ac.uk/GIN_V1/GINServices?Request=GetData&format=JSON"
            f"&observatoryIagaCode=HAD&samplesPerDay=1440&publicationState=adj-or-rep&dataStartDate={start}&dataDuration=2"
        )
        data, err, cached = self._get_cached_http(url, ttl=3600, fresh=fresh)
        if not isinstance(data, dict) or "X" not in data:
            return {"status": "error", "error": err or "bad shape"}
        times, xs, ys = data.get("datetime", []), data.get("X", []), data.get("Y", [])
        series = [(t, math.hypot(x, y)) for t, x, y in zip(times, xs, ys) if x is not None and y is not None]
        if not series:
            return {"status": "skipped", "error": "BGS GIN serving nulls (embargo/delay)"}
        hs = [h for _, h in series[-180:]]
        rng = max(hs) - min(hs)
        label = (
            "quiet" if rng < 20 else "unsettled" if rng < 50 else "active" if rng < 100
            else "minor storm" if rng < 200 else "storm"
        )
        return {"status": "ok", "h_now": round(series[-1][1]), "range_3h": round(rng, 1), "label": label, "cached": cached}

    def _fetch_neo(self, cfg: Dict[str, Any], fresh: bool) -> Dict[str, Any]:
        today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        url = f"https://api.nasa.gov/neo/rest/v1/feed?start_date={today}&end_date={today}&api_key={self._nasa_key(cfg)}"
        data, err, cached = self._get_cached_http(url, ttl=3600, fresh=fresh)
        if not isinstance(data, dict):
            return {"status": "error", "error": err or "bad shape"}
        neos = data.get("near_earth_objects", {}).get(today, [])
        rocks = []
        for n in neos:
            try:
                ca = n["close_approach_data"][0]
                dia = n["estimated_diameter"]["meters"]
                rocks.append({
                    "name": n.get("name", "?").strip("()"),
                    "ld": float(ca["miss_distance"]["lunar"]),
                    "kms": float(ca["relative_velocity"]["kilometers_per_second"]),
                    "dia_m": (dia["estimated_diameter_min"] + dia["estimated_diameter_max"]) / 2.0,
                    "pha": bool(n.get("is_potentially_hazardous_asteroid")),
                })
            except (KeyError, IndexError, TypeError, ValueError):
                continue
        rocks.sort(key=lambda r: r["ld"])
        shown = rocks[:3] + [r for r in rocks[3:] if r["pha"]][:2]
        return {"status": "ok", "count": len(rocks), "pha": sum(r["pha"] for r in rocks), "closest": shown, "cached": cached}

    def _fetch_donki_cme(self, cfg: Dict[str, Any], fresh: bool) -> Dict[str, Any]:
        now = datetime.now(timezone.utc)
        start = (now - timedelta(days=3)).strftime("%Y-%m-%d")
        url = f"https://api.nasa.gov/DONKI/CME?startDate={start}&endDate={now.strftime('%Y-%m-%d')}&api_key={self._nasa_key(cfg)}"
        data, err, cached = self._get_cached_http(url, ttl=3600, fresh=fresh)
        if not isinstance(data, list):
            return {"status": "error", "error": err or "bad shape"}
        cmes = []
        for item in data:
            analyses = item.get("cmeAnalyses") or []
            best = next((a for a in analyses if a.get("isMostAccurate")), analyses[0] if analyses else {})
            speed, lon, lat = best.get("speed"), best.get("longitude"), best.get("latitude")
            earthward = (abs(float(lon)) <= 45 and abs(float(lat)) <= 45) if (lon is not None and lat is not None) else None
            transit_h = (AU_KM / float(speed) / 3600.0) if speed else None
            cmes.append({
                "start": item.get("startTime"), "speed": speed, "type": best.get("type"),
                "earthward": earthward, "transit_h": transit_h,
            })
        cmes.sort(key=lambda c: c["start"] or "", reverse=True)
        return {"status": "ok", "count": len(cmes), "recent": cmes[:3], "cached": cached}

    def _fetch_usgs(self, cfg: Dict[str, Any], fresh: bool) -> Dict[str, Any]:
        min_mag = float(cfg.get("min_mag", 4.5))
        week, err_w, cached_w = self._get_cached_http(
            f"https://earthquake.usgs.gov/earthquakes/feed/v1.0/summary/{min_mag}_week.geojson", ttl=900, fresh=fresh
        )
        day, _, _ = self._get_cached_http(
            "https://earthquake.usgs.gov/earthquakes/feed/v1.0/summary/2.5_day.geojson", ttl=900, fresh=fresh
        )
        if not isinstance(week, dict) or "features" not in week:
            return {"status": "error", "error": err_w or "no features"}
        now_ms = datetime.now(timezone.utc).timestamp() * 1000.0
        events = []
        for f in week["features"]:
            try:
                p, g = f["properties"], f["geometry"]["coordinates"]
                mag = float(p["mag"]) if p["mag"] is not None else 0.0
                depth = float(g[2]) if g[2] is not None else 10.0
                events.append({"mag": mag, "depth": depth, "place": str(p.get("place")), "t_ms": p.get("time") or 0, "lat": g[1], "lon": g[0]})
            except (KeyError, TypeError, ValueError, IndexError):
                continue
        if not events:
            return {"status": "error", "error": "empty catalog"}
        mags = [e["mag"] for e in events]
        n = len(mags)
        b_value = compute_gutenberg_richter_b(mags, min_mag)
        energy_j = sum(10 ** (1.5 * e["mag"] + 4.8) for e in events)
        m_equiv = (math.log10(energy_j) - 4.8) / 1.5
        top5 = sorted(events, key=lambda e: e["mag"], reverse=True)[:5]
        last24 = [e for e in events if now_ms - e["t_ms"] <= 86_400_000]
        near = []
        home = cfg["location"]
        if isinstance(day, dict):
            for f in day.get("features", []):
                try:
                    p, g = f["properties"], f["geometry"]["coordinates"]
                    d_km = haversine_km(home["lat"], home["lon"], g[1], g[0])
                    if d_km <= float(cfg.get("home_radius_km", 500)):
                        near.append({"mag": float(p["mag"] or 0), "place": str(p.get("place")), "km": round(d_km)})
                except (KeyError, TypeError, ValueError, IndexError):
                    continue
            near.sort(key=lambda e: e["km"])
        return {
            "status": "ok", "count": n, "max_mag": max(mags), "mean_mag": round(sum(mags) / n, 2),
            "deep": sum(1 for e in events if e["depth"] > 100),
            "shallow_sig": sum(1 for e in events if e["mag"] >= 4.5 and e["depth"] < 50),
            "high_nrg": sum(1 for e in events if e["mag"] > 5.0 and e["depth"] < 50),
            "b_value": b_value, "energy_j": energy_j, "m_equiv": round(m_equiv, 2),
            "count_24h": len(last24), "daily_rate_wk": round(n / 7.0, 1),
            "top5": top5, "near_home": near[:5], "cached": cached_w,
        }

    def _fetch_gdacs(self, fresh: bool) -> Dict[str, Any]:
        now = datetime.now(timezone.utc)
        frm = (now - timedelta(days=7)).strftime("%Y-%m-%d")
        to = now.strftime("%Y-%m-%d")
        url = (
            "https://www.gdacs.org/gdacsapi/api/events/geteventlist/SEARCH"
            f"?fromDate={frm}&toDate={to}&alertlevel=Green;Orange;Red&eventlist=EQ;TC;FL;VO;WF;DR"
        )
        data, err, cached = self._get_cached_http(url, ttl=1800, fresh=fresh)
        if not isinstance(data, dict) or "features" not in data:
            return {"status": "error", "error": err or "bad shape"}
        counts = {"Green": 0, "Orange": 0, "Red": 0}
        by_type: Dict[str, int] = {}
        notable = []
        seen = set()
        for f in data["features"]:
            p = f.get("properties", {})
            if p.get("iscurrent") is not None and str(p.get("iscurrent")).lower() != "true":
                continue
            eid = p.get("eventid") or (p.get("eventtype"), p.get("name"))
            if eid in seen:
                continue
            seen.add(eid)
            level = p.get("alertlevel", "Green")
            etype = p.get("eventtype", "?")
            counts[level] = counts.get(level, 0) + 1
            by_type[etype] = by_type.get(etype, 0) + 1
            if level in ("Orange", "Red"):
                notable.append({"level": level, "type": GDACS_TYPES.get(etype, etype), "name": p.get("name") or "?"})
        notable.sort(key=lambda x: 0 if x["level"] == "Red" else 1)
        return {"status": "ok", "counts": counts, "by_type": by_type, "notable": notable[:6], "cached": cached}

    def _firms_key(self, cfg: Dict[str, Any]) -> str:
        return str(cfg.get("firms_map_key") or os.environ.get("FIRMS_MAP_KEY") or "").strip()

    def _fetch_thermal_anomalies(self, cfg: Dict[str, Any], fresh: bool) -> Dict[str, Any]:
        """
        v2.4.0 Human-CLI Allowlisted Thermal/Wildfire Anomalies:
          - Primary: 100% keyless NASA EONET open wildfires feed (`eonet.gsfc.nasa.gov`).
          - Optional augmentation: NASA FIRMS VIIRS 24h CSV (`firms.modaps.eosdis.nasa.gov`)
            when user provides `firms_map_key` in `grimoire_config.json` or env `FIRMS_MAP_KEY`.
        """
        loc = cfg["location"]
        radius_km = float(cfg.get("home_radius_km", 500))
        data, err, cached = self._get_cached_http(
            "https://eonet.gsfc.nasa.gov/api/v3/events?category=wildfires&status=open&limit=25",
            ttl=1800,
            fresh=fresh,
        )
        events: List[Dict[str, Any]] = []
        if isinstance(data, dict):
            for ev in data.get("events", []):
                geoms = ev.get("geometry") or []
                if not geoms:
                    continue
                g = geoms[-1]
                coords = g.get("coordinates") or []
                if len(coords) >= 2 and isinstance(coords[0], (int, float)) and isinstance(coords[1], (int, float)):
                    ev_lon, ev_lat = float(coords[0]), float(coords[1])
                    d_km = round(haversine_km(float(loc["lat"]), float(loc["lon"]), ev_lat, ev_lon))
                    events.append({
                        "id": ev.get("id"),
                        "title": str(ev.get("title") or "Wildfire")[:80],
                        "date": str(g.get("date") or "")[:19],
                        "lat": round(ev_lat, 2),
                        "lon": round(ev_lon, 2),
                        "km": d_km,
                    })
        events.sort(key=lambda e: e["km"])
        near = [e for e in events if e["km"] <= radius_km]

        firms_hotspots: Optional[int] = None
        firms_mode = "eonet_keyless"
        fkey = self._firms_key(cfg)
        if fkey:
            lat_c, lon_c = float(loc["lat"]), float(loc["lon"])
            d_deg = max(1.0, min(5.0, radius_km / 111.0))
            west = max(-180.0, lon_c - d_deg)
            east = min(180.0, lon_c + d_deg)
            south = max(-90.0, lat_c - d_deg)
            north = min(90.0, lat_c + d_deg)
            furl = (
                f"https://firms.modaps.eosdis.nasa.gov/api/area/csv/{fkey}/VIIRS_SNPP_NRT/"
                f"{west:.2f},{south:.2f},{east:.2f},{north:.2f}/1"
            )
            csv_txt, _, _ = self._get_cached_http(furl, as_json=False, ttl=1800, fresh=fresh)
            if isinstance(csv_txt, str) and "latitude" in csv_txt.lower():
                rows = [ln for ln in csv_txt.splitlines() if ln.strip()]
                firms_hotspots = max(0, len(rows) - 1)
                firms_mode = "eonet+firms_viirs"

        if not isinstance(data, dict) and firms_hotspots is None:
            return {"status": "error", "error": err or "thermal feed unavailable"}

        return {
            "status": "ok",
            "mode": firms_mode,
            "open_events": len(events),
            "within_radius": len(near),
            "nearest_km": events[0]["km"] if events else None,
            "nearest_title": events[0]["title"] if events else None,
            "firms_hotspots_24h": firms_hotspots,
            "top5": events[:5],
            "cached": cached,
        }

    def _fetch_celestrak_iss(self, cfg: Dict[str, Any], now_utc: datetime, fresh: bool) -> Dict[str, Any]:
        """
        v2.4.0 Human-CLI Allowlisted Keyless ISS (NORAD 25544) Orbital Pass Feed.
        Tries fast official ARISS/NASA TLE (`live.ariss.org`), then `api.wheretheiss.at`,
        then `celestrak.org` (TTL 3600s, 5s timeout) and computes local pass geometry offline.
        """
        mirrors = (
            ("live.ariss.org", "https://live.ariss.org/iss.txt"),
            ("api.wheretheiss.at", "https://api.wheretheiss.at/v1/satellites/25544/tles?format=text"),
            ("celestrak.org", "https://celestrak.org/NORAD/elements/gp.php?CATNR=25544&FORMAT=tle"),
        )
        tle_txt: Any = None
        last_err: Optional[str] = None
        used_source = "live.ariss.org"
        cached_flag = False
        for src_name, url in mirrors:
            data, err, cached = self._get_cached_http(url, as_json=False, ttl=3600, timeout=5, tries=1, fresh=fresh)
            if data and "1 25544" in str(data) and "2 25544" in str(data):
                tle_txt = data
                used_source = src_name
                cached_flag = cached
                break
            last_err = err or f"{src_name} invalid TLE"
        if not tle_txt:
            return {"status": "error", "error": last_err or "ISS TLE mirrors unavailable"}
        loc = cfg["location"]
        res = compute_iss_pass_from_tle(str(tle_txt), float(loc["lat"]), float(loc["lon"]), now_utc=now_utc)
        res["cached"] = cached_flag
        res["source"] = used_source
        return res

    def _fetch_weather(self, cfg: Dict[str, Any], fresh: bool) -> Dict[str, Any]:
        loc = cfg["location"]
        url = (
            "https://api.open-meteo.com/v1/forecast"
            f"?latitude={loc['lat']}&longitude={loc['lon']}"
            "&current=temperature_2m,apparent_temperature,relative_humidity_2m,precipitation,"
            "weather_code,pressure_msl,wind_speed_10m,wind_gusts_10m,wind_direction_10m,cloud_cover"
            "&daily=temperature_2m_max,temperature_2m_min,precipitation_sum,"
            "precipitation_probability_max,uv_index_max,wind_gusts_10m_max"
            "&hourly=soil_moisture_3_to_9cm&past_days=31&forecast_days=2&timezone=auto"
        )
        data, err, cached = self._get_cached_http(url, ttl=900, fresh=fresh)
        if not isinstance(data, dict) or "current" not in data:
            return {"status": "error", "error": err or "bad shape"}
        cur = data["current"]
        daily = data.get("daily", {})
        dtimes = daily.get("time", [])
        tz = ZoneInfo(loc["tz"])
        today_str = datetime.now(tz).strftime("%Y-%m-%d")
        ti = dtimes.index(today_str) if today_str in dtimes else max(0, len(dtimes) - 2)
        psum = daily.get("precipitation_sum", [])
        rain7 = round(sum(v for v in psum[max(0, ti - 7):ti] if v is not None), 1)
        rain30 = round(sum(v for v in psum[max(0, ti - 30):ti] if v is not None), 1)
        normal = cfg.get("rain_normals_mm", DEFAULT_GRIMOIRE_CONFIG["rain_normals_mm"])[datetime.now(tz).month - 1]
        return {
            "status": "ok", "cached": cached, "current": cur,
            "code_text": WMO_CODES.get(cur.get("weather_code"), "?"),
            "t_max": daily.get("temperature_2m_max", [None] * (ti + 1))[ti],
            "t_min": daily.get("temperature_2m_min", [None] * (ti + 1))[ti],
            "rain_today": daily.get("precipitation_sum", [None] * (ti + 1))[ti],
            "rain_prob": daily.get("precipitation_probability_max", [None] * (ti + 1))[ti],
            "rain7": rain7, "rain30": rain30,
            "rain30_pct_normal": round(100 * rain30 / normal) if normal else None,
        }

    def _fetch_marine(self, cfg: Dict[str, Any], fresh: bool) -> Dict[str, Any]:
        mp = cfg.get("marine_point", cfg["location"])
        url = (
            "https://marine-api.open-meteo.com/v1/marine"
            f"?latitude={mp['lat']}&longitude={mp['lon']}"
            "&hourly=sea_level_height_msl,sea_surface_temperature,wave_height&timezone=auto&forecast_days=2"
        )
        data, err, cached = self._get_cached_http(url, ttl=1800, fresh=fresh)
        if not isinstance(data, dict) or "hourly" not in data:
            return {"status": "error", "error": err or "bad shape"}
        tz = ZoneInfo(cfg["location"]["tz"])
        hh = data["hourly"]
        times = [datetime.fromisoformat(t).replace(tzinfo=tz) for t in hh.get("time", [])]
        levels = hh.get("sea_level_height_msl", [])
        ssts = hh.get("sea_surface_temperature", [])
        waves = hh.get("wave_height", [])
        now = datetime.now(tz)
        sst = wave = None
        for i, t in enumerate(times):
            if t <= now:
                if i < len(ssts) and ssts[i] is not None:
                    sst = ssts[i]
                if i < len(waves) and waves[i] is not None:
                    wave = waves[i]
        extremes = []
        for i in range(1, len(levels) - 1):
            a, b, c = levels[i - 1], levels[i], levels[i + 1]
            if a is None or b is None or c is None:
                continue
            if (b >= a and b > c) or (b > a and b >= c):
                kind = "HIGH"
            elif (b <= a and b < c) or (b < a and b <= c):
                kind = "LOW"
            else:
                continue
            denom = a - 2 * b + c
            off = clip(0.5 * (a - c) / denom, -1, 1) if abs(denom) > 1e-9 else 0.0
            height = b - 0.25 * (a - c) * off
            t = times[i] + timedelta(hours=off)
            if extremes and extremes[-1]["kind"] == kind and (t - extremes[-1]["t"]) < timedelta(hours=3):
                continue
            extremes.append({"t": t, "h": round(height, 2), "kind": kind})
        upcoming = [e for e in extremes if e["t"] >= now]
        today_vals = [v for t, v in zip(times, levels) if v is not None and t.date() == now.date()]
        tide_range = round(max(today_vals) - min(today_vals), 1) if today_vals else None
        return {"status": "ok", "cached": cached, "sst": sst, "wave": wave, "next_tides": upcoming[:4], "range_today": tide_range}

    # ---------- Self-Scoring Ledger ----------

    def ledger_load(self) -> List[Dict[str, Any]]:
        if not self.ledger_path.exists():
            return []
        entries = []
        for line in self.ledger_path.read_text(encoding="utf-8", errors="replace").splitlines():
            s = line.strip()
            if s:
                try:
                    entries.append(json.loads(s))
                except json.JSONDecodeError:
                    continue
        return entries

    def _ledger_append(self, entry: Dict[str, Any]) -> None:
        self.base_dir.mkdir(parents=True, exist_ok=True)
        with self.ledger_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(entry, default=str) + "\n")

    def _usgs_count(self, start: datetime, end: datetime, min_mag: float) -> Optional[int]:
        url = (
            "https://earthquake.usgs.gov/fdsnws/event/1/count?format=geojson"
            f"&starttime={start.strftime('%Y-%m-%dT%H:%M:%S')}"
            f"&endtime={end.strftime('%Y-%m-%dT%H:%M:%S')}&minmagnitude={min_mag}"
        )
        data, _, _ = self._get_cached_http(url, ttl=600)
        if isinstance(data, dict) and "count" in data:
            return int(data["count"])
        return None

    def _base_rate_prob(self, min_mag: float, window_h: float) -> Optional[float]:
        now = datetime.now(timezone.utc)
        n = self._usgs_count(now - timedelta(days=365), now, min_mag)
        if n is None:
            return None
        lam_per_h = n / (365.25 * 24.0)
        return 1.0 - math.exp(-lam_per_h * window_h)

    def ledger_update(self, gridload: float, components: Dict[str, Any], cfg: Dict[str, Any], offline: bool = True) -> Dict[str, Any]:
        now = datetime.now(timezone.utc)
        entries = self.ledger_load()
        watches = [e for e in entries if e.get("type") == "watch"]
        resolved_ids = {e.get("watch_id") for e in entries if e.get("type") == "resolution"}
        crit = float(cfg.get("criterion_mag", 6.5))

        newly_resolved = []
        open_watch = None
        for w in watches:
            if w.get("id") in resolved_ids:
                continue
            w_end = datetime.fromisoformat(w["window_end"])
            w_start = datetime.fromisoformat(w["window_start"])
            if w_end <= now and not offline:
                cnt = self._usgs_count(w_start, w_end, float(w.get("criterion_mag", crit)))
                if cnt is None:
                    continue
                p_base = self._base_rate_prob(float(w.get("criterion_mag", crit)), (w_end - w_start).total_seconds() / 3600.0)
                res = {
                    "type": "resolution", "watch_id": w["id"], "resolved_at": now.isoformat(),
                    "hit": cnt > 0, "event_count": cnt,
                    "p_base": round(p_base, 3) if p_base is not None else None,
                }
                self._ledger_append(res)
                entries.append(res)
                newly_resolved.append(res)
            elif w_end > now:
                open_watch = w

        issued = None
        if gridload >= float(cfg.get("watch_threshold", 70)) and open_watch is None and not offline:
            p_base = self._base_rate_prob(crit, 40.0)
            issued = {
                "type": "watch", "id": now.isoformat(), "issued": now.isoformat(),
                "window_start": (now + timedelta(hours=32)).isoformat(),
                "window_end": (now + timedelta(hours=72)).isoformat(),
                "criterion_mag": crit, "scope": "global", "gridload": gridload,
                "components": {k: components[k] for k in ("cme_i", "atm_p", "crustal_s")},
                "assumed": components.get("assumed", []),
                "p_base_at_issue": round(p_base, 3) if p_base is not None else None,
            }
            self._ledger_append(issued)
            open_watch = issued

        resolutions = [e for e in entries if e.get("type") == "resolution"]
        hits = sum(1 for r in resolutions if r.get("hit"))
        p_bases = [r["p_base"] for r in resolutions if r.get("p_base") is not None]
        return {
            "open_watch": open_watch, "issued_now": issued, "newly_resolved": newly_resolved,
            "n_resolved": len(resolutions), "hits": hits,
            "hit_rate": round(hits / len(resolutions), 2) if resolutions else None,
            "mean_p_base": round(sum(p_bases) / len(p_bases), 3) if p_bases else None,
        }

    # ---------- Main Reading Entrypoint ----------

    def run_reading(
        self,
        live: bool = False,
        fresh: bool = False,
        include_all_hours: bool = False,
        caller_context: str = "human_cli",
        save_snapshot: bool = True,
    ) -> Dict[str, Any]:
        """
        Executes a Gnostic Grimoire reading.
        GATE S15 ENFORCEMENT:
          `live=True` is ONLY permitted when `caller_context == "human_cli"`.
          AI/MCP/CodeMode/Auto callers raising `live=True` fail closed with PermissionError.
        """
        if live and caller_context != "human_cli":
            raise PermissionError(
                f"S15 AIR-GAP LOCK: Live Grimoire network fetch denied for caller_context={caller_context!r}. "
                "Only interactive human CLI (`grimoire --live`) may fetch public science feeds."
            )

        cfg = self.load_config()
        tz = ZoneInfo(cfg["location"]["tz"])
        now_utc = datetime.now(timezone.utc)
        now_local = now_utc.astimezone(tz)
        lat, lon = float(cfg["location"]["lat"]), float(cfg["location"]["lon"])

        # 1. Pure Offline Ephemeris
        solar = self._get_solar_day(now_utc, lat, lon)
        hours = self._planetary_hours(solar[0], solar[2], solar[3], tz)
        hi = next((i for i, h in enumerate(hours) if h["start"] <= now_utc < h["end"]), None)
        p_hour = hours[hi] if hi is not None else None
        moon = self._get_moon(now_utc)
        stars = self._get_stars(now_utc, lat, lon)
        visible = self._get_visible_planets(now_utc, lat, lon)
        moonrise, moonset = self._get_moon_rise_set(now_utc, lat, lon)

        if ephem is not None:
            sun = ephem.Sun()
            sun.compute(_to_edate(now_utc))
            sun_sign = self._zodiac_of(sun)
            sidereal = str(self._build_observer(lat, lon, now_utc).sidereal_time())
            reg_geo = ephem.star("Regulus")
            reg_geo.compute(_to_edate(now_utc))
            reg_lon = degrees(ephem.Ecliptic(reg_geo).lon) % 360.0
            sun_lon = degrees(ephem.Ecliptic(sun).lon) % 360.0
            delta_lon = (reg_lon - sun_lon) % 360.0
            caz_days = delta_lon / 0.9856
            caz_sep = min(delta_lon, 360.0 - delta_lon)
            cazimi = {
                "sep": round(caz_sep, 1),
                "days": round(caz_days),
                "date": (now_utc + timedelta(days=caz_days)).strftime("%Y-%m-%d"),
                "now": bool(caz_sep < 1.0),
            }
            next_sol = _safe_dt(ephem.next_solstice(_to_edate(now_utc)))
            solstice_countdown = {"date": next_sol.strftime("%Y-%m-%d"), "days": (next_sol - now_utc).days}
        else:
            sun_sign = ("Sagittarius", "♐", 0.0)
            sidereal = "00:00:00"
            cazimi = {"sep": 120.0, "days": 120, "date": "", "now": False}
            solstice_countdown = {"date": "", "days": 0}

        # 2. Telemetry Layer (Offline Cached vs Opt-In Human Live)
        t0 = time_mod.perf_counter()
        results: Dict[str, Dict[str, Any]] = {}
        mode_label = "offline-airgap"

        if live:
            mode_label = "human-live-allowlisted"
            jobs = {
                "kp": lambda: self._fetch_kp(fresh),
                "kp_forecast": lambda: self._fetch_kp_forecast(fresh),
                "wind": lambda: self._fetch_solar_wind(fresh),
                "mag": lambda: self._fetch_mag_field(fresh),
                "xray": lambda: self._fetch_xray(fresh),
                "flare": lambda: self._fetch_flare_latest(fresh),
                "protons": lambda: self._fetch_protons(fresh),
                "scales": lambda: self._fetch_scales(fresh),
                "f107": lambda: self._fetch_f107(fresh),
                "neo": lambda: self._fetch_neo(cfg, fresh),
                "donki": lambda: self._fetch_donki_cme(cfg, fresh),
                "usgs": lambda: self._fetch_usgs(cfg, fresh),
                "gdacs": lambda: self._fetch_gdacs(fresh),
                "thermal": lambda: self._fetch_thermal_anomalies(cfg, fresh),
                "iss": lambda: self._fetch_celestrak_iss(cfg, now_utc, fresh),
                "weather": lambda: self._fetch_weather(cfg, fresh),
                "marine": lambda: self._fetch_marine(cfg, fresh),
                "schumann": lambda: self._fetch_schumann(cfg, fresh),
                "hartland": lambda: self._fetch_hartland(fresh),
            }
            with ThreadPoolExecutor(max_workers=10) as ex:
                futs = {ex.submit(fn): name for name, fn in jobs.items()}
                for fut in as_completed(futs):
                    name = futs[fut]
                    try:
                        results[name] = fut.result() or {"status": "error", "error": "empty"}
                    except Exception as exc:
                        results[name] = {"status": "error", "error": str(exc)[:140]}
        else:
            # Reuse last cached live snapshot telemetry if present (zero sockets!)
            prev = self.load_latest_snapshot()
            if isinstance(prev, dict) and prev.get("mode") == "human-live-allowlisted":
                mode_label = "offline-with-cached-telemetry"
                for sec in ("cosmic", "earth", "orbital", "local"):
                    for k, v in (prev.get(sec) or {}).items():
                        if isinstance(v, dict):
                            results[k] = v

        fetch_ms = int((time_mod.perf_counter() - t0) * 1000)

        def R(name: str) -> Dict[str, Any]:
            return results.get(name, {"status": "offline"})

        engine = compute_rhc_seismic_engine(R("wind"), R("mag"), R("xray"), R("kp"), moon, R("usgs"), R("schumann"))
        ledger = self.ledger_update(engine["gridload"], engine, cfg, offline=not live)
        predictions = self.load_predictions()

        health = {
            name: {"ok": r.get("status") == "ok", "cached": bool(r.get("cached", False))}
            for name, r in results.items()
            if r.get("status") not in ("skipped", "offline")
        }

        snapshot: Dict[str, Any] = {
            "ok": True,
            "version": "2.4-grimoire",
            "mode": mode_label,
            "timestamp_utc": now_utc.isoformat(),
            "timestamp_local": now_local.strftime("%A %d %B %Y · %H:%M %Z"),
            "location": cfg["location"],
            "astro": {
                "planetary_hour": (
                    {
                        "ruler": p_hour["ruler"], "glyph": p_hour["glyph"], "phase": p_hour["phase"],
                        "num": p_hour["num"], "tone_hz": p_hour["tone_hz"], "day_ruler": p_hour["day_ruler"],
                        "end_local": p_hour["end"].astimezone(tz).strftime("%H:%M"),
                    }
                    if p_hour else None
                ),
                "upcoming_hours": [
                    {
                        "ruler": h["ruler"], "glyph": h["glyph"], "phase": h["phase"],
                        "num": h["num"], "tone_hz": h["tone_hz"],
                        "start_local": h["start"].astimezone(tz).strftime("%H:%M"),
                        "end_local": h["end"].astimezone(tz).strftime("%H:%M"),
                    }
                    for h in (hours if include_all_hours else (hours[hi:hi + 4] if hi is not None else []))
                ],
                "moon": {
                    **moon,
                    "next_full": moon["next_full"].isoformat() if isinstance(moon.get("next_full"), datetime) else str(moon.get("next_full")),
                    "next_new": moon["next_new"].isoformat() if isinstance(moon.get("next_new"), datetime) else str(moon.get("next_new")),
                },
                "sun_sign": {"name": sun_sign[0], "glyph": sun_sign[1], "deg": round(sun_sign[2], 1)},
                "sidereal": sidereal,
                "cazimi": cazimi,
                "solstice_countdown": solstice_countdown,
                "solar": {
                    "sunrise": solar[0].astimezone(tz).strftime("%H:%M") if solar[0] else None,
                    "noon": solar[1].astimezone(tz).strftime("%H:%M") if solar[1] else None,
                    "sunset": solar[2].astimezone(tz).strftime("%H:%M") if solar[2] else None,
                    "next_sunrise": solar[3].astimezone(tz).strftime("%H:%M") if solar[3] else None,
                },
                "moonrise": moonrise.astimezone(tz).strftime("%H:%M") if moonrise else None,
                "moonset": moonset.astimezone(tz).strftime("%H:%M") if moonset else None,
                "stars": {
                    k: {
                        **v,
                        "transit": v["transit"].astimezone(tz).strftime("%H:%M") if isinstance(v.get("transit"), datetime) else None,
                    }
                    for k, v in stars.items()
                },
                "visible_planets": visible,
            },
            "cosmic": {k: R(k) for k in ("kp", "kp_forecast", "wind", "mag", "xray", "flare", "protons", "scales", "f107", "neo", "donki", "schumann", "hartland")},
            "earth": {"usgs": R("usgs"), "gdacs": R("gdacs"), "thermal": R("thermal")},
            "orbital": {"iss": R("iss")},
            "local": {"weather": R("weather"), "marine": R("marine")},
            "rhc": {
                "engine": engine,
                "ledger": ledger,
            },
            "predictions": predictions,
            "feeds": health,
            "fetch_ms": fetch_ms,
        }

        if save_snapshot and (live or not self.latest_path.exists()):
            try:
                self.latest_path.write_text(json.dumps(snapshot, default=str, indent=2), encoding="utf-8")
            except Exception:
                pass

        return snapshot

    def format_report(self, snap: Dict[str, Any], show_all_hours: bool = False) -> str:
        astro = snap["astro"]
        loc = snap["location"]
        ph = astro.get("planetary_hour")
        moon = astro["moon"]
        sun = astro["sun_sign"]
        caz = astro["cazimi"]
        eng = snap["rhc"]["engine"]
        led = snap["rhc"]["ledger"]

        lines: List[str] = [
            "╔════════════════════════════════════════════════════════════════════╗",
            "║     GNOSTIC GRIMOIRE v2.4 — Y DARLLENIAD O'R TIR (Awen Grid)       ║",
            f"║  Mode: {snap['mode']:<28}  Fetch: {snap['fetch_ms']:>4} ms              ║",
            "╚════════════════════════════════════════════════════════════════════╝",
            f"📅 {snap['timestamp_local']} | 📍 {loc['name']} ({loc['lat']}, {loc['lon']})",
        ]
        if ph:
            lines.append(
                f"🪐 {ph['glyph']} {ph['ruler']} Hour #{ph['num']} ({ph['phase']}, day of {ph['day_ruler']}) "
                f"· {ph['tone_hz']:.0f} Hz · until {ph['end_local']}"
            )
        lines.append(
            f"🌙 {moon['name']} ({moon['phase_pct']}% lit, age {moon['age_days']}d) · "
            f"{moon['sign_glyph']} {moon['sign']} {moon['sign_deg']}° · {moon['dist_km']:,} km · syzygy {moon['days_to_syzygy']}d"
        )
        lines.append(
            f"☉ Sun {sun['glyph']} {sun['name']} {sun['deg']}° · LST {astro['sidereal']} · "
            f"☉→Regulus {caz['sep']}° (cazimi {caz['date']}, {caz['days']}d)"
            + (" [CAZIMI NOW!]" if caz.get("now") else "")
        )

        # Sky & Fixed Stars
        lines.append("\n── 🌌 THE SKY & FIXED STARS ──────────────────────────────────────────")
        sol = astro.get("solar", {})
        lines.append(
            f"  Sunrise {sol.get('sunrise') or '—'} · Noon {sol.get('noon') or '—'} · "
            f"Sunset {sol.get('sunset') or '—'} · Moonrise {astro.get('moonrise') or '—'} · Moonset {astro.get('moonset') or '—'}"
        )
        vis = astro.get("visible_planets", [])
        lines.append(
            "  Above horizon: "
            + (" · ".join(f"{v['glyph']}{v['name']} {v['alt']:.0f}°@{v['az']:.0f}°" for v in vis) if vis else "Sun rules the sky")
        )
        for name, s in astro.get("stars", {}).items():
            state = "above" if s["up"] else "below"
            extra = f" · transit {s.get('transit') or '—'} ({fnum(s.get('transit_alt'))}°)" if name == "Regulus" else ""
            anchor = "  ⚓ ANCHOR WINDOW" if s.get("anchor_window") else ""
            lines.append(f"  ⭐ {name:<10} alt {s['alt']:+6.2f}°  az {s['az']:6.1f}°  {state}{extra}{anchor}")

        if show_all_hours and astro.get("upcoming_hours"):
            lines.append("\n── 🪐 ALL 24 PLANETARY HOURS ─────────────────────────────────────────")
            for h in astro["upcoming_hours"]:
                cur = " ◀ NOW" if ph and h["num"] == ph["num"] and h["phase"] == ph["phase"] else ""
                lines.append(
                    f"  {h['phase']:<5} #{h['num']:>2} {h['glyph']} {h['ruler']:<8} "
                    f"{h['start_local']} → {h['end_local']} · {h['tone_hz']:.0f} Hz{cur}"
                )

        # Cosmic / Earth / Orbital / Local summary when live or cached
        kp = snap["cosmic"].get("kp", {})
        wind = snap["cosmic"].get("wind", {})
        mag = snap["cosmic"].get("mag", {})
        xray = snap["cosmic"].get("xray", {})
        sch = snap["cosmic"].get("schumann", {})
        usgs = snap["earth"].get("usgs", {})
        gdacs = snap["earth"].get("gdacs", {})
        thermal = snap["earth"].get("thermal", {})
        iss = (snap.get("orbital") or {}).get("iss", {})
        wx = snap["local"].get("weather", {})
        if any(d.get("status") == "ok" for d in (kp, wind, usgs, gdacs, wx, sch, thermal, iss)):
            lines.append("\n── ☀️ COSMIC · 🌍 EARTH · 🛰️ ORBITAL · 🌊 LOCAL TELEMETRY ────────────")
            if kp.get("status") == "ok":
                lines.append(f"  Kp {kp['kp']:.1f} ({kp['label']}) · Wind {fnum(wind.get('speed'), '.0f')} km/s · Bz {fnum(mag.get('bz'), '+.1f')} nT · X-ray {xray.get('cls', '—')}")
            if sch.get("status") == "ok":
                lines.append(f"  Schumann F1 {fnum(sch.get('frequency'), '.2f')} Hz · amp {fnum(sch.get('amplitude'))} · Q {fnum(sch.get('q'), '.0f')}")
            if usgs.get("status") == "ok":
                lines.append(
                    f"  USGS M4.5+ (7d): {usgs['count']} events · max M{usgs['max_mag']:.1f} · "
                    f"shallow {usgs['shallow_sig']} · GR b={usgs.get('b_value') or 'n<30'} · M_eq={usgs['m_equiv']}"
                )
            if gdacs.get("status") == "ok":
                gc = gdacs.get("counts") or {}
                top_n = gdacs.get("notable") or []
                not_txt = f" · top: {top_n[0]['level']} {top_n[0]['type']} ({str(top_n[0]['name'])[:32]})" if top_n else ""
                lines.append(
                    f"  GDACS (7d): Red {gc.get('Red', 0)} · Orange {gc.get('Orange', 0)} · Green {gc.get('Green', 0)}{not_txt}"
                )
            if thermal.get("status") == "ok":
                firms_part = f" · FIRMS 24h={thermal['firms_hotspots_24h']}" if thermal.get("firms_hotspots_24h") is not None else ""
                near_part = f" · nearest {thermal['nearest_km']} km ({thermal.get('nearest_title', '')[:32]})" if thermal.get("nearest_km") is not None else ""
                lines.append(
                    f"  Thermal ({thermal.get('mode', 'eonet_keyless')}): {thermal.get('open_events', 0)} open wildfires "
                    f"({thermal.get('within_radius', 0)} local){near_part}{firms_part}"
                )
            if iss.get("status") == "ok":
                np_info = iss.get("next_pass") or {}
                np_txt = f" · next pass {str(np_info.get('rise_utc', ''))[:16]}Z (max {np_info.get('max_alt_deg')}°)" if np_info.get("rise_utc") else ""
                vis_lbl = "ABOVE HORIZON" if iss.get("above_horizon") else "below"
                lines.append(
                    f"  🛰️ Orbital ISS ({iss.get('source', 'live.ariss.org')}): sub ({fnum(iss.get('sublat_deg'))}°, {fnum(iss.get('sublon_deg'))}°) · "
                    f"alt {fnum(iss.get('alt_deg'))}° {iss.get('az_compass', '')} ({vis_lbl}) · "
                    f"period {fnum(iss.get('period_min'))}m{np_txt}"
                )
            if wx.get("status") == "ok":
                cur = wx.get("current", {})
                lines.append(
                    f"  Weather: {fnum(cur.get('temperature_2m'))}°C ({wx.get('code_text')}) · "
                    f"P {fnum(cur.get('pressure_msl'), '.0f')} hPa · Rain 7d/30d {fnum(wx.get('rain7'))}/{fnum(wx.get('rain30'))} mm"
                )

        # RHC Seismic Engine
        lines.append("\n── ⚡ RHC SEISMIC ENGINE — Null Ledger Load ──────────────────────────")
        lines.append(f"  CME_I     (Spark)     [{bar(eng['cme_i'])}] {eng['cme_i']:.2f}  (wind {eng['wind_n']:.2f} · Bz {eng['bz_n']:.2f} · X-ray {eng['xray_n']:.2f})")
        lines.append(f"  Atm_P     (Capacitor) [{bar(eng['atm_p'])}] {eng['atm_p']:.2f}  ({eng['atm_mode']} · Kp {eng['kp_n']:.2f})")
        lines.append(f"  Crustal_S (Target)    [{bar(eng['crustal_s'])}] {eng['crustal_s']:.2f}  (tidal {eng['tidal_n']:.2f} · rate {eng['rate_n']:.2f} · shallow {eng['shallow_n']:.2f})")
        lines.append(f"  GRID LOAD             [{bar(eng['gridload'] / 100.0, 20)}] {eng['gridload']}/100 — {eng['band']}")
        if eng.get("assumed"):
            lines.append(f"  (offline defaults: {', '.join(eng['assumed'])})")
        if led.get("n_resolved"):
            lines.append(f"  Ledger: {led['hits']}/{led['n_resolved']} hits (rate {led['hit_rate']}) vs Poisson base {fnum((led.get('mean_p_base') or 0) * 100, '.0f')}%")
        else:
            lines.append("  Ledger: 0 resolved watches yet — Y Gwir yn Erbyn y Byd.")

        # Open Predictions Board
        lines.append("\n── 🔮 AWEN GRID OPEN PREDICTIONS BOARD ───────────────────────────────")
        sol_cd = astro.get("solstice_countdown", {})
        for pr in snap.get("predictions", []):
            extra = f" · solstice in {sol_cd.get('days')}d ({sol_cd.get('date')})" if pr.get("countdown") == "next_solstice" and sol_cd.get("date") else ""
            lines.append(f"  [{str(pr.get('status', 'open')).upper()}] {pr['title']} — {pr.get('value', '')}{extra}")

        if snap.get("feeds"):
            ok_c = sum(1 for h in snap["feeds"].values() if h.get("ok"))
            lines.append(f"\n📡 Live Feeds: {ok_c}/{len(snap['feeds'])} alive (run `grimoire --live` for fresh human-triggered pull)")
        else:
            lines.append("\n🔒 Air-Gap Mode Active (0 network calls). Run `grimoire --live` for human-triggered science feed pull.")

        lines.append("🦁 As Above (Regulus), So Below (Earth's pulse). The Lion watches the Lion.")
        return "\n".join(lines)

    def calibrate_ledger(
        self,
        obsidian_vault: Any = None,
        min_resolved_samples: int = 10,
    ) -> Dict[str, Any]:
        """
        v2.0 Strictly Offline Empirical Self-Calibration (`grimoire --calibrate` / `--ledger-audit`):
          - Reads local `rhc_seismic_ledger.jsonl` ONLY (0 network calls; preserves Gate S15).
          - Computes empirical hit rate, mean Poisson base rate, lift over chance, and Brier score.
          - Refuses to overfit small samples (`n < min_resolved_samples`).
          - Never silently mutates the core RHC Seismic equation; writes any human-reviewable
            weight proposal solely as a versioned Decision Card in `vaults/private_vault/grimoire/`.
        """
        entries = self.ledger_load()
        watches = {w["id"]: w for w in entries if w.get("type") == "watch" and w.get("id")}
        resolutions = [r for r in entries if r.get("type") == "resolution"]
        n = len(resolutions)

        if n == 0:
            return {
                "ok": True,
                "mode": "offline-calibration-only",
                "network_calls": 0,
                "status": "insufficient_sample",
                "resolved_watches": 0,
                "min_required": min_resolved_samples,
                "recommendation": "No resolved watches yet. Keep logging via human-triggered `grimoire --live`; equation unchanged.",
            }

        hits = sum(1 for r in resolutions if r.get("hit"))
        hit_rate = round(hits / n, 4)
        p_bases = [float(r["p_base"]) for r in resolutions if r.get("p_base") is not None]
        mean_base = round(sum(p_bases) / len(p_bases), 4) if p_bases else None
        lift = round(hit_rate - mean_base, 4) if mean_base is not None else None

        # Brier score using watch gridload/100 as forecast probability
        brier_terms: List[float] = []
        hit_comp = {"cme_i": [], "atm_p": [], "crustal_s": []}
        miss_comp = {"cme_i": [], "atm_p": [], "crustal_s": []}
        for r in resolutions:
            w = watches.get(r.get("watch_id"))
            if not w:
                continue
            p_pred = clip(float(w.get("gridload", 70.0)) / 100.0)
            y = 1.0 if r.get("hit") else 0.0
            brier_terms.append((p_pred - y) ** 2)
            comps = w.get("components") or {}
            bucket = hit_comp if r.get("hit") else miss_comp
            for k in ("cme_i", "atm_p", "crustal_s"):
                if k in comps:
                    bucket[k].append(float(comps[k]))

        brier = round(sum(brier_terms) / len(brier_terms), 4) if brier_terms else None
        proposal: Optional[Dict[str, Any]] = None
        vault_note_path: Optional[str] = None

        if n < min_resolved_samples:
            status = "insufficient_sample"
            rec_txt = f"Resolved {n}/{min_resolved_samples} watches; deferring weight proposals until sample reaches {min_resolved_samples}."
        else:
            status = "calibrated_proposal_ready"
            # Identify strongest discriminative sub-term between hits and misses (human-reviewable only)
            deltas = {}
            for k in ("cme_i", "atm_p", "crustal_s"):
                hm = sum(hit_comp[k]) / len(hit_comp[k]) if hit_comp[k] else 0.0
                mm = sum(miss_comp[k]) / len(miss_comp[k]) if miss_comp[k] else 0.0
                deltas[k] = round(hm - mm, 4)
            strongest = max(deltas, key=lambda k: deltas[k])
            suggested_thresh = 75 if (lift is not None and lift < 0.05) else 70
            proposal = {
                "equation_mutated": False,
                "requires_operator_signoff": True,
                "suggested_watch_threshold": suggested_thresh,
                "strongest_discriminating_term": strongest,
                "component_hit_minus_miss_deltas": deltas,
                "cagd_eta_t": round(max(0.01, min(0.15, 0.08 * math.exp(-0.35 * (brier or 0.0) * n))), 5),
            }
            rec_txt = (
                f"Sample n={n} complete (hit_rate={hit_rate}, base={mean_base}, lift={lift}, Brier={brier}). "
                f"Proposal logged for operator review (equation untouched)."
            )
            if obsidian_vault is not None:
                try:
                    vn = obsidian_vault.write_curated_note(
                        vault="private",
                        title=f"Grimoire_Calibration_n{n}",
                        body=(
                            f"**Offline Empirical Calibration (n={n} resolved watches)**\n\n"
                            f"- Hit Rate: `{hit_rate}` vs Poisson Base: `{mean_base}` (Lift: `{lift}`)\n"
                            f"- Brier Score: `{brier}`\n"
                            f"- Strongest Term: `{strongest}` (`{deltas}`)\n"
                            f"- Proposed `watch_threshold`: `{suggested_thresh}` *(Requires manual operator sign-off; core equation NOT mutated)*"
                        ),
                        bank="private",
                        tags=["grimoire", "calibration", "rsi"],
                        lens="tesla",
                        subfolder="grimoire",
                        caller_role="admin",
                    )
                    vault_note_path = vn.get("note_path")
                except Exception:
                    pass

        cagd_eta_t = round(max(0.01, min(0.15, 0.08 * math.exp(-0.35 * (brier or 0.0) * n))), 5)
        return {
            "ok": True,
            "mode": "offline-calibration-only",
            "network_calls": 0,
            "status": status,
            "resolved_watches": n,
            "hits": hits,
            "hit_rate": hit_rate,
            "mean_poisson_base_rate": mean_base,
            "skill_lift": lift,
            "brier_score": brier,
            "cagd_eta_t": cagd_eta_t,
            "proposal": proposal,
            "vault_proposal_note": vault_note_path,
            "recommendation": rec_txt,
        }

    def evaluate_focus_ladder(
        self,
        snapshot: Optional[Dict[str, Any]] = None,
        chaperone_state: Optional[Dict[str, Any]] = None,
        prev_snapshot: Optional[Dict[str, Any]] = None,
        jepa_sidecar: Optional[Any] = None,
    ) -> Dict[str, Any]:
        """
        v2.1.0 Grimoire-Coupled Gateway Focus Ladder (Focus 3 / 10 / 12 / 15 / 21) +
        Sergeyev T^(1)/T^(2) Transient Burst Detector (100% offline, 0 network calls).
        Couples local/cached GridLoad, Kp, Schumann F1, and Sigma-1 hardware state to
        dual-receptor cognitive routing.
        """
        snap = snapshot or self.load_latest_snapshot() or self.run_reading(live=False, caller_context="offline_focus", save_snapshot=False)
        eng = snap.get("engine") or (snap.get("rhc") or {}).get("engine") or {}
        cosmic = snap.get("cosmic") or {}
        astro = snap.get("astro") or {}

        gridload = float(eng.get("gridload", 0.0))
        kp_info = cosmic.get("kp") or {}
        kp_val = float(kp_info.get("kp", 1.5)) if kp_info.get("status") == "ok" else 1.5
        sch_info = cosmic.get("schumann") or {}
        sch_f1 = float(sch_info.get("frequency", 7.83)) if sch_info.get("status") == "ok" else 7.83

        stars = astro.get("stars") or {}
        anchor_active = any(bool(s.get("anchor_window")) for s in stars.values() if isinstance(s, dict))
        moon = astro.get("moon") or {}
        syzygy_n = float(moon.get("syzygy_n", 0.5))

        chap_shield = bool(chaperone_state and chaperone_state.get("state") == "SIGMA1_SHIELD")

        # Sergeyev T^(1)/T^(2) transient burst delta check against prior snapshot if provided
        sergeyev_burst = False
        delta_grid = 0.0
        delta_kp = 0.0
        if prev_snapshot:
            p_eng = prev_snapshot.get("engine") or {}
            p_kp = (prev_snapshot.get("cosmic") or {}).get("kp") or {}
            delta_grid = round(gridload - float(p_eng.get("gridload", gridload)), 2)
            p_kp_v = float(p_kp.get("kp", kp_val)) if p_kp.get("status") == "ok" else kp_val
            delta_kp = round(kp_val - p_kp_v, 2)
            sergeyev_burst = (abs(delta_grid) >= 12.0) or (abs(delta_kp) >= 1.5)

        if chap_shield or kp_val >= 5.0 or gridload >= 70.0 or sergeyev_burst:
            focus_level = 3
            focus_name = "Focus 3 — Sigma-1 Grounding"
            receptor_mode = "SIGMA1_SHIELD"
            rebus_allowed = False
            rationale = "Geomagnetic storm, high GridLoad, Sergeyev burst, or hardware Sigma-1 Shield active."
        elif gridload >= 50.0 or kp_val >= 4.0:
            focus_level = 10
            focus_name = "Focus 10 — Mind Awake / Steady-State CLI"
            receptor_mode = "CHILL"
            rebus_allowed = False
            rationale = "Elevated GridLoad/Kp; holding deterministic steady-state focus."
        elif syzygy_n >= 0.85 and gridload < 30.0 and kp_val <= 2.0:
            focus_level = 21
            focus_name = "Focus 21 — Bridge Convergence (High-Coherence Syzygy)"
            receptor_mode = "REBUS_GREENLIGHT"
            rebus_allowed = True
            rationale = "Quiet geomagnetic sky + peak lunar syzygy; full cross-vault synthesis permitted."
        elif anchor_active and gridload < 35.0 and kp_val <= 2.5:
            focus_level = 15
            focus_name = "Focus 15 — No-Time Anchor Synthesis"
            receptor_mode = "REBUS_GREENLIGHT"
            rebus_allowed = True
            rationale = "Fixed-star anchor window active under quiet sky; deep synthesis greenlit."
        elif gridload < 40.0 and kp_val <= 3.0:
            focus_level = 12
            focus_name = "Focus 12 — Expanded Awareness (5-HT_2A REBUS)"
            receptor_mode = "REBUS_GREENLIGHT"
            rebus_allowed = True
            rationale = "Quiet geomagnetic field (Kp <= 3, GridLoad < 40); 5-HT_2A REBUS discovery unlocked."
        else:
            focus_level = 10
            focus_name = "Focus 10 — Nominal Steady-State"
            receptor_mode = "CHILL"
            rebus_allowed = False
            rationale = "Moderate environmental load; standard 6+6 RAG recommended."

        # v2.2.0 Offline JEPA temporal anomaly scoring over local cached watch ledger (0 network calls)
        jepa_temporal: Optional[Dict[str, Any]] = None
        if jepa_sidecar is not None:
            try:
                watches = [e for e in self.ledger_load() if e.get("type") == "watch"][-12:]
                series = []
                for w in watches:
                    comps = w.get("components") or {}
                    series.append([
                        float(comps.get("cme_i", 0.0)),
                        float(comps.get("atm_p", 0.0)),
                        float(comps.get("crustal_s", 0.0)),
                        float(w.get("gridload", 0.0)) / 100.0,
                    ])
                series.append([
                    float(eng.get("cme_i", 0.0)),
                    float(eng.get("atm_p", 0.0)),
                    float(eng.get("crustal_s", 0.0)),
                    float(gridload) / 100.0,
                ])
                jepa_temporal = jepa_sidecar.evaluate_temporal_anomaly(series)
            except Exception:
                jepa_temporal = None

        # v2.5.0 Branch-Free Arctan Spiral Fold Multi-Scale Telemetry Normalizer (0 network calls)
        from .phase5_crypto import arctan_spiral_fold

        spiral_fold_telemetry = {
            "gridload": arctan_spiral_fold(gridload, mu=30.0, sigma=15.0),
            "kp": arctan_spiral_fold(kp_val, mu=2.0, sigma=1.2),
            "schumann_f1_hz": arctan_spiral_fold(sch_f1, mu=7.83, sigma=0.15),
            "cme_i": arctan_spiral_fold(float(eng.get("cme_i", 0.0)), mu=0.20, sigma=0.15),
            "atm_p": arctan_spiral_fold(float(eng.get("atm_p", 0.0)), mu=0.25, sigma=0.15),
            "crustal_s": arctan_spiral_fold(float(eng.get("crustal_s", 0.0)), mu=0.35, sigma=0.20),
        }

        return {
            "ok": True,
            "network_calls": 0,
            "focus_level": focus_level,
            "focus_name": focus_name,
            "receptor_mode": receptor_mode,
            "rebus_allowed": rebus_allowed,
            "rationale": rationale,
            "telemetry": {
                "gridload": gridload,
                "band": eng.get("band", "GROUNDED"),
                "kp": kp_val,
                "schumann_f1_hz": sch_f1,
                "syzygy_n": round(syzygy_n, 3),
                "anchor_window": anchor_active,
                "chaperone_shield": chap_shield,
            },
            "spiral_fold_telemetry": spiral_fold_telemetry,
            "sergeyev_burst": {
                "triggered": sergeyev_burst,
                "delta_gridload": delta_grid,
                "delta_kp": delta_kp,
            },
            "jepa_temporal_anomaly": jepa_temporal,
        }
