"""Read NYUSIM path-loss exports as an alternative channel backend.

NYUSIM writes CSV files with path power, delay, azimuth/elevation of departure
and arrival.  This reader converts such an export into the small path structure
used by the generator, without requiring NYUSIM itself.
"""

from __future__ import annotations

from pathlib import Path


def read_nyusim_csv(path: str | Path) -> list[dict]:
    """Parse a NYUSIM CSV export into path dictionaries.

    Expected columns (case-insensitive, order-independent): ``power`` (dBm),
    ``delay`` (ns), ``aoa``/``aod`` (degrees).  Missing optional columns default
    to zero.
    """
    text = Path(path).read_text(encoding="utf-8", errors="ignore").splitlines()
    rows = [line for line in text if line.strip() and not line.startswith("#")]
    if not rows:
        return []
    header = [h.strip().lower() for h in rows[0].split(",")]

    def col(name: str) -> int | None:
        return header.index(name) if name in header else None

    idx_power = col("power") if col("power") is not None else col("path_power")
    if idx_power is None:
        raise ValueError("NYUSIM CSV needs a 'power' column")
    idx_delay = col("delay")
    idx_aod = col("aod") if col("aod") is not None else col("aoa")
    out = []
    for line in rows[1:]:
        parts = line.split(",")
        try:
            power = float(parts[idx_power])
        except (ValueError, IndexError):
            continue
        out.append(
            {
                "power_dbm": power,
                "delay_ns": float(parts[idx_delay]) if idx_delay is not None else 0.0,
                "departure_deg": float(parts[idx_aod]) if idx_aod is not None else 0.0,
            }
        )
    return out
