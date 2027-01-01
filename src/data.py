"""Load the Navion data file.

Reads data/raw/navion_teper1969.txt, where each line holds a name, a
value, its units and its source, for example:

    S               184         ft^2            Fig. X 1, p. 100

Units: English (ft, slug, lb, s). Derivatives are per rad.
See docs/assumptions-log.txt for where every number comes from.
"""

import re
from pathlib import Path

# Standard gravity, 9.80665 m/s^2 converted to ft/s^2.
G = 32.174

# Default location of the data file, found from this file's location
# so it works no matter which folder the code is run from.
DEFAULT_PATH = (
    Path(__file__).resolve().parents[1] / "data" / "raw" / "navion_teper1969.txt"
)

# name, value, units, source. Units and source are separated by two or
# more spaces, because some units contain a single space ("slug ft^2").
_LINE = re.compile(r"^(\S+)\s+(\S+)\s+(.+?)\s{2,}(.+)$")


def load_navion_table(path=DEFAULT_PATH):
    """Return {name: (value, units, source)} for every entry in the file.

    Lines that are empty or start with # are skipped. Any other line
    that does not fit the pattern raises an error, so a typo in the
    file cannot pass silently.
    """
    table = {}
    for number, raw in enumerate(Path(path).read_text().splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        match = _LINE.match(line)
        if match is None:
            raise ValueError(f"Line {number} does not fit the format: {raw!r}")
        name, value, units, source = match.groups()
        if name in table:
            raise ValueError(f"Line {number}: {name} appears twice")
        table[name] = (float(value), units.strip(), source.strip())
    return table


def load_navion(path=DEFAULT_PATH):
    """Return {name: value} for every entry in the file."""
    return {name: entry[0] for name, entry in load_navion_table(path).items()}
