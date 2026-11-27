"""Settings for the Global Colour pipeline.

Everything that is large or secret lives outside the repository:
  - images and the working database go in DATA_DIR (default ~/GlobalColorData)
  - tokens are read from the environment or the repo's .env file (git-ignored)
"""

import os
from pathlib import Path

REPO_DIR = Path(__file__).resolve().parent.parent


def load_env():
    """Load NAME=value pairs from the repo's .env file into os.environ."""
    env_file = REPO_DIR / '.env'
    if not env_file.exists():
        return
    for line in env_file.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith('#') or '=' not in line:
            continue
        name, value = line.split('=', 1)
        os.environ.setdefault(name.strip(), value.strip().strip('"\''))


load_env()

# Where images and the working database are kept. Change with the
# GLOBALCOLOR_DATA variable (e.g. to point at an external SSD).
DATA_DIR = Path(os.environ.get('GLOBALCOLOR_DATA', '~/GlobalColorData')).expanduser()

# Where the viewer reads its results from (small files, kept in the repo).
VIEWER_DATA_DIR = REPO_DIR / 'viewer' / 'data'

# Regions: bounding box as (west, south, east, north) in degrees.
REGIONS = {
    'london': {
        'name': 'London',
        'bbox': (-0.5104, 51.2868, 0.3340, 51.6919),
    },
}

# H3 resolution of the map cells. 8 is roughly 0.7 km2 per hexagon.
H3_RES = 8

# How many street-level images to sample in each cell.
IMAGES_PER_CELL = 30

# At most this many of a cell's images may come from one capture sequence
# (one drive or walk), so a single journey cannot dominate a cell.
MAX_PER_SEQUENCE = 3

# Mapillary thumbnail to download: thumb_256_url, thumb_512_url, ...
THUMB_FIELD = 'thumb_256_url'

# Vertical band of each image that is measured, as fractions of image
# height from the top. Skips most of the sky above and the road below.
BAND_TOP = 0.35
BAND_BOTTOM = 0.75

# Exposure filter. An image is left out of a cell's colours when, measured
# over the whole frame in Oklab lightness (0 black .. 1 white), it is:
MIN_MEAN_LIGHTNESS = 0.28   # darker on average than this: night or dusk
MAX_DARK_FRACTION = 0.50    # more than this share of pixels near black (L < 0.2)
MAX_BRIGHT_FRACTION = 0.50  # more than this share of pixels blown out (L > 0.95)
MIN_LIGHTNESS_SPREAD = 0.05 # less lightness variation than this: blank frame

# Satellite comparison layer: Sentinel-2 cloudless mosaic by EOX (2017
# edition, CC BY 4.0). Zoom 13 is roughly 12 m per pixel at London.
SATELLITE_LAYER = 's2cloudless-2017_3857'
SATELLITE_URL = ('https://tiles.maps.eox.at/wmts/1.0.0/{layer}/default/'
                 'GoogleMapsCompatible/{z}/{y}/{x}.jpg')
SATELLITE_ZOOM = 13

# Number of colours in each image's and each cell's palette.
PALETTE_SIZE = 5


def mapillary_token():
    token = os.environ.get('MAPILLARY_TOKEN')
    if not token:
        raise SystemExit('MAPILLARY_TOKEN not found. Add it to the .env file '
                         '(see .env.example).')
    return token
