"""Mapillary access: list images in an area and fetch thumbnails.

Uses only the published API (https://www.mapillary.com/developer/api-documentation):
  - coverage vector tiles at zoom 14 list every image with its position
  - the Graph API gives a thumbnail URL for an image id
"""

import math
import time

import mapbox_vector_tile
import requests

TILE_URL = 'https://tiles.mapillary.com/maps/vtp/mly1_public/2/{z}/{x}/{y}'
GRAPH_URL = 'https://graph.mapillary.com'
ZOOM = 14  # the only zoom level whose tiles list individual images

session = requests.Session()


def _get(url, *, tries=4, **kwargs):
    """GET with simple retry on rate limiting and server errors."""
    for attempt in range(tries):
        try:
            r = session.get(url, timeout=30, **kwargs)
        except requests.RequestException:
            if attempt == tries - 1:
                raise
            time.sleep(2 ** attempt)
            continue
        if r.status_code in (429, 500, 502, 503, 504) and attempt < tries - 1:
            time.sleep(2 ** attempt)
            continue
        return r
    return r


def tiles_for_bbox(bbox, z=ZOOM):
    """All (x, y) tiles at zoom z that touch bbox = (west, south, east, north)."""
    west, south, east, north = bbox
    n = 2 ** z

    def xtile(lon):
        return int((lon + 180.0) / 360.0 * n)

    def ytile(lat):
        return int((1.0 - math.asinh(math.tan(math.radians(lat))) / math.pi) / 2.0 * n)

    return [(x, y)
            for x in range(xtile(west), xtile(east) + 1)
            for y in range(ytile(north), ytile(south) + 1)]


def images_in_tile(x, y, token, z=ZOOM):
    """Yield a dict for every image point in one coverage tile."""
    r = _get(TILE_URL.format(z=z, x=x, y=y), params={'access_token': token})
    if r.status_code == 404 or not r.content:
        return
    r.raise_for_status()
    layer = mapbox_vector_tile.decode(r.content).get('image')
    if not layer:
        return
    extent = layer.get('extent', 4096)
    n = 2 ** z
    for f in layer['features']:
        px, py = f['geometry']['coordinates']
        # the decoder returns y measured upwards from the tile's bottom edge
        fx = (x + px / extent) / n
        fy = (y + (extent - py) / extent) / n
        p = f['properties']
        yield {
            'id': str(p['id']),
            'lon': fx * 360.0 - 180.0,
            'lat': math.degrees(math.atan(math.sinh(math.pi * (1 - 2 * fy)))),
            'captured_at': p.get('captured_at'),
            'compass': p.get('compass_angle'),
            'seq': p.get('sequence_id'),
            'is_pano': bool(p.get('is_pano')),
        }


def thumb_url(image_id, token, field):
    """Thumbnail URL for one image, or None if the image is unavailable."""
    r = _get(f'{GRAPH_URL}/{image_id}', params={'fields': field},
             headers={'Authorization': f'OAuth {token}'})
    if r.status_code != 200:
        return None
    return r.json().get(field)


def download(url):
    """Fetch an image's bytes, or None on failure."""
    r = _get(url)
    return r.content if r.status_code == 200 else None
