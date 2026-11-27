"""Satellite (vertical view) colour per map cell.

Uses the Sentinel-2 cloudless mosaic by EOX: a cloud-free composite of
satellite imagery served as ordinary map tiles, no account needed. Tiles
are stitched into one picture of the region, then the pixels inside each
hexagonal cell are measured exactly like a street-level image.
"""

import json
import math

import cv2
import h3
import numpy as np

from . import colour, config, mapillary, store

TILE = 256


def _tile_path(region, z, x, y):
    d = store.region_dir(region) / 'satellite'
    d.mkdir(parents=True, exist_ok=True)
    return d / f'{z}_{x}_{y}.jpg'


def _mosaic(region):
    """Download (or reuse) the tiles for the region and stitch them."""
    z = config.SATELLITE_ZOOM
    tiles = mapillary.tiles_for_bbox(config.REGIONS[region]['bbox'], z)
    xs = sorted({t[0] for t in tiles})
    ys = sorted({t[1] for t in tiles})
    image = np.zeros((len(ys) * TILE, len(xs) * TILE, 3), np.uint8)
    fetched = total_bytes = 0
    for x, y in tiles:
        path = _tile_path(region, z, x, y)
        if not path.exists():
            url = config.SATELLITE_URL.format(layer=config.SATELLITE_LAYER, z=z, x=x, y=y)
            data = mapillary.download(url)
            if data is None:
                raise SystemExit(f'Could not download satellite tile {url}')
            path.write_bytes(data)
            fetched += 1
            total_bytes += len(data)
        tile = cv2.imread(str(path))
        r, c = (y - ys[0]) * TILE, (x - xs[0]) * TILE
        image[r:r + TILE, c:c + TILE] = tile
    print(f'Satellite mosaic: {len(tiles)} tiles ({fetched} downloaded, '
          f'{total_bytes / 1e6:.1f} MB), {image.shape[1]}x{image.shape[0]} px')
    return image, xs[0], ys[0], z


def _to_pixel(lat, lng, x0, y0, z):
    n = 2 ** z
    px = (lng + 180.0) / 360.0 * n
    py = (1.0 - math.asinh(math.tan(math.radians(lat))) / math.pi) / 2.0 * n
    return (px - x0) * TILE, (py - y0) * TILE


def region_cells(region):
    """Every map cell whose centre lies in the region's bounding box."""
    west, south, east, north = config.REGIONS[region]['bbox']
    box = h3.LatLngPoly([(south, west), (south, east), (north, east), (north, west)])
    return set(h3.polygon_to_cells(box, config.H3_RES))


def build(region):
    image, x0, y0, z = _mosaic(region)
    lab_image = colour.srgb_to_oklab(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    height, width = image.shape[:2]

    db = store.connect()
    cells = region_cells(region) | {r['cell'] for r in db.execute(
        'SELECT cell FROM cells WHERE region = ?', (region,))}
    db.execute('DELETE FROM satellite WHERE region = ?', (region,))
    done = 0
    for cell in cells:
        pts = np.array([_to_pixel(lat, lng, x0, y0, z)
                        for lat, lng in h3.cell_to_boundary(cell)])
        left, top = np.floor(pts.min(axis=0)).astype(int)
        right, bottom = np.ceil(pts.max(axis=0)).astype(int)
        if left < 0 or top < 0 or right >= width or bottom >= height:
            continue  # hexagon pokes outside the downloaded picture
        mask = np.zeros((bottom - top + 1, right - left + 1), np.uint8)
        cv2.fillPoly(mask, [np.round(pts - (left, top)).astype(np.int32)], 1)
        pixels = lab_image[top:bottom + 1, left:right + 1][mask == 1]
        result = colour.analyse_pixels(pixels)
        result['pixels'] = int(len(pixels))
        db.execute('INSERT INTO satellite VALUES (?, ?, ?)',
                   (region, cell, json.dumps(result)))
        done += 1
    db.commit()
    print(f'Measured satellite colour for {done:,} of {len(cells):,} cells')
