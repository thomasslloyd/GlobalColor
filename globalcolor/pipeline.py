"""The pipeline: plan -> download -> export.

plan      lists what Mapillary has in the region, picks a sample of images
          per map cell, and estimates the download size. Downloads no photos
          apart from a handful used to measure typical file size.
download  fetches the planned thumbnails and measures their colour.
reanalyse re-measures colour from the images already on disk.
satellite measures the vertical view (Sentinel-2 mosaic) for the same cells.
export    writes the per-cell colours to viewer/data/<region>.json.
"""

import hashlib
import heapq
import json
import random
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor

import cv2
import h3
import numpy as np

from . import colour, config, mapillary, store


def _priority(image_id):
    """Stable pseudo-random number per image, so sampling is repeatable."""
    return int(hashlib.sha1(image_id.encode()).hexdigest()[:12], 16)


def _pick(candidates, n, max_per_seq):
    """Choose n images, spreading them across capture sequences."""
    chosen, per_seq, leftover = [], defaultdict(int), []
    for img in sorted(candidates, key=lambda i: _priority(i['id'])):
        if per_seq[img['seq']] < max_per_seq:
            per_seq[img['seq']] += 1
            chosen.append(img)
        else:
            leftover.append(img)
        if len(chosen) == n:
            return chosen
    return chosen + leftover[:n - len(chosen)]


def plan(region, probe=30):
    token = config.mapillary_token()
    bbox = config.REGIONS[region]['bbox']
    west, south, east, north = bbox
    tiles = mapillary.tiles_for_bbox(bbox)
    print(f'Listing Mapillary coverage for {region}: {len(tiles)} tiles')

    keep = config.IMAGES_PER_CELL * 6     # candidates remembered per cell
    heaps = defaultdict(list)             # cell -> heap of (-priority, id, img)
    available = defaultdict(int)
    seen = panos = 0

    def fetch(tile):
        return list(mapillary.images_in_tile(*tile, token))

    start = time.time()
    with ThreadPoolExecutor(8) as pool:
        for i, images in enumerate(pool.map(fetch, tiles), 1):
            for img in images:
                if not (west <= img['lon'] <= east and south <= img['lat'] <= north):
                    continue
                seen += 1
                if img['is_pano']:
                    panos += 1
                    continue
                cell = h3.latlng_to_cell(img['lat'], img['lon'], config.H3_RES)
                available[cell] += 1
                item = (-_priority(img['id']), img['id'], img)
                if len(heaps[cell]) < keep:
                    heapq.heappush(heaps[cell], item)
                elif item > heaps[cell][0]:
                    heapq.heapreplace(heaps[cell], item)
            if i % 100 == 0 or i == len(tiles):
                print(f'  {i}/{len(tiles)} tiles, {seen:,} images seen '
                      f'({time.time() - start:.0f}s)')

    db = store.connect()
    db.execute("DELETE FROM images WHERE region = ? AND status = 'planned'", (region,))
    db.execute('DELETE FROM cells WHERE region = ?', (region,))
    selected = []
    for cell, heap in heaps.items():
        db.execute('INSERT INTO cells VALUES (?, ?, ?)', (region, cell, available[cell]))
        for img in _pick([h[2] for h in heap], config.IMAGES_PER_CELL,
                         config.MAX_PER_SEQUENCE):
            selected.append(img)
            db.execute(
                'INSERT OR IGNORE INTO images '
                '(id, region, cell, lon, lat, captured_at, compass, seq) '
                'VALUES (?, ?, ?, ?, ?, ?, ?, ?)',
                (img['id'], region, cell, img['lon'], img['lat'],
                 img['captured_at'], img['compass'], img['seq']))
    db.commit()

    # Measure typical thumbnail size on a few images to estimate the total.
    sizes = []
    for img in random.Random(0).sample(selected, min(probe, len(selected))):
        url = mapillary.thumb_url(img['id'], token, config.THUMB_FIELD)
        data = mapillary.download(url) if url else None
        if data:
            sizes.append(len(data))
    todo = db.execute("SELECT COUNT(*) FROM images WHERE region = ? AND status = 'planned'",
                      (region,)).fetchone()[0]
    mean_size = float(np.mean(sizes)) if sizes else 0.0
    estimate = todo * mean_size
    store.set_meta(db, f'{region}.estimate_bytes', int(estimate))
    db.commit()

    print()
    print(f'Images on Mapillary in the area : {seen:,} ({panos:,} panoramas skipped)')
    print(f'Map cells with coverage         : {len(heaps):,}')
    print(f'Images selected (max {config.IMAGES_PER_CELL}/cell)   : {len(selected):,}')
    print(f'Still to download               : {todo:,}')
    if sizes:
        print(f'Typical thumbnail ({config.THUMB_FIELD}) : {mean_size / 1024:.1f} KB '
              f'(measured on {len(sizes)})')
        print(f'ESTIMATED DOWNLOAD              : {estimate / 1e6:,.0f} MB')
    else:
        print('Could not measure thumbnail size; no estimate available.')
    print(f'Data folder                     : {config.DATA_DIR}')


def _fetch_and_measure(args):
    region, row, token, keep_images = args
    path = store.image_path(region, row['cell'], row['id'])
    data = path.read_bytes() if path.exists() else None
    if data is None:
        url = mapillary.thumb_url(row['id'], token, config.THUMB_FIELD)
        data = mapillary.download(url) if url else None
        if data is None:
            return row['id'], None, 0
        if keep_images:
            path.write_bytes(data)
    bgr = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if bgr is None:
        return row['id'], None, len(data)
    return row['id'], colour.analyse_image(bgr), len(data)


def download(region, yes=False, keep_images=True, limit=None):
    db = store.connect()
    rows = db.execute("SELECT id, cell FROM images WHERE region = ? AND status = 'planned'",
                      (region,)).fetchall()
    if limit:
        rows = rows[:limit]
    estimate = int(store.get_meta(db, f'{region}.estimate_bytes', 0))
    print(f'{len(rows):,} images to download, estimated {estimate / 1e6:,.0f} MB '
          f'into {config.DATA_DIR}')
    if not rows:
        return
    if not yes:
        print('Nothing downloaded. Re-run with --yes to start.')
        return

    token = config.mapillary_token()
    jobs = [(region, dict(r), token, keep_images) for r in rows]
    done = failed = total_bytes = 0
    start = time.time()
    with ThreadPoolExecutor(16) as pool:
        for image_id, result, size in pool.map(_fetch_and_measure, jobs):
            total_bytes += size
            if result is None:
                failed += 1
                db.execute("UPDATE images SET status = 'failed' WHERE id = ?", (image_id,))
            else:
                done += 1
                db.execute("UPDATE images SET status = 'done', bytes = ?, result = ? "
                           'WHERE id = ?', (size, json.dumps(result), image_id))
            if (done + failed) % 500 == 0:
                db.commit()
                print(f'  {done + failed:,}/{len(rows):,}  {total_bytes / 1e6:,.0f} MB  '
                      f'{failed} failed  ({time.time() - start:.0f}s)')
    db.commit()
    print(f'Finished: {done:,} measured, {failed:,} failed, {total_bytes / 1e6:,.0f} MB')


def _measure_file(job):
    image_id, path = job
    bgr = cv2.imread(path)
    return image_id, (json.dumps(colour.analyse_image(bgr)) if bgr is not None else None)


def reanalyse(region):
    """Re-measure colours from images already on disk (after a method change)."""
    db = store.connect()
    jobs = []
    for r in db.execute("SELECT id, cell FROM images WHERE region = ? AND status = 'done'",
                        (region,)):
        path = store.image_path(region, r['cell'], r['id'])
        if path.exists():
            jobs.append((r['id'], str(path)))
    print(f'Re-measuring {len(jobs):,} images from disk')
    n = 0
    start = time.time()
    with ProcessPoolExecutor() as pool:
        for image_id, result in pool.map(_measure_file, jobs, chunksize=200):
            if result is not None:
                db.execute('UPDATE images SET result = ? WHERE id = ?', (result, image_id))
                n += 1
            if n % 10000 == 0:
                db.commit()
                print(f'  {n:,}/{len(jobs):,} ({time.time() - start:.0f}s)')
    db.commit()
    print(f'Re-measured {n:,} images')


def _viewer_colours(summary, weight_key):
    return {
        'average': colour.to_hex(summary['average']),
        'lab': [round(v, 4) for v in summary['average']],
        'chroma': round(summary['chroma'], 4),
        'palette': [{'hex': colour.to_hex(p['lab']),
                     'lab': [round(v, 4) for v in p['lab']],
                     'weight': round(p[weight_key], 3)} for p in summary['palette']],
    }


def export(region, min_images=5):
    """Write viewer/data/<region>.json: street-level and satellite colour per cell."""
    db = store.connect()
    by_cell = defaultdict(list)
    dropped = defaultdict(lambda: defaultdict(int))
    for r in db.execute("SELECT id, cell, result FROM images "
                        "WHERE region = ? AND status = 'done'", (region,)):
        result = json.loads(r['result'])
        problem = colour.exposure_problem(result)
        if problem:
            dropped[r['cell']][problem] += 1
        else:
            by_cell[r['cell']].append((r['id'], result))
    available = {r['cell']: r['available'] for r in
                 db.execute('SELECT cell, available FROM cells WHERE region = ?', (region,))}
    satellite = {r['cell']: json.loads(r['result']) for r in
                 db.execute('SELECT cell, result FROM satellite WHERE region = ?', (region,))}

    totals = defaultdict(int)
    for reasons in dropped.values():
        for reason, count in reasons.items():
            totals[reason] += count

    cells = []
    for cell in sorted(set(by_cell) | set(satellite)):
        entry = {'h3': cell}
        items = by_cell.get(cell, [])
        if len(items) >= min_images:
            summary = colour.summarise_cell([res for _, res in items])
            entry['street'] = _viewer_colours(summary, 'weight')
            entry['street'].update({
                'n': len(items),
                'excluded': sum(dropped[cell].values()),
                'available': available.get(cell),
                'samples': [i for i, _ in items[:6]],
            })
        if cell in satellite:
            sat = satellite[cell]
            entry['sat'] = _viewer_colours(
                {'average': sat['mean'], 'chroma': sat['chroma'], 'palette': sat['palette']},
                'share')
        if 'street' in entry and 'sat' in entry:
            entry['diff'] = round(float(np.linalg.norm(
                np.array(entry['street']['lab']) - np.array(entry['sat']['lab']))), 4)
        if 'street' in entry or 'sat' in entry:
            cells.append(entry)

    config.VIEWER_DATA_DIR.mkdir(parents=True, exist_ok=True)
    out = config.VIEWER_DATA_DIR / f'{region}.json'
    out.write_text(json.dumps({
        'region': region,
        'name': config.REGIONS[region]['name'],
        'bbox': config.REGIONS[region]['bbox'],
        'h3_res': config.H3_RES,
        'sources': {
            'street': 'Mapillary street-level imagery (CC BY-SA)',
            'sat': 'Sentinel-2 cloudless 2017 by EOX (CC BY 4.0)',
        },
        'excluded_images': dict(totals),
        'cells': cells,
    }, separators=(',', ':')))
    street = sum('street' in c for c in cells)
    sat = sum('sat' in c for c in cells)
    print(f'Excluded images: {dict(totals)}')
    print(f'Exported {len(cells):,} cells ({street:,} with street level, {sat:,} with satellite)')
    print(f'Wrote {out} ({out.stat().st_size / 1e6:.1f} MB)')
