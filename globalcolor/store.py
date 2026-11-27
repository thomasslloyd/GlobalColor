"""Working database (SQLite) kept in the data folder, outside the repo."""

import sqlite3

from . import config

SCHEMA = """
CREATE TABLE IF NOT EXISTS images (
    id TEXT PRIMARY KEY,
    region TEXT NOT NULL,
    cell TEXT NOT NULL,
    lon REAL, lat REAL,
    captured_at INTEGER,
    compass REAL,
    seq TEXT,
    status TEXT NOT NULL DEFAULT 'planned',  -- planned | done | failed
    bytes INTEGER,
    result TEXT                               -- JSON from colour.analyse_image
);
CREATE INDEX IF NOT EXISTS images_region_cell ON images(region, cell);
CREATE TABLE IF NOT EXISTS cells (
    region TEXT NOT NULL,
    cell TEXT NOT NULL,
    available INTEGER,                        -- images Mapillary has in the cell
    PRIMARY KEY (region, cell)
);
CREATE TABLE IF NOT EXISTS satellite (
    region TEXT NOT NULL,
    cell TEXT NOT NULL,
    result TEXT,                              -- JSON from colour.analyse_pixels
    PRIMARY KEY (region, cell)
);
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT);
"""


def region_dir(region):
    d = config.DATA_DIR / region
    d.mkdir(parents=True, exist_ok=True)
    return d


def image_path(region, cell, image_id):
    d = region_dir(region) / 'images' / cell
    d.mkdir(parents=True, exist_ok=True)
    return d / f'{image_id}.jpg'


def connect():
    config.DATA_DIR.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(config.DATA_DIR / 'globalcolor.sqlite')
    db.row_factory = sqlite3.Row
    db.executescript(SCHEMA)
    return db


def set_meta(db, key, value):
    db.execute('INSERT OR REPLACE INTO meta VALUES (?, ?)', (key, str(value)))


def get_meta(db, key, default=None):
    row = db.execute('SELECT value FROM meta WHERE key = ?', (key,)).fetchone()
    return row['value'] if row else default
