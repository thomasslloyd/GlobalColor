"""Command line: python -m globalcolor <command> [region]"""

import argparse

from . import config, pipeline, satellite


def main():
    parser = argparse.ArgumentParser(prog='globalcolor', description=pipeline.__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest='command', required=True)

    def add(name, help):
        p = sub.add_parser(name, help=help)
        p.add_argument('region', nargs='?', default='london', choices=config.REGIONS)
        return p

    add('plan', 'list coverage, choose a sample, estimate download size')
    d = add('download', 'download the planned thumbnails and measure colour')
    d.add_argument('--yes', action='store_true', help='confirm the download')
    d.add_argument('--discard-images', action='store_true',
                   help='do not keep thumbnails on disk after measuring')
    d.add_argument('--limit', type=int, help='only process this many images')
    add('reanalyse', 're-measure colours from images already on disk')
    add('export', 'write per-cell colours for the viewer')
    add('satellite', 'download the satellite mosaic and measure it per cell')

    args = parser.parse_args()
    if args.command == 'plan':
        pipeline.plan(args.region)
    elif args.command == 'download':
        pipeline.download(args.region, yes=args.yes,
                          keep_images=not args.discard_images, limit=args.limit)
    elif args.command == 'reanalyse':
        pipeline.reanalyse(args.region)
    elif args.command == 'export':
        pipeline.export(args.region)
    elif args.command == 'satellite':
        satellite.build(args.region)


if __name__ == '__main__':
    main()
