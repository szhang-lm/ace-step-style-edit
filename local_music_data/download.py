"""Download every published file from a pinned dataset snapshot."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys
import time
from urllib.parse import quote

from transfer import download

HERE = Path(__file__).resolve().parent


def acquire(record, source, destination, retries):
    record = dict(record)
    record['source_url'] = ('https://huggingface.co/datasets/' + source['dataset']
                            + '/resolve/' + source['revision'] + '/'
                            + quote(record['rfilename'], safe='/'))
    for attempt in range(retries + 1):
        try:
            return {**download(record, source['revision'], destination), 'ok': True}
        except Exception as error:
            if attempt == retries:
                return {'file': record['rfilename'], 'ok': False,
                        'error': type(error).__name__, 'status': getattr(error, 'code', None)}
            time.sleep(min(2 ** attempt, 8))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', choices=['music-arena', 'sunogen', 'jamendolyrics'], default='music-arena')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--retries', type=int, default=2)
    parser.add_argument('--limit', type=int, help='Availability check only; omit to download the full snapshot')
    args = parser.parse_args()
    if args.workers < 1 or args.retries < 0 or (args.limit is not None and args.limit < 1):
        parser.error('workers and limit must be positive; retries must be nonnegative')
    source = json.loads((HERE / 'manifests' / (args.dataset + '.json')).read_text())
    records = source['files'] if args.limit is None else source['files'][:args.limit]
    root = (args.output or HERE / 'acquired' / args.dataset).resolve()
    root.mkdir(parents=True, exist_ok=True)
    state = root / 'download_status.jsonl'
    print(json.dumps({'dataset': source['dataset'], 'revision': source['revision'],
                      'full_snapshot_files': len(source['files']), 'requested_files': len(records),
                      'requested_bytes': sum(r.get('size', 0) for r in records),
                      'output': str(root)}, ensure_ascii=False), flush=True)
    results = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool, state.open('a', encoding='utf-8') as log:
        for result in pool.map(lambda record: acquire(record, source, root, args.retries), records):
            results.append(result)
            log.write(json.dumps(result, ensure_ascii=False) + '\n')
            log.flush()
            if not result['ok']:
                print(json.dumps(result, ensure_ascii=False), flush=True)
            if len(results) % 100 == 0:
                print('checked', len(results), '/', len(records), flush=True)
    failed = [r for r in results if not r['ok']]
    summary = {'dataset': source['dataset'], 'revision': source['revision'],
               'requested_files': len(records), 'verified_files': len(results) - len(failed),
               'failed_files': len(failed), 'verified_bytes': sum(r.get('size', 0) for r in results if r['ok']),
               'full_snapshot_complete': not failed and len(records) == len(source['files']),
               'failed': failed}
    (root / 'download_summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2))
    print(json.dumps(summary, ensure_ascii=False), flush=True)
    return 1 if failed else 0


if __name__ == '__main__':
    sys.exit(main())
