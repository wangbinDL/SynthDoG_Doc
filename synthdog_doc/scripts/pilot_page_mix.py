"""Count unique synthetic pages by generator language and document type across the frozen pilot recipes."""
import argparse
import collections
import hashlib
import json
import shutil
import sqlite3
import tempfile
from pathlib import Path


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(4 << 20), b''):
            h.update(block)
    return h.hexdigest()


def pinned(path, expected):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError(f'different manifest: {path}')
    return json.loads(raw)


def common_pages(db, expected):
    """Enumerate actual unpadded PLAN entries; repeated crop/layout rows are separate tasks."""
    common = {r[0] for r in db.execute('SELECT record_id FROM common_pages')}
    sql = """SELECT r.record_id,r.image_sha,r.target_sha,p.arm,p.repeat
             FROM records r JOIN plan p ON p.rid=r.id
             WHERE r.family='synthetic' AND r.element='markdown' AND p.repeat=0"""
    pairs, arms = {}, [set() for _ in range(3)]
    for page, image, target, arm, _ in db.execute(sql):
        if (not 0 <= arm < 3 or page in arms[arm] or not image or not target
                or pairs.setdefault(page, (image, target)) != (image, target)):
            raise ValueError('ambiguous original page, labels or training arm')
        arms[arm].add(page)
    if len(common) != expected or any(pages != common for pages in arms):
        raise ValueError('the three recipes do not have the same original pages')
    return pairs


def page_mix(pairs, source, manifest):
    """Join by page ID and both content digests; subject labels come from the generator's provenance."""
    parts = {Path(x['shard']).with_suffix('.jsonl').name: x for x in manifest['files']}
    if len(parts) != len(manifest['files']) or set(parts) != {f.name for f in source.glob('*.jsonl')}:
        raise ValueError('unexpected provenance shard population')
    seen, matched, index_hashes = set(), set(), {}
    before, after = collections.Counter(), collections.Counter()
    for name, spec in sorted(parts.items()):
        buckets, h = collections.Counter(), hashlib.sha256()
        rows = 0
        with (source / name).open('rb') as f:
            for line in f:
                h.update(line)
                row = json.loads(line)
                page, lang, typ = row['record_id'], row['lang'], row['doc_type']
                if (not all(isinstance(x, str) and x for x in (lang, typ, row['branch']))
                        or page != 'sdd:' + row['source_kind'] + ':' + row['name'] or page in seen):
                    raise ValueError('invalid or repeated source page')
                if row['name'].split('__', 2)[:2] != [typ, lang]:
                    raise ValueError('source language or document type disagrees with its frozen page ID')
                seen.add(page)
                buckets.update(('lang:' + lang, 'type:' + typ, 'branch:' + row['branch']))
                rows += 1
                before[lang, typ] += 1
                if page in pairs:
                    if pairs[page] != (row['image_sha256'], row['target_sha256']):
                        raise ValueError('page identity agrees but image or Markdown differs')
                    matched.add(page)
                    after[lang, typ] += 1
        if rows != spec['counts']['accepted'] or dict(buckets) != spec['buckets']:
            raise ValueError(f'source categories differ from the frozen intermediate manifest: {name}')
        index_hashes[name] = h.hexdigest()
    if len(seen) != manifest['eligible_rows'] or matched != pairs.keys():
        raise ValueError('source and training population do not reconcile')
    langs, types = sorted({k[0] for k in before}), sorted({k[1] for k in before})
    return {'unique_training_pages': len(matched), 'source_pages': len(seen), 'languages': langs,
            'document_types': types, 'language_counts': {lang: sum(after[lang, t] for t in types) for lang in langs},
            'type_counts': {t: sum(after[lang, t] for lang in langs) for t in types},
            'pages': {lang: {t: after[lang, t] for t in types} for lang in langs},
            'excluded': {lang: {t: before[lang, t] - after[lang, t] for t in types} for lang in langs},
            'index_sha256': index_hashes}


def main(args):
    recipe, remix, source = (pinned(path, pin) for path, pin in
                             ((args.recipe, args.recipe_sha), (args.remix, args.remix_sha),
                              (args.source, args.source_sha)))
    count = recipe['common_synthetic_pages']
    if (not count or remix['common_synthetic_pages'] != count or recipe['database_sha256'] != remix['database_sha256']
            or source['canary'] or source['post_exclude_exact_duplicates'] != 0):
        raise ValueError('unexpected population or changed recipe')
    dbpath = args.recipe.parent / 'PLAN.sqlite'
    with tempfile.TemporaryDirectory(dir=args.scratch) as temp:
        if shutil.disk_usage(temp).free > dbpath.stat().st_size + (512 << 20):
            dbpath = Path(shutil.copyfile(dbpath, Path(temp) / 'PLAN.sqlite'))
        if digest(dbpath) != recipe['database_sha256']:
            raise ValueError('different training plan')
        with sqlite3.connect(dbpath.resolve().as_uri() + '?mode=ro&immutable=1', uri=True) as db:
            pairs = common_pages(db, count)
    result = page_mix(pairs, args.source.parent / 'index', source)
    result.update(recipe_sha256=args.recipe_sha, remix_sha256=args.remix_sha,
                  source_manifest_sha256=args.source_sha, plan_sha256=recipe['database_sha256'],
                  script_sha256=digest(Path(__file__)), scope='Unpadded shared full-page recipe, not an A training prefix')
    with args.output.open('x', encoding='utf-8') as f:
        json.dump(result, f, sort_keys=True, indent=2, ensure_ascii=False)
        f.write('\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('recipe', 'remix', 'source'):
        parser.add_argument('--' + key, type=Path, required=True)
        parser.add_argument('--' + key + '-sha', required=True)
    parser.add_argument('--scratch', type=Path, default=Path('/dev/shm'))
    parser.add_argument('--output', type=Path, required=True)
    main(parser.parse_args())
