"""Check consistency of aggregate tables without opening the licensed data."""
import argparse
from pathlib import Path
import json
import math
import sys

from .evaluate import signature, schedule
from .source import DIGEST


def match(a, b):
    assert math.isfinite(a) and math.isclose(a, b, rel_tol=1e-11, abs_tol=1e-12), (a, b)


def check_condition(folder, split, mode, count):
    with (folder / (split + '-' + mode + '.json')).open(encoding='utf-8') as src:
        report = json.load(src)
    assert report['archive_sha256'] == DIGEST and report['version'] == signature()
    assert report['n'] == count and report['empty'] == 0
    assert (report['split'], report['mode']) == (split, mode)
    upstream, pattern, methods = schedule(mode)
    assert (report['foreground'], report['pattern']) == (upstream, pattern)
    assert set(report['metrics']) == set(methods)
    ref = report['metrics']['guided']
    for case in report['metrics'].values():
        for k in ('seeds', 'eligible', 'off_plane_reference', 'off_reference',
                  'support', 'unmarked_id', 'instances', 'edges'):
            assert case[k] == ref[k]
        assert case['min_accuracy'] <= case['mean_accuracy'] <= case['max_accuracy'] <= 1
        assert case['min_accuracy'] <= case['median_accuracy'] <= case['max_accuracy']
        assert 0 <= case['id_recall_macro'] <= 1
        assert 0 <= case['median_s'] <= case['total_s']
        assert 0 < case['eligible'] <= case['off_plane_reference']
        assert case['right'] + case['wrong'] + case['unknown'] == case['eligible']
        assert case['edge_right'] + case['merged'] <= case['edges']
        match(case['pooled_accuracy'], case['right'] / case['eligible'])
        match(case['edge_both_correct'], case['edge_right'] / case['edges'])
        match(case['edge_collapse'], case['merged'] / case['edges'])
        match(case['off_plane_volume_recovered'], case['right'] / case['off_plane_reference'])
        if 'reviewed' in case:
            assert case['flagged_errors'] <= min(case['reviewed'], case['wrong'])
            match(case['review_share_of_assigned'], case['reviewed'] / (case['eligible'] - case['unknown']))
            match(case['error_capture'], case['flagged_errors'] / case['wrong'])
            match(case['review_error_rate'], case['flagged_errors'] / case['reviewed'])
    assert {q['versus'] for q in report['paired']} == set(methods) - {'guided'}
    for pair in report['paired']:
        assert pair['improved'] + pair['unchanged'] + pair['reduced'] == count
        match(pair['mean_difference'], ref['mean_accuracy'] - report['metrics'][pair['versus']]['mean_accuracy'])
        assert pair['omit_one_range'][0] <= pair['mean_difference'] <= pair['omit_one_range'][1]
    print(split, mode, 'OK')
    return report


def check_extension(folder, main):
    data = json.loads((folder / 'development-guard.json').read_bytes())
    assert data['primary_version'] == signature() and data['split'] == 'development'
    for name, n in [('pilot', 8), ('remaining', 41), ('all_blocks', 49)]:
        section = data[name]
        assert section['n'] == n
        t = section['totals']
        for field in ('held', 'errors', 'contact'):
            assert t['primary_' + field] <= t['expanded_' + field]
        for k in ('primary', 'expanded'):
            q = section[k]
            kept = t['assigned'] - t[k + '_held']
            match(q['assigned_held'], t[k + '_held'] / t['assigned'])
            match(q['error_capture'], t[k + '_errors'] / t['errors'])
            match(q['contact_capture'], t[k + '_contact'] / t['contact'])
            match(q['eligible_kept'], kept / t['eligible'])
            match(q['kept_accuracy'], 1 - (t['errors'] - t[k + '_errors']) / kept)
    for k, v in t.items():
        assert data['pilot']['totals'][k] + data['remaining']['totals'][k] == v
    ref = main['metrics']['guided']
    assert t['eligible'] == ref['eligible'] and t['assigned'] == ref['eligible'] - ref['unknown']
    assert t['errors'] == ref['wrong'] and t['primary_held'] == ref['reviewed']
    assert t['primary_errors'] == ref['flagged_errors']
    print('Development inspection study agrees with independent base run.')


def run(folder):
    first = check_condition(folder, 'reserved', 'main', 25)
    second = check_condition(folder, 'reserved', 'parallel', 25)
    assert first['upstream_hash'] == second['upstream_hash']
    ideal = check_condition(folder, 'reserved', 'oracle', 25)
    guided = ideal['metrics']['guided']
    assert guided['eligible'] == first['metrics']['guided']['off_plane_reference']
    assert guided['off_reference'] == 0
    development = check_condition(folder, 'development', 'main', 49)
    check_extension(folder, development)


if __name__ == '__main__':
    if sys.flags.optimize:
        raise SystemExit('Use Python without optimization flags.')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    run(parser.parse_args().folder)
