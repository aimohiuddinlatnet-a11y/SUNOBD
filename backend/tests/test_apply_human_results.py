"""Unit tests for scripts/apply_human_results.py with a fake results.json (no real owner data)."""
import csv
import importlib.util
import json
import pathlib

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[3]
spec = importlib.util.spec_from_file_location('apply_human_results', ROOT / 'scripts' / 'apply_human_results.py')
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)

CAT = {
    'items': [
        {'id': 'a1', 'kind': 'listen', 'informs': ['REQ-1', 'REQ-2'], 'supports': ['CTX-1']},
        {'id': 'a2', 'kind': 'ab', 'informs': ['REQ-1'], 'supports': []},
        {'id': 'a3', 'kind': 'check', 'informs': ['REQ-3'], 'supports': []},
        {'id': 'u1', 'kind': 'unavailable', 'informs': ['VID-X'], 'supports': []},
        {'id': 'u2', 'kind': 'unavailable', 'informs': ['REQ-2'], 'supports': []},
        {'id': 'd1', 'kind': 'decision', 'informs': [], 'supports': ['REQ-9']},
    ]
}


def res(items, **kw):
    d = {'schema': mod.RESULTS_SCHEMA, 'exported_at': '2026-12-18T10:00:00Z', 'listener': 'Tester', 'device': 'headphones', 'items': items, 'decisions': {}}
    d.update(kw)
    return d


def rows_by_id(rows):
    return {r['id']: r for r in rows}


def test_nothing_marked_gives_no_rows():
    rows, _ = mod.compute_rows(res({'a1': {'verdict': 'NOT_PLAYED'}, 'a2': {'verdict': 'NOT_PLAYED'}}), CAT)
    assert rows == []
    rows, _ = mod.compute_rows(res({}), CAT)
    assert rows == []


def test_pass_only_when_all_mapped_items_pass():
    rows, _ = mod.compute_rows(res({'a1': {'verdict': 'PASS'}, 'a2': {'verdict': 'PASS'}, 'a3': {'verdict': 'PASS'}}), CAT)
    r = rows_by_id(rows)
    assert r['REQ-1']['verdict'] == 'PASS'
    assert r['REQ-3']['verdict'] == 'PASS'
    # REQ-2 is also mapped to the unavailable placeholder u2 -> can never be PASS
    assert r['REQ-2']['verdict'] == 'PARTIAL'
    assert 'VID-X' not in r


def test_one_pass_one_unplayed_is_partial_not_pass():
    rows, _ = mod.compute_rows(res({'a1': {'verdict': 'PASS'}}), CAT)
    assert rows_by_id(rows)['REQ-1']['verdict'] == 'PARTIAL'
    assert 'a2=NOT_PLAYED' in rows_by_id(rows)['REQ-1']['how_verified']


def test_fail_and_unsure():
    rows, _ = mod.compute_rows(res({'a1': {'verdict': 'PASS'}, 'a2': {'verdict': 'FAIL', 'notes': 'clicks\nat 2s'}, 'a3': {'verdict': 'UNSURE'}}), CAT)
    r = rows_by_id(rows)
    assert r['REQ-1']['verdict'] == 'FAIL'
    assert 'clicks at 2s' in r['REQ-1']['notes']
    assert r['REQ-3']['verdict'] == 'PARTIAL'


def test_catalogue_is_authoritative_and_bad_values_ignored():
    forged = {'a3': {'verdict': 'PASS', 'requirements': ['REQ-1']}, 'zzz': {'verdict': 'PASS'}, 'a1': {'verdict': 'pass'}, 'a2': {'verdict': 'APPROVED'},
              'u1': {'verdict': 'PASS'}, 'd1': {'verdict': 'PASS'}}
    rows, ignored = mod.compute_rows(res(forged), CAT)
    r = rows_by_id(rows)
    assert set(r) == {'REQ-3'}  # forged requirements, lowercase/unknown verdicts, placeholder and decision verdicts give nothing
    assert 'zzz' in ignored


def test_wrong_schema_rejected():
    with pytest.raises(ValueError):
        mod.compute_rows({'schema': 'other', 'items': {}}, CAT)
    with pytest.raises(ValueError):
        mod.compute_rows({'schema': mod.RESULTS_SCHEMA}, CAT)


def test_main_writes_csv_and_dry_run(tmp_path):
    rp, ip, op = tmp_path / 'results.json', tmp_path / 'items.json', tmp_path / 'G_human.csv'
    rp.write_text(json.dumps(res({'a3': {'verdict': 'PASS', 'notes': 'ok'}})), encoding='utf-8')
    ip.write_text(json.dumps(CAT), encoding='utf-8')
    assert mod.main(['--results', str(rp), '--items', str(ip), '--out', str(op), '--dry-run']) == 0
    assert not op.exists()
    assert mod.main(['--results', str(rp), '--items', str(ip), '--out', str(op)]) == 0
    got = list(csv.DictReader(open(op, encoding='utf-8')))
    assert [g['id'] for g in got] == ['REQ-3'] and got[0]['verdict'] == 'PASS'
    assert list(got[0].keys()) == mod.COLUMNS


def test_real_catalogue_is_consistent():
    cat = json.load(open(ROOT / 'qa' / 'human_acceptance' / 'items.json', encoding='utf-8'))
    ids = [i['id'] for i in cat['items']]
    assert len(ids) == len(set(ids))
    for i in cat['items']:
        if i['kind'] in ('unavailable', 'decision'):
            assert i['minutes'] == 0
    # an empty results file produces no rows from the real catalogue
    rows, _ = mod.compute_rows(res({}), cat)
    assert rows == []
