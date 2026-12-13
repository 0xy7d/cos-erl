#!/usr/bin/env python3
"""Reconstruct thesis Tables 4.2, 4.3 and 4.4 from recorded artifacts.

References are transcribed from the final thesis, Sections 3.8 and 4.2-4.4.
Archive reconstruction is not fresh training evidence. Only supplied manifests
are evaluated as revised runs; condition labels never determine run identity.
"""
import argparse
import csv
import hashlib
import json
import math
import sys
from collections import Counter
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
MODES = ('mutation', 'critic', 'random', 'linucb')
GENERATIONS = {'HalfCheetah-v5': 5, 'Reacher-v5': 100, 'Swimmer-v5': 5}
SEEDS = (57, 67)
PRIMARY = dict(zip(GENERATIONS, ((765.45, 1194.46, 1085.99, 1582.67),
                               (-8.63, -8.84, -8.81, -8.89),
                               (37.70, 40.03, 41.22, 44.90))))
FINAL = dict(zip(GENERATIONS, ((773.09, 1536.52, 1216.55, 2036.55),
                             (-9.09, -9.48, -8.52, -5.87),
                             (48.71, 42.77, 48.26, 57.93))))
ALLOCATIONS = {('HalfCheetah-v5', 57): (2, 43), ('HalfCheetah-v5', 67): (5, 40),
               ('Reacher-v5', 57): (793, 107), ('Reacher-v5', 67): (550, 350),
               ('Swimmer-v5', 57): (10, 35), ('Swimmer-v5', 67): (28, 17)}
TOLERANCE = .0051  # Published scores rounded to two decimal places.


def jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def identity(metadata):
    return tuple(metadata[k] for k in ('environment', 'mode', 'seed'))


def validate_run(path, expected=None, revised=False):
    """Return reducers and audit errors without concealing malformed records."""
    result = {'path': str(path), 'errors': [], 'deviations': [], 'hashes': {}}
    if expected is not None:
        result['identity'] = expected
    errors = result['errors']
    try:
        contents = {}
        for name in ('metadata.json', 'metrics.jsonl', 'offspring.jsonl', 'selector.json'):
            raw = (path / name).read_bytes()
            result['hashes'][name] = hashlib.sha256(raw).hexdigest()
            contents[name] = raw
        metadata = json.loads(contents['metadata.json'])
        key = identity(metadata)
        result['identity'] = key
        env, mode, seed = key
        if expected is not None and key != expected:
            errors.append(f'metadata identity mismatch: expected {expected}, got {key}')
        if env not in GENERATIONS or mode not in MODES or type(seed) is not int:
            raise ValueError(f'unsupported identity {key}')
        n = GENERATIONS[env]
        horizon = 50 if env == 'Reacher-v5' else 1000
        for field, value in (('episode_horizon', horizon), ('planned_generations', n),
                             ('planned_operator_decisions', n * 9), ('population_size', 10)):
            if field in metadata and metadata[field] != value:
                errors.append(f'metadata {field} mismatch')
        if metadata.get('parameters', {}).get('pop_size', 10) != 10:
            errors.append('metadata population size mismatch')
        if mode == 'linucb':
            features = metadata.get('features', metadata.get('selector', {}).get('features'))
            if features != ['intercept', 'parent_fitness_rank', 'parent_action_novelty', 'population_median_progress']:
                errors.append('learned mode requires full thesis context features')
            if metadata.get('shuffle_features', False):
                errors.append('learned mode must not shuffle thesis context features')
        records = jsonl(path / 'metrics.jsonl')
        events = jsonl(path / 'offspring.jsonl')
        selector = json.loads(contents['selector.json'])
        if len(records) != n or [r['generation'] for r in records] != list(range(1, n + 1)):
            errors.append(f'checkpoint completeness mismatch: expected generations 1..{n}')
        if len(events) != n * 9:
            errors.append(f'offspring completeness mismatch: expected {n * 9}, got {len(events)}')
        for field, value in (('requested_train_frames', 100000),
                             ('evaluation_episodes_per_generation', 5), ('threads', 1), ('device', 'cpu')):
            if metadata.get(field) != value:
                errors.append(f'metadata {field} mismatch: expected {value}')
        by_generation = {}
        for event in events:
            by_generation.setdefault(event['generation'], []).append(event)
        if set(by_generation) != set(range(1, n + 1)):
            errors.append('offspring generation range mismatch')
        cumulative = Counter()
        schedule = []
        for r in records:
            g = r['generation']
            if identity(r) != key:
                errors.append(f'g{g}: checkpoint identity mismatch')
            for field, value in (('train_frames', g * 20 * horizon),
                                 ('gradient_updates', g * 20 * horizon),
                                 ('evaluation_frames', g * 5 * horizon),
                                 ('training_frames_by_role', {'parents': g * 10 * horizon,
                                  'offspring': g * 9 * horizon, 'rl': g * horizon})):
                if r.get(field) != value:
                    errors.append(f'g{g}: {field} mismatch')
            returns = r['evaluation_episode_returns']
            if (len(returns) != 5 or not all(math.isfinite(x) for x in returns)
                    or not math.isfinite(r['evaluation_return'])
                    or not math.isclose(mean(returns), r['evaluation_return'], abs_tol=1e-9)):
                errors.append(f'g{g}: five-episode evaluation mean mismatch')
            children = by_generation.get(g, [])
            counts = Counter(e['operator'] for e in children)
            if len(children) != 9 or len({e['offspring_id'] for e in children}) != 9:
                errors.append(f'g{g}: expected nine unique offspring')
            if set(counts) - {'mutation', 'critic'} or (mode in ('mutation', 'critic') and counts[mode] != 9):
                errors.append(f'g{g}: mode operator mismatch')
            resets = {e['paired_reset_seed'] for e in children}
            if len(resets) != 1:
                errors.append(f'g{g}: common reset seed mismatch')
            if not revised and resets != {seed + 100000 + g}:
                errors.append(f'g{g}: archived reset schedule mismatch')
            schedule.append((g, sorted(resets), r.get('evaluation_reset_seeds')))
            cumulative.update(counts)
            for field, want in (('operator_counts', counts), ('selector_total_counts', cumulative)):
                if r.get(field) != {op: want[op] for op in ('mutation', 'critic')}:
                    errors.append(f'g{g}: {field} mismatch')
        if selector['counts'] != {op: cumulative[op] for op in ('mutation', 'critic')}:
            errors.append('saved selector counts mismatch')
        if records and events:
            result.update(primary=mean(r['evaluation_return'] for r in records),
                          final=records[-1]['evaluation_return'], mutation=cumulative['mutation'],
                          critic=cumulative['critic'], schedule=schedule, metadata=metadata)
        else:
            errors.append('empty checkpoint or offspring input')
        version = 1 if env == 'Swimmer-v5' else 2
        if metadata.get('protocol_version') != version:
            message = f'protocol version differs from archived environment version {version}'
            (result['deviations'] if revised else errors).append(message)
        if seed not in SEEDS:
            result['deviations'].append('seed differs from thesis seeds 57/67')
        if revised:
            result['deviations'].extend(['seed architecture unverified: protocol_version does not identify RNG streams; current runner uses SeedSequence, unlike archived offset streams',
                                       'full archived protocol compliance unverified for revised metadata'])
        for field in ('initial_networks_sha256', 'probe_sha256', 'versions'):
            if not metadata.get(field):
                result['deviations'].append(f'paired provenance unverified: missing {field}')
        if not metadata.get('source_sha256'):
            result['deviations'].append('source and reporting reset schedule provenance unverified: missing source_sha256')
    except (OSError, ValueError, KeyError, TypeError, ZeroDivisionError) as exc:
        errors.append(f'missing/corrupt artifact: {exc}')
    result['status'] = 'missing' if any('No such file' in e for e in errors) else ('mismatch' if errors else 'complete')
    return result


def archive_paths(root):
    for env in GENERATIONS:
        for mode in MODES:
            for seed in SEEDS:
                path = (root / f'learned-{mode}-seed{seed}' if env == 'Swimmer-v5' else
                        root / 'cos-multienv-cpu' / env / f'{mode}-seed{seed}')
                yield (env, mode, seed), path


def evaluate(paths, revised=False):
    runs = []
    seen = set()
    for expected, path in paths:
        run = validate_run(path, expected, revised)
        key = run.get('identity')
        if key and (key[0] not in GENERATIONS or key[1] not in MODES or key[2] not in SEEDS):
            run['errors'].append(f'unexpected thesis cell: {key}')
            run['status'] = 'mismatch'
        if key in seen:
            run['errors'].append(f'duplicate metadata identity: {key}')
            run['status'] = 'mismatch'
        seen.add(key)
        runs.append(run)
    expected_cells = {(e, m, s) for e in GENERATIONS for m in MODES for s in SEEDS}
    for key in sorted(expected_cells - seen):
        runs.append({'identity': key, 'path': '', 'status': 'missing',
                     'errors': ['missing expected thesis cell'], 'deviations': [], 'hashes': {}})
    # Compare actual pairing evidence across modes, never compare policy returns.
    for env in GENERATIONS:
        for seed in {k[2] for k in seen if k and k[0] == env}:
            group = [r for r in runs if r.get('identity', ())[:1] == (env,)
                     and r['identity'][2] == seed and 'metadata' in r]
            for field in ('initial_networks_sha256', 'probe_sha256', 'parameters', 'versions', 'source_sha256'):
                values = [r['metadata'].get(field) for r in group]
                if len({json.dumps(v, sort_keys=True) for v in values}) > 1:
                    for r in group:
                        r['errors'].append(f'paired metadata {field} mismatch across modes')
                        r['status'] = 'mismatch'
            if len({json.dumps(r['schedule']) for r in group}) > 1:
                for r in group:
                    r['errors'].append('paired reset/evaluation schedule mismatch across modes')
                    r['status'] = 'mismatch'
    return runs


def table_rows(runs, source):
    rows = []
    for env in GENERATIONS:
        for i, mode in enumerate(MODES):
            group = [r for r in runs if r.get('identity', ())[:2] == (env, mode)
                     and r.get('identity')[2] in SEEDS and r['status'] == 'complete']
            for table, field, ref in (('4.2', 'primary', PRIMARY[env][i]), ('4.3', 'final', FINAL[env][i])):
                value = mean(r[field] for r in group) if len(group) == 2 else None
                rows.append(dict(source=source, table=table, environment=env, mode=mode, seed='',
                                 metric=field, actual=value, reference=ref,
                                 numerical_match='missing' if value is None else ('match' if abs(value-ref) <= TOLERANCE else 'mismatch')))
    for (env, seed), allocation in ALLOCATIONS.items():
        group = [r for r in runs if r.get('identity') == (env, 'linucb', seed) and r['status'] == 'complete']
        for field, ref in zip(('mutation', 'critic'), allocation):
            value = group[0][field] if len(group) == 1 else None
            rows.append(dict(source=source, table='4.4', environment=env, mode='linucb', seed=seed,
                             metric=field, actual=value, reference=ref,
                             numerical_match='missing' if value is None else ('match' if value == ref else 'mismatch')))
    return rows


def manifest_paths(path):
    entries = json.loads(path.read_text())
    if not isinstance(entries, list) or not entries:
        raise ValueError('manifest must be a nonempty list')
    paths = []
    for entry in entries:
        if 'error' in entry:
            raise ValueError(f'manifest contains failed run: {entry}')
        out = Path(entry['output'])
        if not out.is_absolute():
            candidates = [out, ROOT / out, path.parent / out]
            candidates.extend(parent / out for parent in path.resolve().parents)
            out = next((p for p in candidates if p.is_dir()), path.parent / out)
        paths.append((None, out.resolve()))
    return paths


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive-root', type=Path, required=True,
                        help='explicit historical archive directory, not the active run/ root')
    parser.add_argument('--manifest', type=Path)
    parser.add_argument('--report', type=Path, default=ROOT / 'run/analysis/thesis_reproduction_report.md')
    parser.add_argument('--output', type=Path, default=ROOT / 'run/analysis/thesis_reproduction.csv')
    args = parser.parse_args(argv)
    for path in (args.report, args.output):
        if path.exists():
            parser.error(f'refusing to overwrite existing file: {path}')
        if path.resolve().is_relative_to(args.archive_root.resolve()):
            parser.error('report paths must not be inside the historical archive')
    if args.report.resolve() == args.output.resolve():
        parser.error('report and output must be distinct paths')
    sources = [('archive reconstruction', evaluate(archive_paths(args.archive_root)))]
    if args.manifest:
        try:
            sources.append(('revised manifest', evaluate(manifest_paths(args.manifest), revised=True)))
        except (OSError, ValueError, KeyError, TypeError) as exc:
            parser.error(f'invalid manifest: {exc}')
    rows = []
    lines = ['# Thesis RL table reconstruction', '',
             'Archive reconstruction != fresh training evidence. References: final thesis Sections 3.8 and 4.2-4.4.',
             'Primary: mean of all post-generation five-episode checkpoint means, excluding generation zero. Final: last checkpoint mean.',
             'Training runs are the analysis units; episodes and checkpoints are not additional replicates. Two root-seed labels do not establish independent RNG streams. No cross-environment return pooling.',
             'Original Swimmer used protocol 1; HalfCheetah/Reacher used protocol 2. Current SeedSequence differs from archived offset streams.',
             'Reporting reset seeds are not recorded in original logs: their equality is supported by paired source hashes and the archived source schedule, not directly observed reset logs.',
             'Numerical matches are separate from protocol compliance; learned allocations are observed results, not invariants for new seeds.', '']
    failed = False
    for source, runs in sources:
        lines.extend([f'## {source}', '', '| Environment | Mode | Seed | Status | Protocol deviations / errors |', '|---|---|---|---|---|'])
        for r in runs:
            env, mode, seed = r.get('identity', ('unknown', 'unknown', 'unknown'))
            compliance = 'not compliant with archived protocol' if r['deviations'] else ('compliant with checked recorded fields' if not r['errors'] else 'failed recorded protocol checks')
            notes = [compliance] + r['deviations'] + r['errors']
            lines.append(f"| {env} | {mode} | {seed} | {r['status']} | {'; '.join(notes) or 'none detected'} |")
            if r['status'] != 'complete':
                failed = True
        lines.extend(['', '### Artifact provenance', ''])
        for r in runs:
            lines.append(f"- `{r['path']}`: primary={r.get('primary')}, final={r.get('final')}, "
                         f"mutation={r.get('mutation')}, critic={r.get('critic')}; "
                         f"SHA256 `{json.dumps(r['hashes'], sort_keys=True)}`")
        current = table_rows(runs, source)
        rows.extend(current)
        lines.extend(['', '| Table | Environment | Mode | Seed | Metric | Actual | Reference | Numerical comparison |', '|---|---|---|---|---|---|---|---|'])
        for r in current:
            lines.append('| ' + ' | '.join(str(r[k]) for k in ('table', 'environment', 'mode', 'seed', 'metric', 'actual', 'reference', 'numerical_match')) + ' |')
        failed |= any(r['numerical_match'] != 'match' for r in current)
    for path in (args.report, args.output):
        path.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    with args.report.open('x') as handle:
        handle.write('\n'.join(lines) + '\n')
    print(f'{args.report}\n{args.output}')
    return int(failed)


if __name__ == '__main__':
    sys.exit(main())
