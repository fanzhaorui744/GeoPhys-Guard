"""Recheck the published paired statistics or evaluate the annotation boxes."""
import argparse
import json
from pathlib import Path
import numpy as np
from scipy.stats import binomtest
from run import (EXP4_DIR, EXP8_DIR, REPO, ReSpaceAdapter, _make_cfg, _projection_count_tests,
                 _rollout_rows, compute_whole_scene_functional_metrics, evaluate_full_scene_state,
                 exact_mcnemar, paired_wilcoxon)


def check(condition, message):
    if not condition:
        raise ValueError(message)


def load_rows(path):
    records = [json.loads(line) for line in path.read_text(encoding='utf8').splitlines() if line.strip()]
    indexed = {r['scene_idx']: r for r in records}
    check(len(indexed) == len(records), f'Duplicate scene IDs: {path}')
    return indexed


def check_summary():
    metrics = json.loads((REPO / 'results/FINAL_TOPVENUE_METRICS.json').read_text(encoding='utf8'))['exp8_rigor_ablations']
    fixed = metrics['exp8d_fixed_asset_and_670']
    for key in ('fixed_asset_gt_326', 'fixed_asset_s0size_sensitivity'):
        track = fixed[key]
        for seed, row in track['per_seed'].items():
            pair = row['equal_vs_dp_all']['mcnemar_orientation_ok']
            wins, losses = pair['n10_a_only'], pair['n01_b_only']
            check(wins + losses + pair['n11'] + pair['n00'] == pair['n'], 'Wrong orientation denominator')
            p = binomtest(wins, wins + losses).pvalue if wins + losses else 1.0
            check(np.isclose(p, pair['p_value'], atol=1e-15), 'McNemar mismatch')
            print(f"8D {track['size_source']}, seed {seed}: n={pair['n']}, discordant {wins}/{losses}, p={p:.5f}")
    for code, name in [('8E', 'exp8e_modeb_rigid_rollout100'), ('8F', 'exp8f_locked_rollout100')]:
        tests = metrics[name]['paired_tests']
        if code == '8E':
            tests = tests['vs_Incremental_DirectProj_Rigid']
        p = tests['projections_reduction']
        w, l = p['wins_fewer_modeb'], p['losses_more_modeb']
        check(w + p['ties'] + l == p['n_rooms'] == 100, 'Wrong projection denominator')
        check(np.isclose(binomtest(w, w + l).pvalue, p['sign_test_p'], atol=0), 'Sign test mismatch')
        print(f"{code}: {w} fewer, {p['ties']} ties, {l} more projections; sign p={p['sign_test_p']:.4g}")


def audit(locked):
    rooms = load_rows(EXP4_DIR / 'rooms_670_v2.jsonl')
    ids = [r['scene_idx'] for r in _rollout_rows()]
    check(len(set(ids)) == len(ids) == 100, 'Expected 100 distinct rooms')
    adapter, cfg = ReSpaceAdapter(), _make_cfg('equal', allow_shrink=False, use_unc=False)
    runs = load_rows(EXP8_DIR / 'exp8f_locked_rollout100.jsonl') if locked else {}
    gt, dp, mb = [], [], []
    same_step, objects = 0, 0
    for idx in ids:
        room = rooms[idx]
        seq = room['existing_objects'] + [room['target_gt']]
        objects += len(seq)
        gt.append(evaluate_full_scene_state(seq, len(seq), room, adapter, cfg))
        if not locked:
            continue
        record = runs[idx]
        check(record['file_id'] == room['file_id'], f'Wrong room {idx}')
        for key, dest in [('Incremental_DirectProj_Locked', dp), ('ModeB_Rigid_Locked', mb)]:
            arm = record[key]
            items = arm['final_objects']
            check([o['size'] for o in items] == [o['size'] for o in seq], f'Count or size mismatch: {idx}')
            state = evaluate_full_scene_state(items, len(seq), room, adapter, cfg)
            check(state['all_objects_strict_valid'] == arm['all_objects_strict_valid'], f'Validity mismatch: {idx}')
            state.update(compute_whole_scene_functional_metrics(items, room, seq, category_source='gt'))
            state['projections'] = arm['projections']
            state['first_failure'] = next((s['n_placed'] for s in arm['step_curve'] if not s['all_objects_strict_valid']), None)
            dest.append(state)
        if not dp[-1]['all_objects_strict_valid'] and not mb[-1]['all_objects_strict_valid']:
            same_step += int(dp[-1]['first_failure'] == mb[-1]['first_failure'])
    result = {'rooms': len(ids), 'objects': objects,
              'gt_pass': sum(r['all_objects_strict_valid'] for r in gt),
              'gt_oob_rooms': sum(r['n_oob_objects'] > 0 for r in gt),
              'gt_collision_rooms': sum(r['n_colliding_pairs'] > 0 for r in gt),
              'gt_walkable_rooms': sum(r['walkable_ok'] for r in gt)}
    if locked:
        def pair(field):
            return [[r[field] for r in rows] for rows in (mb, dp)]
        result['validity'] = exact_mcnemar(*pair('all_objects_strict_valid'))
        result['shared_failures_same_step'] = same_step
        result['projection_reduction'] = _projection_count_tests(*pair('projections'))
        for k in ['scene_orientation_ok_rate', 'scene_functional_disruption_rate']:
            a, b = pair(k)
            diff = np.subtract(a, b)
            means = np.random.default_rng(42).choice(diff, (50000, len(diff))).mean(axis=1)
            result[k] = dict(paired_wilcoxon(a, b), mean_difference_ci95_pp=np.percentile(100 * means, [2.5, 97.5]).tolist())
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--mode', choices=['summary', 'gt', 'locked'], default='summary')
    args = cli.parse_args()
    if args.mode == 'summary':
        check_summary()
    else:
        audit(args.mode == 'locked')
