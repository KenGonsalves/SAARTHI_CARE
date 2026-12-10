"""Freeze and verify candidate B without rewriting candidate A's evidence."""
import argparse
import json
from datetime import datetime, timezone
from evaluate_v5 import sha
from evaluate_v52 import provenance
from generate_data import ROOT

EXTRA_CODE = ('safety_router_v52_extension.py','predict_v52_release.py',
              'evaluate_v52_release.py','v52_release_evidence.py',
              'compare_v52.py','tests/test_v52_extension.py','reserve_v52_confirmation.py')
FREEZE = ROOT/'model_v52/release_candidate_B.json'


def snapshot():
    parent = provenance(ROOT/'model_v52')
    paths = (*EXTRA_CODE,'data_v52_confirmation/fresh_holdout.jsonl',
             'data_v52_confirmation/freeze.json','reports/v52_evaluation/evaluation.json',
             'reports/v52_comparison/comparison.json')
    return {'parent_selected_model_evidence':parent,
            'sha256':{p:sha(ROOT/p) for p in paths}}


def verify_candidate_b():
    record = json.loads(FREEZE.read_text())
    if record['candidate'] != '5.2-B' or record['snapshot'] != snapshot():
        raise ValueError('Candidate-B files changed after freeze')
    fresh = json.loads((ROOT/'data_v52_confirmation/freeze.json').read_text())
    if fresh['split']['sha256'] != sha(ROOT/'data_v52_confirmation/fresh_holdout.jsonl'):
        raise ValueError('Second holdout changed after pre-correction reservation')
    if fresh.get('no_model_inference') is not True:
        raise ValueError('Missing holdout reservation evidence')
    return record


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--freeze',action='store_true')
    args=parser.parse_args()
    if args.freeze:
        if FREEZE.exists():raise FileExistsError('Candidate B is already frozen')
        fresh=json.loads((ROOT/'data_v52_confirmation/freeze.json').read_text())
        FREEZE.write_text(json.dumps({
            'candidate':'5.2-B','frozen_at_utc':datetime.now(timezone.utc).isoformat(),
            'new_holdout_reserved_at':fresh['frozen_at_utc'],'snapshot':snapshot(),
            'weights':'Actual trained v5.2 candidate-A checkpoint; unchanged',
            'calibration':'Same validation-fitted neural temperatures; unchanged',
            'change':'Versioned explicit-distress rule extension following two candidate-A SOS misses',
            'benchmark_roles':'Original 100/280/200/285 and candidate-A400 are exposed regressions; second200 is newly reserved',
            'selection':'No checkpoint or threshold retuning; extension unit tests before second-holdout inference',
            'limitations':'Synthetic family-held-out evaluation only; not clinical validation'},indent=2)+'\n')
    print(json.dumps(verify_candidate_b(),indent=2))


if __name__=='__main__':main()
