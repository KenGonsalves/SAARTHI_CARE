"""Recompute and verify all v5.2 release gates; missing evidence fails closed."""
import argparse
import json
from pathlib import Path
from evaluate_v52 import verify_release
from generate_data import ROOT

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('report',nargs='?',type=Path,default=ROOT/'reports/v52_evaluation/evaluation.json')
    result=verify_release(parser.parse_args().report)
    print(json.dumps(result,indent=2))
    raise SystemExit(0 if result['passed'] else 1)
