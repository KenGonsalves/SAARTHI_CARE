"""Candidate-B v5.2 inference with unchanged trained weights and calibration."""
import argparse
import json
from pathlib import Path
import torch
from generate_data import ROOT
from predict_v52 import SaarthiMuRILV52
from safety_router_v52_extension import apply_extension


class SaarthiMuRILV52Release(SaarthiMuRILV52):
    """Use only the frozen candidate-B extension and original selected model."""

    def __init__(self, directory: Path | str = ROOT / 'model_v52',
                 base: str | None = None, checkpoint: str | None = None,
                 device: str = 'cpu') -> None:
        from v52_release_evidence import verify_candidate_b

        evidence = verify_candidate_b()
        frozen_model = ROOT / evidence['snapshot']['parent_selected_model_evidence']['model']
        if Path(directory).resolve() != frozen_model.resolve() or base is not None or checkpoint is not None:
            raise ValueError('Candidate B requires its frozen selected model, backbone and checkpoint')
        super().__init__(directory=directory, device=device)

    def predict_many(self, transcripts: list[str]) -> list[dict]:
        return [apply_extension(item) for item in super().predict_many(transcripts)]


def main() -> None:
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('text',nargs='+')
    parser.add_argument('--model',type=Path,default=ROOT/'model_v52')
    parser.add_argument('--cpu-threads',type=int,default=6)
    args=parser.parse_args()
    if args.cpu_threads < 1:
        parser.error('cpu-threads must be positive')
    torch.set_num_threads(args.cpu_threads)
    reader=SaarthiMuRILV52Release(args.model)
    print(json.dumps(reader.predict_many(args.text),ensure_ascii=False,indent=2,allow_nan=False))


if __name__=='__main__':main()
