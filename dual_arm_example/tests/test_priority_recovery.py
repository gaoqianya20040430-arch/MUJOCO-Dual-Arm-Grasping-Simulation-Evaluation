"""Recovery must preserve old results and frozen scientific settings."""
import contextlib
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'tools'))
from recover_priority_replication import prepare
from run_pair_feasibility import digest
from offline_guard import OfflineViolation


class PriorityRecoveryTests(unittest.TestCase):
    def make_source(self,p):
        source=p/'source';seed=source/'seed1';seed.mkdir(parents=True)
        original=dict(inputs_sha256={},code_sha256={},seeds=[1,2],policies=['original','combined_gate'],
                      n_trials=656,rule='pass first then original id',k=[5,10],support='unchanged')
        (source/'run_config.json').write_text(json.dumps(original))
        (seed/'run_config.json').write_text(json.dumps(dict(seed=1,priority_gates=True)))
        (seed/'integrity.json').write_text(json.dumps(dict(inputs_unchanged=True,predictions_unchanged=True)))
        (seed/'predictions.csv').write_text('candidate_id,pad_accept\n0,True\n')
        (seed/'prediction_checkpoint.json').write_text(json.dumps(dict(sha256=digest(seed/'predictions.csv'))))
        return source,original

    def test_copy_preserves_scientific_protocol_and_source_bytes(self):
        with tempfile.TemporaryDirectory() as td,patch.dict(os.environ,{'POWERSHELL_TELEMETRY_OPTOUT':'1'}):
            p=Path(td);source,original=self.make_source(p)
            before={str(f.relative_to(source)):f.read_bytes() for f in source.rglob('*') if f.is_file()}
            with contextlib.redirect_stdout(io.StringIO()):result=prepare(source,p/'new')
            for field in ('seeds','policies','n_trials','rule','k','support'):
                self.assertEqual(result[field],original[field])
            for f,data in before.items():self.assertEqual((source/f).read_bytes(),data)
            for f in (source/'seed1').iterdir():self.assertEqual(f.read_bytes(),(p/'new/seed1'/f.name).read_bytes())
            self.assertFalse((p/'new/seed2').exists())
            with self.assertRaises(FileExistsError):prepare(source,p/'new')

    def test_missing_optout_refuses_before_writing(self):
        with tempfile.TemporaryDirectory() as td,patch.dict(os.environ,{'POWERSHELL_TELEMETRY_OPTOUT':''}):
            out=Path(td)/'new'
            with self.assertRaises(OfflineViolation):prepare(Path(td)/'missing',out)
            self.assertFalse(out.exists())

    def test_prediction_tampering_refuses_before_writing(self):
        with tempfile.TemporaryDirectory() as td,patch.dict(os.environ,{'POWERSHELL_TELEMETRY_OPTOUT':'1'}):
            p=Path(td);source,_=self.make_source(p)
            (source/'seed1/predictions.csv').write_text('changed')
            with self.assertRaises(ValueError):prepare(source,p/'new')
            self.assertFalse((p/'new').exists())


if __name__=='__main__':unittest.main()
