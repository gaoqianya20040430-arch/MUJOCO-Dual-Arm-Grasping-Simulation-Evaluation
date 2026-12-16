import base64
import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'tools')]
from materialize_gso_assets import materialize,git_sha

class IntegrityTests(unittest.TestCase):
    def setup_fixture(self,t):
        root=Path(t)/'results/new';root.mkdir(parents=True);cache=Path(t)/'cache';cache.mkdir();data=b'hello\n';sha=git_sha(data)
        names=['model.obj','model.xml','texture.png']+[f'model_collision_{i}.obj' for i in range(32)]
        manifest=dict(phase='PINNED_SOURCE_ASSET_ACQUISITION',split_status='unassigned',repository='fixture',commit='0'*40,models=[dict(id='gso_fixture',name='fixture',files=[dict(name=n,sha=sha,size=len(data)) for n in names])])
        (root/'transfer_manifest.json').write_text(json.dumps(manifest));return root,cache,data,sha

    def test_wrong_blob_never_materializes_an_asset(self):
        with tempfile.TemporaryDirectory() as t:
            root,cache,data,sha=self.setup_fixture(t);(cache/(sha+'.b64')).write_text(base64.b64encode(b'wrong\n').decode())
            with patch('bimanual_grasp.config.PROJECT_ROOT',Path(t)):
                with self.assertRaisesRegex(ValueError,'mismatch'):materialize(root,cache,True)
            self.assertEqual(list((root/'assets/gso_fixture').iterdir()),[])

    def test_original_bytes_preserved_and_completed_output_is_readonly(self):
        with tempfile.TemporaryDirectory() as t:
            root,cache,data,sha=self.setup_fixture(t);(cache/(sha+'.b64')).write_text(base64.b64encode(data).decode())
            with patch('bimanual_grasp.config.PROJECT_ROOT',Path(t)),contextlib.redirect_stdout(io.StringIO()):
                materialize(root,cache,True)
                self.assertEqual((root/'assets/gso_fixture/model.obj').read_bytes(),data)
                self.assertTrue((root/'asset_integrity.json').exists())
                with self.assertRaises(FileExistsError):materialize(root,cache,False)

if __name__=='__main__':unittest.main()
