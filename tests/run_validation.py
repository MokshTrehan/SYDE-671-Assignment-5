"""Run the independent suite and save measured known-motion diagnostics.

From assignment5: python tests/run_validation.py
"""
from pathlib import Path
import hashlib
import json
import sys
import unittest
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
sys.path.insert(0,str(ROOT/'tests'))
from test_optical_flow import known_motion_diagnostics

if __name__=='__main__':
    suite=unittest.defaultTestLoader.discover(str(ROOT/'tests'),pattern='test_*.py')
    result=unittest.TextTestRunner(verbosity=2).run(suite)
    pcm=ROOT/'data/sphere/sphere.1.pcm'
    data=pcm.read_bytes()
    magic,dimensions,header_max,payload=data.split(b'\n',3)
    vectors=np.frombuffer(payload,dtype='<f4').reshape(200,200,2)
    report=dict(
        tests_run=result.testsRun, failures=len(result.failures), errors=len(result.errors),
        successful=result.wasSuccessful(), python=sys.version,
        known_motion_description='Two analytic continuous periodic images sampled at pixel centres; displacement known by construction. Mean endpoint errors are genuine known-motion EPE. All methods use the same interior 8-pixel border exclusion.',
        known_motion=known_motion_diagnostics(),
        pcm_reference=dict(file='data/sphere/sphere.1.pcm',sha256=hashlib.sha256(data).hexdigest(),
            magic=magic.decode(),dimensions=dimensions.decode(),header_max=float(header_max),
            payload_bytes=len(payload),dtype='little-endian float32',shape=[200,200,2],
            all_finite=bool(np.isfinite(vectors).all()),maximum_magnitude=float(np.linalg.norm(vectors,axis=-1).max()),
            center_uv=[float(x) for x in vectors[100,100]],
            identical_files=sum(p.read_bytes()==data for p in pcm.parent.glob('*.pcm')),
            caveat='Interleaved forward u,v convention empirically supported; original Otago frame/convention documentation inaccessible. Treat EPE to this field as supplied-reference difference, not independently verified ground-truth error.'),
    )
    (ROOT/'results').mkdir(exist_ok=True)
    (ROOT/'results/validation.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))
    raise SystemExit(0 if result.wasSuccessful() else 1)
