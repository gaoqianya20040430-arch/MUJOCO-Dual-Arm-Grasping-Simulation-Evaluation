"""Build the vendored MIT-licensed Ruckig C++ scalar bridge (Windows + MinGW g++)."""
from pathlib import Path
import shutil
import subprocess

ROOT = Path(__file__).resolve().parents[1]

if __name__ == '__main__':
    compiler = shutil.which('g++')
    if not compiler:
        raise SystemExit('MinGW g++ is required to build the local Ruckig bridge.')
    source = ROOT/'third_party/ruckig'
    out = ROOT/'.planning-build'
    out.mkdir(exist_ok=True)
    command = [compiler, '-std=c++20', '-DM_PI=3.14159265358979323846', '-O2', '-shared', '-static', '-I'+str(source/'include'),
               str(source/'bridge.cpp'), *map(str, sorted((source/'src/ruckig').glob('*.cpp'))),
               '-o', str(out/'ruckig_bridge.dll')]
    subprocess.run(command, check=True)
    print(out/'ruckig_bridge.dll')
