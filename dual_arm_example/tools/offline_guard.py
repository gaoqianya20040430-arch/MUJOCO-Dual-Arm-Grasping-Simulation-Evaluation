"""Fail-closed Python network guard for a future approved local simulation retry.

This is Python audit enforcement, NOT OS network isolation. It cannot attest to
arbitrary native DLL traffic or disable the hosting shell's earlier startup.
The host must inherit the documented PowerShell opt-out before starting.
"""
from __future__ import annotations
import argparse
import os
from pathlib import Path
import runpy
import sys


class OfflineViolation(PermissionError):
    """Denied OS operation; stdlib may safely fall back to local native APIs."""
    pass


def check_event(event, args):
    if event == 'socket.__new__':
        # Windows AF_INET=2, AF_INET6=23; Linux AF_INET6=10 for portability.
        if len(args)>1 and int(args[1]) in (2,10,23):
            raise OfflineViolation('Internet socket creation disabled for offline computation')
    if event in ('socket.connect','socket.sendto','socket.sendmsg','socket.getaddrinfo',
                 'socket.gethostbyname','socket.gethostbyaddr','socket.getnameinfo'):
        raise OfflineViolation('Network or DNS operation disabled for offline computation')
    if event in ('subprocess.Popen','os.system','os.posix_spawn','os.spawn','os.exec'):
        raise OfflineViolation('Child process creation disabled inside offline computation')


def require_host_optout(environ):
    value=environ.get('POWERSHELL_TELEMETRY_OPTOUT','').lower()
    if value not in ('1','true','yes'):
        raise OfflineViolation('Host PowerShell telemetry opt-out was not inherited; simulation remains paused')


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--diagnose',action='store_true')
    parser.add_argument('script',nargs='?')
    parser.add_argument('script_args',nargs=argparse.REMAINDER)
    args=parser.parse_args(argv)
    require_host_optout(os.environ)
    sys.addaudithook(check_event)
    if args.diagnose:
        import socket
        try:
            socket.socket(socket.AF_INET,socket.SOCK_STREAM)
        except OfflineViolation:
            print('PASS inherited shell telemetry opt-out; Python network audit guard active. No simulation started.')
            return
        raise RuntimeError('Network guard failed')
    if not args.script:
        parser.error('script is required unless --diagnose is used')
    script=Path(args.script).resolve()
    allowed=Path(__file__).resolve().with_name('run_pair_feasibility.py')
    if script!=allowed:
        raise OfflineViolation('This offline wrapper only permits the existing pair-feasibility runner')
    sys.argv=[str(script)]+args.script_args
    sys.path.insert(0,str(script.parent))
    runpy.run_path(str(script),run_name='__main__')


if __name__=='__main__':
    main()
