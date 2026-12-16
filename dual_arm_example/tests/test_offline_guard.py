"""Security checks without network requests or starting a simulation."""
from pathlib import Path
import subprocess
import sys
import unittest

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'tools'))
from offline_guard import check_event, require_host_optout, OfflineViolation


class OfflineGuardTests(unittest.TestCase):
    def test_missing_optout_is_fail_closed(self):
        with self.assertRaises(OfflineViolation):require_host_optout({})
        with self.assertRaises(OfflineViolation):require_host_optout({'POWERSHELL_TELEMETRY_OPTOUT':'0'})
        require_host_optout({'POWERSHELL_TELEMETRY_OPTOUT':'1'})

    def test_blocks_dns_connections_and_subprocesses(self):
        for event in ('socket.getaddrinfo','socket.connect','socket.sendto','subprocess.Popen','os.system'):
            with self.subTest(event=event):
                with self.assertRaises(OfflineViolation):check_event(event,())
        check_event('open',('local_file.csv','r',0))

    def test_actual_audit_hook_blocks_before_network(self):
        # -S avoids site initialization. No scientific dependencies or simulation.
        code=f'''import sys,socket,subprocess
sys.path.insert(0,{str(ROOT/'tools')!r})
from offline_guard import check_event,OfflineViolation
sys.addaudithook(check_event)
blocked=0
for action in (lambda:socket.socket(socket.AF_INET,socket.SOCK_STREAM),lambda:socket.getaddrinfo('example.invalid',443),lambda:subprocess.Popen([sys.executable,'-V'])):
 try:action()
 except OfflineViolation:blocked+=1
assert blocked==3,blocked
import platform
assert platform.system()
if sys.platform=='win32':assert platform.system()=='Windows'
print('PASS socket, DNS and subprocess blocked before execution')
'''
        result=subprocess.run([sys.executable,'-S','-c',code],capture_output=True,text=True,timeout=15)
        self.assertEqual(result.returncode,0,result.stderr)
        self.assertIn('blocked before execution',result.stdout)


if __name__=='__main__':unittest.main()
