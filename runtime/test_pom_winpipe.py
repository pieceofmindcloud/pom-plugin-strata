"""Each substitute pipe carries a child's stdin, stdout and end of file, and a suspended child runs (Windows only)."""

import faulthandler
import os
import subprocess
import sys
import unittest

import pom_winpipe as P

ECHO = "import sys; d = sys.stdin.buffer.read(); sys.stdout.buffer.write(d[::-1]); sys.stderr.write('err')"
LINES = "import sys\nfor line in sys.stdin: print('got ' + line.strip(), flush=True)"

# A process whose default permissions leave itself out, as on the machines that refuse CreatePipe: what fails there
# without the substitutes, then the same with them.
LOCKED_OUT = r"""
import subprocess, sys
import pom_winpipe as P
P._set_default_dacl(["SY"])
def refused():
    try:
        for handle in P._create_pipe(None, 0): P._k32.CloseHandle(handle)
    except PermissionError:
        return True
    return False
assert refused(), "CreatePipe was not refused"
P.install()
child = subprocess.Popen([sys.executable, "-c", "print('ran')"], stdout=subprocess.PIPE, creationflags=0x4)
assert P._chosen == "token", P._chosen
assert not refused(), "the default permissions were not mended"
def otherwise(pid): raise AssertionError("no thread handle was kept")
assert P.resumer(otherwise)(child.pid)
assert child.communicate(timeout=30)[0].strip() == b"ran"
assert not P._suspended
inner = "import pom_winpipe as P; [P._k32.CloseHandle(h) for h in P._create_pipe(None, 0)]; print('inherited')"
print(subprocess.run([sys.executable, "-c", inner], stdout=subprocess.PIPE, timeout=30).stdout.decode().strip())
"""


def setUpModule():
    faulthandler.dump_traceback_later(240, exit=True)   # a pipe that never ends must not hold the build


def tearDownModule():
    faulthandler.cancel_dump_traceback_later()


@unittest.skipUnless(os.name == "nt", "the substitutes are for Windows")
class Pipes(unittest.TestCase):
    def setUp(self):
        P.install()
        P._chosen = None

    def test_the_system_pipe_is_the_first_choice(self):
        def fake(attributes, size, real=P._create_pipe):
            self.used = True
            return real(attributes, size)
        self.used, real = False, P._create_pipe
        P._create_pipe = fake
        try:
            read, write = P.create_pipe(None, 0)
        finally:
            P._create_pipe = real
        for handle in (read, write):
            P._k32.CloseHandle(handle)
        self.assertTrue(self.used)
        self.assertIsNone(P._chosen)

    def test_a_refused_pipe_is_replaced(self):
        def refuse(*_):
            raise PermissionError(13, "refused")
        real = P._create_pipe
        P._create_pipe = refuse
        try:
            done = subprocess.run([sys.executable, "-c", "print('hi')"], capture_output=True, timeout=30)
        finally:
            P._create_pipe = real
        self.assertEqual(done.stdout.strip(), b"hi")
        self.assertIn(P._chosen, P.METHODS)

    def test_every_substitute_carries_a_child(self):
        data = os.urandom(1 << 20)
        for method in P.METHODS:
            with self.subTest(method):
                P._chosen = method
                done = subprocess.run([sys.executable, "-c", ECHO], input=data, capture_output=True, timeout=60)
                self.assertEqual((done.returncode, done.stdout, done.stderr), (0, data[::-1], b"err"))

    def test_every_substitute_answers_line_by_line_and_ends_with_the_child(self):
        for method in P.METHODS:
            with self.subTest(method):
                P._chosen = method
                child = subprocess.Popen([sys.executable, "-u", "-c", LINES], stdin=subprocess.PIPE,
                                         stdout=subprocess.PIPE, text=True, bufsize=1)
                for word in ("one", "two"):
                    child.stdin.write(word + "\n")
                    child.stdin.flush()
                    self.assertEqual(child.stdout.readline(), f"got {word}\n")
                child.stdin.close()
                self.assertEqual(child.stdout.read(), "")
                self.assertEqual(child.wait(30), 0)
                child.stdout.close()

    def test_a_process_left_out_of_its_own_permissions(self):
        here = os.path.dirname(os.path.abspath(P.__file__))
        done = subprocess.run([sys.executable, "-c", LOCKED_OUT], capture_output=True, text=True, timeout=90,
                              env={**os.environ, "PYTHONPATH": here})
        self.assertEqual((done.returncode, done.stdout.strip()), (0, "inherited"), done.stderr)

    def test_a_suspended_child_waits_for_resume(self):
        child = subprocess.Popen([sys.executable, "-c", "print('ran')"], stdout=subprocess.PIPE, creationflags=0x4)
        with self.assertRaises(subprocess.TimeoutExpired):
            child.wait(2)
        self.assertTrue(P.resumer(lambda pid: False)(child.pid))
        self.assertEqual(child.communicate(timeout=30)[0].strip(), b"ran")
        self.assertFalse(P.resumer(lambda pid: False)(child.pid))   # the handle is used once

    def test_devnull_works(self):
        done = subprocess.run([sys.executable, "-c", "import sys; print(len(sys.stdin.read())); sys.exit(3)"],
                              stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, timeout=30)
        self.assertEqual(done.returncode, 3)


class Elsewhere(unittest.TestCase):
    @unittest.skipIf(os.name == "nt", "not Windows")
    def test_nothing_changes(self):
        before = subprocess.Popen._get_devnull
        self.assertFalse(P.install())
        self.assertIs(subprocess.Popen._get_devnull, before)


if __name__ == "__main__":
    unittest.main()
