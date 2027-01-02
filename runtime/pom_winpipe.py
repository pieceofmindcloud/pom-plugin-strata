"""Pipes and child processes for the runtime's Python on a Windows whose sandbox refuses them.

The POM runs a plugin, and so this Python and the engine, inside an
AppContainer. On some Windows 11 machines CreatePipe answers "access denied"
there, and `subprocess` makes every pipe with it: Strata's server could start
neither the image encoder nor the engine. What such a process creates gets the
default permissions of its token, and there they leave its own AppContainer
out. `install()` keeps CreatePipe as the first choice and, only when it is
refused, tries in order:

1. CreatePipe again, once the token's default permissions name this user and
   this AppContainer: that also covers everything else this process creates
   from then on;
2. CreatePipe with a security descriptor that names them;
3. a named pipe under `\\\\.\\pipe\\LOCAL\\`, the names an AppContainer may use.

(A connected pair of loopback sockets is no choice: when the child ends,
reading the last of its output fails instead of reaching the end of the file.)

The first one that works is used from then on, and the choice is written to
stderr (the Strata log) once. `subprocess.DEVNULL` gets the same care: where the
null device is refused, an empty temporary file stands in for it.

The same permissions stop a process from opening the thread of a child it has
just created. Strata starts its engine suspended and opens that thread to let
it run (`serve/winjob.py`), so the engine was ended before it began. `install()`
keeps the thread handle CreateProcess returns for a suspended child, and
`resumer()`, which pom_strata_server.py puts in winjob, lets it run with that.

scripts/build-runtime.sh puts this file and a `sitecustomize.py` that calls
`install()` in the Windows runtime's site-packages, so every Python process of
the runtime has it. Elsewhere nothing here runs.
"""

from __future__ import annotations

import contextlib
import os
import subprocess
import sys

METHODS = ("token", "dacl", "named")
_chosen: str | None = None

if os.name == "nt":
    import _winapi
    import ctypes
    import tempfile
    import uuid
    from ctypes import wintypes as w

    _k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    _adv = ctypes.WinDLL("advapi32", use_last_error=True)
    _INVALID = ctypes.c_void_p(-1).value

    class _SecurityAttributes(ctypes.Structure):
        _fields_ = [("length", w.DWORD), ("descriptor", ctypes.c_void_p), ("inherit", w.BOOL)]

    _k32.GetCurrentProcess.restype = w.HANDLE
    _k32.CloseHandle.argtypes = [w.HANDLE]
    _k32.LocalFree.argtypes = [ctypes.c_void_p]
    _k32.CreatePipe.argtypes = [ctypes.POINTER(w.HANDLE), ctypes.POINTER(w.HANDLE), ctypes.c_void_p, w.DWORD]
    _k32.CreateNamedPipeW.argtypes = [w.LPCWSTR] + [w.DWORD] * 6 + [ctypes.c_void_p]
    _k32.CreateNamedPipeW.restype = w.HANDLE
    _k32.CreateFileW.argtypes = [w.LPCWSTR, w.DWORD, w.DWORD, ctypes.c_void_p, w.DWORD, w.DWORD, w.HANDLE]
    _k32.CreateFileW.restype = w.HANDLE
    _adv.OpenProcessToken.argtypes = [w.HANDLE, w.DWORD, ctypes.POINTER(w.HANDLE)]
    _adv.GetTokenInformation.argtypes = [w.HANDLE, ctypes.c_int, ctypes.c_void_p, w.DWORD, ctypes.POINTER(w.DWORD)]
    _adv.ConvertSidToStringSidW.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)]
    _adv.ConvertStringSecurityDescriptorToSecurityDescriptorW.argtypes = [
        w.LPCWSTR, w.DWORD, ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p]
    _adv.GetSecurityDescriptorDacl.argtypes = [
        ctypes.c_void_p, ctypes.POINTER(w.BOOL), ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(w.BOOL)]
    _adv.SetTokenInformation.argtypes = [w.HANDLE, ctypes.c_int, ctypes.c_void_p, w.DWORD]
    _k32.ResumeThread.argtypes = [w.HANDLE]
    _k32.ResumeThread.restype = w.DWORD

    def _need(ok) -> None:
        if not ok:
            raise ctypes.WinError(ctypes.get_last_error())

    def _token_sid(information: int) -> str | None:
        """The SID a TOKEN_* structure starts with: 1 is the user, 31 the AppContainer (none outside one)."""
        token = w.HANDLE()
        _need(_adv.OpenProcessToken(_k32.GetCurrentProcess(), 0x8, ctypes.byref(token)))
        try:
            buffer = (ctypes.c_void_p * 64)()
            size = w.DWORD()
            _need(_adv.GetTokenInformation(token, information, buffer, ctypes.sizeof(buffer), ctypes.byref(size)))
        finally:
            _k32.CloseHandle(token)
        if not buffer[0]:
            return None
        text = ctypes.c_void_p()
        _need(_adv.ConvertSidToStringSidW(buffer[0], ctypes.byref(text)))
        try:
            return ctypes.wstring_at(text.value)
        finally:
            _k32.LocalFree(text)

    class _Security:
        """SECURITY_ATTRIBUTES open to this user, SYSTEM and this AppContainer; the handles are not inherited."""

        def __init__(self, sids=None):
            sids = sids or ["SY", _token_sid(1), _token_sid(31)]
            sddl = "D:" + "".join(f"(A;;GA;;;{sid})" for sid in sids if sid)
            self.descriptor = ctypes.c_void_p()
            _need(_adv.ConvertStringSecurityDescriptorToSecurityDescriptorW(
                sddl, 1, ctypes.byref(self.descriptor), None))
            self.attributes = _SecurityAttributes(ctypes.sizeof(_SecurityAttributes), self.descriptor, False)

        def __enter__(self):
            return ctypes.byref(self.attributes)

        def __exit__(self, *_):
            _k32.LocalFree(self.descriptor)

    def _set_default_dacl(sids=None) -> None:
        """Makes `_Security`'s permissions the ones everything this process creates gets by default."""
        with _Security(sids) as security:
            present, defaulted, dacl = w.BOOL(), w.BOOL(), ctypes.c_void_p()
            _need(_adv.GetSecurityDescriptorDacl(security._obj.descriptor, ctypes.byref(present),
                                                 ctypes.byref(dacl), ctypes.byref(defaulted)))
            token = w.HANDLE()
            # TOKEN_ADJUST_DEFAULT; TokenDefaultDacl, whose structure is the one pointer
            _need(_adv.OpenProcessToken(_k32.GetCurrentProcess(), 0x80, ctypes.byref(token)))
            try:
                _need(_adv.SetTokenInformation(token, 6, ctypes.byref(dacl), ctypes.sizeof(dacl)))
            finally:
                _k32.CloseHandle(token)

    def _token(size: int) -> tuple[int, int]:
        if _chosen != "token":
            _set_default_dacl()
        return _create_pipe(None, size)

    def _dacl(size: int) -> tuple[int, int]:
        read, write = w.HANDLE(), w.HANDLE()
        with _Security() as security:
            _need(_k32.CreatePipe(ctypes.byref(read), ctypes.byref(write), security, size))
        return read.value, write.value

    def _named(size: int) -> tuple[int, int]:
        name = rf"\\.\pipe\LOCAL\pom-strata-{os.getpid()}-{uuid.uuid4().hex}"
        size = size or 65536
        with _Security() as security:
            # PIPE_ACCESS_INBOUND | FILE_FLAG_FIRST_PIPE_INSTANCE; bytes, blocking, no remote clients; one instance
            read = _k32.CreateNamedPipeW(name, 0x1 | 0x80000, 0x8, 1, size, size, 0, security)
            _need(read not in (None, _INVALID))
            write = _k32.CreateFileW(name, 0x40000000, 0, security, 3, 0, None)   # GENERIC_WRITE, OPEN_EXISTING
            if write in (None, _INVALID):
                error = ctypes.get_last_error()
                _k32.CloseHandle(read)
                raise ctypes.WinError(error)
        return read, write

    _MAKERS = {"token": _token, "dacl": _dacl, "named": _named}
    _create_pipe = _winapi.CreatePipe

    def _say(text: str) -> None:
        try:
            print(f"[pom] {text}", file=sys.stderr, flush=True)
        except (OSError, ValueError, AttributeError):
            pass

    def create_pipe(attributes, size):
        """`_winapi.CreatePipe`, or the first substitute that works when Windows refuses it."""
        global _chosen
        if _chosen:
            return _MAKERS[_chosen](size)
        try:
            return _create_pipe(attributes, size)
        except PermissionError as error:
            # the words only: the exception's traceback would keep the caller's frame alive, and with it the pipe end
            # that must close for the child's output to end
            refused, winerror = str(error), getattr(error, "winerror", None) or 5
        failures = []
        with contextlib.suppress(OSError):
            refused += ", in an AppContainer" if _token_sid(31) else ", outside any AppContainer"
        for method in METHODS:
            try:
                pair = _MAKERS[method](size)
            except OSError as error:
                failures.append(f"{method}: {error}")
                continue
            _chosen = method
            _say(f"Windows refused CreatePipe ({refused}); using the {method} pipe instead"
                 + (f" (also refused: {'; '.join(failures)})" if failures else ""))
            return pair
        _say(f"Windows refused CreatePipe ({refused}) and every substitute: {'; '.join(failures)}")
        raise ctypes.WinError(winerror)

    _CREATE_SUSPENDED = 0x4
    _create_process = _winapi.CreateProcess
    _suspended: dict[int, int] = {}   # pid of a child created suspended: a handle of its first thread

    def create_process(*args):
        """`_winapi.CreateProcess`, which keeps a suspended child's thread handle for `resumer()`."""
        process, thread, pid, tid = _create_process(*args)
        if args[5] & _CREATE_SUSPENDED:
            with contextlib.suppress(OSError):   # then the child is resumed the way the caller knows
                me = _winapi.GetCurrentProcess()
                _suspended[pid] = _winapi.DuplicateHandle(me, thread, me, 0, False, _winapi.DUPLICATE_SAME_ACCESS)
        return process, thread, pid, tid

    def _get_devnull(self):
        """`Popen._get_devnull`, with an empty file that goes away when closed where the null device is refused."""
        if not hasattr(self, "_devnull"):
            try:
                self._devnull = os.open(os.devnull, os.O_RDWR)
            except PermissionError:
                path = os.path.join(tempfile.gettempdir(), f"pom-null-{uuid.uuid4().hex}")
                self._devnull = os.open(path, os.O_RDWR | os.O_CREAT | os.O_EXCL | os.O_TEMPORARY | os.O_NOINHERIT)
        return self._devnull


def install() -> bool:
    """Puts the substitutes behind `subprocess`; False where there is nothing to do."""
    if os.name != "nt":
        return False
    _winapi.CreatePipe = create_pipe
    _winapi.CreateProcess = create_process
    subprocess.Popen._get_devnull = _get_devnull
    return True


def resumer(otherwise):
    """A `resume(pid) -> bool` for children created suspended: with the kept handle, else `otherwise(pid)`."""
    def resume(pid: int) -> bool:
        thread = _suspended.pop(pid, None)
        if thread is None:
            return otherwise(pid)
        try:
            resumed = _k32.ResumeThread(thread) != 0xFFFFFFFF
        finally:
            _k32.CloseHandle(thread)
        return resumed or otherwise(pid)
    return resume
