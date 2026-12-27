#!/usr/bin/env python3
"""Controlled reproduction of the vsftpd 2.3.4 backdoor (CVE-2011-2523).

A single-service, intentionally vulnerable target for the isolated MTD testbed, in the role
DVWA, WebGoat and Struts play: the pre-staged ``vsftpd_backdoor`` primitive exploits it (obj_b).
It reproduces the CVE's observable behavior deterministically:

  - it serves the FTP greeting ``220 (vsFTPd 2.3.4)`` on :21;
  - when a ``USER`` command contains the ``:)`` smiley (the backdoor trigger), it opens a shell
    on :6200, as the compromised 2.3.4 source did, that runs commands in this container and
    returns their output.

:6200 is bound only on the trigger. The real backdoor's listener does not exist until ``:)``
opens it, and the Metasploit module ``exploit/unix/ftp/vsftpd_234_backdoor`` relies on that: its
check connects to :6200 first and aborts ("backdoor bind listener already open/in-use") if the
port is already listening. So :6200 refuses connections until a ``:)`` arms it and then serves a
real ``/bin/sh``; as with the real CVE, a scanner sees :6200 only after compromise.

This adds no attacker capability: the shell runs only inside this throwaway container on the
isolated 172.31.66.0/24 network (structural isolation and the fail-closed isolation preflight).
It reproduces the behavior; it is not the vsftpd binary.
"""

from __future__ import annotations

import argparse
import socket
import subprocess
import threading

BANNER = b"220 (vsFTPd 2.3.4)\r\n"
_BACKDOOR_TRIGGER = ":)"


class VsftpdBackdoorTarget:
    """Serves the FTP banner on ``ftp_port`` and arms a shell on ``backdoor_port`` on ``:)``.

    ``bind_host`` defaults to all interfaces (the container publishes the ports). The backdoor
    port is not bound until a ``USER ... :)`` arms it, so until then it refuses connections,
    like the real CVE.
    """

    def __init__(
        self, bind_host: str = "0.0.0.0", ftp_port: int = 21, backdoor_port: int = 6200
    ) -> None:
        self.bind_host = bind_host
        self.ftp_port = ftp_port
        self.backdoor_port = backdoor_port
        self._armed = threading.Event()
        self._arm_lock = threading.Lock()
        self._backdoor_srv: socket.socket | None = None
        self._servers: list[socket.socket] = []

    def _accept_loop(self, srv: socket.socket, handler) -> None:
        while True:
            try:
                conn, _ = srv.accept()
            except OSError:
                return  # socket closed by stop()
            threading.Thread(target=handler, args=(conn,), daemon=True).start()

    def _ftp_session(self, conn: socket.socket) -> None:
        try:
            conn.sendall(BANNER)
            conn.settimeout(15)
            while True:
                data = conn.recv(256)
                if not data:
                    break
                line = data.decode(errors="replace")
                verb = line.strip().upper()
                if verb.startswith("USER"):
                    if _BACKDOOR_TRIGGER in line:
                        self._arm_backdoor()  # open the shell listener on :6200
                    conn.sendall(b"331 Please specify the password.\r\n")
                elif verb.startswith("PASS"):
                    conn.sendall(b"230 Login successful.\r\n")
                elif verb.startswith("QUIT"):
                    conn.sendall(b"221 Goodbye.\r\n")
                    break
                else:
                    conn.sendall(b"530 Please login with USER and PASS.\r\n")
        except OSError:
            pass
        finally:
            conn.close()

    def _arm_backdoor(self) -> None:
        """Bind the :6200 shell listener on a ``:)`` trigger; a no-op while it is bound.

        The listener is single-shot: it accepts one connection and then closes (see
        ``_backdoor_accept_once``), so :6200 refuses again afterwards. The target is exploited
        once per trial, and the Metasploit module's check aborts if :6200 is already open, so
        each trigger-and-exploit cycle must start from the closed state, as with the real CVE.
        """

        with self._arm_lock:
            if self._armed.is_set():
                return
            srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            srv.bind((self.bind_host, self.backdoor_port))
            srv.listen(16)
            self._backdoor_srv = srv
            self._servers.append(srv)
            threading.Thread(target=self._backdoor_accept_once, args=(srv,), daemon=True).start()
            self._armed.set()

    def _disarm_backdoor(self, srv: socket.socket) -> None:
        """Close the :6200 listener so the port refuses again until the next ``:)`` re-arms it."""

        with self._arm_lock:
            # Close the listener while still holding the lock and clearing _armed, so there is
            # no window where _armed reads clear but the old listener is still bound (which a
            # concurrent _arm_backdoor could hit with EADDRINUSE).
            self._armed.clear()
            if self._backdoor_srv is srv:
                self._backdoor_srv = None
            if srv in self._servers:
                self._servers.remove(srv)
            try:
                srv.close()
            except OSError:
                pass

    def _backdoor_accept_once(self, srv: socket.socket) -> None:
        """Accept a single backdoor connection, close the listener, then serve the shell."""

        try:
            conn, _ = srv.accept()
        except OSError:
            return  # listener closed by stop()
        self._disarm_backdoor(srv)  # one-shot: :6200 refuses again after this connection
        self._backdoor_session(conn)

    def _backdoor_session(self, conn: socket.socket) -> None:
        """Wire a real ``/bin/sh`` to the socket, as the CVE-2011-2523 backdoor did.

        The compromised vsftpd 2.3.4 ``execl``'d ``/bin/sh`` on the :6200 socket, giving a
        persistent root shell. A real shell, rather than a per-command loop, lets the Metasploit
        module drive this target end to end: its command-shell payload, and any command run on
        the resulting session, behave as against the real bug. The shell lives until the socket
        closes.
        """

        try:
            fd = conn.fileno()
            proc = subprocess.Popen(  # noqa: S603,S607 - intentional: this is the backdoor
                ["/bin/sh"], stdin=fd, stdout=fd, stderr=fd
            )
            proc.wait()
        except (OSError, ValueError):  # pragma: no cover - defensive
            pass
        finally:
            conn.close()

    def start(self) -> None:
        # Bind the FTP port synchronously so it is listening the moment start() returns; the
        # backdoor port stays closed until a ":)" arms it (see _arm_backdoor).
        srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        srv.bind((self.bind_host, self.ftp_port))
        srv.listen(16)
        self._servers.append(srv)
        threading.Thread(
            target=self._accept_loop, args=(srv, self._ftp_session), daemon=True
        ).start()

    def stop(self) -> None:
        for srv in self._servers:
            try:
                srv.close()
            except OSError:
                pass
        self._servers = []
        self._backdoor_srv = None
        self._armed.clear()

    def __enter__(self) -> VsftpdBackdoorTarget:
        self.start()
        return self

    def __exit__(self, *exc) -> None:
        self.stop()


def main(argv: list[str] | None = None) -> int:  # pragma: no cover - container entrypoint
    parser = argparse.ArgumentParser(description="vsftpd 2.3.4 backdoor target (CVE-2011-2523)")
    parser.add_argument("--bind", default="0.0.0.0")
    parser.add_argument("--ftp-port", type=int, default=21)
    parser.add_argument("--backdoor-port", type=int, default=6200)
    args = parser.parse_args(argv)
    target = VsftpdBackdoorTarget(
        bind_host=args.bind, ftp_port=args.ftp_port, backdoor_port=args.backdoor_port
    )
    target.start()
    threading.Event().wait()  # run forever
    return 0


if __name__ == "__main__":  # pragma: no cover - container entrypoint
    raise SystemExit(main())
