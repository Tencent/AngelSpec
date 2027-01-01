"""mooncake_master picks free ports instead of dying silently on a taken one.

Reproduced on 2026-12-10 with mooncake 0.3.14: with its RPC port held by a
LISTEN socket the master logs "Restore lifecycle -> Serving", then exits 1
about 100 ms later without a shutdown or error line (master.cpp:1786 returns
coro_rpc's failure code). A held metrics port (default 9003) fails the same
way at master.cpp:1741. Both are silent, so the ports are probed up front.
"""

import socket
import unittest
from unittest import mock

from angelspec.transfer.mooncake.utils import (
    _DEFAULT_METRICS_PORT,
    MooncakeMaster,
    _next_free_port,
    _port_is_free,
)

# Ports are taken from below the kernel's ephemeral range (40001-60999 on this
# host). Inside it the kernel may hand a port out as an outgoing connection's
# source port, and a test that picked one could fail before it started.
_PORT_BLOCK_BASE = 21000


def _free_block(count: int) -> int:
    """First port of a run of ``count`` currently free ports below the ephemeral range."""
    port = _PORT_BLOCK_BASE
    while not all(_port_is_free(port + i) for i in range(count)):
        port += count
        if port > 30000:
            raise RuntimeError("No free port block for the test")
    return port


class _HeldPorts:
    """Bind exactly the given ports for the duration of a test so they read as taken."""

    def __init__(self, *ports: int):
        self.ports = ports
        self._socks = []
        for port in ports:
            s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            s.bind(("", port))
            s.listen(1)
            self._socks.append(s)

    @classmethod
    def block(cls, count: int) -> "_HeldPorts":
        """Hold the next free run of ``count`` consecutive ports."""
        base = _free_block(count)
        return cls(*range(base, base + count))

    def close(self):
        for s in self._socks:
            s.close()
        self._socks.clear()


class TestPortProbing(unittest.TestCase):
    def test_free_port_is_reported_free_and_held_port_is_not(self):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
            probe.bind(("", 0))
            free_port = probe.getsockname()[1]
        self.assertTrue(_port_is_free(free_port))

        held = _HeldPorts(free_port)
        self.addCleanup(held.close)
        self.assertFalse(_port_is_free(free_port))

    def test_next_free_port_skips_taken_ports(self):
        held = _HeldPorts.block(3)
        self.addCleanup(held.close)
        first = held.ports[0]
        self.assertEqual(_next_free_port(first), first + 3)

    def test_next_free_port_skips_claimed_ports(self):
        held = _HeldPorts.block(1)
        self.addCleanup(held.close)
        first = held.ports[0]
        # first + 1 is free but already claimed by another listener of this master.
        self.assertEqual(_next_free_port(first + 1, frozenset({first + 1})), first + 2)

    def test_next_free_port_gives_up_after_the_scan_window(self):
        held = _HeldPorts.block(64)
        self.addCleanup(held.close)
        with self.assertRaises(RuntimeError):
            _next_free_port(held.ports[0])


class TestResolvePorts(unittest.TestCase):
    def test_all_free_ports_are_kept(self):
        base = _free_block(3)
        self.assertEqual(
            MooncakeMaster._resolve_ports(base, base + 1, base + 2),
            (base, base + 1, base + 2),
        )

    @unittest.skipUnless(
        _port_is_free(_DEFAULT_METRICS_PORT),
        f"default metrics port {_DEFAULT_METRICS_PORT} is in use on this host",
    )
    def test_default_metrics_port_is_kept_when_free(self):
        base = _free_block(2)
        self.assertEqual(
            MooncakeMaster._resolve_ports(base, base + 1, None),
            (base, base + 1, _DEFAULT_METRICS_PORT),
        )

    def test_taken_rpc_port_moves_and_the_rest_stay(self):
        held = _HeldPorts.block(1)
        self.addCleanup(held.close)
        rpc = held.ports[0]
        self.assertEqual(
            MooncakeMaster._resolve_ports(rpc, rpc + 1, rpc + 2),
            (rpc + 1, rpc + 2, rpc + 3),
        )

    def test_taken_default_metrics_port_moves(self):
        held = _HeldPorts(_DEFAULT_METRICS_PORT)
        self.addCleanup(held.close)
        base = _free_block(2)
        rpc, http, metrics = MooncakeMaster._resolve_ports(base, base + 1, None)
        self.assertEqual((rpc, http), (base, base + 1))
        self.assertEqual(metrics, _DEFAULT_METRICS_PORT + 1)

    def test_explicit_metrics_port_moves_when_taken(self):
        held = _HeldPorts.block(1)
        self.addCleanup(held.close)
        metrics = held.ports[0]
        base = _free_block(2)
        self.assertEqual(
            MooncakeMaster._resolve_ports(base, base + 1, metrics),
            (base, base + 1, metrics + 1),
        )

    def test_two_adjacent_taken_ports_do_not_collapse_onto_one(self):
        # Both replacements start scanning at rpc + 1; without tracking what
        # this call already picked they would resolve to the same port.
        held = _HeldPorts.block(2)
        self.addCleanup(held.close)
        rpc, http = held.ports
        resolved = MooncakeMaster._resolve_ports(rpc, http, http + 1)
        self.assertEqual(len(set(resolved)), 3)
        self.assertEqual(resolved, (rpc + 2, rpc + 3, rpc + 4))
        for port in resolved:
            self.assertTrue(_port_is_free(port))

    def test_resolved_ports_are_distinct_when_all_are_taken(self):
        held = _HeldPorts.block(3)
        self.addCleanup(held.close)
        resolved = MooncakeMaster._resolve_ports(*held.ports)
        self.assertEqual(len(set(resolved)), 3)
        for port in resolved:
            self.assertTrue(_port_is_free(port))


class TestLastMasterOutput(unittest.TestCase):
    def test_empty_tail_says_so(self):
        master = MooncakeMaster()
        self.assertIn("printed nothing", master._last_master_output())

    def test_tail_reports_the_masters_own_lines(self):
        master = MooncakeMaster()
        master._stderr_tail.append("I1210 master.cpp:1585] Master service started")
        master._stderr_tail.append("E1210 master_admin_service.cpp:283] Address already in use")
        out = master._last_master_output()
        self.assertIn("Address already in use", out)
        self.assertIn("Master service started", out)

    def test_tail_is_bounded(self):
        master = MooncakeMaster()
        for i in range(200):
            master._stderr_tail.append(f"line {i}")
        self.assertLessEqual(len(master._stderr_tail), 40)
        self.assertNotIn("line 0\n", master._last_master_output() + "\n")
        self.assertIn("line 199", master._last_master_output())


class TestStartRetries(unittest.TestCase):
    """A master that exits(1) right after "Serving" is retried on other ports."""

    def _start(self, side_effect, max_attempts=3):
        master = MooncakeMaster()
        with mock.patch.object(master, "shutdown") as shutdown, mock.patch.object(
            master, "_start_once", side_effect=side_effect
        ) as once:
            result = None
            error = None
            try:
                result = master.start(50151, 18090, max_attempts=max_attempts)
            except RuntimeError as e:
                error = e
        return result, error, once, shutdown

    def test_first_attempt_succeeds_without_retrying(self):
        result, error, once, shutdown = self._start([{"master_addr": "h:50151", "metadata_port": 18090}])
        self.assertIsNone(error)
        self.assertEqual(result["master_addr"], "h:50151")
        self.assertEqual(once.call_count, 1)
        self.assertEqual(once.call_args.args[1:3], (50151, 18090))
        shutdown.assert_not_called()

    def test_failed_attempts_are_retried_on_other_ports(self):
        ok = {"master_addr": "h:50153", "metadata_port": 18092}
        result, error, once, shutdown = self._start(
            [RuntimeError("died during startup (exit code: 1)"), RuntimeError("again"), ok]
        )
        self.assertIsNone(error)
        self.assertEqual(result, ok)
        self.assertEqual(once.call_count, 3)
        self.assertEqual(
            [c.args[1:3] for c in once.call_args_list],
            [(50151, 18090), (50152, 18091), (50153, 18092)],
        )
        # The dead process is torn down before each retry.
        self.assertEqual(shutdown.call_count, 2)

    def test_gives_up_after_max_attempts_with_the_last_error(self):
        last = RuntimeError("third failure")
        result, error, once, shutdown = self._start(
            [RuntimeError("first"), RuntimeError("second"), last]
        )
        self.assertIsNone(result)
        self.assertIs(error, last)
        self.assertEqual(once.call_count, 3)
        self.assertEqual(shutdown.call_count, 3)

    def test_retry_uses_ports_past_the_requested_ones(self):
        # A port that just killed the master can still look free, so the retry
        # must not ask for the requested ports again.
        master = MooncakeMaster()
        seen = []

        def fake(bin_path, port, http_port, http_host, kv_lease_ttl_s, metrics_port):
            seen.append((port, http_port, metrics_port))
            raise RuntimeError("boom")

        with mock.patch.object(master, "shutdown"), mock.patch.object(
            master, "_start_once", side_effect=fake
        ):
            with self.assertRaises(RuntimeError):
                master.start(50151, 18090, metrics_port=9103, max_attempts=2)
        self.assertEqual(seen, [(50151, 18090, 9103), (50152, 18091, 9104)])
