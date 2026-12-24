"""Verify BlueZ MTU observation using a fake Bleak backend, without radio access."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from emg_client.emg.ble_source import BleakGattTransport
from emg_client.platform_adapters.base import HostPlatform
from emg_client.platform_adapters.registry import get_platform_bundle


@pytest.mark.parametrize("fails", [False, True])
def test_bluez_mtu_acquired_before_read_and_failure_is_unknown(monkeypatch, fails):
    clients = []

    class Backend:
        acquired = False

        async def _acquire_mtu(self):
            if fails:
                raise RuntimeError("AcquireWrite unavailable")
            self.acquired = True

    class Client:
        def __init__(self, target, **kwargs):
            self._backend = Backend()
            self.services = SimpleNamespace(
                get_service=lambda _: object(),
                get_characteristic=lambda _: object(),
            )
            clients.append(self)

        async def connect(self):
            pass

        async def disconnect(self):
            pass

        @property
        def mtu_size(self):
            assert self._backend.acquired, "Must not read BlueZ's default 23"
            return 247

    monkeypatch.setattr("bleak.BleakClient", Client)
    transport = BleakGattTransport(get_platform_bundle(HostPlatform.LINUX).ble)
    try:
        _, mtu = transport.connect("FA:05:9D:5C:23:C4", raw_device=object())
        assert mtu == (None if fails else 247)
        if fails:
            assert transport.mtu_details["observation"] == "not_observed"
            assert "AcquireWrite" in transport.mtu_details["error"]
        else:
            assert transport.mtu_details["observation"] == "bluez_acquired"
    finally:
        transport.close()
