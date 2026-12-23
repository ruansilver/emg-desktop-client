"""EMG domain package (pure V5 0x05 codec, device sources, DEC-017 reorder, and pipeline).

Exports are resolved on first access so spawned roles only load their own dependencies.
"""

from __future__ import annotations

from importlib import import_module
from typing import Any

_EXPORTS: dict[str, tuple[str, str]] = {
    "BandpassStage": ("emg_client.emg.stages", "BandpassStage"),
    "BleCommandRejected": ("emg_client.emg.ble_source", "BleCommandRejected"),
    "BleConnectionPhase": ("emg_client.emg.ble_source", "BleConnectionPhase"),
    "BleConstants": ("emg_client.emg.contracts", "BleConstants"),
    "BleDeviceConfig": ("emg_client.emg.contracts", "BleDeviceConfig"),
    "BleDiscoveredDevice": ("emg_client.emg.ble_source", "BleDiscoveredDevice"),
    "BleGattTransport": ("emg_client.emg.ble_source", "BleGattTransport"),
    "BleLinkDiagnostics": ("emg_client.emg.ble_source", "BleLinkDiagnostics"),
    "BleakEmgSource": ("emg_client.emg.ble_source", "BleakEmgSource"),
    "BleakGattTransport": ("emg_client.emg.ble_source", "BleakGattTransport"),
    "DEFAULT_MOCK_DEVICE_ID": ("emg_client.emg.mock_source", "DEFAULT_MOCK_DEVICE_ID"),
    "EMG_CHANNEL_COUNT": ("emg_client.emg.contracts", "BleConstants.EMG_CHANNEL_COUNT"),
    "EMG_RAW_MIDPOINT": ("emg_client.emg.contracts", "BleConstants.EMG_RAW_MIDPOINT"),
    "EMG_UV_SCALE": ("emg_client.emg.contracts", "BleConstants.EMG_UV_SCALE"),
    "RHS2116_LSB_UV": ("emg_client.emg.contracts", "RHS2116_LSB_UV"),
    "EmgBatch": ("emg_client.emg.contracts", "EmgBatch"),
    "EmgDeviceSource": ("emg_client.emg.source", "EmgDeviceSource"),
    "EmgPacketParser": ("emg_client.emg.parser", "EmgPacketParser"),
    "EmgPipeline": ("emg_client.emg.pipeline", "EmgPipeline"),
    "EmgPipelineConfig": ("emg_client.emg.filter_config", "EmgPipelineConfig"),
    "EmgQualityMetrics": ("emg_client.emg.contracts", "EmgQualityMetrics"),
    "EmgReorderBuffer": ("emg_client.emg.reorder", "EmgReorderBuffer"),
    "EmgSample": ("emg_client.emg.contracts", "EmgSample"),
    "EmgSourceKind": ("emg_client.emg.contracts", "EmgSourceKind"),
    "EmgStage": ("emg_client.emg.stages", "EmgStage"),
    "EmgStreamDiagnostics": ("emg_client.emg.contracts", "EmgStreamDiagnostics"),
    "FilterEpochEvent": ("emg_client.emg.filter_config", "FilterEpochEvent"),
    "MockEmgSource": ("emg_client.emg.mock_source", "MockEmgSource"),
    "MockWaveformConfig": ("emg_client.emg.mock_source", "MockWaveformConfig"),
    "NonV5FirmwareError": ("emg_client.emg.ble_source", "NonV5FirmwareError"),
    "NormalizeMode": ("emg_client.emg.filter_config", "NormalizeMode"),
    "NormalizeStage": ("emg_client.emg.stages", "NormalizeStage"),
    "NotchStage": ("emg_client.emg.stages", "NotchStage"),
    "NotchStrategy": ("emg_client.emg.filter_config", "NotchStrategy"),
    "NotchWidthMode": ("emg_client.emg.filter_config", "NotchWidthMode"),
    "RectifyMode": ("emg_client.emg.filter_config", "RectifyMode"),
    "RectifyStage": ("emg_client.emg.stages", "RectifyStage"),
    "SimulatedBleGattTransport": ("emg_client.emg.ble_source", "SimulatedBleGattTransport"),
    "SlotGapInterval": ("emg_client.emg.contracts", "SlotGapInterval"),
    "SosFilterStage": ("emg_client.emg.stages", "SosFilterStage"),
    "UpdateStrategy": ("emg_client.emg.filter_config", "UpdateStrategy"),
    "V5CapFlags": ("emg_client.emg.contracts", "V5CapFlags"),
    "V5ClockProbeResponse": ("emg_client.emg.contracts", "V5ClockProbeResponse"),
    "V5ClockProbeSample": ("emg_client.emg.contracts", "V5ClockProbeSample"),
    "V5DeviceInfo": ("emg_client.emg.contracts", "V5DeviceInfo"),
    "V5DeviceStatsSnapshot": ("emg_client.emg.contracts", "V5DeviceStatsSnapshot"),
    "V5DspFlags": ("emg_client.emg.contracts", "V5DspFlags"),
    "V5ErrCode": ("emg_client.emg.contracts", "V5ErrCode"),
    "V5ErrorResponse": ("emg_client.emg.contracts", "V5ErrorResponse"),
    "V5Fad0Capabilities": ("emg_client.emg.contracts", "V5Fad0Capabilities"),
    "V5Fad3Flags": ("emg_client.emg.contracts", "V5Fad3Flags"),
    "V5Fad3Frame": ("emg_client.emg.contracts", "V5Fad3Frame"),
    "V5HardwareFaultError": ("emg_client.emg.ble_source", "V5HardwareFaultError"),
    "V5HwState": ("emg_client.emg.contracts", "V5HwState"),
    "V5MarkKind": ("emg_client.emg.contracts", "V5MarkKind"),
    "V5MarkResponse": ("emg_client.emg.contracts", "V5MarkResponse"),
    "V5Opcode": ("emg_client.emg.contracts", "V5Opcode"),
    "V5ParseError": ("emg_client.emg.parser", "V5ParseError"),
    "V5SetConfigResponse": ("emg_client.emg.contracts", "V5SetConfigResponse"),
    "V5StartStreamResponse": ("emg_client.emg.contracts", "V5StartStreamResponse"),
    "V5StopStreamResponse": ("emg_client.emg.contracts", "V5StopStreamResponse"),
    "VALID_NORMALIZE_MODES": ("emg_client.emg.filter_config", "VALID_NORMALIZE_MODES"),
    "VALID_NOTCH_STRATEGIES": ("emg_client.emg.filter_config", "VALID_NOTCH_STRATEGIES"),
    "VALID_NOTCH_WIDTH_MODES": ("emg_client.emg.filter_config", "VALID_NOTCH_WIDTH_MODES"),
    "VALID_RECTIFY_MODES": ("emg_client.emg.filter_config", "VALID_RECTIFY_MODES"),
    "VALID_SOURCE_KINDS": ("emg_client.emg.contracts", "VALID_SOURCE_KINDS"),
    "VALID_UPDATE_STRATEGIES": ("emg_client.emg.filter_config", "VALID_UPDATE_STRATEGIES"),
    "calculate_reconnect_backoff_ms": (
        "emg_client.emg.ble_source",
        "calculate_reconnect_backoff_ms",
    ),
    "decode_fad0": ("emg_client.emg.parser", "decode_fad0"),
    "decode_fad2_response": ("emg_client.emg.parser", "decode_fad2_response"),
    "decode_fad3_v5_frame": ("emg_client.emg.parser", "decode_fad3_v5_frame"),
    "encode_fad0": ("emg_client.emg.parser", "encode_fad0"),
    "encode_fad3_packet": ("emg_client.emg.parser", "encode_fad3_packet"),
    "encode_fad3_v5_packet": ("emg_client.emg.parser", "encode_fad3_v5_packet"),
    "filter_and_rank_discovered_devices": (
        "emg_client.emg.ble_source",
        "filter_and_rank_discovered_devices",
    ),
    "fuse_sos_stages": ("emg_client.emg.stages", "fuse_sos_stages"),
    "raw_uint16_to_uv": ("emg_client.emg.parser", "raw_uint16_to_uv"),
    "uv_to_raw_uint16": ("emg_client.emg.parser", "uv_to_raw_uint16"),
    "v5_fad3_calc_n_max": ("emg_client.emg.parser", "v5_fad3_calc_n_max"),
    "v5_fad3_min_mtu": ("emg_client.emg.parser", "v5_fad3_min_mtu"),
    "v5_fad3_packet_len": ("emg_client.emg.parser", "v5_fad3_packet_len"),
    "validate_sample_rate_hz": ("emg_client.emg.contracts", "validate_sample_rate_hz"),
}

__all__ = list(_EXPORTS)


def __getattr__(name: str) -> Any:
    if name not in _EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module, attribute = _EXPORTS[name]
    value = import_module(module)
    for part in attribute.split("."):
        value = getattr(value, part)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
