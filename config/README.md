# Configuration examples

`example.json` is a validated starting point for the 1.0.0 client. Copy it to
an application settings location or pass it with `--config`. The default uses
the 2000 Hz Mock source and synthetic camera frames, so it is safe for offline
development. For operator-run real acquisition, select BLE and the wristband in
the workbench, or set `emg.source_kind` to `ble` and `emg.target_device_id` in a
separate profile. Set `emg.tick_unit` to the device's confirmed unit (the accepted
CQUT BCI device uses `us`; omitted values retain the legacy `ms` default).
Real camera capture uses `vision.source_kind="opencv"` and a verified
`vision.model_asset_path`, or the bundled `assets/hand_landmarker.task`.
The example retains synthetic sources and does not contain personal settings.
See `packaging/release-manifest.json` for the verified S015 scope and open targets.

On Linux, set `emg.bluez_adapter` to an existing controller name such as `hci1`
to use a specific USB adapter for discovery, connection, and recovery. Omit it
or use `null` for backend selection. A non-null value requires Linux; it does
not change the system default controller or other devices' connections.
The acceptance CLI's `--scan-adapter hci1` also applies to `--suite product`
and is saved in `product-settings.json` for the normal four-process workbench.
The two UGREEN USB adapters (A: 10d7:b012, reported as Actions; B: 33fa:0012)
use this same path; controller selection does
not imply that a particular host/adapter/peripheral combination has passed
hardware acceptance. For operator-run Linux product diagnostics, combine
`--hci-monitor --close-after-product` to capture startup through worker cleanup
without an unbounded upload/UI wait. This requires the existing `sudo -v`
authorization for `btmon` and never changes PHY, drivers, or controller defaults.

The default `cloud.base_url` is `https://oemg.ruansilver.com/api/v1`. At GUI
startup, only the exact previous default `http://127.0.0.1:8080/api/v1` in
automatically loaded `settings.json` is upgraded in memory, and only if the
data directory has no cloud history. Existing upload jobs, uploaded records,
mirror or sync state, or an unreadable ledger keep the old address. Passing
a file with `--config` preserves its URL, including a local development server.
Use a separate `data_root_dir` for each platform to keep experiment IDs distinct.
Registration opens the same platform's `/register` page in the default browser.
Saved sessions are now scoped to the platform URL. Sign in again after upgrading.
Device labels outside printable ASCII keep their original keyring identity
and use `emg-desktop-client` in the HTTP device header.

The cloud HTTP client is created on first network use, so proxy or certificate
configuration errors cannot block local acquisition. Cloud operations retain
HTTPX's environment proxy/TLS handling and report initialization failures in
the platform UI; the application does not rewrite proxy variables or silently
fall back to a direct connection. In particular, HTTPX 0.28.1 does not accept
the generic `socks://` scheme. Supported SOCKS configurations also require
HTTPX's optional SOCKS dependency. These settings can be corrected separately
when enabling platform login/upload; they are not required for local capture.

The `data_root_dir` value may contain spaces or non-ASCII characters. Model
assets are loaded through `model_asset_buffer`, so a configured model path does
not depend on an ASCII-only filesystem path.

## Upload concurrency

`cloud.max_concurrent_uploads` defaults to `5` and accepts only integers from
`1` to `10`. Older configuration files without this field use `5`; booleans,
floats and strings are rejected. The main window passes this value to the
upload manager. The existing single-upload action remains available; batch
selection and an on-screen concurrency control are handled by the next UI step.

The manager can change the limit while running. Increasing it starts waiting
jobs immediately; decreasing it lets current jobs finish before scheduling more.
Collection freezes subsequent upload requests, including authentication refresh
and retry, and blocks new submissions until collection stops. Task cancellation
preserves acknowledged chunks for an explicit retry. See the
[upload API contract](../src/emg_client/cloud/README.md) for UI integration.
