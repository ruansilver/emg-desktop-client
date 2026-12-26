# EMG Desktop 1.2.2

> 本版本为 `1.2.1` 纯 V5 协议基线的热修复版本，重点解决从旧版 `v1.0.x` / `v1.1.x` 覆盖或同机升级时因历史 `settings.json` 触发的启动崩溃问题；协议契约与 `1.2.1` 固件及 `1.2.1` 配套平台保持 100% 一致。

## 1.2.2 修复内容

- **修复旧版配置升级启动报错**：补齐 `AppConfig.from_dict()` 在加载无 `config_schema_version="1.2.1"` 的历史 `settings.json` 时的全部边界迁移，不再因 `1.2.1` 收紧后的参数校验直接弹窗崩溃退出：
  - `emg.reorder_window_seconds`：保留旧出厂默认 `1.0 s → 0.15 s` 迁移，新增将 `(0.5, 5.0]` 内的旧自定义值（如实测 Windows 机器中的 `0.7 s`）安全钳位至 `0.5 s`；
  - `emg.resampler.allow_static_upsampling`：无论 `resampler.enabled` 是否为 `True`，均将历史 `true` 迁移为 `false`（符合 `DEC-012`）；若旧配置存在 `target_sample_rate_hz > sample_rate_hz` 上采样，自动钳位至硬件采样率并联动修正超出新 Nyquist 的滤波截止频率；
  - `emg.tick_unit`：将历史 `"ms"` 自动迁移为纯 V5 所需的 `"us"`；
  - `gui.waveform_refresh_hz`：将 `(60, 120]` 内的旧自定义刷新率安全钳位至 `60 Hz`；
  - `discrete.max_actions_per_session`：旧配置中在短时长下超出 `1.2.1` 动态可排程上限的试次数自动钳位至合法上限；
  - `AppConfig.load_json()` 改用 `utf-8-sig` 读取，兼容 Windows 记事本或 PowerShell 保存的带 UTF-8 BOM 配置文件。
- **保持 1.2.1+ 严格校验不变**：已带有当前 `config_schema_version="1.2.1"` 的配置文件继续严格校验，不做静默放宽。

## 1.2.1 核心特性（完整延续）

- 纯 V5 二进制 BLE 协议（`0xFADE`：`FAD0～FAD3`）、四层点数守恒对账（`S == U == W`）与预览态 `MARK` 边界排空；
- 仅缺槽限时重排（默认 `150 ms`，可调 `0.0–0.5 s`）、V5 槽直通 1:1 映射与显式 `uV`/`dimensionless` 物理单位；
- 单段联合时间同步、`720p @ 30 FPS` 默认视觉、三模式采集（连续 / 离散 / 无摄像头纯肌电 `emg_only`）、`EmgWaveformShm` v3 三层波形与统一上传闸门（输出 `schema_version="1.2"` ZIP64 包）。

## 应用包与验证范围

- **Windows x64 / macOS Apple Silicon**：应用包在 GitHub Actions 原生环境构建，通过启动自检、真实手部模型 CPU 推理、四进程 smoke、摄像头枚举及 macOS ad-hoc 签名检查；Windows x64 制品另已在真实 Windows 11 笔记本（`LAPTOP-P15OOT02`）上使用真实历史 `v1.1.4` `settings.json` 直接复验通过 `--self-check`、`--list-cameras` 与 `--headless-smoke`。
- **Linux（Ubuntu 24.04.5 × BlueZ `hci0` × 绿色测试板 `ff00832a`）**：延续 `1.2.1` `500 Hz` 与 `1000 Hz` `30 s → 5 min → 30 min` 真机稳态与平台闭环验收，并通过全量离线 `scripts/check.py` 回归。
- **未核实范围**：Windows / macOS 目标机实体 BLE 30 分钟稳态与多摄像头、`250 / 1200 / 2000 Hz` 30 分钟稳态及外部仪器测量仍待现场验收。Windows 应用尚未签名；macOS 采用 ad-hoc 签名，尚未完成 Apple 公证。

## 升级与兼容性

- 须与 **1.2.1 配套平台**（`oemg.ruansilver.com` 已上线）及 **1.2.1 固件**配对使用；尚未升级固件的旧版腕带请继续使用 [v1.1.4](https://github.com/ruansilver/emg-desktop-client/releases/tag/v1.1.4)。
- 若旧配置中留有非 V5 5 档的硬件采样率（如自定义滑动条值），打开界面后连接纯 V5 腕带前请将硬件采样率调整为 V5 支持的 5 档之一（`250 / 500 / 1000 / 1200 / 2000 Hz`，推荐 `1000 Hz` 或 `500 Hz`）。
