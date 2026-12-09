# 多协议离线验收与录包回放

以下命令从代码仓根目录运行，使用已安装项目依赖的 Python。

## 模拟连接、采集与重连

```bash
python scripts/ble_acceptance.py --mode mock --suite link --sample-rate 500 --tick-unit ms --mock-wire-protocol 0x04 --duration-seconds 6 --restart-seconds 0.1 --stop-seconds 0.1 --recovery-seconds 10
```

`--mock-wire-protocol` 支持 `0x02`（默认）、`0x03`、`0x04`，仅用于 `mock + link`。`0x03`/`0x04` 首个合法包自动使用 `us`，`--tick-unit` 保留为旧协议的配置。生成目录含 `report.json`、时间线和原始通知 `fad3-packets.bin`。四进程连续/离散产品链路另由 `tests/test_v114_multiprotocol_pipeline_integration.py` 覆盖。

## 只读回放原始通知

```bash
python scripts/ble_acceptance.py --replay-fad3 path/to/fad3-packets.bin --sample-rate 500 --tick-unit ms
```

命令逐条读取 `EMGFAD3 version 1` 的宿主时间、长度及原始字节，复用正式解码器和重排器，向标准输出写 JSON，不访问设备。报告包括协议、输出行数、首末流时间、坏帧、回绕、分段及包序号审计。`0x03` 的 `confirmed_missing_packets` 为窗口后结算的整包遗漏；`0x02`/`0x04` 或跟踪证据不完整时为 `null`。

二进制 v1 文件不含源重连标记，不能从 tick 倒退或混包猜测重连。新录包在同目录 `report.json` 的 `raw_fad3_capture.source_epoch_starts` 保存对应的零基 `packet_index`。对非零索引逐个传入，例如：

```bash
python scripts/ble_acceptance.py --replay-fad3 path/to/fad3-packets.bin --sample-rate 500 --replay-epoch-start 500 --replay-epoch-start 900
```

没有已知标记时按一个源 epoch 回放；`0x04` 的宿主静默 ≥8 秒仍由重排器自动分段。历史录包如缺少重连证据，回放结果只能说明提供的分段假设下的解码/重排情况。

## ZIP 审计契约

- CSV 列和文件格式保持不变；`0x04` 的 `emg_timing.csv.tick_raw` 是展开后的 `uint64` 微秒时间。
- `manifest.json` 与 `quality.json` 记录实际末段 `wire_protocol`、`effective_tick_unit`。跨协议重连的各段协议/单位/重排模式保存在 `quality.json.reorder_quality.clock_epochs`。
- `quality.json.packet_seq_quality` 完整保留终态包序号审计，包括 `tracking_complete` 与 `tracking_overflow_count`。未知或不适用的整包遗漏不能当作 0。
- `inspect_bundle()` 按各时钟段的实际单位验证原始、标准化及对齐数据；旧 ZIP 缺少新增字段时保持原审查语义。
