# 纯 V5（0x05）离线验收与录包回放

以下命令从代码仓根目录运行，使用已安装项目依赖的 Python。

## 模拟连接、采集与重连

```bash
python scripts/ble_acceptance.py --mode mock --suite link --sample-rate 1000 --tick-unit us --mock-wire-protocol 0x05 --duration-seconds 6 --restart-seconds 0.1 --stop-seconds 0.1 --recovery-seconds 10
```

1.2.1 仅支持纯 V5（`0x05`）协议与微秒（`us`）设备时间戳，`--sample-rate` 支持 `250 / 500 / 1000 / 1200 / 2000` Hz。生成目录含 `report.json`、时间线和原始通知 `fad3-packets.bin`。

## 只读回放原始通知

```bash
python scripts/ble_acceptance.py --replay-fad3 path/to/fad3-packets.bin --sample-rate 1000 --tick-unit us
```

命令逐条读取 `EMGFAD3 version 1` 的宿主时间、长度及原始字节，复用正式 V5 解码器和 `DEC-017` 仅缺槽限时重排器，向标准输出写 JSON，不访问设备。报告包括协议、输出行数、首末流时间、坏帧、分段及 32 位 `packet_seq` 包序号审计。

二进制 v1 文件不含源重连标记，不能从 tick 倒退或混包猜测重连。新录包在同目录 `report.json` 的 `raw_fad3_capture.source_epoch_starts` 保存对应的零基 `packet_index`。对非零索引逐个传入，例如：

```bash
python scripts/ble_acceptance.py --replay-fad3 path/to/fad3-packets.bin --sample-rate 1000 --replay-epoch-start 500 --replay-epoch-start 900
```

## ZIP 审计契约

- `schema_version="1.2"`，`emg_timing.csv` 记录 64 位微秒 `device_us` 与 32 位计划槽号 `slot`，`emg_slot_gaps.csv` 记录紧凑已确认缺槽区间。
- `manifest.json` 与 `quality.json` 记录 `wire_protocol="fad3_v5_0x05"` 与 `effective_tick_unit="us"`。
- `quality.json.packet_seq_quality` 完整保留终态包序号审计，包括 `tracking_complete` 与 `tracking_overflow_count`。
- `inspect_bundle()` 验证原始、标准化及单段联合对齐数据；旧 ZIP 缺少新增字段时保持向后兼容审查语义。
