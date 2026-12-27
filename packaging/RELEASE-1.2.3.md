# EMG Desktop 1.2.3

本次更新加强了开始采集前的腕带检查，改进了缺样统计和停采摘要。查看波形时可以冻结画面、逐道读数，采集仍在后台继续。

[下载 Windows x64 应用](https://github.com/ruansilver/emg-desktop-client/releases/download/v1.2.3/emg-desktop-client-1.2.3-windows-x64.zip) · [下载 Mac ARM64 应用](https://github.com/ruansilver/emg-desktop-client/releases/download/v1.2.3/emg-desktop-client-1.2.3-darwin-arm64.zip)

2026 年 12 月 27 日补充发布 Mac 原生应用，与 Windows 版使用相同的 `v1.2.3` 源码。两个应用包均包含运行环境和手部模型。需要自行构建的用户仍可下载 [Mac 源码构建包](https://github.com/ruansilver/emg-desktop-client/releases/download/v1.2.3/emg-desktop-client-1.2.3-macos-arm64-build-kit.zip)。

## 采集与保存

- **腕带连接**　BLE 硬件采样率可选 250、500、1000、1200、2000 Hz。降档前会列出受影响的输出采样率、带通和陷波设置。确认后才会应用。开始采集前，客户端会核对当前连接的配置回读和首个有效数据包。
- **缺样核对**　连续出现多个缺口时，分别按各自的剩余时间等待补包。保留开流起点、首段缺槽与停止边界，避免停采后的预览数据混入本场记录。停采后按本场实验包的原始数据行数核实覆盖情况，区分设备缺槽和写队列丢样。
- **离散试次**　生成列表、选择试次和开始采集使用同一份计划。修改试次数或生成顺序后，请重新生成列表。
- **实验数据**　停采摘要会说明保存结果、上传限制或未封包文件的位置。纯肌电实验会标明无视觉数据。选择“无视觉/未知”时，也能找到未写入质量状态的记录。

## 波形与工作台

- 点击波形后按空格键可冻结或恢复实时显示。单道视图可用方向键切换通道。光标读数会标明插值、预热和缺口，避免把缺口另一侧的样本当作当前位置的读数。
- 同时显示原始信号和归一化信号时，微伏与无量纲数据分别使用独立刻度。首屏突出到达率、丢样和信号稳定性，参数面板会按窗口宽度和采集模式调整位置。
- 修复了收起或切换面板后，悬停提示仍访问已销毁控件的问题。

## 升级和兼容性

1. 停止采集，保留旧应用目录、配置与实验数据，解压新版本到独立目录。Windows x64 运行 `EMGDesktop/EMGDesktop.exe`。使用 macOS 13 或更高版本的 Apple Silicon 设备请解压 Mac 原生应用包，打开 `EMGDesktop.app`。
2. 本版仅支持 V5 腕带，沿用 **1.2.1 固件、1.2.1 配套平台**和 `schema_version="1.2"` 实验包。尚未升级固件的旧版腕带请继续使用 [v1.1.4](https://github.com/ruansilver/emg-desktop-client/releases/tag/v1.1.4)。
3. 如果旧版配置的带通范围与采样率冲突，或时长不足以安排一次离散试次，请在启动窗口修正参数，点击“备份并保存”。原文件会备份为同目录下的 `.bak` 文件。取消会退出并保留原文件。若旧配置使用五档以外的硬件采样率，请在连接腕带前重新选择。

## 验证范围

- **Windows x64**　[原生构建](https://github.com/ruansilver/emg-desktop-client/actions/runs/51966465163)通过启动自检、手部模型 CPU 推理、四进程启动退出和摄像头枚举。运行机未接实体摄像头。应用未签名。ZIP 随附 SHA-256、构建信息和验证记录。
- **macOS ARM64**　[原生构建](https://github.com/ruansilver/emg-desktop-client/actions/runs/52033606081)通过签名校验、启动自检、手部模型 CPU 推理、四进程启动退出和摄像头枚举。46 项测试全部通过。运行机未接实体摄像头。应用采用 ad-hoc 签名，未经 Apple 公证，首次打开时可能出现系统安全提示。ZIP 随附 SHA-256、构建信息和验证记录。
- **Linux**　1,905 项离线测试通过，另排除 1 项会打开真实摄像头的用例。启动自检和四进程模拟运行通过。

本次未在实体腕带上重测。历史 500 Hz 和 1000 Hz 的 30 分钟稳态结果仅适用于 1.2.1 的 Ubuntu 测试组合。Windows 和 macOS 的实体蓝牙采集、多摄像头切换及长时间稳态仍需现场验收。
