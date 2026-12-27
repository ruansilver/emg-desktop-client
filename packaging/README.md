# 源码交付与运行说明

1.2.4 提供 Windows x64 和 macOS ARM64 原生应用包。Mac 用户解压原生包后打开 `EMGDesktop.app`。如需自行构建，可下载另附的源码构建包，解压后在包内运行 `bash BUILD-MAC.command`。构建条件和验证方式见[原生打包说明](README-native.md)。下文保留源码包的运行方式及 1.0.0 历史验收背景，当前平台状态以[发布清单](release-manifest.json)和每份制品的构建记录为准。

1.0.0 本地交付是含模型的源码包，使用 Python 3.12 运行。
当前 Ubuntu 主机与绿联 B 的产品场景和扫描修复已通过真机验证。
已验证场景、测量口径和 1.1.0 待验收范围见 [发布清单](release-manifest.json)。

## 日常启动

在已配置项目 Python 环境的终端中进入解包目录，启动普通工作台：

```bash
PYTHONPATH=src python -m emg_client
```

首次无用户配置时默认使用 Mock/合成源；已有用户默认配置时会加载保存的配置。
要始终以独立的 Mock 配置启动，可将 `config/example.json` 复制为自己的配置后使用
`--config "/absolute/path/my-settings.json"`，不要覆盖已有配置。示例配置默认连接
`https://oemg.ruansilver.com/api/v1`。如需连接本地或自建平台，请在独立配置中填写 `cloud.base_url`。

本项目当前开发机可直接使用既有入口（由用户执行，会预加载真实相机）：

```bash
bash "/mnt/ext_drive/workspace/Your WorkSpace/wristbandDataSys/emg-data-acquisition/native-desktop-client/docs/AI dev docs/1.0.0/.local/run-local-motion-tuning.sh"
```

该入口复用已保存的 `motion-tuning-settings.json` 和左手选择；加 `--check` 仅核对配置及路径。
当前档案保存的是 BLE + 真实相机。窗口就绪后扫描设备、选择腕带并连接，再开始连续或离散采集。
普通工作台不自动执行五包验收。停止后保留连接和预览；退出时释放本应用的设备和工作进程。
使用通用 CLI 时仍应在任务面板确认实际手侧，验收过的动作参数仅对记录场景有证据。

本机 X11 运行沿用既有启动器的 Qt 库路径；该绝对路径只适用于当前开发机。
其他 Ubuntu 主机需具备自己的 Qt 图形运行库、摄像头及蓝牙权限。

## 包内内容与复核

源码包包含 Git checkpoint 的源码、测试、`pyproject.toml`、`requirements.lock`、
配置示例、发布说明，以及 `assets/hand_landmarker.task`。
`release-info.json` 记录代码提交和源资料提交；`SHA256SUMS` 列出每个载荷文件的 SHA-256，
不包含校验清单自身。包外另有压缩包的 SHA-256。解包后在包根执行：

```bash
sha256sum -c SHA256SUMS
```

模型为 7,819,105 字节，SHA-256：
`fbc2a30080c3c557093b5ddfc334698132eb341044ccee322ccf8bcf3607cde1`。
从源码目录运行会自动找到包内 `assets/hand_landmarker.task`；也可设置
`vision.model_asset_path` 或 `EMG_HAND_LANDMARKER_MODEL_PATH`。
移动到新机器时需清理个人配置中指向旧机器的模型、相机和数据目录路径。

包内不带 Python 解释器或依赖 wheel。`requirements.lock` 是 Ubuntu 环境的实际锁定快照，
包含平台相关依赖，尚未在 Windows/macOS 验证安装，不能直接视为三平台锁文件。
已有项目环境无需重新安装。新目标机应在独立 Python 3.12 环境内完成依赖安装与验证；
Windows/macOS 的安装结果应追加对应目标机证据后再声明支持。

包内不含 `.local/`、账号凭据、个人默认配置、历史运行日志、会话数据库或采集录像。
测试目录中的固定回归样本属于测试输入；真实验收原件留在资料仓。
源码包使用包内模型运行，交付后的运行不需要访问 Android 参考仓。

## 离线验证

在包根使用项目解释器运行以下命令；Mock/合成源不会发起真实 BLE 操作。
pytest 显式排除唯一会打开真实 V4L2 相机的用例，仍保留真实模型加载和 CPU 回退检查。

```bash
python -m compileall -q src tests
python -m ruff check src tests
QT_QPA_PLATFORM=offscreen PYTHONPATH=src python -m pytest -q -k 'not test_real_v4l2_2k_usb_camera_mjpeg_and_keep_alive_if_present'
QT_QPA_PLATFORM=offscreen PYTHONPATH=src python -m emg_client --self-check
QT_QPA_PLATFORM=offscreen PYTHONPATH=src python -m emg_client --headless-smoke
```

以上 shell 写法用于本机 Bash。`--self-check --platform windows` 或 `macos` 在 Ubuntu
执行时只选择适配边界，不代表在对应操作系统运行过。`passed=true` 允许 warning，
必须读取 `checks`；例如模型缺失仍可能只报 warning，不能据此开始真实相机验收。

## 数据与后续覆盖

正式 ZIP 保存滤波 EMG、原始 EMG、时间侧车和对应视觉/事件数据及质量记录；
启用的原始录像留在会话同级视频目录，不进入上传 ZIP。配置 2000Hz、实际到达率和
停止 ACK 观测遵循发布清单中的 P007/P008 口径。

平台实验 8/9 的连续和离散闭环已验证。适配器 A 的原主机产品场景、Windows/macOS
真机、高速相机、GPU 和跨场景动作覆盖转入 1.1.0 真机验收。平台镜像全量恢复的
稳定续页也在 1.1.0 实现和验收。
