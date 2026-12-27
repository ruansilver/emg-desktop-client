# EMG Desktop 1.2.4

客户端现在默认连接 [EMG 平台](https://oemg.ruansilver.com)。**升级后请重新登录**，本地采集与导出仍可离线使用。

[下载 Windows x64 应用](https://github.com/ruansilver/emg-desktop-client/releases/download/v1.2.4/emg-desktop-client-1.2.4-windows-x64.zip) · [下载 Mac ARM64 应用](https://github.com/ruansilver/emg-desktop-client/releases/download/v1.2.4/emg-desktop-client-1.2.4-darwin-arm64.zip) · [Mac 源码构建包](https://github.com/ruansilver/emg-desktop-client/releases/download/v1.2.4/emg-desktop-client-1.2.4-macos-arm64-build-kit.zip)

两个应用包均包含运行环境和手部模型。每个 ZIP 随附 SHA-256 校验文件。三份压缩包均来自[同一源码提交](https://github.com/ruansilver/emg-desktop-client/commit/2942e5eba74389dddcb647ed90287943405a0319)。

## 登录和注册

- 点击右上角的 **登录 / 未登录**，核对平台地址后登录。没有账号时，点击 **在浏览器中注册**，提交申请并在审批通过后回到客户端登录。若无法启动浏览器，可复制窗口中的注册网址。
- 客户端按平台地址分别保存登录凭据。启动时恢复账号与手动登录同时发生时，避免重复请求个人资料。
- 自定义设备标签含中文等字符时，客户端会用通用设备名 `emg-desktop-client` 发送网络请求，本机仍按原设备名保存凭据。

## 旧配置和实验数据

- 自动加载的 `settings.json` 仍使用旧默认地址 `http://127.0.0.1:8080/api/v1` 时，客户端会检查实验目录。如果没有云端记录，会自动切换到 `https://oemg.ruansilver.com/api/v1`。仅在本地保存的实验仍在原目录。
- 如果已有上传任务、已上传实验、云端镜像或同步记录，或无法核实数据库，客户端会保留原地址。自定义地址和通过 `--config` 指定的地址保持不变。连接多个平台时，请为每个平台设置独立的 `data_root_dir`，避免混用实验编号。

## 安装和兼容性

停止采集，保留旧应用目录、配置与实验数据，将新版本解压到独立目录。Windows x64 运行 `EMGDesktop/EMGDesktop.exe`。Apple Silicon Mac 需要 macOS 13 或更高版本，解压后打开 `EMGDesktop.app`。

继续使用 V5 协议、1.2.1 固件和配套平台，实验包格式仍为 `schema_version="1.2"`。尚未升级固件的旧腕带请继续使用 [v1.1.4](https://github.com/ruansilver/emg-desktop-client/releases/tag/v1.1.4)。

## 验证范围

- **Windows x64**　[原生构建](https://github.com/ruansilver/emg-desktop-client/actions/runs/52044344042)通过启动自检、手部模型 CPU 推理、四进程启动退出与摄像头枚举。42 项测试通过，跳过 4 项 macOS 共享内存测试。运行机未接实体摄像头。应用未签名，首次启动可能出现系统安全提示。
- **macOS ARM64**　[macOS 15 原生构建](https://github.com/ruansilver/emg-desktop-client/actions/runs/52045438371)通过签名校验、启动自检、手部模型 CPU 推理、四进程启动退出与摄像头枚举。46 项测试全部通过。运行机未接实体摄像头。应用采用 ad-hoc 签名，未经 Apple 公证，首次启动可能出现系统安全提示。
- **Linux**　1,903 项离线测试通过，另排除 1 项会打开实体摄像头的测试。启动自检及四进程模拟运行通过。

已确认正式平台的注册表单可打开。本次未提交注册申请，未使用真实账号进行登录或上传，也未在实体腕带和摄像头上复测采集。
