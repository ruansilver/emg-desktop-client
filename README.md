<div align="center">

# EMG Desktop

**肌电与手部运动数据采集工作台**

连接腕带、观察波形、记录动作，完成一次实验的数据采集与整理。

[下载应用](https://github.com/ruansilver/emg-desktop-client/releases/latest) · [快速开始](#快速开始) · [功能一览](#功能一览) · [问题反馈](https://github.com/ruansilver/emg-desktop-client/issues)

</div>

---

## 下载

当前版本 **v1.1.2**。应用包已包含运行环境和手部模型，解压后即可启动，无需单独安装 Python。

| 平台 | 应用包 | 启动方式 |
| --- | --- | --- |
| **Windows · x64** | [下载 Windows ZIP](https://github.com/ruansilver/emg-desktop-client/releases/download/v1.1.2/emg-desktop-client-1.1.2-windows-x64.zip) | 解压完整目录，运行 `EMGDesktop/EMGDesktop.exe` |
| **macOS · Apple Silicon** | [下载 Mac ARM64 ZIP](https://github.com/ruansilver/emg-desktop-client/releases/download/v1.1.2/emg-desktop-client-1.1.2-darwin-arm64.zip) | 解压后打开 `EMGDesktop.app` |

Mac 面向 M4 等 Apple Silicon 设备，需要 macOS 13 或更高版本。Linux 当前使用源码运行。

应用包的 SHA-256 校验文件与版本说明随每次发布提供。[查看全部发布文件](https://github.com/ruansilver/emg-desktop-client/releases/latest)

## 功能一览

| 功能 | 使用体验 |
| --- | --- |
| **实时肌电** | 开始采集前即可预览 16 通道波形，支持通道对比与独立放大窗口 |
| **信号处理** | 配置带通、陷波、全波整流和 RMS，保留原始采集数据 |
| **手部追踪** | 摄像头实时预览、21 点手部关键点及可选原始视频记录 |
| **采集模式** | 连续记录，或按动作标签与试次列表进行离散手势采集 |
| **实验管理** | 搜索实验、编辑名称与备注、查看摘要并导出数据包 |
| **平台协作** | 登录配套平台，批量上传实验并跟踪上传进度 |

## 快速开始

首次启动默认使用 **Mock 模拟设备** 和 **模拟摄像头**，工作台会自动显示模拟波形。可以先选择连续模式，体验采集、停止和实验管理流程。

连接真实设备时，准备兼容的 BLE 腕带和摄像头，并允许应用访问蓝牙与相机。

1. 在 **EMG 设备** 中将数据源切换为 **蓝牙腕带**，点击 **扫描设备**。
2. 选择腕带并点击 **连接**，等待工作台显示实时波形。
3. 在 **摄像头与 MediaPipe** 中选择实体摄像头，确认 **预览就绪**。
4. 选择采集模式。使用离散模式时，先配置动作标签并点击 **生成列表**。
5. 点击 **开始采集**，结束后点击 **停止采集**，等待保存完成。
6. 打开 **实验数据**，查看、整理或导出本次实验。

平台上传需要配置配套服务并登录账号。本地采集与导出可独立使用。

### 多摄像头选择

接入多个摄像头后，在 **摄像头与 MediaPipe** 中点击 **刷新**。下拉框会列出系统已识别的摄像头，并在名称后显示设备路径（Linux）或设备编号（Windows/macOS），便于区分同型号设备。

待机时选择任意摄像头，预览会自动切换；也可随时在待机状态切回 **模拟摄像头**。采集中需先停止采集再切换。一次采集使用一个摄像头。

刷新列表会按设备路径（Linux）或设备身份（Windows/macOS）保留选择。未找到的当前设备显示 **未发现**，可选择其他设备或模拟摄像头；拔插导致设备路径变化时，请刷新并重新选择。Windows/macOS 在打开前会重新核对设备身份；所选设备已断开时提示重新选择，不会自动改用另一台。

## 版本状态

Windows 与 Mac 应用包已通过启动自检、进程通信和模型推理检查。Mac 构建在 ARM64 云端环境验证，M4 真机的蓝牙与相机采集仍待验收。

Windows 应用尚未签名，Mac 采用 ad-hoc 签名且尚未完成 Apple 公证，首次打开时可能出现系统安全提示。每个版本的验证范围随发布记录提供。[查看 v1.1.2 说明](https://github.com/ruansilver/emg-desktop-client/releases/tag/v1.1.2)

## 问题反馈

反馈时请附上应用版本、操作系统、设备型号、复现步骤和必要截图，便于定位问题。[提交 Issue](https://github.com/ruansilver/emg-desktop-client/issues/new)
