# EMG Desktop 1.2.3 原生打包

Windows 交付采用目录包，入口为 `EMGDesktop\EMGDesktop.exe`。macOS 交付面向 M4 等 Apple Silicon 设备，目标架构为 `arm64`，入口为 `EMGDesktop.app`。包内携带 Python、运行依赖、配置示例和手部模型。

Windows x64 与 macOS ARM64 使用 GitHub Actions 原生 runner 构建，并执行包内自检、四进程 smoke 和摄像头枚举检查。结果与实际运行环境以每个制品附带的 `validation.json` 为准；云端 runner 无实体摄像头，实际多设备切换仍需目标硬件验收。

## 构建输入

使用项目源码 checkout，或含 `SOURCE_COMMIT` 的源码构建包。源码包应包含 `packaging`、`src`、`pyproject.toml`、`config/example.json` 和 `assets/hand_landmarker.task`。模型应为 7,819,105 字节，SHA-256 为 `fbc2a30080c3c557093b5ddfc334698132eb341044ccee322ccf8bcf3607cde1`。

构建脚本在源码目录内创建 `.build-venv`、`build` 和 `dist/native`。`packaging/constraints-runtime.txt` 固定本轮运行依赖，`packaging/requirements-native.txt` 固定 PyInstaller。构建日志和安装后的完整依赖版本应随验证记录保留。

## Windows x64

在 Windows 上使用 Python 3.12 x64。进入源码目录后在 PowerShell 执行下方命令，`-Python` 可指定独立解释器的完整路径。

Windows 打包约束采用 Qt 6.8.3，满足项目声明的最低版本。本轮用独立 CPython 构建，避免 Anaconda 的 ICU 搜索路径与 Qt 冲突。macOS 仍固定 Qt 6.11.0。

```powershell
.\packaging\build_windows.ps1 -Python python
```

构建输出为 `dist\native\EMGDesktop` 及其 ZIP、SHA-256 清单。解压后运行目录中的 `EMGDesktop.exe`，同时保留 `_internal` 等随包文件。模型和动态库均由该目录加载。

在目标 Windows 上完成启动自检、四进程 smoke、Mock 采集和录像回填验证，再记录真实 BLE、相机与系统凭据的验收结果。自检允许返回警告，应核对模型、凭据、加速器的具体状态。Windows 窗口程序的日志写入应用本地数据目录下的 `logs`，启动脚本输出的构建记录保存在 `build`。

## Apple Silicon / M4

GitHub Actions 的 `Build macOS ARM64` 默认使用 `macos-latest`。若任务因运行机容量不足而在排队阶段超时，可在手动运行时勾选 `use_macos_15`，或给 `gh workflow run build-macos-arm64.yml` 添加 `-f use_macos_15=true`。两种环境都要求原生 ARM64，并执行相同的签名、模型和启动检查。

使用原生 `arm64` Python 3.12，以及系统提供的 `codesign`、`lipo`、`ditto`。本轮 PySide6 和 OpenCV wheel 要求 macOS 13 或更高版本。若构建工具缺失，先安装 Apple Command Line Tools。Python 可使用 python.org 的 macOS universal2 安装包，再确认运行架构为 `arm64`。[Python macOS 下载](https://www.python.org/downloads/macos/) · [Apple Command Line Tools](https://developer.apple.com/documentation/xcode/installing-the-command-line-tools/)

在 Mac 终端中进入源码目录执行下方命令。脚本兼容从 Git checkout 和含 `SOURCE_COMMIT` 的构建包启动，并在开始时检查系统、Python 和模型路径。

```bash
./packaging/build_macos.command
```

指定 Python 路径时使用命令级变量。

```bash
EMG_BUILD_PYTHON="/absolute/path/python3.12" ./packaging/build_macos.command
```

若已有本机钥匙串内的代码签名身份，可通过 `EMG_CODESIGN_IDENTITY` 传入。缺省由 PyInstaller 进行 ad-hoc 签名。脚本会验证 app 的 arm64 架构、签名、包内模型哈希、启动自检及离屏四进程 smoke。结果写入 `build/logs/macos-arm64-<UTC时间>/validation.json`，其中关联 ZIP 哈希。任一步失败时，已有输出仍按待验证候选处理。[PyInstaller macOS 签名说明](https://pyinstaller.org/en/stable/feature-notes.html#macos-binary-code-signing)

成功输出包括以下文件。

- `dist/native/EMGDesktop.app`
- `dist/native/emg-desktop-client-1.2.3-darwin-arm64.zip`
- 对应的 `.zip.sha256` 和 `build-info.json`
- `build/logs/macos-arm64-<UTC时间>` 中的构建、签名、自检、smoke 与验证记录

构建器生成的 `build-info.json` 记录构建阶段事实，脚本的 `validation.json` 记录随后实际执行的验证结果。首次访问相机和蓝牙时，由 macOS 权限提示确认。真实采集、长稳录像和 Keychain 持久凭据需在目标机继续验收。Apple notarization 和跨设备分发的 Gatekeeper 验证按实际签名身份另行执行并记录。[Apple macOS 软件公证](https://developer.apple.com/documentation/security/notarizing-macos-software-before-distribution)

## Apple Silicon 依赖核验

2026-12-04 已查询 PyPI 官方元数据，固定版本具有 Python 3.12 可用的 macOS arm64 或 universal2 wheel。下表记录 wheel 标签范围，安装和应用运行仍需在目标 Mac 验证。

| 依赖 | 版本 | 已确认的 wheel |
|---|---|---|
| PySide6 / Essentials / Addons / shiboken6 | 6.11.0 | `cp310-abi3-macosx_13_0_universal2` |
| OpenCV contrib | 4.13.0.90 | `cp37-abi3-macosx_13_0_arm64` |
| MediaPipe | 0.10.32 | `py3-none-macosx_11_0_arm64` |
| NumPy | 2.2.6 | `cp312-cp312-macosx_11_0_arm64`、`macosx_14_0_arm64` |
| SciPy | 1.13.1 | `cp312-cp312-macosx_12_0_arm64` |
| PyInstaller | 6.22.3 | `py3-none-macosx_10_13_universal2` |

bleak 0.22.3 在 macOS 选择 PyObjC 10.3 系列的 CoreBluetooth 和 libdispatch 依赖。M4 构建选择单架构 arm64，PyInstaller 会核对被收集扩展模块的架构。[PyPI PySide6](https://pypi.org/pypi/PySide6/6.11.0/json) · [PyPI OpenCV](https://pypi.org/pypi/opencv-contrib-python/4.13.0.90/json) · [PyPI MediaPipe](https://pypi.org/pypi/mediapipe/0.10.32/json) · [PyPI NumPy](https://pypi.org/pypi/numpy/2.2.6/json) · [PyPI SciPy](https://pypi.org/pypi/scipy/1.13.1/json) · [PyPI PyInstaller](https://pypi.org/pypi/PyInstaller/6.22.3/json) · [PyPI bleak](https://pypi.org/pypi/bleak/0.22.3/json)
