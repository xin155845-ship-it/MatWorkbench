# MatWorkbench

Windows半导体材料计算工作台，支持手动和辅助建模、Quantum ESPRESSO密度泛函计算、LAMMPS分子动力学、参数收敛扫描、科研绘图和本机Codex API。

本公开源码取自通用桌面版0.6.1。个人项目、凭据、专利实施例及未发表研究数据保存在各自的私有工作区。

## 使用Windows整合包

完整的Windows x64整合包应同时包含桌面程序、计算运行镜像、镜像校验文件和启动器。将其完整解压到有足够空间的可写目录，双击 `start.cmd`。首次启动导入专属WSL 2环境，创建本地计算账户的AiiDA配置，并检查QE与LAMMPS。Windows启用WSL时可能需要管理员确认和一次系统重启。用户无需安装Python、编译QE或填写LAMMPS路径。

数据和虚拟磁盘分别保存在所选目录下的 `user-data` 和 `linux-disk`。首次启动后保留该目录。GitHub的“Download ZIP”提供开发源码；整合包以包含上述四部分并通过实算验收的二进制发布附件为准。

## 发布状态

本仓库提供通用源码。Windows离线包以Releases中明确列出的附件为准。

## 开发与许可

从Git检出的源码包含数据清单。构建二进制前，用开发环境运行 `python scripts/materialize_library.py` 取得并逐项校验公开数据库文件。离线整合包已包含这些文件。

Python 3.12。入口为 `python -m matwork`，桌面依赖见 `pyproject.toml`，Windows打包配置位于 `scripts/MatWorkbench.spec`。本机HTTP API与桌面共用计算队列和项目数据。

原创程序采用Apache-2.0。QE、LAMMPS、Qt、Ubuntu组件和赝势保留各自的许可证及署名，见LICENSE、NOTICE和THIRD_PARTY_NOTICES.md。
