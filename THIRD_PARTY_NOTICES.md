# 第三方软件与模型资产声明

适用：MatWorkbench 0.1.0科研预览版。核对日期：2026-10-16。

本项目原创代码采用Apache License 2.0，原文见[LICENSE](LICENSE)。这份许可不改变第三方软件、运行库、模拟引擎、势函数、赝势、训练数据或模型权重的许可。组件名称用于说明依赖和兼容性，不表示上游项目对本产品背书。

本文件是依赖分类与来源索引，**不是“全部分发合规已经完成”的证明**。最终发行应按实际构建的精确版本、组件、二进制和传递依赖保存完整许可证、版权声明及需要提供的对应源代码/安装信息。仅有链接、pip元数据或一份顶层许可证不能代替这些材料。

## 桌面与核心依赖

| 组件 | 主项目许可/本次核对 | 官方依据与分发注意事项 |
| --- | --- | --- |
| CPython | PSF许可及历史许可；随解释器还可能有第三方组件 | [Python许可全文](https://docs.python.org/3/license.html)；以实际解释器随附LICENSE和组件声明为准 |
| PySide6-Essentials / shiboken6 | 本次开发环境6.12.0元数据提供`LGPL-3.0-only OR GPL-2.0-only OR GPL-3.0-only`选项；本项目发行方向选择可适用的LGPLv3路径 | [Qt for Python许可说明](https://doc.qt.io/qtforpython-6/licenses.html)、[Qt官方LGPL义务说明](https://www.qt.io/development/open-source-lgpl-obligations)、[PySide LGPLv3原文](https://github.com/pyside/pyside-setup/blob/dev/LICENSES/LGPL-3.0-only.txt)；实际Qt模块和第三方代码须分别核对 |
| Qt运行库 | Qt所使用模块的LGPLv3/GPL/商业许可及各第三方组件许可 | [Qt许可概览](https://doc.qt.io/qt-6/licensing.html)；不能因Python包名含Essentials就推定随包每个库均只有同一种许可 |
| VTK | BSD三条款式项目许可；内部第三方组件另行声明 | [官方Copyright.txt](https://github.com/Kitware/VTK/blob/master/Copyright.txt)；保留原版权、条款和免责声明 |
| ASE | LGPL-2.1-or-later | [官方LICENSE](https://gitlab.com/ase/ase/-/blob/master/LICENSE)；保留LGPL文本与版权、核对修改和重新组合/替换要求，不能用本项目Apache许可覆盖ASE |
| NumPy | 主项目BSD-3-Clause；本次2.5.4 wheel声明还包括0BSD、MIT、Zlib、CC0-1.0 | [主项目LICENSE](https://github.com/numpy/numpy/blob/main/LICENSE.txt)；实际wheel内完整licenses与二进制依赖声明均需保留 |
| SciPy | 主项目BSD-3-Clause；wheel另含数值库/运行库许可 | [主项目LICENSE](https://github.com/scipy/scipy/blob/main/LICENSE.txt)；本次Windows wheel声明涉及OpenBLAS、LAPACK及GCC运行库例外等，不能压缩成单一BSD标签 |
| Matplotlib | Matplotlib项目许可，基于PSF许可风格，含历史版本和所带组件声明 | [官方LICENSE](https://github.com/matplotlib/matplotlib/blob/main/LICENSE/LICENSE)；保留完整随包许可与组件信息，不标成MIT |
| Pydantic / pydantic-core | MIT | [Pydantic LICENSE](https://github.com/pydantic/pydantic/blob/main/LICENSE)、[pydantic-core LICENSE](https://github.com/pydantic/pydantic-core/blob/main/LICENSE) |
| FastAPI | MIT | [官方LICENSE](https://github.com/fastapi/fastapi/blob/master/LICENSE)；Starlette等传递依赖有各自许可 |
| Uvicorn | BSD-3-Clause | [官方LICENSE](https://github.com/encode/uvicorn/blob/main/LICENSE.md) |
| HTTPX | BSD-3-Clause | [官方LICENSE](https://github.com/encode/httpx/blob/master/LICENSE.md)；HTTP Core、证书包等另行核对 |
| psutil | BSD-3-Clause | [官方LICENSE](https://github.com/giampaolo/psutil/blob/master/LICENSE) |
| filelock | 本次3.32.7为MIT | [当前官方LICENSE](https://github.com/tox-dev/filelock/blob/main/LICENSE)；历史版本许可不可直接套用到本次发行，反之亦然 |

开发环境实际版本与发行包可能不同。PySide6、NumPy、SciPy和VTK更新后，必须重新检查随包许可证目录与库清单。科学和GUI测试通过不会自动完成许可审核。

## PySide6/Qt的LGPL分发安排

本预览包在`resources/third_party_licenses/Qt-6.12.0/`附有LGPLv3、GPLv3及元数据列出的GPLv2原文。其来源为Qt官方`pyside/pyside-setup`的`v6.12.0`源码标签；`source_manifest.json`记录每份原文的精确URL、字节数与SHA-256。安装的官方wheel仅附商业许可指引，不能据此省略所选择开源许可的全文；构建器会核对补充文本与当前PySide6/shiboken6版本及哈希。附有这些全文不代表对应源码提供、重新组合、安装信息和Qt内部第三方组件的全部义务已经审完。

LGPLv3允许在满足其全部要求的前提下，用Qt适用库开发保持应用源码非公开的产品；**不能把它误写成“使用PySide就必须将全部应用闭源代码开源”**。本项目当前主动以Apache2.0提供自身源码，但这是主项目的许可选择，不是LGPL对所有应用的统一要求。

当前发行方向保留动态库和完整目录结构，避免把Qt永久封装为不可替换的静态内容。接收者应能取得该发行实际使用库的对应源代码及必要安装信息，并能修改/替换适用的LGPL库、运行重新组合的程序；应用条款不得禁止为调试这些库修改所需的逆向工程。应一并提供适用GPL/LGPL文本、醒目的库使用声明、版权与修改记录。是否需要额外对象文件或其他材料应按实际链接/打包方式核对。

便携目录和源码包有助于满足重新组合条件，**不等于已经自动满足全部LGPL要求**。每次正式对外发行前，发布负责人应验证实际库替换路径、对应源码取得方式、完整许可文件、打包/安装限制以及全部Qt模块；仅提供上游主页链接不足以代替版本对应的源代码安排。选择Qt商业许可属于另一条需要单独取得授权的路径。

## WSL计算环境与引擎

| 组件 | 许可与范围 | 官方依据 |
| --- | --- | --- |
| AiiDA core | MIT | [官方LICENSE](https://github.com/aiidateam/aiida-core/blob/main/LICENSE.txt) |
| aiida-quantumespresso | MIT；安装依赖不表示已经复用或验收上游全部WorkChain | [官方LICENSE](https://github.com/aiidateam/aiida-quantumespresso/blob/main/LICENSE.txt) |
| Quantum ESPRESSO | GPL-2.0-or-later，具体组件另核对 | [官方README许可说明](https://github.com/QEF/q-e#license)、[License原文](https://github.com/QEF/q-e/blob/develop/License) |
| LAMMPS | 通常发行版为GPLv2；以选用版本LICENSE和源文件为准 | [官方许可说明](https://docs.lammps.org/Intro_opensource.html)、[LICENSE](https://github.com/lammps/lammps/blob/develop/LICENSE)；不默认把特殊申请的LGPL版本当作本版依赖 |
| Ubuntu、MPI、数学库、系统运行库 | 各包各自许可 | 安装器通过发行源获取，不因为由本平台启动安装就变为Apache许可；如果另制离线镜像或重新分发引擎二进制，应保存包清单、版权与对应源码安排 |

本项目通过独立AiiDA进程运行引擎，没有把QE/LAMMPS源代码改成主项目Apache代码。这种部署结构不会免除引擎自身的分发义务，也不能作为适用于任意未来链接方式的许可结论。

## 可选开发组件

- pymatgen为可选材料工具依赖，采用MIT，见[官方LICENSE](https://github.com/materialsproject/pymatgen/blob/master/LICENSE)。当前未安装/未调用它的功能不能写成产品能力。
- PyInstaller为构建工具，采用带特定例外的GPL许可；例外允许按自己的许可分发由它生成的应用，但应用包含的其他库仍各自受约束，见[官方许可说明](https://pyinstaller.org/en/stable/license.html)。
- pytest、hatchling、安装器编译工具及其运行时应按实际发行是否包含分别清点；不要把开发环境所有包都误认成最终运行依赖，也不要漏掉实际被收集的二进制组件。

## 可选外部Ollama服务

Ollama为使用者单独安装的外部服务，主项目采用MIT，见[官方LICENSE](https://github.com/ollama/ollama/blob/main/LICENSE)。本平台只通过本机HTTP接口调用，并未随发行包捆绑Ollama程序或任何大模型权重。各模型、量化权重、模型派生版本和训练数据继续遵循各自许可，不能从Ollama的MIT许可推导它们全部可自由分发。

用户自行选择模型时应登记模型身份、版本/digest、来源、许可与用途限制。连接本机服务或通过结构化JSON校验不代表模型权重的科研适用性、隐私配置或许可审核已经通过。

## 势、赝势、模型与数据

当前源代码发行**不捆绑许可证尚未核实的势、赝势、模型权重或训练数据**。用户选择文件后，资产仓库记录内容SHA-256、原文件名、来源/许可备注及可检查的格式属性；登记成功或元素覆盖不代表该资产适用当前材料和科学目标，也不代表已经取得再分发权。

第三方代码开源不能自动推导其模型权重、预训练数据或赝势库使用相同许可。后续加入MACE、CHGNet、NEP、DeePMD等时，须逐项登记代码许可、精确权重版本/哈希、权重许可、训练数据来源、用途限制及引擎兼容性。没有这份记录的资产不进入公开发行包。

项目ZIP可能包含用户任务引用的本地势/赝势资产。向他人发送项目包前，应核对其许可和数据共享范围；本版不会把用户输入的“未核实”备注转换成许可已经通过的结论。

## 每个正式发行包需要保留的材料

1. 本项目LICENSE、NOTICE、该版本源码及本文件。
2. 精确依赖/二进制清单、版本、内容哈希和构建记录；不能只用宽范围`pyproject.toml`代替发行清单。
3. 实际wheel与Qt/VTK/科学库内部全部适用许可证、版权及NOTICE文件；包括捆绑数学库、编译器运行库和证书包等传递组件。
4. LGPL/GPL等要求的版本对应源码和必要安装/重新组合信息，及库替换的验证记录；修改过的第三方库还需要保留修改记录。
5. 独立的模型/势/赝势/数据许可台账；离线计算环境镜像有单独包清单。

预览版尚未将这份清单宣称为已完成的正式发布认证。发现许可证目录、对应源码取得方式或可替换库安排缺失时，应补齐发行材料后再扩大分发范围。
