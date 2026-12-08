# Codex与本机API

MatWorkbench提供可由Codex或本机脚本调用的接口。桌面、命令行和自动化使用同一后台、项目目录、校验规则与任务队列。无需启动第二套服务，也无需让Codex手动复制认证令牌。

## 调用入口与认证

在便携包的解压目录中运行：

```powershell
.\desktop\MatWorkbench.exe --data-dir ".\user-data" --api GET /system/capabilities --api-output ".\capabilities.json"
```

安装程序是无控制台桌面程序。脚本应使用`Start-Process -PassThru -WindowStyle Hidden`取得当前CLI进程，再调用`$process.WaitForExit(150000)`只等待这个进程，随后读取`--api-output`指定的UTF-8 JSON文件。不要使用`Start-Process -Wait`：它可能继续等待CLI启动的常驻后台进程树，即使API响应已经完成。该模式不打开工作台窗口，CLI退出后后台继续正常驻留。

- `--api METHOD PATH`：调用本机相对路径，支持GET、POST、PATCH、PUT、DELETE；实际可用方法以OpenAPI为准。
- `--api-body request.json`：提交UTF-8 JSON对象，接受Windows PowerShell产生的UTF-8 BOM；不把请求内容塞进命令行。
- `--api-output response.json`：响应文件，安装版必须指定；响应先写入临时文件再原子替换。
- `--api-no-start`：仅连接已经运行的后台。省略时可以自动启动当前数据目录的后台。
- `--api-timeout 120`：单次请求超时，允许5—600秒；不是科学任务运行时限。
- `--data-dir`：使用与桌面相同的数据目录。省略时沿用既有环境变量／Windows安装配置的默认目录。

源码环境可使用`python -m matwork`替代可执行文件；未指定输出文件时，源码入口可向标准输出写JSON。

后台只监听`127.0.0.1`，端口动态分配。桥接入口复用现有`BackendClient`，自动读取该数据目录中的`endpoint.json`与`api.token`，验证后台的数据目录身份和版本。令牌不作为命令行参数，不出现在响应、OpenAPI或诊断示例中。完整远程URL、网络路径和路径跳转不会被桥接入口接受。数据目录指向旧版活动后台时返回版本不匹配，不另外启动竞争后台。

AI厂商API与这里的本机计算API是两套连接；调用计算API不需要读取DeepSeek等AI密钥。此功能没有新增远程监听、外网开放或AI自动提交权限。

## JSON响应及退出码

成功响应：

```json
{
  "bridge_contract_version": "1.0",
  "application_version": "0.3.3",
  "method": "GET",
  "path": "/system/capabilities",
  "ok": true,
  "result": {}
}
```

失败响应的`ok`为`false`，`error.type`和`error.message`说明原因。提交错误还保留请求中的`submission_id`／`study_id`及重试提示。退出码0表示HTTP操作返回成功；2表示请求或后台错误；3表示响应文件无法保存。请求文件和响应文件不能相同，也不能用响应覆盖应用的目录数据库、认证文件、外观配置、草稿等已知状态文件。

**退出码0不等于计算成功。**例如缺少赝势的提交会返回正常API响应，但任务状态为`BLOCKED`，计算不会启动。

## 先发现能力，再读取参数模式

|目的|方法与路径|说明|
|---|---|---|
|发现接口|`GET /system/capabilities`|契约版本、调用流程、状态与幂等规则|
|完整参数模式|`GET /openapi.json`|已认证的机器可读OpenAPI，包含现有模型和字段约束|
|引擎与资源状态|`GET /system/health`|查看真实运行环境是否就绪|
|项目列表／创建|`GET /projects`、`POST /projects`|创建体为`{"name":"项目名"}`|
|几何建模预览|`POST /structures/build`|使用有限`StructurePlan`，返回未保存、未优化结构|
|保存结构|`POST /projects/{project_id}/structures`|请求体为构建返回的完整`structure`对象|
|结构列表／详情|`GET /projects/{project_id}/structures`、`GET /structures/{structure_id}`|沿用不可变版本与父结构关联|
|资产查询／登记|`GET /assets`、`POST /assets`|赝势和势函数仍须进行内容、元素与许可核对|
|输入校验与预览|`POST /workflows/preview`|返回真实输入文本、`checks`和资产记录；不提交任务|
|提交计算|`POST /workflows/submit`|完整`WorkflowRequest`，必须显式提供`submission_id`|
|任务状态、日志和结果|`GET /runs/{run_id}`|读取`state`、`log`／`stdout_tail`、`result`、`scientific_status`|
|增量事件|`GET /runs/{run_id}/events?after=0`|下次把`after`设为上次收到的最大事件ID|
|取消|`POST /runs/{run_id}/cancel`|取消请求与最终状态分别核验|
|完整输入包导出|`POST /workflows/export-inputs`|写入指定空目录，含资产、哈希和清单|
|收敛扫描|`POST /studies`、`GET /studies/{study_id}`|沿用已有扫描模型；创建须显式保存`study_id`|

已有接口未改名。除最小`GET /health`外，科学数据、发现接口和OpenAPI均要求本机认证。`/system/capabilities`的引擎名单表示支持范围，是否已安装及可运行以`/system/health`为准。

## 可复制的PowerShell调用函数

从便携包根目录打开PowerShell。下例使用当前解压目录。函数只完成显式调用，不自动提交其他任务。

```powershell
$MatworkExecutable = (Resolve-Path '.\desktop\MatWorkbench.exe').Path
$MatworkDataDirectory = (Resolve-Path '.\user-data').Path
$MatworkApiDirectory = (Join-Path (Get-Location) 'api')
New-Item -ItemType Directory -Path $MatworkApiDirectory -Force | Out-Null

function Invoke-MatworkApi {
    param([string]$Method, [string]$ApiPath, $Body = $null, [string]$Tag = 'response')
    $invocationId = [guid]::NewGuid().ToString('N')
    $responsePath = Join-Path $MatworkApiDirectory ($Tag + '-' + $invocationId + '.json')
    $arguments = @('--data-dir', ('"{0}"' -f $MatworkDataDirectory),
        '--api', $Method, ('"{0}"' -f $ApiPath),
        '--api-output', ('"{0}"' -f $responsePath))
    if ($null -ne $Body) {
        $requestPath = Join-Path $MatworkApiDirectory ($Tag + '-request.json')
        $Body | ConvertTo-Json -Depth 40 | Set-Content -LiteralPath $requestPath -Encoding UTF8
        $arguments += @('--api-body', ('"{0}"' -f $requestPath))
    }
    $process = Start-Process -FilePath $MatworkExecutable -ArgumentList $arguments `
        -WindowStyle Hidden -PassThru
    try {
        if (-not $process.WaitForExit(150000)) {
            throw 'CLI等待超时：后台保持运行；请先核对响应文件与任务编号，不要自动重新提交。'
        }
        $exitCode = $process.ExitCode
    }
    finally {
        $process.Dispose()
    }
    if (-not (Test-Path -LiteralPath $responsePath)) {
        throw "API未产生响应文件，退出码：$exitCode"
    }
    $response = Get-Content -LiteralPath $responsePath -Raw -Encoding UTF8 | ConvertFrom-Json
    if ($exitCode -ne 0 -or -not $response.ok) {
        throw ($response.error | ConvertTo-Json -Depth 10 -Compress)
    }
    return $response.result
}

$capabilities = Invoke-MatworkApi GET /system/capabilities -Tag capabilities
$schema = Invoke-MatworkApi GET /openapi.json -Tag openapi
$health = Invoke-MatworkApi GET /system/health -Tag health
```

响应文件可能包含用户授权处理的项目、结构和计算结果，应保存在受控工作目录；不把整个响应目录当作公开诊断包上传。

每次调用使用独立响应文件，避免读取上次遗留结果。等待超时只结束当前脚本等待，不强杀常驻后台，也不自动重新提交。后台由工作台管理；日常API调用结束无需关闭它。

## 从建模到计算的明确步骤

以下Si示例用于说明协议。5.43Å是示例初始晶格常数，截断能、k点和资源设置也只是演示值；不能代替目标体系、赝势与性质的收敛验证。

### 1. 创建项目，构建并保存未优化结构

```powershell
$project = Invoke-MatworkApi POST /projects @{ name = 'Codex调用示例' } -Tag project
$buildRequest = @{
    plan = @{
        source = 'recipe'
        recipe = @{ kind = 'bulk'; material = 'Si'; crystal = 'diamond';
            a_angstrom = 5.43; repeat = @(1, 1, 1); cubic = $true }
        operations = @()
    }
}
$previewStructure = Invoke-MatworkApi POST /structures/build $buildRequest -Tag structure-preview
$structure = Invoke-MatworkApi POST "/projects/$($project.id)/structures" `
    $previewStructure.structure -Tag structure-saved
```

`/structures/build`支持现有`StructurePlan`的切面、超胞、替位、删除、应变、平移、真空与固定操作，参数以OpenAPI模式为准。编辑已有结构时，使用`source="current"`并同时提供`current_structure_id`；服务端从现有目录读取结构，不接受客户端伪造当前结构来源。新建结构不能同时传当前结构ID。此步骤不调用AI，不执行任意代码，不写入项目，也不做能量优化；随后显式保存才进入项目。

### 2. 确认真实资产，保存请求并校验

先通过`GET /assets`检查已有赝势。选择与元素、泛函和任务相符的真实UPF文件；下例路径必须替换，不能把格式测试文件用于真实计算。

```powershell
$assets = Invoke-MatworkApi GET /assets -Tag assets
$submissionId = [guid]::NewGuid().ToString()
$workflow = @{
    submission_id = $submissionId
    project_id = $project.id
    structure_id = $structure.id
    engine = 'qe'
    qe = @{
        calculation = 'scf'
        ecutwfc_ry = 40.0
        ecutrho_ry = 320.0
        kpoints = @(4, 4, 4)
        pseudopotentials = @{ Si = 'D:\请替换为真实资产目录\Si.UPF' }
    }
    resources = @{ mpi_ranks = 4; omp_threads = 1; estimated_memory_gb = 8.0;
        max_attempt_seconds = 14400 }
}
$inputPreview = Invoke-MatworkApi POST /workflows/preview $workflow -Tag workflow-preview
$inputPreview.checks | Format-Table level, code, message
$inputErrors = @($inputPreview.checks | Where-Object { $_.level -eq 'error' })
if ($inputErrors.Count -gt 0) { throw '输入校验未通过，未提交计算。' }
```

查看输入文本与警告后，在用户已授权这项仿真且条件明确时提交。若目标、资产或资源约束不明确，由Codex先澄清具体问题，不把未知量补成已确认事实。

### 3. 显式提交，轮询，检查科学结果

```powershell
$run = Invoke-MatworkApi POST /workflows/submit $workflow -Tag submitted
$runId = $run.id
$run | Select-Object id, state, message, scientific_status

# 每次查询保存新状态；可由Codex间隔约5秒重复调用。
$status = Invoke-MatworkApi GET "/runs/$runId" -Tag status
$events = Invoke-MatworkApi GET "/runs/$runId/events?after=0" -Tag events
$status.log
$status.result

# 用户要求取消时：
# $cancelled = Invoke-MatworkApi POST "/runs/$runId/cancel" -Tag cancelled
```

`SUCCEEDED`、`FAILED`、`CANCELLED`、`IMPORTED`和`BLOCKED`为当前任务终态。`UNKNOWN`需要核对实际后台状态，不能据此另发一个新任务。`CANCELLING`只是正在取消，应继续确认最终状态。

`SUCCEEDED`不自动代表科研有效。继续核对`scientific_status`、`result.warnings`、SCF／离子收敛，以及任务特有的物理检查。没有原始结果时不补造曲线和指标。

LAMMPS使用同一工作流接口，`engine="lammps"`并按OpenAPI填写`md`中的势函数文件、系综、温度、时间步长和步数；不另建执行通道。收敛扫描沿用现有`StudyRequest`，也不会绕过任务准入和资产检查。

## 重试与幂等

1. 在首次提交前，把完整请求和`submission_id`保存为文件。
2. 网络超时或调用中断后，先查询`GET /runs`或项目任务列表，按`submission_id`核对。
3. 确需重试时，复用**同一编号和完全相同的请求内容**；后台返回同一任务，不重复提交。
4. 同一编号搭配不同参数会被拒绝。主动修改参数是新计算，应生成新编号，并明确新增任务范围。
5. 项目创建和结构构建没有计算提交那样的编号幂等语义；不要在响应含糊时盲目反复创建项目。先查项目列表，结构保存则沿用已生成的结构ID。

桥接入口不自动轮询直到结束，不自动重试含糊提交，不替用户选择科学参数。它提供明确的动作与结果，供Codex在用户授权的任务范围内编排。

## 给Codex的操作约定

可在项目自己的说明中引用本文件，无需安装全局skill。建议按以下约定协作：

> 使用MatWorkbench本机API完成已授权仿真。先读`/system/capabilities`与`/openapi.json`，再检查环境。使用相同数据目录，避免直接修改数据库或读取AI密钥。保存原始需求、结构计划、输入JSON与提交编号；先预览并处理错误，再显式提交。轮询已有任务、保留日志和来源，按最终运行状态与科学状态分别报告。不要把协议测试、缺失结果或输入检查通过当作真实科学计算成功。

## 验证范围

新增接口和桥接入口通过隔离目录中的真实loopback HTTP测试，覆盖认证、OpenAPI、项目／结构、输入预览、提交幂等、日志／结果读取、取消、非法输入和输出保护。测试执行器是明确标识的协议模拟，不运行QE或LAMMPS，不接触用户活动项目。安装版实际调用与真实引擎仿真属于不同验证层次，具体完成情况以本版交付报告为准。
