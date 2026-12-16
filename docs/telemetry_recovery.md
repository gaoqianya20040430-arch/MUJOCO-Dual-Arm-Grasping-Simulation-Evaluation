# 遥测拦截的修复准备：尚未重跑 seed2

> 后续更新：用户设置并重启后，进程已继承 opt-out=1；通过保护诊断及兼容修正后，seed2 在新目录补跑完成。参见 [完整恢复报告](pair_priority_recovered_replication.md)。下文保留修复前的检查记录，并不表示当前仍未完成。

## 已确认与尚未确认

自动审批此前因向未核验 Visual Studio 端点的遥测连接（载荷未知）拒绝 seed2。该拒绝仍有效，没有换入口或间接重跑仿真。原 seed2 中断目录和已完成 seed1 结果保持只读。

微软文档确认：PowerShell 使用 Application Insights 发送遥测，且 `POWERSHELL_TELEMETRY_OPTOUT=1` 必须在 PowerShell **进程启动之前**设置。当前执行环境中此变量未设置。因此它是启动链上已确认存在的潜在遥测来源；但没有捕获前次连接的进程和载荷，**不能断言前次一定来自 PowerShell**。

官方依据：<https://learn.microsoft.com/en-us/powershell/module/microsoft.powershell.core/about/about_telemetry?view=powershell-7.5>。

已检查项目入口、mink/mujoco/qpsolvers 的 Python 文件以及 PowerShell profile；未定位到显式的 Visual Studio 遥测调用，四个 profile 文件也不存在。此检查不覆盖所有 native DLL、依赖或宿主环境，不能证明全局没有外连。

## 自动修复为什么停在这里

尝试保存用户级 opt-out 时，系统返回 `Requested registry access is not allowed`；原用户变量和当前进程变量仍为空。没有修改用户设置成功。

另一项只做环境核验的受管启动检查失败，接口报告 `Managed execution requires a usable CODEX_CLI_PATH`；当前执行器也只支持 PowerShell。没有利用这些失败切换入口去执行被拒绝的仿真。未申请管理员权限、未改防火墙、未安装依赖。

## 用户本机的一次性步骤

在普通 Windows **命令提示符（CMD）** 中执行：

```bat
setx POWERSHELL_TELEMETRY_OPTOUT 1
```

也可在本机双击 `dual_arm_example/tools/disable_powershell_telemetry.cmd`。该脚本仅保存上述用户环境变量，不启动仿真、不发送网络请求、不请求管理员权限。

随后完全退出并重新打开 Codex / 承载当前任务的 ChatGPT 工作环境，使新的宿主进程继承变量。只在已经打开的 PowerShell 中设置 `$env:...` 不能取消它更早发生的启动遥测；保存用户变量也不会自动改写现有宿主进程的环境。

## 恢复后仍要先验证

下一轮先读新启动进程继承的变量，再运行 `tools/offline_guard.py --diagnose`。如果没有继承 opt-out，工具会在加载仿真代码之前拒绝继续。

新增 Python audit guard 会拒绝 Internet socket 创建、DNS/连接/发送，以及计算内部新建子进程。它只是 **Python 层控制**，不是 OS 防火墙或 native DLL 网络隔离，不能用它声称所有可能的外连都被证明不存在。此前被拒绝的连接来源若仍不能核验，或再次触发审批，仍应暂停，不能把 wrapper 当作绕过拒绝的手段。

当前只准备了保护与验证，不执行 seed2。后续补跑必须使用全新输出目录，保持候选、门控规则、阈值、seed=2 和物体池不变；汇总时也不能覆盖原中断目录或把缺失试验填零。
