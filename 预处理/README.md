# RM65 空载六维预处理

本次已完成空载夹爪的力与力矩辨识、六维重力/零偏补偿、TCP 移点及离线数据导出。没有安装销钉，d=0。按用户授权的安装面原点假设，传感器 z=8 mm、固定 TCP z=150.5 mm、力臂 142.5 mm；当前安装/工具轴按同向处理。

1. [装配与坐标](01_装配与坐标系.md)：原生法兰、两块转接件、夹爪固定点和采用的尺寸。
2. [六维重力与零偏辨识](02_重力补偿辨识.md)：真实历史数据、拟合方法和重现命令。
3. [TCP 六维力转换](03_TCP与六维力转换.md)：处理顺序、符号、输出参考点与数组。
4. [时间对齐](04_时间对齐.md)：新遥操作数据的时序处理；旧静态标定时间不能当作动态对齐证据。
5. [HEX 参考点调查](05_HEX力矩参考点调查.md)：联网文档与用户授权的假设。

从 `07_train` 目录运行（不连接硬件）：

```powershell
..\.venv\Scripts\python.exe -m rm65_collect preprocess-empty-gripper --csv ../05_admittance/calib/data/calib_tool.csv --refit
```

活动参数为 `configs/payload_empty_gripper.json`，由 `configs/collection.json` 加载。`results/assembly_status.json` 只记录装配与状态。旧 CSV、`legacy_refit.json`、`legacy_unique_seq_refit.json` 与原有素材均保留，不是本次运行参数入口。

结果包括 `results/empty_gripper_preprocessing_check.json`、`results/empty_gripper_compensated.csv`、`results/empty_gripper_compensated.npz`。3925 个唯一采样均保存原始六维力、传感器原点补偿值和 TCP 移点值。

软件完成状态与实机验收独立：配置中的 `preprocessing_ready=true`，而 `frames.verified`、`calibration.verified` 保持 false。默认只读采集可以使用完整补偿链，显式运动仍须完成已有的工具、通信和实机检查。本次没有连接机器人执行运动，也未宣称新增实测标定。

原始资料仍在 `素材`：原 TCP/重力补偿 PDF、旧处理笔记与两张 CAD 图。后续若加销，需另建负载配置并更新实际 TCP；不属于本次空载处理。
