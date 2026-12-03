# HEX 力矩参考点联网调查与当前采用值

核查日期：2026-12-01，Asia/Shanghai。本次查找原始 HEX 六维 UDP 输出中的力矩相对哪个物理点定义，重点区分传感器原点、工具 TCP、整机质心与安装面。

在本次检索并检查的资料中，未找到足以直接确认当前设备原始 UDP 力矩参考点的明确说明。这是有限资料的调查结果，不表示其他版本手册或厂家支持资料一定不存在。

| 资料 | 检查结果 |
| --- | --- |
| [OnRobot UR 用户手册 v1.2.1，厂家手册镜像](https://manualzz.com/doc/61729193/onrobot-3fg15--hex-e-qc--rg2--rg2-ft--rg6--sg-user-manual) | 检查 HEX 设置、六维反馈及 TCP/COG 部分；有基座/工具反馈与几何坐标，不能直接确认当前原始 UDP 力矩参考点。 |
| [OnRobot HEX-E Sensor 2.0 Datasheet v1.0](https://cfzcobots.com/wp-content/uploads/2017/03/hex_e_sensor_2-0_datasheet_june_2018-1.pdf) | 有轴向图和接口说明；该版本与 HEX-E QC 不同，不能据此确认当前设备的原点。 |
| OnRobot 官网旧 DOOSAN 手册下载链接 | 本次访问跳转到官网主页，未用其跳转结果作为原点依据。 |

根据用户明确指示，本次采用 HEX 底部安装面中心作为 S 原点；相对机器人原生法兰位置为 `[0,0,8] mm`，当前固定 TCP 为 `[0,0,150.5] mm`，力臂为 `[0,0,142.5] mm`，均按同轴同向模型，d=0。

配置以 `sensor_origin_basis`、`sensor_origin_assumption_authorized=true` 记录这一选择，`sensor_origin_manufacturer_verified=false` 保留来源状态。该假设不会再阻止空载软件处理链完成。详细来源索引保存在 `results/hex_reference_research.json`。

重力辨识中的质心是相对原始力矩输出参考点的回归参数。把该点放到安装面属于本次几何假设；低无接触残差不能单独证明假设成立。若以后获得不同的厂家原点定义，可修正 T_FS，并使用同一原始六维数据重算 TCP 移点。
