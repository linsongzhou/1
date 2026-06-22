# Upgraded Directional 3D JRC Algorithm

本文档说明本次在 `point_cloud_processing_engine.py` 外拆分出的精确 3D JRC 方向分析算法。算法实现位于：

- `PointCloudProcessingEngine/jrc_models.py`
- `PointCloudProcessingEngine/jrc_core.py`
- `PointCloudProcessingEngine/jrc_validation.py`

主界面文件仍可直接运行，JRC 页面、Grasselli 页面和节理力学页面通过上述模块调用新算法。

## 1. 数据层级

新版 JRC 流程区分两个层级：

- `processed_points`：主程序已有流程处理后的点云，可能经过导入、去重、PCA 校正、去平面、ROI 裁剪、顶面提取等。
- `JRCGrid`：JRC 模块从当前点云构建一次的规则高度场，包含 `z/x/y/valid_mask/dx/dy`。

JRC 主流程不再在每个方向、每条剖面或绘图函数里重复执行统计去噪、去平面和二次插值。若需要归零，仅执行有效高度均值归零。

## 2. JRC 专用网格

`build_jrc_surface_grid()` 使用物理网格间距构建规则网格：

- X、Y 方向按真实跨度分别计算 `nx/ny`，不强制正方形网格。
- 默认使用线性插值。
- 凸包外和插值失败位置保持 `valid_mask=False`，不使用最近邻填满。
- 返回真实 `dx/dy` 和覆盖率元数据。

旧 `grid_surface()` 保留给非 JRC 页面，避免影响原有功能。

## 3. 方向剖面

`extract_directional_profiles()` 在物理坐标系中定义剪切方向：

```text
s = [cos(theta), sin(theta)]
n = [-sin(theta), cos(theta)]
```

每条剖面沿 `s` 方向按真实距离采样，横向沿 `n` 方向布置。高度由双线性插值得到，不再使用像素索引四舍五入。

无效区域按连续有效段切分，剖面不会跨越空洞。界面中的“剖面条数”会传入 `requested_profile_count`，不再被忽略。

## 4. Z2 与经验 JRC

单条剖面 Z2 由真实距离计算：

```text
delta_s = diff(distance)
delta_z = diff(height)
slope = delta_z / delta_s
Z2 = sqrt(mean(slope^2))
```

重复距离点会被删除，`delta_s<=0` 的段不会参与计算。

经验模型统一注册在 `JRC_MODELS`：

- `legacy_power_model`: `JRC = 51.85 * Z2^0.6 - 10.37`
- `classic_log_z2_model`: `JRC = 32.2 + 32.47 * log10(Z2)`
- `legacy_z2_length_model`: `JRC = 32.2 + 32.47 * log10(Z2 / L)`

其中 `legacy_z2_length_model` 仅用于复现旧工程，因其将无量纲 Z2 再除以长度，量纲和来源待核实，不作为默认推荐。

每个方向输出 Z2 中位数、均值、标准差、IQR、剖面 JRC 中位数、剖面数量和警告。推荐代表值使用中位数，不再把全部方向剖面混合后简单平均。

## 5. 定向 Grasselli 算法

`triangulate_surface()` 将每个完整有效 2x2 网格单元划分为两个三角形，默认交替对角线，保存：

- 三维顶点；
- 上向法向量；
- 真实面积；
- XY 投影面积；
- 平面斜率 `slope_x/slope_y`。

对剪切方向 `theta`，方向坡度为：

```text
directional_gradient = slope_x*cos(theta) + slope_y*sin(theta)
```

约定：

- `directional_gradient > 0`：沿剪切方向上升，为迎剪面；
- `directional_gradient <= 0`：背剪面。

表观倾角：

```text
theta_star = atan(directional_gradient)
```

只统计迎剪面的正表观倾角。因此正向 `theta` 与反向 `theta+180` 可以得到不同结果。

## 6. Grasselli 面积曲线

对角度阈值 `alpha`：

```text
A_theta(alpha) =
sum(projected_area of facing facets with theta_star >= alpha)
/ total_valid_projected_area
```

分母是总有效投影面积，不是迎剪面积。

拟合模型：

```text
A_theta = A0 * ((theta_max - alpha) / theta_max)^C
```

输出：

- `A0`
- `theta_max_raw`
- `theta_max_robust`，默认 99.5% 分位，避免单个异常三角面控制结果
- `theta_max_fit`
- `C`
- `R2`
- `RMSE`
- `facing_area_ratio`
- 面积加权表观倾角
- `grasselli_index = theta_max_fit / (C + 1)`
- `grasselli_index_with_a0 = A0 * theta_max_fit / (C + 1)`

拟合失败时返回 `valid=False` 和警告，不再静默回填默认参数。

## 7. 全方向扫描

`scan_directional_jrc()` 默认计算：

```text
directions = arange(0, 180, 5)
```

每个方向保存：

- Z2 剖面统计；
- 经验 JRC；
- Grasselli 参数；
- 几何等效 JRC；
- Bootstrap 置信区间；
- 质量等级；
- 警告。

总结果 `JRCAnalysisResult` 保存完整方向数组，并给出：

- 推荐方向；
- 推荐 JRC；
- 最大/最小/中位 JRC；
- 各向异性指数；
- 局部 JRC 结果；
- 分辨率分析结果；
- 元数据和中间结果。

各向异性指数：

```text
(jrc_max - jrc_min) / (abs(jrc_max) + abs(jrc_min) + epsilon)
```

## 8. 几何等效 JRC 与校准 JRC

当前未提供本项目直剪试验校准模型时：

```text
geometry_equivalent_jrc = JRC_Z2_median
```

这只是多剖面 Z2 经验模型给出的几何等效值。Grasselli 指标用于方向性和三维形貌评价，不直接命名为 JRC。

只有导入直剪试验并建立本项目校准模型后，才允许输出 `calibrated_jrc`。当前界面和报告会保留：

- `jrc_z2_raw`
- `jrc_z2_clipped`
- `grasselli_index`
- `geometry_equivalent_jrc`
- `calibrated_jrc`

没有机械标定时会记录 `MECHANICAL_CALIBRATION_UNAVAILABLE`。

## 9. Bootstrap 不确定性

`bootstrap_directional_jrc()` 以整条剖面为重采样单位，不把空间相邻网格点当作独立样本。输出：

- 中位数；
- Bootstrap 标准差；
- 置信区间下限；
- 置信区间上限；
- 有效和失败次数。

## 10. 局部 JRC 分布

`calculate_local_jrc_map()` 在推荐方向上用滑动物理窗口计算局部 JRC。有效比例不足的窗口返回 `NaN`，不填 0。输出局部均值、中位数、标准差、IQR、5/95 分位和变异系数。

## 11. 分辨率收敛分析

`analyze_jrc_resolution()` 按多个采样间距倍率重采样并计算：

- Z2；
- JRC_Z2；
- Grasselli 指标；
- `theta_max_fit`；
- `C`；
- 相邻分辨率相对变化。

当前实现使用高斯平滑后重采样作为抗混叠近似。若相邻级别变化未达到稳定阈值，会记录 `NO_RESOLUTION_CONVERGENCE`。

## 12. 直剪反算接口

`back_calculate_jrc_from_direct_shear()` 实现 Barton-Choubey 反算：

```text
friction_angle_total = atan(peak_shear_stress / normal_stress)
denominator = log10(jcs / normal_stress)
jrc_back = (friction_angle_total - basic_friction_angle) / denominator
```

输入非法或分母接近 0 时返回无效警告，不静默截断。

## 13. 主界面集成

JRC 页面最小增量增加：

- 方向起点；
- 方向终点；
- 方向步长；
- 剖面采样间距；
- Z2 经验模型；
- 是否计算局部 JRC；
- 局部窗口尺寸；
- 是否执行分辨率分析。

`calculate_jrc_page()` 调用 `compute_accurate_3d_jrc()`，并保留 `last_jrc_metrics` 兼容字典。

Grasselli 页面优先显示定向 Grasselli 结果。旧版无方向总坡度拟合保留为 legacy 参考，不再作为默认方向分析。

节理力学页面优先读取 `last_jrc_analysis.recommended_jrc`。若结果是 `geometry_equivalent_jrc`，会提示尚未通过直剪试验标定；若质量等级为 D 或 F，不静默载入。

## 14. 导出

新版 JRC 导出在保留旧 CSV/TXT 的基础上增加：

- `*_jrc_summary.csv`
- `*_jrc_directional.csv`
- `*_jrc_profiles.csv`
- `*_grasselli_directional.csv`
- `*_local_jrc_map.csv`
- `*_resolution_analysis.csv`
- `*_jrc_warnings.txt`

导出包含网格间距、方向步长、模型 ID、有效面积比例、软件版本和计算时间等元数据。

## 15. 与严格 ISO 或标准软件的一致性风险

本模块是岩体节理 3D JRC 与 Grasselli 方向性评价的工程实现，不声称已通过任何标准参考软件一致性认证。当前限制包括：

- 几何等效 JRC 默认仍基于 Z2 经验关系，未完成本项目直剪标定。
- Grasselli 到 JRC 的通用映射未被编造；需要用户试验数据校准。
- 分辨率分析采用工程抗混叠近似，极端尖峰或强非平稳表面仍需人工复核。
- 有效区域严重缺失、剖面不足或 Grasselli 拟合差时，质量等级会降为 D/F。
- 旧 `lgG`、盒维等辅助指标保留为 legacy 信息，不参与新版推荐 JRC。

