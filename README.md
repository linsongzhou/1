# GeoFusion3D V2.0

**InSAR—高密度电法—钻孔多源协同三维地质建模软件**

GeoFusion3D V2.0 在 V1.0 快速融合模式基础上，新增“协同约束反演模式”。软件面向矿山边坡、滑坡、采空区、地面塌陷区等工程地质场景，综合 InSAR 地表形变先验、高密度电法原始观测和钻孔地层硬约束，生成三维电阻率模型、地质异常潜变量、冲突指数、不确定性指数、收敛残差分析、留一钻孔验证、消融对比和补充钻孔推荐。

V2.0 的严谨定位是：**钻孔硬约束和 InSAR 形变先验驱动的三维高密度电法协同约束反演**。当前版本不声称已经实现全耦合多物理场联合反演，因为只有高密度电法具有明确反演算子；InSAR 是活动性先验，钻孔是地质硬约束和概率标定锚点。

> 演示项目：数据由正演模型生成，仅用于测试软件流程和算法性能，不代表真实工程结论。  
> 软件输出结果仅用于辅助分析，实际工程解释需结合现场调查和专业判断。

## 运行环境

- Python 3.11 或更高版本
- Windows 10/11
- 主要依赖：Streamlit、Plotly、Pandas、NumPy、SciPy、scikit-learn、openpyxl、pytest

## 安装与启动

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

Windows 用户也可以双击 `run_windows.bat`。

## 桌面版启动

V2.0 已新增 PySide6 桌面版原型：

```bash
pip install -r requirements-desktop.txt
python desktop_app.py
```

Windows 用户也可以双击：

```text
run_desktop_windows.bat
```

如需打包为 Windows 桌面程序，可运行：

```text
build_desktop_windows.bat
```

## 运行模式

### 模式 A：快速融合模式

适用于只有外部电法反演成果的项目。输入 InSAR 点、外部三维电阻率点、钻孔和地形数据，沿用 V1.0 的快速融合算法。

### 模式 B：协同约束反演模式

适用于具有高密度电法原始观测数据的项目。输入电极坐标、ABMN 原始观测、InSAR、钻孔和地形数据，软件执行基础电法反演、钻孔约束电法反演和 InSAR—钻孔协同约束反演。

## V2.0 演示流程

1. 启动软件。
2. 点击“加载 V2.0 正演合成项目”。
3. 进入“原始电法数据”查看电极、ABMN 原始观测和伪剖面。
4. 进入“协同约束反演”，查看反演参数和内存预估，点击“开始协同约束反演”。
5. 进入“收敛与残差分析”查看目标函数、模型变化量、残差直方图和残差伪剖面。
6. 进入“方法对比与验证”运行四组消融对比和留一钻孔验证。
7. 进入“三维可视化”查看电阻率、地质异常潜变量、InSAR 地下活动性先验、冲突和不确定性图层。
8. 进入“成果导出”导出 V2.0 反演成果和 HTML 报告。

## V1.0 快速模式

点击“加载 V1.0 演示项目”，进入“多源融合建模”，点击“开始多源融合建模”，即可运行原快速融合流程。

## 测试

```bash
pytest
```

当前验收测试包含 V1.0 和 V2.0 共 16 个测试。

## SimPEG 兼容性

V2.0 已建立 `SimPEGDCBackend` 后端门面。当 SimPEG/discretize 不可用时，软件会清楚提示并使用内置轻量 DC 核函数后端完成演示、测试和流程验证。该轻量后端不是完整有限体积 SimPEG 反演，不会被界面或报告伪装成完整 SimPEG 结果。

如需尝试完整 SimPEG 环境：

```bash
pip install -r requirements-inversion.txt
```

## 后续扩展接口

代码中已预留多时相 InSAR、多期电法、VTK/RES3DINV 导入、PySide6 桌面版、VTK/OBJ 导出、贝叶斯协同反演、信息增益钻孔动态布设，以及 V3.0 力学位移正演接口 `DisplacementForwardBackend`。

## 层析成像法

当前版本新增 `src/tomography/` 模块和 `05D_层析成像法` 页面，实现基于直射线走时的二维工程剖面层析成像原型。该功能支持震源点、接收点和走时观测表导入，构建射线路径长度矩阵，并采用带平滑、钻孔先验和 InSAR 活动性先验的 SIRT 迭代恢复速度场。

演示数据可在页面中一键生成并加载，文件位于 `data/demo/tomography/`。测试命令：

```bash
python -m pytest tests/test_tomography.py -q
```

注意：层析成像结果是走时数据约束下的速度模型解释结果；InSAR 只作为活动性先验，不是地下速度直接观测；只有当钻孔数据提供 `velocity_m_s` 测井速度字段时，才会形成局部速度硬约束。
