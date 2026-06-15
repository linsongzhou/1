from __future__ import annotations

import html
import json

import pandas as pd

from src.core.constants import ENGINEERING_NOTICE, SOFTWARE_NAME_CN, SOFTWARE_VERSION
from src.core.project import ProjectConfig


def build_html_report(
    config: ProjectConfig,
    settings: dict,
    quality: dict,
    model: pd.DataFrame | None,
    recommendations: pd.DataFrame | None,
) -> str:
    category_html = "<p>模型尚未计算。</p>"
    if model is not None and not model.empty and "final_category" in model:
        counts = model["final_category"].value_counts().reset_index()
        counts.columns = ["类别", "体素数"]
        category_html = counts.to_html(index=False, classes="table")
    rec_html = "<p>暂无推荐钻孔。</p>"
    if recommendations is not None and not recommendations.empty:
        rec_html = recommendations.to_html(index=False, classes="table")
    quality_html = f"<pre>{html.escape(json.dumps(quality, ensure_ascii=False, indent=2))}</pre>"
    settings_html = f"<pre>{html.escape(json.dumps(settings, ensure_ascii=False, indent=2))}</pre>"
    return f"""<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8">
  <title>{html.escape(config.project_name)} - GeoFusion3D 分析报告</title>
  <style>
    body {{ font-family: 'Microsoft YaHei', Arial, sans-serif; margin: 32px; color: #1f2937; line-height: 1.65; }}
    h1, h2 {{ color: #0f3d5e; }}
    .meta {{ background: #eef6fb; border-left: 5px solid #0f6b99; padding: 12px 16px; }}
    .risk {{ background: #fff7ed; border-left: 5px solid #ea580c; padding: 12px 16px; }}
    .table {{ border-collapse: collapse; width: 100%; margin: 12px 0; }}
    .table th, .table td {{ border: 1px solid #d1d5db; padding: 6px 8px; }}
    pre {{ background: #f3f4f6; padding: 12px; overflow: auto; }}
  </style>
</head>
<body>
  <h1>{SOFTWARE_NAME_CN} V{SOFTWARE_VERSION}</h1>
  <div class="meta">
    <strong>项目名称：</strong>{html.escape(config.project_name)}<br>
    <strong>软件版本：</strong>{SOFTWARE_VERSION}<br>
    <strong>数据来源：</strong>{html.escape(config.data_source_type)}<br>
    <strong>项目说明：</strong>{html.escape(config.description or '无')}
  </div>
  <h2>输入数据统计与质量检查</h2>
  {quality_html}
  <h2>建模参数</h2>
  {settings_html}
  <h2>主要计算流程</h2>
  <ol>
    <li>统一坐标范围并建立三维体素网格。</li>
    <li>将钻孔地层作为局部硬约束写入体素。</li>
    <li>对三维电阻率反演结果进行空间插值并计算可信度。</li>
    <li>根据 InSAR 形变速率、累计位移、相干性和梯度生成地表活动性并向地下衰减传播。</li>
    <li>计算多源融合异常概率、冲突指数和不确定性指数。</li>
    <li>基于高不确定性、冲突和异常边界推荐补充钻孔。</li>
  </ol>
  <h2>主要模型结果</h2>
  {category_html}
  <h2>推荐补充钻孔</h2>
  {rec_html}
  <h2>风险提示</h2>
  <div class="risk">
    本报告由 GeoFusion3D V1.0 原型软件自动生成。{ENGINEERING_NOTICE}
    InSAR 活动性仅表示地表形变响应，不直接等价为地下岩性；电法结果以导入反演成果为基础，解释需结合现场条件。
  </div>
</body>
</html>"""


def build_inversion_html_report(config, inversion_result, ablation_table=None, validation_table=None) -> str:
    """Build V2.0 cooperative inversion HTML report."""
    convergence = inversion_result.convergence.to_html(index=False, classes="table") if inversion_result and not inversion_result.convergence.empty else "<p>暂无收敛记录。</p>"
    comparison = inversion_result.comparison.to_html(index=False, classes="table") if inversion_result and not inversion_result.comparison.empty else "<p>暂无方法对比。</p>"
    conflicts = inversion_result.conflict_table.head(200).to_html(index=False, classes="table") if inversion_result and not inversion_result.conflict_table.empty else "<p>暂无高冲突记录。</p>"
    uncertainty = inversion_result.uncertainty_table.head(200).to_html(index=False, classes="table") if inversion_result and not inversion_result.uncertainty_table.empty else "<p>暂无高不确定性记录。</p>"
    ablation = ablation_table.to_html(index=False, classes="table") if ablation_table is not None and not ablation_table.empty else "<p>暂无消融对比。</p>"
    validation = validation_table.to_html(index=False, classes="table") if validation_table is not None and not validation_table.empty else "<p>暂无留一钻孔验证。</p>"
    project_name = html.escape(config.project_name)
    return f"""<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8">
  <title>{project_name} - GeoFusion3D V2.0 协同约束反演报告</title>
  <style>
    body {{ font-family: 'Microsoft YaHei', Arial, sans-serif; margin: 32px; color: #1f2937; line-height: 1.65; }}
    h1, h2 {{ color: #0f3d5e; }}
    .meta {{ background: #eef6fb; border-left: 5px solid #0f6b99; padding: 12px 16px; }}
    .risk {{ background: #fff7ed; border-left: 5px solid #ea580c; padding: 12px 16px; }}
    .table {{ border-collapse: collapse; width: 100%; margin: 12px 0; font-size: 13px; }}
    .table th, .table td {{ border: 1px solid #d1d5db; padding: 5px 7px; }}
  </style>
</head>
<body>
  <h1>GeoFusion3D V2.0 协同约束反演报告</h1>
  <div class="meta">
    <strong>项目名称：</strong>{project_name}<br>
    <strong>软件版本：</strong>2.0.0<br>
    <strong>计算模式：</strong>协同约束反演模式<br>
    <strong>数据来源：</strong>{html.escape(config.data_source_type)}<br>
    <strong>电极数量：</strong>{inversion_result.survey.n_electrodes}<br>
    <strong>电法测量数量：</strong>{inversion_result.survey.n_data}<br>
    <strong>网格数量：</strong>{inversion_result.mesh.n_cells}<br>
    <strong>反演后端：</strong>{html.escape(inversion_result.backend_name)}<br>
    <strong>收敛状态：</strong>{html.escape(inversion_result.convergence_status.reason)}
  </div>
  <h2>目标函数与收敛记录</h2>{convergence}
  <h2>方法对比</h2>{comparison}{ablation}
  <h2>留一钻孔验证</h2>{validation}
  <h2>冲突区</h2>{conflicts}
  <h2>高不确定性区</h2>{uncertainty}
  <h2>局限性说明</h2>
  <div class="risk">
    本软件结果属于多源数据约束下的辅助解释结果。InSAR 地下传播场属于模型先验，不属于直接观测结果。
    地质异常概率不等同于确定岩性结论。实际工程应用仍需结合现场调查、钻探、物探复核和专业判断。
  </div>
</body>
</html>"""
