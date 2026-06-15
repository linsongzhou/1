from __future__ import annotations

from pathlib import Path

import streamlit as st

from src.core.constants import PROJECTS_DIR
from src.core.project import ProjectConfig, load_project, save_project
from src.core.session_state import duplicate_demo_project, reset_to_new_project, sidebar_flow, top_project_bar

st.set_page_config(page_title="项目管理 - GeoFusion3D", layout="wide")
sidebar_flow()
top_project_bar()
st.title("项目管理")

project: ProjectConfig = st.session_state.project
with st.form("project_form"):
    project_name = st.text_input("项目名称", project.project_name)
    description = st.text_area("项目说明", project.description)
    coordinate_unit = st.selectbox("坐标单位", ["m", "km"], index=0 if project.coordinate_unit == "m" else 1)
    elevation_unit = st.selectbox("高程单位", ["m", "km"], index=0 if project.elevation_unit == "m" else 1)
    coordinate_system_note = st.text_input("水平坐标系备注", project.coordinate_system_note)
    working_directory = st.text_input("软件工作目录", project.working_directory)
    submitted = st.form_submit_button("保存到当前会话")
    if submitted:
        st.session_state.project = ProjectConfig(
            project_name=project_name,
            description=description,
            coordinate_unit=coordinate_unit,
            elevation_unit=elevation_unit,
            coordinate_system_note=coordinate_system_note,
            working_directory=working_directory,
            data_source_type=project.data_source_type,
            files=project.files,
        )
        st.success("项目设置已更新。")

cols = st.columns(4)
if cols[0].button("新建项目", use_container_width=True):
    reset_to_new_project("新建项目")
    st.rerun()
if cols[1].button("保存项目 JSON", use_container_width=True, type="primary"):
    path = Path(st.session_state.project.working_directory or PROJECTS_DIR) / f"{st.session_state.project.project_name}.json"
    saved = save_project(st.session_state.project, path)
    st.success(f"项目已保存：{saved}")
if cols[2].button("导出演示项目副本", use_container_width=True):
    copied = duplicate_demo_project()
    st.success(f"演示项目副本已导出：{copied}")

uploaded = st.file_uploader("加载项目配置 JSON", type=["json"])
if uploaded is not None:
    temp_path = PROJECTS_DIR / "_uploaded_project.json"
    temp_path.write_bytes(uploaded.getbuffer())
    st.session_state.project = load_project(temp_path)
    st.success("项目配置已加载。数据文件可在数据导入页重新载入。")

st.info("项目配置保存为 JSON 文件；数据本体不嵌入项目文件，便于后续扩展为桌面软件和多项目管理。")

