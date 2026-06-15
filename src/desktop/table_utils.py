from __future__ import annotations

import pandas as pd
from PySide6.QtWidgets import QTableWidget, QTableWidgetItem


def set_table_dataframe(table: QTableWidget, df: pd.DataFrame | None, max_rows: int = 500) -> None:
    table.clear()
    if df is None or df.empty:
        table.setRowCount(0)
        table.setColumnCount(0)
        return
    view = df.head(max_rows).copy().reset_index(drop=True)
    for col in view.columns:
        if pd.api.types.is_object_dtype(view[col]) or pd.api.types.is_categorical_dtype(view[col]):
            view[col] = view[col].astype(str)
    view = view.fillna("")
    table.setColumnCount(len(view.columns))
    table.setRowCount(len(view))
    table.setHorizontalHeaderLabels([str(c) for c in view.columns])
    for r in range(len(view)):
        for c, col in enumerate(view.columns):
            item = QTableWidgetItem(str(view.iat[r, c]))
            table.setItem(r, c, item)
    table.resizeColumnsToContents()

