from __future__ import annotations


class DisplacementForwardBackend:
    """Reserved V3.0 interface for mechanical displacement forward modeling."""

    def predict_los_displacement(self, model, geometry, satellite_params):
        raise NotImplementedError("V2.0 未实现力学-LOS 位移正演；该接口为 V3.0 风险预警模块预留。")

