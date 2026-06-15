from src.inversion.survey_builder import build_dc_survey
from tests.v2_helpers import load_forward_case


def test_survey_builder_electrode_mapping(tmp_path):
    _, electrodes, measurements, *_ = load_forward_case(tmp_path)
    survey = build_dc_survey(electrodes, measurements)
    assert survey.n_electrodes == electrodes["electrode_id"].nunique()
    assert survey.abmn_indices.shape == (len(measurements), 4)
    first = measurements.iloc[0]
    assert survey.electrode_id_to_index[first["a_id"]] == survey.abmn_indices[0, 0]
    assert {"pseudo_x", "pseudo_y", "pseudo_z", "pseudo_depth"}.issubset(survey.measurements.columns)

