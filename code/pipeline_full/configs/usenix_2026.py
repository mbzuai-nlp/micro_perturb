from configs.pipeline_stage_config import PipelineStageConfig
from configs.dataset_configs.usenix_2026_config import CONFIG


# SETIING FOR ADDITIONAL VENUE PERTURBATION SUCCESS STUDY
ADDITIONAL_VENUE_CONFIG = {
    "edit_latex": PipelineStageConfig(["gpt_54"]), # Use same settings for model as original study
    "generate_ground_truth_description": None,
    "identification_and_localization": None,
    "judge": None,
}