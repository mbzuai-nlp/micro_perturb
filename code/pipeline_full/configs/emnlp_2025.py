from configs.pipeline_stage_config import PipelineStageConfig
from configs.dataset_configs.emnlp_2025_config import CONFIG, SUPPLEMENTARY_INPUT_PATH

# SETTING FOR MAIN RESULTS
MAIN_PIPELINE_CONFIG = {
    "edit_latex": PipelineStageConfig(["gpt_54"]),
    "generate_ground_truth_description": PipelineStageConfig(["gpt_54"]),
    "identification_and_localization": PipelineStageConfig(CONFIG["DETECT_CONFIG"]["TASK_MODELS_INFO"].keys()),
    "judge": PipelineStageConfig(
        ["gpt_54"],
        {
            "filter_list": None,
            "filter_models": None,
        },
        {
            "output_suffix": "all",
        }
    ),
}

# SETTING FOR ALTERNATIVE GENERATION
ALT_PIPELINE_CONFIG = {
    "edit_latex": PipelineStageConfig(["opus_5"]),
    "generate_ground_truth_description": PipelineStageConfig(["opus_5"]),
    "identification_and_localization": PipelineStageConfig(["gpt_54", "gpt_54_mini", "gpt_54_nano"]),
    "judge": PipelineStageConfig(
        ["gpt_54"],
        {
            "filter_list": None,
            "filter_models": None,
        },
        {
            "output_suffix": "gpt_54_family",
        }
    ),
}

# SETTING FOR JUDGEMENT CORRELATION STUDY
JUDGE_CORRELATION_PIPELINE_CONFIG = {
    "edit_latex": PipelineStageConfig(["gpt_54"]),
    "generate_ground_truth_description": PipelineStageConfig(["gpt_54"]),
    "identification_and_localization": PipelineStageConfig(["gpt_54", "gemini_25_flash", "qwen_3_vl_30b_a3b_thinking"]),
    "judge": PipelineStageConfig(
        ["gpt_54", "opus_5", "qwen_3_vl_30b_a3b_thinking"],
        {
            "filter_list": SUPPLEMENTARY_INPUT_PATH + 'annotated_ids.txt',
            "filter_models": None,
        },
        {
            "output_suffix": "annotated",
        }
    )
}

# SETTING FOR MODEL JUDGEMENT BIAS STUDY
JUDGE_BIAS_PIPELINE_CONFIG = {
    "edit_latex": PipelineStageConfig(["gpt_54"]),
    "generate_ground_truth_description": PipelineStageConfig(["gpt_54"]),
    "identification_and_localization": PipelineStageConfig(["gpt_54"]),
    "judge": PipelineStageConfig(
        ["opus_5", "qwen_3_vl_30b_a3b_thinking"], #don't need to run gpt_54 again
        {
            "filter_list": None,
            "filter_models": ["gpt_54"],
        },
        {
            "output_suffix": "gpt_54_only",
        }
    ),
}

JUDGE_CONSISTENCY_PIPELINE_CONFIG = {
    "edit_latex": PipelineStageConfig(["gpt_54"]),
    "generate_ground_truth_description": PipelineStageConfig(["gpt_54"]),
    "identification_and_localization": PipelineStageConfig(["gpt_54", "gemini_25_flash", "qwen_3_vl_30b_a3b_thinking"]),
    "judge": PipelineStageConfig(
        ["gpt_54", "gpt_54_1", "gpt_54_2", "gpt_54_3", "gpt_54_4"], #running gpt_54 should just use cached responses
        {
            "filter_list": None,
            "filter_models": ["gpt_54", "gemini_25_flash", "qwen_3_vl_30b_a3b_thinking"], #don't actually need to specify this
        },
        {
            "output_suffix": "one_model_per_family",
        }
    ),
}

# SETTING FOR SEARCH-AUGMENTED BASELINE
SEARCH_PIPELINE_CONFIG = {
    "edit_latex": PipelineStageConfig(["gpt_54"]),
    "generate_ground_truth_description": PipelineStageConfig(["gpt_54"]),
    "identification_and_localization": PipelineStageConfig(["gpt_54_mini_search"]),
    "judge": PipelineStageConfig(
        ["gpt_54"],
        {
            "filter_list": None,
            "filter_models": None,
        },
        {
            "output_suffix": "search",
        }
    ),
}