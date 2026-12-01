# Each step produces output in the form {input_file_name}___{task_id}_{model_id}
# so as long as previous step model is different or current step is different it won't overwrite

OUTPUT_DIR = "output/"

#Path to directory containing latex projects, with folders named after manuscript ids. Basically the input path.
DATA_FOLDER_PATH = 'dataset/emnlp_2025/arxiv_sources'
SUPPLEMENTARY_INPUT_PATH = 'supplementary_input_emnlp_2025/'

CONFIG = {}

CONFIG["PREPROCESSING_CONFIG"] = {
    "TASK_ID": "preprocessing",
    # Specify number of manuscripts to skip before starting generation (e.g. if used during development)
    "SKIP_SAMPLES": 21, #19 #16 #6 used for examples and ICL, 10 for IAA round 1
    # Number of manuscripts to use for generation
    "NUM_SAMPLES": 60,
    "DATA_FOLDER_PATH": DATA_FOLDER_PATH,
    "OUTPUT_PATH": OUTPUT_DIR+'input_manuscript_ids.txt',
    "METADATA_OUTPUT_PATH": OUTPUT_DIR+'metadata/metadata.dill'
}

CONFIG["GENERATE_CONFIG"] = {
    "TASK_ID": "edit_latex",
    # Path to arxiv dataset, where each folder is the latex source for the project
    "DATA_FOLDER_PATH": DATA_FOLDER_PATH,
    # Output path for edits
    "OUTPUT_FOLDER_PATH": OUTPUT_DIR+'generate/',
    "METADATA_OUTPUT_PATH": OUTPUT_DIR+'metadata/metadata.dill',
    "STRUCTURED_OUTPUT_PATH": 'generate/structured_outputs.py',
    # where to store edited latex and pdf files
    "EDITED_OUTPUT_DIR": OUTPUT_DIR+'datasets/',
    "TASK_MODELS_INFO": {
        "gpt_54": (("openai", "gpt-5.4", "gpt_54", OUTPUT_DIR+"judge_gpt54_workspace"), {"reasoning_effort": "high", "batch": (15, 5)}),
        "opus_5": (("openrouter", "anthropic/claude-opus-5", "opus_5", OUTPUT_DIR+"opus_5_workspace"), {"reasoning_effort": "high"})
    }
}

CONFIG["GENERATE_GROUND_TRUTH_CONFIG"] = {
    "TASK_ID": 'generate_ground_truth_description',
    "TASK_MODELS_INFO": {
        "gpt_54": (("openai", "gpt-5.4", "gpt_54", OUTPUT_DIR+"judge_gpt54_workspace"), {"reasoning_effort": "high", "batch": (15, 5)}),
        "opus_5": (("openrouter", "anthropic/claude-opus-5", "opus_5", OUTPUT_DIR+"opus_5_workspace"), {"reasoning_effort": "high"})
    },
    "OUTPUT_FOLDER_PATH": OUTPUT_DIR+'ground_truth/',
}

CONFIG["DETECT_CONFIG"] = {
    "TASK_ID": 'identification_and_localization',
    "TASK_MODELS_INFO": {
        "gpt_54_nano": (("openai", "gpt-5.4-nano-2026-03-17", "gpt_54_nano", OUTPUT_DIR+"detect_gpt54_nano_workspace"), {"reasoning_effort": "high", "batch": (15, 5)}),
        "gpt_54": (("openai", "gpt-5.4-2026-03-05", "gpt_54", OUTPUT_DIR+"detect_gpt54_workspace"), {"reasoning_effort": "high", "batch": (15, 5)}),
        "gpt_54_mini": (("openai", "gpt-5.4-mini-2026-03-17", "gpt_54_mini", OUTPUT_DIR+"detect_gpt54_mini_workspace"), {"reasoning_effort": "high", "batch": (15, 5)}),
        "gpt_54_nano_low": (("openai", "gpt-5.4-nano-2026-03-17", "gpt_54_nano_low", OUTPUT_DIR+"detect_gpt54_nano_workspace"), {"reasoning_effort": "low", "batch": (15, 5)}),
        "gpt_54_mini_low": (("openai", "gpt-5.4-mini-2026-03-17", "gpt_54_mini_low", OUTPUT_DIR+"detect_gpt54_mini_workspace"), {"reasoning_effort": "low", "batch": (15, 5)}),
        "gpt_54_search": (("openai", "gpt-5.4-2026-03-05", "gpt_54", OUTPUT_DIR+"detect_gpt54_search_workspace"), {"reasoning_effort": "high", "tools": True}),
        "gpt_54_nano_search": (("openai", "gpt-5.4-nano-2026-03-17", "gpt_54_nano", OUTPUT_DIR+"detect_gpt54_nano_search_workspace"), {"reasoning_effort": "high", "tools": True}),
        "gpt_54_mini_search": (("openai", "gpt-5.4-mini-2026-03-17", "gpt_54_mini", OUTPUT_DIR+"detect_gpt54_mini_search_workspace"), {"reasoning_effort": "high", "tools": True}),
        "gemini_25_flash": (("gemini", "gemini-2.5-flash", "gemini_25_flash", OUTPUT_DIR+"detect_gemini_25_flash_workspace"), {"reasoning_effort": None}), #dynamic reasoning by default
        "gemini_25_flash_lite": (("gemini", "gemini-2.5-flash-lite", "gemini_25_flash_lite", OUTPUT_DIR+"detect_gemini_25_flash_lite_workspace"), {"reasoning_effort": None}), #no reasoning by default
        "gemini_25_flash_high": (("gemini", "gemini-2.5-flash", "gemini_25_flash_high", OUTPUT_DIR+"detect_gemini_25_flash_high_workspace"), {"reasoning_effort": "high"}),
        "gemini_25_flash_lite_high": (("gemini", "gemini-2.5-flash-lite", "gemini_25_flash_lite_high", OUTPUT_DIR+"detect_gemini_25_flash_lite_high_workspace"), {"reasoning_effort": "high"}),
        "gemini_25_flash_none": (("gemini", "gemini-2.5-flash", "gemini_25_flash_none", OUTPUT_DIR+"detect_gemini_25_flash_none_workspace"), {"reasoning_effort": "none"}),
        "qwen_3_vl_30b_a3b_thinking": (("openrouter", "qwen/qwen3-vl-30b-a3b-thinking", "qwen_3_vl_30b_a3b_thinking", OUTPUT_DIR+"qwen_3_vl_30b_a3b_thinking"), None),
        "qwen_3_vl_8b_thinking": (("openrouter", "qwen/qwen3-vl-8b-thinking", "qwen_3_vl_8b_thinking", OUTPUT_DIR+"qwen_3_vl_8b_thinking"), None),
        "qwen_3_vl_8b_instruct": (("openrouter", "qwen/qwen3-vl-8b-instruct", "qwen_3_vl_8b_instruct", OUTPUT_DIR+"qwen_3_vl_8b_instruct"), None),
        # THIS DOESN'T ACTUALLY WORK - JUST MAKE SURE THAT THESE ARE ALREADY IN THE OUTPUT FOLDER SO THAT IT JUST SKIPS RUNNING
        "qwen3_vl_4b_local": (("vllm", "qwen/qwen3-vl-4b-thinking", "qwen3_vl_4b_local", OUTPUT_DIR+"qwen_3_vl_4b_thinking_local"), None),
        "qwen3_vl_8b_local": (("vllm", "qwen/qwen3-vl-4b-thinking", "qwen3_vl_4b_local", OUTPUT_DIR+"qwen_3_vl_8b_thinking_local"), None),
        "qwen3_vl_32b_local": (("vllm", "qwen/qwen3-vl-4b-thinking", "qwen3_vl_4b_local", OUTPUT_DIR+"qwen_3_vl_32b_thinking_local"), None),
    },
    "OUTPUT_FOLDER_PATH": OUTPUT_DIR+'detect/',
}

CONFIG["JUDGE_CONFIG"] = {
    "TASK_ID": "judge",
    "TASK_MODELS_INFO": {
        'gpt_54': (("openai", "gpt-5.4", "gpt_54", OUTPUT_DIR+"judge_gpt54_workspace"), {"reasoning_effort": "high", "batch": (250, 10)}),
        "opus_5": (("openrouter", "anthropic/claude-opus-5", "opus_5", OUTPUT_DIR+"opus_5_workspace"), {"reasoning_effort": "high"}),
        'qwen_3_vl_30b_a3b_thinking': (("openrouter", "qwen/qwen3-vl-30b-a3b-thinking", "qwen_3_vl_30b_a3b_thinking", OUTPUT_DIR+"qwen_3_vl_30b_a3b_thinking"), None),
        #repeat for self-consistency check
        'gpt_54_1': (("openai", "gpt-5.4", "gpt_54_1", OUTPUT_DIR+"judge_gpt54_1_workspace"), {"reasoning_effort": "high", "batch": (250, 10)}),
        'gpt_54_2': (("openai", "gpt-5.4", "gpt_54_2", OUTPUT_DIR+"judge_gpt54_2_workspace"), {"reasoning_effort": "high", "batch": (250, 10)}),
        'gpt_54_3': (("openai", "gpt-5.4", "gpt_54_3", OUTPUT_DIR+"judge_gpt54_3_workspace"), {"reasoning_effort": "high", "batch": (250, 10)}),
        'gpt_54_4': (("openai", "gpt-5.4", "gpt_54_4", OUTPUT_DIR+"judge_gpt54_4_workspace"), {"reasoning_effort": "high", "batch": (250, 10)}),
    },
    "OUTPUT_FOLDER_PATH": OUTPUT_DIR+'judge/',
    "STRUCTURED_OUTPUT_PATH": 'judge/structured_outputs.py',
}