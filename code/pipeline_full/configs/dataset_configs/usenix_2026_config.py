OUTPUT_DIR = "output_usenix_2026/"

#Path to directory containing latex projects, with folders named after manuscript ids. Basically the input path.
DATA_FOLDER_PATH = 'dataset/usenix_2026/arxiv_sources'
SUPPLEMENTARY_INPUT_PATH = None

CONFIG = {}

CONFIG["PREPROCESSING_CONFIG"] = {
    "TASK_ID": "preprocessing",
    # Specify number of manuscripts to skip before starting generation (e.g. if used during development)
    "SKIP_SAMPLES": 0,
    # Number of manuscripts to use for generation
    "NUM_SAMPLES": 24,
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
    }
}