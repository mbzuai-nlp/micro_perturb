import importlib
import runpy

PREDEFINED_CONFIGS = {
    "emnlp_2025": './configs/emnlp_2025.py',
    "acl_2026": './configs/acl_2026.py',
    "usenix_2026": './configs/usenix_2026.py',
}

PREDEFINED_CONFIG = PREDEFINED_CONFIGS["emnlp_2025"]
PIPELINE_NAME = 'SEARCH_PIPELINE_CONFIG'

pipeline_configs = runpy.run_path(PREDEFINED_CONFIG)
CONFIG = pipeline_configs['CONFIG']
PIPELINE_CONFIG = pipeline_configs[PIPELINE_NAME]