class PipelineStageConfig:
    def __init__(self, model_ids, input_settings=None, run_settings=None, postprocess_settings=None):
        self.model_ids = model_ids
        # setttings that affect individual steps of the stage
        self.input_settings = input_settings
        self.run_settings = run_settings
        self.postprocess_settings = postprocess_settings