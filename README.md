# Micro-Perturb: An Automated Perturbation-Based Framework for Evaluating LLMs on Table-Text Weakness Detection

## Table of Contents

- [Overview](#overview)
    - [Abstract](#abstract)
- [Code](#code)
    - [Requirements](#requirements)
    - [Setup](#setup)
    - [Pipeline](#pipeline)
- [Data Artifacts](#data-artifacts)

## Overview

Companion repository to the paper "Micro-Perturb: An Automated Perturbation-Based Framework for Evaluating LLMs on Table-Text Weakness Detection".

![Micro-Perturb Categories](assets/examples.png)

### Abstract

Scholarly peer-reviewing is a critical but time-consuming task. Existing work has studied how language models can assist in the review process, with scientific errors and weaknesses detection emerging as a key application. Motivated by the existing work on scientific claim verification, we introduce the task of \emph{table--text weakness detection} in scientific manuscripts. Through an inductive qualitative analysis of peer-review data, we identify five main categories of table--text weaknesses. We then introduce a guided perturbation pipeline for introducing such weaknesses into scientific manuscripts, and evaluate models on their ability to detect them. Extensive human validation demonstrates that our pipeline reliably generates realistic weaknesses across most categories. Finally, we benchmark various vision-language models on both the full generated dataset and a human-validated subset. Our results show that the models are able to reliably detect explicit logical inconsistencies, but struggle with more subtle semantic, contextual, and methodological weaknesses.

## Code
### Requirements

#### API Keys
Add keys to the following environment variables: `OPENAI_API_KEY`, `OPENROUTER_API_KEY`, `GEMINI_API_KEY` depending on which API you are using.

To use our search-enabled baseline, add an OpenAlex API key to your environment before running `export OPENALEX_KEY=<YOUR KEY>`.

You must also configure boto3 with your aws credentials, see [instructions](https://docs.aws.amazon.com/boto3/latest/guide/quickstart.html#configuration). We use the arXiv aws bucket which is requester pays, so ensure that the account is setup for billing. To setup boto3 you may use `aws configure` or setup `~/.aws/credentials`:

```
[default]
aws_access_key_id = YOUR_ACCESS_KEY
aws_secret_access_key = YOUR_SECRET_KEY
```

#### System tools
Install [latexmk](https://mgeier.github.io/latexmk.html#installation), [latexpand](https://miktex.org/packages/latexpand), and [Poppler](https://poppler.freedesktop.org/).

#### Packages
Install requirements.

`cd code`

`pip install -r requirements.txt`

Also install the shared package containing utility code:

`cd pipeline_full`

`pip install -e .`

The full pipeline can be found in `code/pipeline_full`. The file `code/pipeline_full/config.py` can be edited to change the configuration of the pipeline run. It contains preconfigured pipelines that were used in the paper.

### Setup

Our pipeline requires LaTeX source as input. We provide two helper scripts: one compiles a list of papers from a provided *ACL venue and links them to their arXiv versions. The second is a downloader that accepts a list of target arXiv ids and downloads their corresponding LaTeX source.

#### Metadata Downloader
This script is at:

`/code/pipeline_full/dataset/metadata_collector.py`

The metadata downloader creates a list of all papers for the conference and links them to their arXiv repositories and ids. To run the metadata downloader:
```
uv run metadata_collector.py
    -e, --event_name used as the output directory name
    -u, --url full url to the aclanthology page of the event
    -mc, --main_count number of papers in the main conference proceedings
    -fc, --findings_count number of papers in the findings of the conference
```

The `mc` and `fc` arguments should match the data in the url page (including the full volume; these will be skipped in the code).

To run for EMNLP 2025:
```
cd /code/pipeline_full/dataset
uv run --python 3.12 metadata_collector.py -e emnlp_2025 -u https://aclanthology.org/events/emnlp-2025/ -mc 1810 -fc 1406
```

For ACL 2026:
```
cd /code/pipeline_full/dataset
uv run --python 3.12 metadata_collector.py -e acl_2026 -u https://aclanthology.org/events/acl-2026/ -mc 2223 -fc 2164
```

#### Manuscript Downloader

After downloading the metadata for a conference, the manuscripts can be downloaded from arXiv using their s3 storage. The bucket is requester pays, and each chunk is approximately 500 MB, so ensure that you have sufficient disk space before running. We provide a downloader for this at:

`/code/pipeline_full/dataset/latex_s3_downloader.py`

To run the downloader:

```
uv run latex_s3_downloader.py
    -e, --event_name used in the output directory name
    -t, --target_list list of specific arXiv_ids to download
    -m, --metadata_file path to file containing metadata
    -o, --output_dir path to output directory
```

The target_list is a file containing an arXiv id on each line specifying which files to download. If the file is empty, all manuscripts will be downloaded.

We do not provide the original LaTeX source used in our experiments due to licensing restrictions. To download those, please use our provided downloader with the correct EMNLP 2025 arguments:

`uv run python latex_s3_downloader.py -e emnlp_2025 -t ./required_list_emnlp_2025.txt -m ./emnlp_2025/arxiv_metadata.json --output_dir=<OUTPUT_DIR>`

For ACL 2026:
`uv run python latex_s3_downloader.py -e acl_2026 -t required_list_acl_2026.txt -m ./acl_2026/arxiv_metadata.json --output_dir=<OUTPUT_DIR>`

### Pipeline

#### Overview
![Micro-Perturb Pipeline Overview](assets/perturbation_pipeline.png)

##### Pipeline Steps
(1) an edit model produces a list of changes to insert the desired weakness type. `/code/pipeline_full/generate/generate_edits.py`

(2) the changes are algorithmically validated and compiled. `/code/pipeline_full/generate/perform_edits.py`

(3) a model generates a description of the inserted weakness. `/code/pipeline_full/ground_truth/generate_ground_truth.py`

(4) the model under evaluation generates a description of all table-text weaknesses it identifies in the edited manuscript. `/code/pipeline_full/detect/detect.py`

(5) a judge scores the response against the ground-truth. `/code/pipeline_full/judge/judge.py`

##### Directory Structure
For each step, the relevant code that is executed resides in `/code/pipeline_full/<STEP>/`. 

The output of each step is in `/code/pipeline_full/<OUTPUT_DIR>/<STEP>/`. Each model generates a response file as well as a cache file for the step.

The `/code/pipeline_full/shared` directory contains useful helper code. The `/code/pipeline_full/shared/utils/DataHandlers.py` file contains a class for iterating over the files in a folder and ensuring that they compile. The `/code/pipeline_full/shared/ModelClient.py` file contains a class that abstracts away the details of API calls, allowing us to switch between models, API providers, and batch mode easily in the pipeline.

#### Config

The dataset, models and pipeline steps need to be configured at `/code/pipeline_full/config.py`. The config essentially consists of two parts: 

(1) A dataset config contains all information about the manuscripts to use, where each step should store its output, and which models are available to a step and their hyperparameters. The appropriate file in `/code/pipeline_full/configs/dataset_configs/` can be edited to add new models or change directories.

(2) A pipeline config contains all information about how each stage is configured for a particular run. Stages can be configured to use specific models, supplementary input, or skipped entirely. Pipeline configs are stored in `/code/pipeline_full/configs/`. We used multiple pipeline configurations for our EMNLP 2025 experiments, for example by changing the judges or generator model, or including a search baseline. All configurations used in our work are predefined in these files.

Dataset configs are provided for each of the three datasets in our work (emnlp 2025, acl 2026, usenix 2026) and can be set by changing the `PREDEFINED_CONFIG` key in `/code/pipeline_full/config.py` to the relevant value. For our EMNLP 2025 dataset, the appropriate pipeline can be set by changing the name of `PIPELINE_NAME`. 

#### Running the Pipeline
To run the pipeline:

`cd /code/pipeline_full`

`python run.py`

All outputs will be stored in the appropriate `OUTPUT_DIR` folder specified in the dataset configuration file.

For models run locally using VLLM, move the output files into the detection output folder (by default this is `pipeline_full/output/detect/`) and run the pipeline as usual.

## Data Artifacts

As part of our study, we ran numerous pipelines that produced their own sets of intermediary artifacts (perturbations, ground-truth, judge results, etc.). As the process is stochasitc, running the pipeline will not produce the same results every time. As such, we provide the artifacts produced in our study in `/data/data_artifacts.zip`. To use this data, unzip it and simply copy the relevant outputs into the corresponding pipeline output folders. Ensure that the correct pipeline configuration is set in `/code/pipeline_full/config.py`, and that all relevant output is copied into the folder.

For example, to evaluate a new model on the same GPT-5.4 generated perturbations for EMNLP 2025 as our main results, set the `PIPELINE_NAME` to `MAIN_PIPELINE_CONFIGURATION` in `/code/pipeline_full/config.py` and copy the files `responses_edit_latex_gpt_54.dill`, `responses_edit_latex_gpt_54_validated.dill`, `responses_edit_latex_gpt_54_edited.dill`, `responses_edit_latex_gpt_54_compiled.dill` into `/code/pipeline_full/output/generate/`. When running the pipeline, it should print that cached results are being used for the generation stage; if not, there is an issue with the configuration.

Each final artifact file starts with `responses_`, followed by the `<stage>_<model_name>` to indicate which model was used for that stage. Thus, the Claude Opus 5 generations have the same names as the previously listed files, but use `opus_5` in place of `gpt_54`.

After setting the correct configuration and copying the output files, simply run the pipeline as described in the previous section.
