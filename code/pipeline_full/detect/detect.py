import json
import random
import base64
import os
import shutil
import subprocess
import dill
import nltk
import config
import itertools
import io
import math
import textwrap
import shared.taxonomy as taxonomy
import time
import importlib
import argparse
import re
import xml.etree.ElementTree as ET
import requests

from PIL import Image
from shared.utils.DataHandlers import LatexDataHandler
from shared.utils.ModelClient import ModelClient
from pathlib import Path
from collections import Counter
from pdf2image import convert_from_bytes
from pylatexenc.latexwalker import LatexWalker, get_default_latex_context_db
from pylatexenc.latex2text import LatexNodes2Text
from pylatexenc.macrospec import MacroSpec

from string2string.distance import LevenshteinEditDistance

def get_system_prompt(tools=False):
    system_prompt = textwrap.dedent("""
        # Identity
        You are a peer-review assistant that identifies errors and weaknesses in scientific manuscripts.

        # Task
        You will be provided with a scientific manuscript. Your task is to identify and locate any errors, weaknesses, or inconsistencies between the claims made in the text and the values presented in the tables. You should pay particular attention to the types of errors and weaknesses described below.
                                    
        """[1:]
    )

    error_extension = textwrap.dedent("""
        # Error or Weakness
        This section contains a list of error or weakness types and their corresponding definitions.

        """[1:]
    )

    for error_category in taxonomy.TAXONOMY_DATA.keys():
        description = taxonomy.TAXONOMY_DATA[error_category]['description']
        error_name = taxonomy.TAXONOMY_DATA[error_category]['name']
        error_extension += f"## {error_name}\n{description}\n\n"

    req = textwrap.dedent("""
        # Requirements
        * You should be as specific as possible; try to provide the specific sentences or tables in the manuscript that are relevant to the identified error or weakness.
        * You should be as comprehensive as possible; identify all weaknesses or errors in the manuscript, even if the source of the issue is the same.
        * If more than one of the categories described above is relevant to an error or weakness, you should explain and attempt to localize it for each relevant category.
        * You should focus on identifying weaknesses and errors. Do not abstain from responding, do not include irrelevant information even if it may be helpful, and do not ask follow-up questions.
        """[1:]
    )

    return system_prompt + error_extension + req

SYSTEM_PROMPT = get_system_prompt()

MESSAGE_TEMPLATE_IMAGES = """Identify any inconsistencies between the text and tables in the provided manuscript. You are provided with images of the pages of the manuscript."""

MESSAGE_TEMPLATE_LATEX = """Identify any inconsistencies between the text and tables in the provided manuscript. You are provided with the latex source of the manuscript.

# Manuscript
{0}
"""

MESSAGE_TEMPLATE_IMAGES_AND_LATEX = """# Manuscript
{0}

Identify any inconsistencies between the text and tables in the provided manuscript. You are provided with the images of the pages of the manuscript and the latex source of the manuscript.
"""

# from prismm-bench code in llms-eval: https://github.com/EvolvingLMMs-Lab/lmms-eval/tree/main/lmms_eval/tasks/prismm_bench
def concat_images(images, column_num=3):
    if not images:
        return None

    if column_num == 1:
        total_height = images[0].height * len(images)
        total_width = images[0].width
    else:
        rows = math.ceil(len(images) / column_num)
        total_height = images[0].height * rows
        total_width = images[0].width * column_num

    concatenated_image = Image.new("RGB", (total_width, total_height), "white")

    x_offset, y_offset = 0, 0
    for cnt, image in enumerate(images):
        concatenated_image.paste(image, (x_offset, y_offset))
        x_offset += image.width
        if (cnt + 1) % column_num == 0:
            y_offset += image.height
            x_offset = 0

    return concatenated_image

def get_pdf_bytes(doc):
    pdf_data = doc.get("pdf")
    if pdf_data is None:
        raise ValueError("PDF data not found in document")
    return pdf_data.stream.getvalue()

# modified from prismm-bench code in llms-eval: https://github.com/EvolvingLMMs-Lab/lmms-eval/tree/main/lmms_eval/tasks/prismm_bench
def paper_to_img_grid(paper_path):
    visuals = []
    # pdf_bytes = get_pdf_bytes(doc)
    
    with open(paper_path, 'rb') as pdf:
        pdf_bytes = pdf.read()

    if not pdf_bytes:
        return visuals

    try:
        images = convert_from_bytes(pdf_bytes, dpi=144, last_page=50)  # safeguard for very large documents
        max_images = 5
        column_num = 3

        if not images:
            return visuals

        pages_per_image = math.ceil(len(images) / max_images)

        for i in range(0, len(images), pages_per_image):
            batch_pages = images[i : i + pages_per_image]
            concatenated_image = concat_images(batch_pages, column_num)
            if concatenated_image:
                visuals.append(concatenated_image.convert("RGB"))
            if len(visuals) >= max_images:
                break
    except Exception as e:
        print(e)
        pass

    return visuals

def prepare_image_req_data(paper_path):
    if f'{paper_path.stem}_visual_grid.dill' in os.listdir(paper_path.parent):
        with open(paper_path.parent / f'{paper_path.stem}_visual_grid.dill', 'rb') as fp:
            img_data = dill.load(fp)
    else:
        visuals = paper_to_img_grid(paper_path)

        img_data = []
        for vis in visuals:
            img_byte_arr = io.BytesIO()
            vis.save(img_byte_arr, format='PNG')
            img_byte_arr = img_byte_arr.getvalue()
            base64_img = base64.b64encode(img_byte_arr).decode('utf-8')
            img_data.append(base64_img)

        with open(paper_path.parent / f'{paper_path.stem}_visual_grid.dill', 'wb') as fp:
            dill.dump(img_data, fp)

    req_data = {
        'system_prompt': SYSTEM_PROMPT,
        'message': MESSAGE_TEMPLATE_IMAGES,
        'img_data': img_data,
    }

    return req_data

def prepare_latex_req_data(paper_path):
    with open(paper_path, 'r') as fp:
        latex = fp.read()    

    req_data = {
        'system_prompt': SYSTEM_PROMPT,
        'message': MESSAGE_TEMPLATE_LATEX.format(latex),
    }

    return req_data

def prepare_images_and_latex_req_data(paper_path_images, paper_path_latex):
    req_data = prepare_image_req_data(paper_path_images)
    with open(paper_path_latex, 'r') as fp:
        latex = fp.read()    

    req_data['message'] = MESSAGE_TEMPLATE_IMAGES_AND_LATEX.format(latex)
    return req_data


#---------------------------------------------------------- FOR TOOL USAGE: TAILORED TO EMNLP 2025, CHECK IF USING ANYWHERE ELSE -----------------------------
def get_abstract_from_inv(inv_abs):
    abstract_ind = []
    for word, indices in inv_abs.items():
        for ind in indices:
            abstract_ind.append((ind, word))

    abstract_id = sorted(abstract_ind, key=lambda x: x[0])
    abstract = ' '.join([w[1] for w in abstract_id])
    return abstract

def contains_filter_string(paper_content, filter_blocks, max_dist=0.2):
    EDIT_DISTANCE = LevenshteinEditDistance()
    # replace non-alphanumeric characters with spaces
    norm_content = re.sub(r"[^a-z0-9]+", " ", paper_content.lower().strip())
    content_words = norm_content.split()
    for filter in filter_blocks:
        norm_filter = re.sub(r"[^a-z0-9]+", " ", filter.lower().strip())

        # content is short or empty, skip it
        if len(norm_filter) < 10:
            continue

        filter_words = norm_filter.split()

        if norm_filter in norm_content:
            return True

        # sliding window over content
        n = len(filter_words)
        step = max(1, n // 20)
        for start in range(0, max(1, len(content_words) - n + 1), step):
            window = content_words[start:start + n]
            # cheap check first: skip windows sharing less than half the filter's words
            if len(set(window) & set(filter_words)) < 0.5 * len(set(filter_words)):
                continue

            if EDIT_DISTANCE.compute(window, filter_words) <= max_dist * len(filter_words):
                return True

    return False

def is_before_publication_cutoff(date_str, cutoff):
    return date_str < cutoff

def search_papers(query, filter_strings):
    OPENALEX_KEY = os.getenv("OPENALEX_KEY") 
    endpoint = "https://api.openalex.org/works"
    cutoff = "2025-05-18"
    limit = 10
    params = {
        "search": query, 
        "filter": [f"to_publication_date:{cutoff}", "has_content.grobid_xml:true"],
        "select": "id,display_name,publication_date,abstract_inverted_index,primary_location,has_content",
        "per_page": limit,
        "api_key": OPENALEX_KEY
    }

    MAX_RETRIES = 3
    for i in range(MAX_RETRIES):
        try:
            res = requests.get(endpoint, params=params, timeout=60)
            res.raise_for_status()
            break
        except Exception as e:
            print(f'OpenAlex API Error: {e}')
            if i == MAX_RETRIES-1:
                return []

            time.sleep(60)

    res_data = res.json().get("results", [])
    out = []
    for paper_data in res_data:
        title = paper_data.get("display_name") or ""
        inv_abs = paper_data.get("abstract_inverted_index") or {}
        abstract = get_abstract_from_inv(inv_abs)
        date = paper_data.get("publication_date") or ""
        paper_id = paper_data["id"].split("/")[-1]

        should_filter = contains_filter_string(title, filter_strings) | (not is_before_publication_cutoff(date, cutoff))
        if should_filter:
            continue

        out.append({
            "paper_id": paper_id,
            "date": date,
            "title": title,
        })

    return out

def get_metadata(paper_id):
    OPENALEX_KEY = os.getenv("OPENALEX_KEY") 
    endpoint = "https://api.openalex.org/works" + "/" + paper_id 
    cutoff = "2025-05-18"
    limit = 10
    params = {
        "select": "id,display_name,publication_date,abstract_inverted_index,primary_location,has_content",
        "api_key": OPENALEX_KEY
    }

    MAX_RETRIES = 3
    for i in range(MAX_RETRIES):
        try:
            res = requests.get(endpoint, params=params, timeout=60)
            res.raise_for_status()
            break
        except Exception as e:
            print(f'OpenAlex API Error: {e}')
            if i == MAX_RETRIES-1:
                return {}

            time.sleep(60)

    return res.json()

def read_abstract(paper_id, filter_strings):
    paper_data = get_metadata(paper_id)
    title = paper_data.get("display_name") or ""
    inv_abs = paper_data.get("abstract_inverted_index") or {}
    abstract = get_abstract_from_inv(inv_abs)
    date = paper_data.get("publication_date") or ""
    cutoff = "2025-05-18"
        
    should_filter = contains_filter_string(title, filter_strings) | contains_filter_string(abstract, filter_strings) | (not is_before_publication_cutoff(date, cutoff))
    if should_filter:
        return {}

    return {
        "paper_id": paper_id,
        "date": date,
        "title": title,
        "abstract": abstract,
    }

def xml_to_paragraphs(content):
    body = ET.fromstring(content)
    tei = "{http://www.tei-c.org/ns/1.0}"
    body = body.find(f".//{tei}text/{tei}body") #recursive search for text tag with a body child, tei provides namespace
    paragraphs = []
    if body is not None:
        for div in body.iter(f"{tei}div"):
            head = div.find(f"{tei}head")
            section = "".join(head.itertext()).strip() if head is not None else ""
            for p in div.findall(f"{tei}p"):
                text = " ".join("".join(p.itertext()).split())
                if not text:
                    continue

                paragraphs.append((section, text))

    return paragraphs

def paragraphs_to_markdown(paragraphs):
    by_section = {}
    for para in paragraphs:
        s, p = para
        arr = by_section.get(s, [])
        arr.append(p)
        by_section[s] = arr

    markdown = ""
    for k, v in by_section.items():
        markdown += f'# {k}\n\n'
        markdown += '\n\n'.join(v) + '\n\n'

    # set a hard cap so we don't have a very long file, at 8 chars per word and about 30k tokens (~20k words), we have a 160k char limit
    markdown = markdown[:160000]

    return markdown
    
def read_paper(paper_id, filter_strings):
    paper_data = get_metadata(paper_id)
    cutoff = "2025-05-18"
    title = paper_data.get("display_name") or ""
    inv_abs = paper_data.get("abstract_inverted_index") or {}
    abstract = get_abstract_from_inv(inv_abs)
    date = paper_data.get("publication_date") or ""
    has_content = paper_data.get("has_content") or {}
    has_grobid = has_content.get('grobid_xml', False)
    should_filter = contains_filter_string(title, filter_strings) | contains_filter_string(abstract, filter_strings) | (not is_before_publication_cutoff(date, cutoff)) | (not has_grobid) 
    if should_filter:
        return {}


    OPENALEX_KEY = os.getenv("OPENALEX_KEY") 
    endpoint = f"https://content.openalex.org/works/{paper_id}.grobid-xml"
    params = {
        "api_key": OPENALEX_KEY
    }

    MAX_RETRIES = 3
    for i in range(MAX_RETRIES):
        try:
            res = requests.get(endpoint, params=params, timeout=120)
            res.raise_for_status()
            break
        except Exception as e:
            print(f'OpenAlex API Error: {e}')
            if i == MAX_RETRIES-1:
                return {}

            time.sleep(60)

    paper_text = res.content
    paragraphs = xml_to_paragraphs(paper_text)

    # not really markdown but should still preserve some structure
    markdown = paragraphs_to_markdown(paragraphs)

    should_filter = contains_filter_string(markdown, filter_strings)
    if should_filter:
        return {}
    
    return {
        "paper_id": paper_id,
        "title": title,
        "content": markdown,
    }

def get_tools_list():
    tools = [
        {
            "type": "function",
            "name": "search_papers",
            "strict": True,
            "description": "Retrieves up to ten relevant papers by searching a query using the OpenAlex API. Results will not contain the manuscript being reviewed.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "A plain-text search query field",
                    },
                },
                "required": ["query"],
                "additionalProperties": False,
            },
        },
        {
            "type": "function",
            "name": "read_abstract",
            "strict": True,
            "description": "Retrieves the paper abstract using the OpenAlex API. Results will not contain the manuscript being reviewed.",
            "parameters": {
                "type": "object",
                "properties": {
                    "paper_id": {
                        "type": "string",
                        "description": "An OpenAlex works id",
                    },
                },
                "required": ["paper_id"],
                "additionalProperties": False,
            },
        },
        {
            "type": "function",
            "name": "read_paper",
            "strict": True,
            "description": "Retrieves the paper content from the OpenAlex API. Results will not contain the manuscript being reviewed.",
            "parameters": {
                "type": "object",
                "properties": {
                    "paper_id": {
                        "type": "string",
                        "description": "An OpenAlex works id",
                    },
                },
                "required": ["paper_id"],
                "additionalProperties": False,
            },
        },
    ]

    return tools

def call_tool(name, args, title, abstract):
    try:
        print(f'Calling tool: {name}')
        args = json.loads(args)
        if name == "search_papers":
            return json.dumps(search_papers(args["query"], [title]))

        if name == "read_abstract":
            return json.dumps(read_abstract(args["paper_id"], [title, abstract]))
        
        if name == "read_paper":
            return json.dumps(read_paper(args["paper_id"], [title, abstract]))

        return json.dumps({"error": f"Unknown tool {name}"})
    except Exception as e:
        return json.dumps({"error": str(e)})

# tag is something like \title{ or \abstract{
# WARNING: this will not work for all cases, if changing datasets implement a more robust version
def extract_title(tex):
    tag = "\\title{"
    _, suffix = tex.split(tag, 1)

    #find the appropriate closing curly brace for the tag
    open = 1
    for i, char in enumerate(suffix):
        if char == '{':
            open += 1
        elif char == '}':
            open -= 1

        if open == 0:
            break
    
    tag_content = suffix[:i].strip()

    context = get_default_latex_context_db()
    # add macros to be removed - this was specifically for EMNLP 2025, but should apply for others too and can be expanded
    context.add_context_category("title-cleanup", prepend=True, macros=[
        MacroSpec("thanks", "{"),
        MacroSpec("includegraphics", "[{"),
        MacroSpec("makebox", "[[{"),
        MacroSpec("raisebox", "{[[{"),
    ])

    nodes, _, _ = LatexWalker(tag_content, latex_context=context).get_latex_nodes()
    text = LatexNodes2Text(strict_latex_spaces='macros').nodelist_to_text(nodes)
    text = " ".join(text.split()).strip(" :")
    # this is a temp workaround for a specific paper
    if len(text) == 0 and "SwarmAgentic" in tex:
        text = "SwarmAgentic: Towards Fully Automated Agentic System Generation via Swarm Intelligence"

    return text

def extract_abstract(tex):
    open_tag = "\\begin{abstract}"
    close_tag = "\\end{abstract}"
    tex = tex.split(open_tag, 1)[1]
    tex = tex.split(close_tag, 1)[0]
    try:
        text = LatexNodes2Text(strict_latex_spaces='macros').latex_to_text(tex)
    except:
        text = tex
    return text.strip()

def add_tool_prompt(system_prompt):
    tool_text = textwrap.dedent("""
        # Literature Tools
        You can search the scientific literature published before this manuscript was submitted. You have access to the following tools:
        * search_papers: find related papers by query (returns ids, titles, dates). Limited to 10 calls.
        * read_abstract: read an abstract for a specific paper by its id. Limited to 5 calls.
        * read_paper: read the full text for a specific paper by its id. Limited to 1 call.

        These should be used to identify table-text weaknesses that may depend on prior work.
        """[1:]
    )

    return system_prompt + '\n' + tool_text
# -------------------------------------------------------------------------------------------------------------------------------------------------

def manuscript_iterator(project_data, sampling_details):
    for paper_id, error_id, data in project_data:
        meta_id = f'{paper_id}___{error_id}' #combined paper + error id
        for input_type in ['images', 'images_and_latex', 'latex']:
            meta_id_input = meta_id + '___' + input_type
            if input_type == 'images':
                paper_path = data['edited_pdf_path']
                req_data = prepare_image_req_data(paper_path)
            elif input_type == 'latex':
                paper_path = data['edited_latex_path']
                req_data = prepare_latex_req_data(paper_path)
            elif input_type == 'images_and_latex':
                paper_path_images = data['edited_pdf_path']
                paper_path_latex = data['edited_latex_path']
                req_data = prepare_images_and_latex_req_data(paper_path_images, paper_path_latex)

            if sampling_details:
                req_data = req_data | sampling_details

            if sampling_details.get("tools", False):
                filter_strings = []
                edited_latex_path = data['edited_latex_path']
                with open(edited_latex_path, "r") as fp:
                    content = fp.read()
                title = extract_title(content)
                abstract = extract_abstract(content)

                req_data["tools"] = {
                    'tool_list': get_tools_list(),
                    'call_tool':  lambda name, args, title=title, abstract=abstract: call_tool(name, args, title, abstract),
                    'max_tool_rounds': {'search_papers': 10, 'read_abstract': 5, 'read_paper': 1}
                }

                req_data['system_prompt'] = add_tool_prompt(req_data['system_prompt'])
                #req_data["call_tool"] = lambda name, args, title=title, abstract=abstract: call_tool(name, args, title, abstract)
                
            yield (meta_id_input, req_data)

def detect_weaknesses(config, model_id, input_file, output_file, cache_path):
    #for model_client in DETECTION_CLIENTS:
    task_id = config["TASK_ID"]
    model_info = config["TASK_MODELS_INFO"][model_id]
    model_client = ModelClient(*model_info[0])
    sampling_details = model_info[1]

    batch = False
    if "batch" in sampling_details and sampling_details["batch"] is not None:
        batch = sampling_details["batch"]

    project_data = []
    with open(input_file, 'rb') as fp:
        compiled_data = dill.load(fp)

        for project_id, error_id, compiled in compiled_data:
            if compiled['valid'] and compiled["edited_pdf_path"] is not None:
                project_data.append((project_id, error_id, compiled))

    req_iterator = manuscript_iterator(project_data, sampling_details)
    
    for meta_id, res in model_client.iterative_query(req_iterator, cache_file_path=cache_path, batch=False, retry_cached_empty_response=True):
        paper_id, error_id, input_type = meta_id.split('___')
        error_id = meta_id.split('___')[1]
        print(meta_id)
        res_dict = {
            'model_id': model_client.model_prefix_name,
            'task_id': task_id,
            'input_type': input_type,
            'response_text': res
        }

        for compiled in compiled_data:
            if compiled[0] == paper_id and compiled[1] == error_id:
                if 'model_responses' in compiled[2]:
                    compiled[2]['model_responses'].append(res_dict)
                else:
                    compiled[2]['model_responses'] = [res_dict]
                break

    with open(output_file, 'wb') as fp:
        dill.dump(compiled_data, fp)

if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        prog='Identify table-text weaknesses in manuscripts',
        description='Identify table-text weaknesses in a manuscript using the specified model',
    )

    parser.add_argument('config_filepath')
    parser.add_argument('model_id')
    parser.add_argument('input_file')

    args = parser.parse_args()

    config = importlib.import_module(args.config_filepath).CONFIG["DETECT_CONFIG"]
    model_id = args.model_id #model used to generate perturbations; model info must be in config for this task
    input_file = args.input_file #path to responses from perturbation step - don't actually use this info, just manuscript info

    detect_weaknesses(config, model_id, input_file)
