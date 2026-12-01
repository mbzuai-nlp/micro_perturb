#!/bin/bash

#python latex_s3_downloader.py -e emnlp_2025 -t ./target_list.txt -m ./emnlp_2025/arxiv_metadata.json -o /Volumes/Data Backup/arxiv/
#python latex_s3_downloader.py -e emnlp_2025 -t ./required_list.txt -m ./emnlp_2025/arxiv_metadata.json --output_dir="/Volumes/Data Backup/arxiv/"

#python metadata_collector.py -e emnlp_2025 -u https://aclanthology.org/events/emnlp-2025/ -mc 1810 -fc 1406
#python latex_s3_downloader.py -e emnlp_2025 -t ./required_list.txt -m ./emnlp_2025/arxiv_metadata.json --output_dir="./workspace/arxiv_sources/"

#uv run python metadata_collector.py -e acl_2026 -u https://aclanthology.org/events/acl-2026/ -mc 2223 -fc 2164
#uv run python latex_s3_downloader.py -e acl_2026 -t required_list_acl_2026.txt -m ./acl_2026/arxiv_metadata.json --output_dir="./acl_2026/arxiv_sources/"
uv run python latex_s3_downloader.py -e acl_2026 -t required_list_acl_2026.txt -m ./acl_2026/arxiv_metadata.json --output_dir="/Volumes/Data Backup/arxiv_sources_acl_2026/"