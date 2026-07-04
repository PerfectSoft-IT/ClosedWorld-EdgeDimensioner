import os
import logging
import requests
from typing import List

# Initialize the module-level logger
logger = logging.getLogger(__name__)

def download_huggingface_dataset(edition: str, warehouse_id: int, output_dir: str) -> None:
    """
    Downloads spatial ground truth and calibration files from the NVIDIA HuggingFace repository.

    Args:
        edition (str): The AI City Challenge edition (e.g., "MTMC_Tracking_2026").
        warehouse_id (int): The integer ID of the warehouse (e.g., 0).
        output_dir (str): The local directory path where files will be saved.

    Raises:
        requests.exceptions.RequestException: If the download request fails.
    """
    warehouse_folder: str = f"Warehouse_{warehouse_id:03d}"
    base_url: str = f"https://huggingface.co/datasets/nvidia/PhysicalAI-SmartSpaces/resolve/main/{edition}/train/{warehouse_folder}/"
    
    files_to_download: List[str] = [
        "calibration.json",
        "ground_truth.json",
        "map.png"
    ]
    
    os.makedirs(output_dir, exist_ok=True)
    logger.info(f"Initiating download pipeline: {edition} -> {warehouse_folder}")
    
    for file_name in files_to_download:
        target_path: str = os.path.join(output_dir, file_name)
        
        if os.path.exists(target_path):
            logger.info(f"File '{target_path}' already exists. Skipping download.")
            continue
            
        logger.info(f"Downloading '{file_name}' to '{target_path}'...")
        
        try:
            response = requests.get(base_url + file_name)
            response.raise_for_status()
            
            with open(target_path, 'wb') as f:
                f.write(response.content)
            logger.info(f"Saved '{target_path}'.")
            
        except requests.exceptions.HTTPError as err_http:
            logger.error(f"HTTP Error: Failed to download '{file_name}'. URL: {base_url + file_name}")
            raise err_http
        except requests.exceptions.RequestException as err_net:
            logger.error(f"Network Error: Failed to download '{file_name}'.")
            raise err_net