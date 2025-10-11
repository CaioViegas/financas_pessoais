import sys
import kagglehub
import shutil
import pandas as pd
import logging
from pathlib import Path
from typing import List

sys.path.append(str(Path(__file__).resolve().parent.parent.parent))

from configs import paths  
from src.utils.dataset_describer import describe_dataset
from src.etl.load import save_data

log_dir = paths.LOGS_DIR
log_dir.mkdir(parents=True, exist_ok=True)
log_file = log_dir / "dataset_download.log"

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)

if not logger.handlers:
    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)
    console_formatter = logging.Formatter("%(asctime)s - %(levelname)s - %(message)s")
    console_handler.setFormatter(console_formatter)

    file_handler = logging.FileHandler(log_file)
    file_handler.setLevel(logging.INFO)
    file_handler.setFormatter(console_formatter)

    logger.addHandler(console_handler)
    logger.addHandler(file_handler)

def extract_data(slug: str, file_extension: str = ".csv", generate_eda: bool = True) -> List[Path]:

    raw_dir = paths.RAW_DIR
    raw_dir.mkdir(parents=True, exist_ok=True)
    saved_files: List[Path] = []

    try:
        logger.info(f"Starting download for dataset: '{slug}'")
        dataset_path = Path(kagglehub.dataset_download(slug))

        if not dataset_path.exists():
            raise FileNotFoundError(f"Kaggle download failed: {dataset_path} not found.")

        csv_files = list(dataset_path.glob(f"*{file_extension}"))
        if not csv_files:
            logger.warning(f"No files with extension '{file_extension}' found in {dataset_path}.")
            return []

        for file in csv_files:
            dest_file = raw_dir / file.name
            shutil.copy(file, dest_file)
            saved_files.append(dest_file)
            logger.info(f"File copied to raw directory: {dest_file.name}")

            try:
                df = pd.read_csv(dest_file)
                if df.empty:
                    logger.warning(f"Empty DataFrame detected: {file.name}")
                    continue

                if generate_eda:
                    logger.info(f"Running EDA summary for: {file.name}")
                    describe_dataset(df, name=file.stem, display=False)

                save_data(df, save_dir=raw_dir, base_filename=file.stem)
                logger.info(f"Saved processed version of {file.name}")

            except pd.errors.EmptyDataError:
                logger.error(f"Empty CSV: {file.name} - could not read contents.")

            except pd.errors.ParserError as e:
                logger.error(f"Parsing error in {file.name}: {e}")

            except Exception as e:
                logger.error(f"Error while processing {file.name}: {e}", exc_info=True)

    except Exception as e:
        logger.error(f"Dataset download failed for '{slug}': {e}", exc_info=True)

    finally:
        if "dataset_path" in locals() and dataset_path.exists():
            shutil.rmtree(dataset_path, ignore_errors=True)
            logger.info(f"Temporary directory removed: {dataset_path}")

        logger.info(f"Download process completed for: '{slug}'")
        logger.info(f"Files saved: {len(saved_files)}")

    return saved_files

if __name__ == "__main__":
    extract_data("miadul/personal-finance-ml-dataset", generate_eda=True)