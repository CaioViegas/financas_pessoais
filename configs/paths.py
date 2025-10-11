from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = PROJECT_ROOT / 'data'

PROCESSED_DIR = DATA_DIR / 'processed'

RAW_DIR = DATA_DIR / 'raw'

##########################################

TRANSFORMED_DIR = DATA_DIR / 'transformed'

LOGS_DIR = PROJECT_ROOT / 'logs'

MODELS_DIR = PROJECT_ROOT / 'models'

NOTEBOOKS_DIR = PROJECT_ROOT / 'notebooks'

SCRIPTS_DIR = PROJECT_ROOT / 'scripts'

##########################################

SRC_DIR = PROJECT_ROOT / 'src'

ETL_DIR = SRC_DIR / 'etl'

UTILS_DIR = SRC_DIR / 'utils'

##########################################

TESTS_DIR = PROJECT_ROOT / 'tests'