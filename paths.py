from pathlib import Path
import os

HOME = Path.home()
PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / "data"
CLOUD_DATA_DIR = DATA_DIR / "cloud_computing"
WAIFUS_DIR = PROJECT_ROOT / "WaifuModels"
MESSAGE_HISTORY_PATH = os.path.join(PROJECT_ROOT, DATA_DIR, "raw_data.db")
ID_NAME_REFERENCE_PATH = os.path.join(PROJECT_ROOT, DATA_DIR, "id_name_dict.db")
TRAINING_DATA_PATH = os.path.join(DATA_DIR, "training_data.db")
ROCmVENV = HOME / ".virtualenvs/HaremBot-convert_gguf/bin/python"
LLAMA_CLI = HOME / "llama.cpp/build/bin/llama-cli"
LLAMA_SERVER = HOME / "llama.cpp/build/bin/llama-server"