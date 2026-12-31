from huggingface_hub import HfApi, create_repo, HfFileSystem, list_repo_tree, RepoFolder
from huggingface_hub import login as hf_login
from utils.DataCollection.DiscordObjects import Author
from paths import *
from config import huggingface_token
from discord import Member
from utils.DataCollection.DatasetLoader import LoadProcessedData
from pathlib import Path

repo_id = "minhphamtdn2310/HaremBot"
api = HfApi(token=huggingface_token)
hf_login(token=huggingface_token)
fs = HfFileSystem(token=huggingface_token)


def upload_huggingface_repo():
    create_repo(repo_id=repo_id, repo_type="dataset", private=True, exist_ok=True)
    processeddata = LoadProcessedData()
    processeddata.cloud_upload_wrap()
    print("uploading huggingface repo")
    api.upload_folder(
        folder_path=f"{CLOUD_DATA_DIR}/upload/",
        path_in_repo="data",
        repo_id=repo_id,
        repo_type="dataset",
    )
    api.upload_file(
        path_or_fileobj=f"{PROJECT_ROOT}/utils/PersonaCreation/TrainModel.py",
        path_in_repo="utils/TrainModel.py",
        repo_id=repo_id,
        repo_type="dataset",
    )
    print("completed")
    processeddata.db.close()

def download_huggingface_waifu_LORA(WaifuTarget: Author | Member):
    entries = list_repo_tree(
        repo_id=repo_id,
        path_in_repo="results",
        repo_type="dataset",
        token=huggingface_token,
    )
    target_folder = None
    for entry in entries:
        if isinstance(entry, RepoFolder):
            folder_name = entry.path.split("/", 1)[-1]
            if folder_name.split("_", 1)[0] == str(WaifuTarget.id):
                target_folder = f"{entry.path}/final"
                break

    if target_folder is None:
        raise FileNotFoundError(f"No LoRA for id={WaifuTarget.id} in results/")

    local_dest = Path(f"{WAIFUS_DIR}/Loras/{WaifuTarget.id}_{WaifuTarget.name}/final")
    local_dest.mkdir(parents=True, exist_ok=True)
    hf_fs_path = f"datasets/{repo_id}/{target_folder}"

    for item in fs.ls(hf_fs_path, detail=True):
        if item["type"] == "file":
            filename = Path(item["name"]).name
            fs.get(item["name"], str(local_dest / filename))

if __name__ == "__main__":
    download_huggingface_waifu_LORA(Author(name="Revi2.0", id=6969, bot=False))