import subprocess
import os
from paths import WAIFUS_DIR, LLAMA_SERVER
from utils.DataCollection.DiscordObjects import Author
from discord import Member

env = {**os.environ, "HSA_OVERRIDE_GFX_VERSION": "11.0.1"}
def run(WaifuTarget : Author | Member, quantization : str = "q8-0"):
    model = WAIFUS_DIR/ f"GGUF/{WaifuTarget.id}_{WaifuTarget.name}_{quantization}.gguf"
    # ./build/bin/llama-server -m "/mnt/d/path/to/your-model.gguf" -ngl 99 -c 8192 --jinja
    subprocess.run([
        str(LLAMA_SERVER), "-m", str(model),
        "-ngl", "99",
        "-c", "8192",
        "--port", "8080",
        "--reasoning", "off",
        "--jinja"
    ], check=True, env=env)

if __name__ == "__main__":
    run(Author(id=299086647205691393, name="esdeathgod", bot=False))