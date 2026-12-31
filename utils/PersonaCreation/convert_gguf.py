from paths import ROCmVENV, HOME
import subprocess

CONVERTER = HOME / "llama.cpp/convert_hf_to_gguf.py"
def convert_safetensors_to_gguf(model_dir : str, outfile : str, outtype="q8_0"):
    subprocess.run([
        str(ROCmVENV), str(CONVERTER), model_dir,
        "--outtype", outtype, "--outfile", outfile
    ], check=True)
    print("gguf converted")


# from paths import PROJECT_ROOT, WAIFUS_DIR
# modeldir = PROJECT_ROOT / "WaifuModels/Merged/6969_Revi"
# out = WAIFUS_DIR / "GGUF/6969_Revi_q8-0.gguf"
#
# convert_safetensors_to_gguf(str(modeldir), str(out))