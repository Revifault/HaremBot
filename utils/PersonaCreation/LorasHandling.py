from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
from utils.DataCollection.DiscordObjects import Author
from discord import Member as discordMember
from paths import *
from config import Base_Model
from utils.PersonaCreation import convert_gguf


class MergeLoras:
    def __init__(self, WaifuTarget : Author | discordMember):
        self.WaifuTarget = WaifuTarget
        self.lora_dir = f"{WAIFUS_DIR}/Loras/{WaifuTarget.id}_{WaifuTarget.name}/final"
        self.out_dir = f"{WAIFUS_DIR}/Merged/{WaifuTarget.id}_{WaifuTarget.name}/final"
        self._merge()

    def _merge(self):
        base = AutoModelForCausalLM.from_pretrained(
            Base_Model,
            torch_dtype="auto",
            device_map="cpu",
            low_cpu_mem_usage=True,
        )
        model = PeftModel.from_pretrained(base, self.lora_dir).merge_and_unload()
        model.save_pretrained(self.out_dir, max_shard_size="4GB")
        AutoTokenizer.from_pretrained(Base_Model).save_pretrained(self.out_dir)
        print("Lora merging completed!")

    def convert_gguf(self):
        outfile = f"{WAIFUS_DIR}/GGUF/{self.WaifuTarget.id}_{self.WaifuTarget.name}_q8-0.gguf"
        convert_gguf.convert_safetensors_to_gguf(model_dir=self.out_dir, outfile=outfile)

if __name__ == "__main__":
    execute = MergeLoras(Author(6969, False, "Revi2"))
    execute.convert_gguf()
    pass
