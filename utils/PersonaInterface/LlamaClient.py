import subprocess
import openai
from discord import Member
from utils.DataCollection.DiscordObjects import Author
from paths import WAIFUS_DIR, LLAMA_SERVER
import urllib
import os
import time

class LlamaClient():
    def __init__(self,  WaifuTarget : Author | Member, quantization : str):
        self.WaifuTarget = WaifuTarget
        self.quantization = quantization
        self.llama_server = None

    def launch_llama_server(self):
        env = {**os.environ, "HSA_OVERRIDE_GFX_VERSION": "11.0.1"}
        model = next((WAIFUS_DIR / "GGUF").glob(f"{self.WaifuTarget.id}_*_{self.quantization}.gguf"), None)
        if model is None:
            raise FileNotFoundError(
                f"No {self.quantization} GGUF found for waifu {self.WaifuTarget.id}"
            )
        client_process = subprocess.Popen([
            str(LLAMA_SERVER), "-m", str(model),
            "-ngl", "99",
            "-c", "8192",
            "--port", "8080",
            "--jinja",
            "--reasoning", "off"
        ], env=env)
        self.llama_server = client_process
        self._wait_for_server(client_process)

    def terminate_session(self):
        self.llama_server.kill()

    @staticmethod
    def _wait_for_server(llama_server):
        start_time = time.time()
        while time.time() - start_time < 300:
            if llama_server.poll() is not None:
                raise RuntimeError(f"llama server exited with code {llama_server.returncode}")
            try:
                with urllib.request.urlopen("http://127.0.0.1:8080/health", timeout=5) as response:
                    if response.status == 200:
                        print("Llama server ready")
                        return True
            except (urllib.error.URLError, ConnectionResetError):
                time.sleep(2)
        raise TimeoutError("Timed out waiting for llama server")

    @staticmethod
    def prompt_message(message : list[dict]):
        client = openai.OpenAI(base_url="http://127.0.0.1:8080/", api_key="no-key-required")
        completion = client.chat.completions.create(
            model="local-model",
            # messages=[
            #     {"role": "system", "content": "You are replying directly to a message."},
            #     {"role": "user", "content": "revifault: nigger you're missing your shots"}
            # ],
            messages= message,
            stop=["\nuser", "<|im_end|>", "<|eot_id|>"],
            max_tokens= 800,
            temperature= 0.7,
            top_p= 0.9,
            frequency_penalty= 0.3,
            presence_penalty= 0.2,
            extra_body={
                "min_p" : 0.05,
            }
        )
        return(completion.choices[0].message.content)



if __name__ == "__main__":
    client = LlamaClient(Author(id=400291046816350218, name="revi", bot=False), "q8-0")
    client.launch_llama_server()
    messages = [
        {"role": "system", "content": "You are chatting in a group channel. Respond to the overall conversation."},
        {"role": "user", "content": f"revifault: Hi"},
    ]
    reply = client.prompt_message(messages)
    while True:
        userInput = input("type Q to quit")
        if userInput.lower() == "q":
            client.terminate_session()
            break