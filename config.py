ALLOWED_CHANNELS = {
    1455909384961003734,            #main chat
    #1577093110834397244,           #testing the bot
    1231579584743604245,             #pictures
    1529308335264895026,             #milk tea
    1549269805876650094,             #pubg
    1499077101813371010,            #VR Chat
    1231579584743604245,             #pictures
    1465359787729621124,            #NSFW
}
WAIFU_MESSAGE_CHANNEL = {
    1577093110834397244             #testing the bot
}
CLOUD_COMPUTING_REQUIREMENTS = [
"transformers", "datasets", "peft", "trl", "bitsandbytes", "accelerate", "brotli>=1.2.0", "huggingface_hub[cli]"
]

import os
from dotenv import load_dotenv
load_dotenv()
discord_token = os.getenv('DISCORD_TOKEN')
huggingface_token = os.getenv('HUGGINGFACE_TOKEN')
Base_Model = "huihui-ai/Huihui-Qwen3.5-9B-abliterated"
reply_chain_cols = """
            id              INTEGER PRIMARY KEY AUTOINCREMENT,
            channel_id      INTEGER NOT NULL,
            channel_name    TEXT NOT NULL,
            json_contents   TEXT NOT NULL            
        """
sliding_window_cols = """
            id              INTEGER PRIMARY KEY AUTOINCREMENT,
            channel_id      INTEGER NOT NULL,
            channel_name    TEXT NOT NULL,
            overlap_id      INTEGER NOT NULL,
            json_contents   TEXT NOT NULL            
        """