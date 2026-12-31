# HaremBot

This is a Discord Bot that collects past messages sent by members in a Discord server and then trains an AI persona based on whoever was chosen from that pool of members. The trained Persona will then be available as a .gguf file, which is hosted on a llama-server. Users can interact with the model by texting on the designated Discord text channel. This model will appear as the targeted user by using webhooks to impart their display name and profile picture.

## Setup

```bash
pip install -r requirements.txt
```
Then follow the llama-cpp installation instructions. 
This repo's codebase runs .gguf models on an AMD 7800XT machine. If your machine is different, you will need to edit the "command line arguments" in LlamaClient.py file to fit your machine

Set these environment variables:
- `DISCORD_TOKEN`
- `HUGGINGFACE_TOKEN`
- `VAST_AI_API_KEY`
VAST_AI is a cloud computing solution that this project was based on. If your machine meets the requirements to train your own AI, you can skip this VastClient step and run TrainModel.py directly on your own machine

## Run

```bash
python bot.py
```

Here are a couple of screenshots of the bot running:

- run training command:

<img width="293" height="196" alt="image" src="https://github.com/user-attachments/assets/b2089d52-5d50-493e-84e2-7d5940b37770" />

- prompt asking for consent:

<img width="588" height="114" alt="{6FA92557-DC31-4915-B4D3-363F3540BC4D}" src="https://github.com/user-attachments/assets/7abfc3b4-0cfc-482d-86ec-3a88213a8005" />

- training status (updated every 15 seconds of snapshots sent from cloud training machine via ssh):

<img width="519" height="80" alt="{E96109BB-1A09-4046-AF00-46FD54499B75}" src="https://github.com/user-attachments/assets/67238f43-2d41-4258-89fc-3bd8eab64409" />

- demo (you can summon someone either by their username or server nickname):

<img width="952" height="1039" alt="{35EBF04C-B61E-405D-9F6C-3485E9F52185}" src="https://github.com/user-attachments/assets/b9ebdace-4c79-4708-ac52-5ef5bd585b62" />


