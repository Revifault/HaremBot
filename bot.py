import discord
from discord.ext import commands
from huggingface_hub import login as hf_login
import config
from config import discord_token, huggingface_token
from pathlib import Path
import asyncio
from paths import WAIFUS_DIR
from utils.PersonaInterface import DiscordPrompting
from utils.PersonaInterface.DiscordPrompting import WaifuBot, WaifuWebhook
from rapidfuzz import fuzz

class AIHaremBot (commands.Bot):
    def __init__(self):
        intents = discord.Intents.default()
        intents.message_content = True  #type: ignore
        intents.guild_messages = True   #type: ignore
        intents.members = True
        super().__init__(command_prefix=commands.when_mentioned, intents=intents)
        self.HaremList = self._HaremList()
        self.activeWaifus = {}
        self._countdown_replyTasks = {}
        self._countdown_groupTask = {}
        self.currentRefTurn = {}

    def _HaremList(self):
        folder = Path(WAIFUS_DIR / "GGUF")
        models = list(folder.glob("*.gguf"))
        out = {}
        for model in models:
            key, value = model.stem.split("_", 1)
            out.setdefault(int(key), []).append(value)
        return out

    async def on_new_message(self, message : discord.Message):
        if not self.activeWaifus:
            return
        # if self._countdown_task is None or self._countdown_task.done():
        #     self._countdown_task = asyncio.create_task(self._countdown(message.channel))
        if message.author.bot:
            return
        for waifu in self.activeWaifus.values():
            await waifu.add_message(message)
        referenced = await DiscordPrompting.get_referenced(message)
        if referenced and referenced.author.bot:
            referencedWaifuID = DiscordPrompting.PromptWindow.read_id(referenced.content)
            if referencedWaifuID and int(referencedWaifuID) in self.activeWaifus:
                self.currentRefTurn[message.channel.id] = (message.author.id, referencedWaifuID)
                key = (message.channel.id, message.author.id)
                task = self._countdown_replyTasks.get(key)

                if task is None or task.done():
                    self._countdown_replyTasks[key] = asyncio.create_task(
                        self._countdownReply(channel= message.channel, waifu= self.activeWaifus[int(referencedWaifuID)], userMessage= message)
                    )
        elif not self.currentRefTurn.get(message.channel.id, None) or self.currentRefTurn[message.channel.id][0] != message.author.id:
            self.currentRefTurn[message.channel.id] = None
            task = self._countdown_groupTask.get(message.channel.id)
            if task is None or task.done():
                self._countdown_groupTask[message.channel.id] = asyncio.create_task(
                    self._countdownGroup(message.channel)
                )
        else:
            key = (message.channel.id, message.author.id)
            task = self._countdown_replyTasks.get(key)

            if task is None or task.done():
                self._countdown_replyTasks[key] = asyncio.create_task(
                    self._countdownReply(channel=message.channel, waifu=self.activeWaifus[int(self.currentRefTurn[message.channel.id][1])], userMessage=message)
                )

    async def _countdownReply(self, channel, waifu, userMessage):
        await asyncio.sleep(10)
        print("prompting directed reply")
        snapshotReply = list(waifu.replyWindow[channel.id][userMessage.author.id].messageList)
        if not snapshotReply:
            print("no reply messages")
            return
        replyText = await waifu.promptReply(snapshotReply)
        preview = userMessage.content[:50].replace("\n", " ")
        sentReply = await waifu.send_text(channel=channel,
            text=f"-# ↪ {userMessage.author.mention} [{preview or 'jump to message'}]({userMessage.jump_url})\n{replyText}"
        )
        sentReply.content = replyText
        waifu.replyWindow[channel.id][userMessage.author.id].updateWindow(sentReply)

    async def _countdownGroup(self, channel):
        await asyncio.sleep(10)                         # messages keep arriving meanwhile
        print("promting reply message")
        for waifu in self.activeWaifus.values():
            snapshotGroup = list(waifu.groupWindow[channel.id].messageList)      # event loop thread, no race
            if not snapshotGroup:
                print(f"no group messages for waifu {waifu.target.name}")
                continue
            groupText = await waifu.promptGroup(snapshotGroup)
            waifu.groupWindow[channel.id].updateWindow(await waifu.send_text(channel= channel, text= groupText))

    async def summon_listener(self, message, nickname):
        print("summon " + nickname)
        bestMatch = 0
        WaifuTarget = None
        async for member in message.guild.fetch_members(limit=None):
            if member.bot:
                continue
            if (candidate := fuzz.partial_ratio(member.display_name, nickname)) >= bestMatch:
                bestMatch = candidate
                WaifuTarget = member
            if (candidate := fuzz.partial_ratio(member.name, nickname)) >= bestMatch:
                bestMatch = candidate
                WaifuTarget = member

        if WaifuTarget is None:
            return
        if bestMatch < 50:
            print("not found")
            return
        if WaifuTarget.id not in self.HaremList:
            print("cant find this model")
            return
        await message.channel.send(f"launching {WaifuTarget.display_name}")
        waifu = WaifuBot(WaifuTarget)
        webhook = await WaifuWebhook.create(self, message.channel)
        waifu.addWebhook(message.channel.id, webhook)
        #await waifu.send_text(channel= message.channel, text= "debugging: hi")
        #self.activeWaifus[WaifuTarget.id] = waifu
        if WaifuTarget.id in self.activeWaifus:
            print("already running this model")
        elif len(self.activeWaifus) >= 1:
            _, bitch = self.activeWaifus.popitem()
            bitch.kill()
        self.activeWaifus[WaifuTarget.id] = waifu
        await waifu.launch(message)

    async def kill_waifus(self):
        for waifu in self.activeWaifus.values():
            waifu.kill()

    async def close(self):
        print("cleaning up...")
        await self.kill_waifus()
        print("cleanup done")

    async def setup_hook(self):
        await self.load_extension("cogs.general")
        await self.load_extension("cogs.TrainWaifu")
        print("Cogs loaded successfully.")

        guild = discord.Object(id=1231579583372066966)
        self.tree.copy_global_to(guild=guild)
        synced = await self.tree.sync(guild=guild)
        print("synced:", [c.name for c in synced])

if __name__ == '__main__':
    hf_login(token=huggingface_token)
    bot = AIHaremBot()
    idle_timers: dict[int, asyncio.Task] = {}
    IDLE_SECONDS = 300

    async def on_idle(channel):
        await channel.send("It's quiet in here... killing all waifu processes")
        await bot.kill_waifus()

    async def idle_countdown(channel):
        await asyncio.sleep(IDLE_SECONDS)
        idle_timers.pop(channel.id, None)
        await on_idle(channel)

    @bot.event
    async def on_ready():
        print(f'Logged in as {bot.user.name} - {bot.user.id}')
        print('message_content intent:', bot.intents.message_content)

    @bot.listen()
    async def on_message(message):
        if message.channel.id not in config.WAIFU_MESSAGE_CHANNEL:
            return

        # summon message is a temporary feature, replace this with slash commands later
        # dont include summon in message window so summon message goes last
        await bot.on_new_message(message)
        if message.author.bot or message.webhook_id:
            return
        summon = message.content.find("summon")
        if summon != -1 and summon + 7 < len(message.content):
            await bot.summon_listener(message, message.content[summon + 6:])

    @bot.listen("on_message")
    async def reset_idle_timer(message):
        if message.channel.id not in config.WAIFU_MESSAGE_CHANNEL:
            return
        if message.author.bot or message.webhook_id:
            return

        old = idle_timers.pop(message.channel.id, None)
        if old:
            old.cancel()
        idle_timers[message.channel.id] = asyncio.create_task(idle_countdown(message.channel))

    if discord_token is None:
        raise RuntimeError('DISCORD_TOKEN environment variable not set')
    if huggingface_token is None:
        raise RuntimeError('HUGGINGFACE_TOKEN environment variable not set')

    bot.run(discord_token)