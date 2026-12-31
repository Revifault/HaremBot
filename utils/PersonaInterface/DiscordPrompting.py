import discord
from datetime import timedelta
from collections import deque
from collections import defaultdict
from discord.ext import commands
from utils.DataCollection.ProcessData import clean_up_message, countTokenSize
from utils.PersonaInterface.LlamaClient import LlamaClient
from paths import WAIFUS_DIR
import re
import asyncio
import sqlite3
from contextlib import closing

class WaifuWebhook:
    webhook_cache = {}
    @classmethod
    async def _get_webhook(cls, bot: commands.Bot, channel: discord.TextChannel) -> discord.Webhook:
        if channel.id in cls.webhook_cache:
            return cls.webhook_cache[channel.id]
        for wh in await channel.webhooks():
            if wh.user == bot.user:
                cls.webhook_cache[channel.id] = wh
                return wh
        wh = await channel.create_webhook(name="Relay")
        cls.webhook_cache[channel.id] = wh
        return wh

    @classmethod
    async def create(cls, bot : commands.Bot, channel : discord.TextChannel):
        webhook = await cls._get_webhook(bot, channel)
        return webhook

class PromptWindow:
    def __init__(self):
        self.messageList = deque()

    @classmethod
    def _format_prompt(cls, waifu : WaifuBot, messageList: list[discord.Message]):
        out = []
        for message in messageList:
            hidden_id = cls.read_id(message.content) or -1
            if message.webhook_id and int(hidden_id) == waifu.target.id:
                role = "assistant"
                message.content = cls._strip_id(message.content)
            elif message.author.bot:
                continue
            else:
                role = "user"
            content = clean_up_message(message)
            if not out or out[-1]["author"] != message.author:
                out.append({
                    "role": role,
                    "author": message.author,
                    "content": [content],
                })
            else:
                out[-1]["content"].append(content)

        activeChatters = set()
        outFormatted = []
        for outmsg in out:
            msg = "\n".join(outmsg["content"])
            if outmsg["author"].bot:
                content = msg
            else:
                authorName = waifu.referenceTable.get(outmsg["author"].id, outmsg["author"].name)
                activeChatters.add(authorName)
                content = f"{authorName}: {msg}"
            outFormatted.append({
                "role": outmsg["role"],
                "content": content,
            })
        return outFormatted, activeChatters

    ZERO, ONE, MARK = "\u200b", "\u200c", "\u2063"
    @classmethod
    def isWaifuMessage(cls, message : discord.Message, WaifuTarget : discord.Member):
        id = cls.read_id(message.content)
        return id and int(id) == WaifuTarget.id and message.author.bot

    @classmethod
    def hide_id(cls, user_id: int) -> str:
        bits = format(user_id, "064b")
        return cls.MARK + "".join(cls.ONE if b == "1" else cls.ZERO for b in bits) + cls.MARK

    @classmethod
    def read_id(cls, content: str) -> str:
        parts = content.split(cls.MARK)
        if len(parts) < 3:
            return ""
        bits = parts[-2]
        if len(bits) != 64 or set(bits) - {cls.ZERO, cls.ONE}:
            return ""
        return str(int("".join("1" if c == cls.ONE else "0" for c in bits), 2))

    HIDDEN = re.compile(f"{MARK}[{ZERO}{ONE}]{{64}}{MARK}")

    @classmethod
    def _strip_id(cls, content: str) -> str:
        return cls.HIDDEN.sub("", content)

class GroupWindow (PromptWindow):
    tokenLimit = 800
    def __init__(self, timeRange : int):
        super().__init__()
        self.range = timedelta(minutes=timeRange)

    def updateWindow(self, message: discord.Message):
        self.messageList.append(message)
        while self.range and self.messageList[-1].created_at - self.messageList[0].created_at > self.range:
            self.messageList.popleft()

    @classmethod
    def getPrompt(cls, messageList : list[discord.Message], waifu: WaifuBot):
        l = 0
        r = len(messageList)
        while l < r:
            center = (l+r)//2
            prompt = cls._format_prompt(waifu, messageList[center:])[0]
            if prompt:
                tokenCount = countTokenSize(prompt)
            else:
                tokenCount = 0
            if tokenCount > cls.tokenLimit:
                l = center+1
            else:
                r = center
        formatted, activeChatters = cls._format_prompt(waifu, messageList[l:])
        if formatted[0]["role"] == "assistant":
            formatted = formatted[1:]
        if formatted[-1]["role"] == "assistant":
            formatted = formatted[:-1]

        if len(activeChatters) > 1:
            return [{"role": "system", "content": "You are chatting in a group channel. Respond to the overall conversation."}] + formatted
        else:
            return [{"role": "system", "content": "You are replying directly to a message."}] + formatted

class ReplyWindow (PromptWindow):
    tokenLimit = 2000
    def __init__(self):
        super().__init__()

    def updateWindow(self, message: discord.Message):
        self.messageList.append(message)

    @classmethod
    def getPrompt(cls, messageList : list[discord.Message], waifu: WaifuBot):
        start = 0
        while start < len(messageList):
            prompt = cls._format_prompt(waifu, messageList[start:])[0]
            if prompt:
                tokenCount = countTokenSize(prompt)
            else:
                tokenCount = 0
            if tokenCount < cls.tokenLimit:
                break
            else:
                start = start+1
        formatted = prompt
        if formatted[-1]["role"] == "assistant":
            formatted = formatted[:-1]
        return [{"role": "system", "content": "You are replying directly to a message."}] + formatted


class WaifuBot:
    def __init__(self, WaifuTarget : discord.Member):
        self.replyWindow = defaultdict(lambda: defaultdict(ReplyWindow))
        self.groupWindow = defaultdict(lambda: GroupWindow(10))
        self.target = WaifuTarget
        self.client = LlamaClient(WaifuTarget, "q8-0")
        self.webhooks = {}
        self.referenceTable = self._read_reference_table(WaifuTarget)
        self.replyMode = defaultdict(lambda: defaultdict(bool))

    def addWebhook(self, channelID : int, webhook):
        self.webhooks[channelID] = webhook

    async def launch(self, message : discord.Message):
        summoner = message.author
        print("confirm summoning")
        await asyncio.to_thread(self.client.launch_llama_server)
        summonerName = self.referenceTable.get(summoner.id, summoner.name)
        messages = [
            {"role": "system", "content": "You are replying directly to a message."},
            {"role": "user", "content": f"{summonerName}: Hi"},
        ]
        startup = await asyncio.to_thread(self.client.prompt_message, messages)
        await self.send_text(message.channel, startup)

    async def add_message(self, message : discord.Message):
        channel = message.channel
        if ref := await get_referenced(message):
            if PromptWindow.isWaifuMessage(ref, self.target):
                self.replyMode[channel.id][message.author.id] = True
                msgList = self.replyWindow[channel.id][message.author.id].messageList
                i = 0
                while i <= len(msgList):
                    if i == len(msgList):
                        msgList.clear()
                    elif msgList[i] == ref:
                        while len(msgList) > i:
                            msgList.pop()
                        break
                    i += 1
                self.replyWindow[channel.id][message.author.id].updateWindow(ref)
                self.replyWindow[channel.id][message.author.id].updateWindow(message)
        elif self.replyMode[channel.id][message.author.id]:
            self.replyWindow[channel.id][message.author.id].updateWindow(message)
        else:
            for key in self.replyMode[channel.id]:
                self.replyMode[channel.id][key] = False
            self.groupWindow[channel.id].updateWindow(message)


    async def promptGroup(self, messageList : list[discord.Message]):
        messages = GroupWindow.getPrompt(messageList, self)
        return await asyncio.to_thread(self.client.prompt_message, messages)

    async def promptReply(self, messageList : list[discord.Message]):
        messages = ReplyWindow.getPrompt(messageList, self)
        return await asyncio.to_thread(self.client.prompt_message, messages)

    async def send_text(self, channel : discord.TextChannel, text : str):
        text = text + PromptWindow.hide_id(self.target.id)
        return await self.webhooks[channel.id].send(
            content=text,
            username= self.target.display_name,
            avatar_url= self.target.display_avatar.url,
            wait= True,
        )

    def kill(self):
        self.client.terminate_session()

    # async def promptGroup(self):
    #     groupChat = self._format_prompt(self.WaifuTarget, self.GroupWindow.messageList)
    #     messages = [{"role": "system", "content": "You are chatting in a group channel. Respond to the overall conversation."}] + groupChat
    #     return await asyncio.to_thread(LlamaClient.prompt_message, messages)
    #
    # async def promptReply(self, targetID : int):
    #     replyChat = self._format_prompt(self.WaifuTarget, self.ReplyWindow[targetID].messageList)
    #     messages = [{"role": "system", "content": "You are replying directly to a message."}] + replyChat
    #     return await asyncio.to_thread(LlamaClient.prompt_message, messages)

    @staticmethod
    def _read_reference_table(WaifuTarget: discord.Member) -> dict[int, str]:
        db_path = next((WAIFUS_DIR / "IDReference").glob(f"{WaifuTarget.id}_*_referenceTable.db"), None)
        if db_path is None:
            raise FileNotFoundError(f"No reference table found for waifu {WaifuTarget.id}")
        with closing(sqlite3.connect(db_path)) as conn:
            rows = conn.execute("SELECT id, name FROM id_name").fetchall()
        return dict(rows)  # {id: name}


async def get_referenced(message: discord.Message) -> discord.Message | None:
    ref = message.reference
    if ref is None or ref.message_id is None:
        return None  # nothing referenced

    if isinstance(ref.resolved, discord.Message):
        return ref.resolved  # already available, no API call
    if isinstance(ref.resolved, discord.DeletedReferencedMessage):
        return None  # original was deleted

    cached = ref.cached_message
    if cached is not None:
        return cached

    try:
        return await message.channel.fetch_message(ref.message_id)
    except discord.HTTPException:
        return None  # deleted, no permission, or request failed