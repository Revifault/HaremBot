from datetime import datetime
from dataclasses import dataclass
import discord
import json

@dataclass (eq=False)
class Author:
    id : int
    bot : bool
    name : str
    @classmethod
    def fromDiscord(cls, dcAuthor : discord.Member):
        return cls(id=dcAuthor.id, bot=dcAuthor.bot)

    def __eq__(self, other):
        if isinstance(other, (discord.Member,discord.User,Author)):     # type: ignore
            return self.id == other.id
        if other is None: return False
        raise ValueError("cant compare")

@dataclass
class Channel:
    id : int
    name : str

@dataclass
class Reference:
    message_id : int

@dataclass
class DiscordMessage:
    id : int
    channel : Channel
    author : Author
    clean_content : str | None
    content : str | None
    created_at : datetime
    reference : Reference | None = None

    @staticmethod
    def constructJSON(message: discord.Message):
        data = {
            "id" : message.id,
            "channel" : {
                "id" : message.channel.id,
                "name" : message.channel.name
                },
            "author" : {
                "id" : message.author.id,
                "bot" : message.author.bot,
                "name" : message.author.name
                },
            "clean_content" : message.clean_content,
            "content" : message.content,
            "created_at" : message.created_at.isoformat(),
            "reference" : {
                "message_id" : message.reference.message_id
                } if message.reference else None
        }
        return json.dumps(data)

    @classmethod
    def fromJSONstring(cls, js : str):
        data = json.loads(js)
        authorData = Author(id=data["author"]["id"], bot=data["author"]["bot"], name=data["author"]["name"])
        referenceData = Reference(message_id=data["reference"]["message_id"]) if data["reference"] and data["reference"]["message_id"] else None
        channelData = Channel(id=data["channel"]["id"],name=data["channel"]["name"])
        return cls(
            id=data["id"],
            channel=channelData,
            author=authorData,
            clean_content=data["clean_content"],
            content=data["content"],
            created_at=datetime.fromisoformat(data["created_at"]),
            reference=referenceData
        )