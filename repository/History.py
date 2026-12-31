import sqlite3
import config
from utils.DataCollection.DiscordObjects import *
from collections import defaultdict
from paths import *

class Database:
    def __init__(self, db_path: str):
        self.connect = sqlite3.connect(db_path)
        self.connect.row_factory = sqlite3.Row
        self.connect.execute("PRAGMA journal_mode=WAL")

    def create_table (self, name : str, columns : str, reset : bool = False):
        if not name.isidentifier():
            raise ValueError(f"Invalid table name: {name}")
        if reset:
            self.connect.execute(f"DROP TABLE IF EXISTS {name}")
        self.connect.execute(f"CREATE TABLE IF NOT EXISTS {name} ({columns})")
        self.connect.commit()

    def drop_all(self):
        cur = self.connect.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"
        )
        for (name,) in cur.fetchall():
            self.connect.execute(f'DROP TABLE IF EXISTS "{name}"')
        self.connect.commit()

    def commit(self):
        self.connect.commit()

    def close(self):
        self.connect.close()

class Table:
    def __init__(self, db : Database, name : str, columns : str, reset : bool = False):
        self.db = db
        self.name = name
        self.columns = columns
        self.db.create_table(name, columns, reset)

    def commit(self):
        self.db.commit()

    def save_to_db(self, data : tuple):
        self.db.connect.execute(f"""
            INSERT OR IGNORE INTO {self.name} VALUES ({', '.join('?'*len(data))})
        """, (
            data
        ))

    def get_last_message_id(self, channel_id: int) -> int | None:
        cursor = self.db.connect.execute(
            f"SELECT MAX(message_id) FROM {self.name} WHERE channel_id = ?",
            (channel_id,)
        )
        row = cursor.fetchone()
        return row[0]

    def read_from_db(self, orderTerms : list[str] = ["channel_id"]):
        cursor = self.db.connect.cursor()
        orderTerms = ", ".join(orderTerms)
        cursor.execute(f"""
            SELECT *
            FROM {self.name}
            ORDER BY {orderTerms}
        """)

        byChannel = defaultdict(list)
        for row in cursor.fetchall():
            byChannel[row["channel_id"]].append(dict(row))
        return byChannel

    def reset(self):
        cur = self.db.connect.cursor()
        cur.execute(f'DROP TABLE IF EXISTS "{self.name}"')
        cur.execute(f'CREATE TABLE "{self.name}" ({self.columns})')
        self.db.commit()
        self.db.connect.execute("VACUUM")

    def close(self):
        self.db.connect.close()

class ScrapeMessages:
    def __init__(self, reset : bool = False):
        self.__db = Database(db_path=MESSAGE_HISTORY_PATH)
        self.table = Table(db=self.__db, name="messages", columns="""
            message_id      INTEGER NOT NULL,
            channel_id      INTEGER NOT NULL,
            json_contents   TEXT
        """,                              
        reset=reset)
    
    async def scrape(self, ctx, limit = None, reset = True) -> str:
        if reset:
            self.table.reset()
        total = 0

        for channel in ctx.guild.text_channels:
            if channel.id not in config.ALLOWED_CHANNELS:
                continue
            perms = channel.permissions_for(ctx.guild.me)
            if not (perms.view_channel and perms.read_message_history):
                await ctx.send(f"Skipping {channel.mention} (no access)")
                continue

            last_id = self.table.get_last_message_id(channel.id)
            after = discord.Object(id=last_id) if last_id else None

            count = 0
            try:
                async for message in channel.history(limit=limit, after=after, oldest_first=False):
                    if message.author.bot:
                        continue
                    
                    message_data = DiscordMessage.constructJSON(message)
                    self.table.save_to_db((message.id, channel.id, message_data))
                    
                    count += 1
                    if count % 500 == 0:
                        self.table.commit()
            finally:
                self.table.commit()
            total+=count
        return f"Finished! Added {total} new messages to database."

    def readDB(self):
        return self.table.read_from_db(["channel_id", "message_id"])

    