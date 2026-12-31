from utils.DataCollection.ProcessData import GetTrainingData
import repository.History as history
import config
from discord import app_commands
from discord.ext import commands
from utils.DataCollection.DiscordObjects import *
from paths import *
from external.VastClient import CloudMachine
from external.HuggingFaceCloud import download_huggingface_waifu_LORA, upload_huggingface_repo
from utils.PersonaCreation.LorasHandling import MergeLoras
import asyncio


class ConsentView(discord.ui.View):
    def __init__(self, target_id: int):
        super().__init__(timeout=300)
        self.target_id = target_id
        self.agreed = False

    async def interaction_check(self, interaction: discord.Interaction) -> bool:
        if interaction.user.id != self.target_id:
            await interaction.response.send_message("Only the target can answer.", ephemeral=True)
            return False
        return True

    @discord.ui.button(label="I agree", style=discord.ButtonStyle.success)
    async def agree(self, interaction: discord.Interaction, button: discord.ui.Button):
        self.agreed = True
        await interaction.response.defer()
        self.stop()

    @discord.ui.button(label="No", style=discord.ButtonStyle.danger)
    async def refuse(self, interaction: discord.Interaction, button: discord.ui.Button):
        await interaction.response.defer()
        self.stop()

class Train(commands.Cog):
    status_text = ""
    def __init__(self, bot):
        self.bot = bot
        self.raw_data = history.ScrapeMessages()
        self.waifuTarget: discord.Member
        self.sent: discord.Message | None = None

    def _parse_and_upload(self, ctx, raw_jsons_data, resetOutputDatabase, on_log):
        waifuTarget = self.waifuTarget
        db = history.Database(db_path=TRAINING_DATA_PATH)
        if resetOutputDatabase:
            on_log("dropped old waifu data")
            db.drop_all()
        #msgList newest first
        #messageList = [DiscordMessage.fromJSONstring(row[2]) for row in reversed(raw_jsons_data)]
        for channel_id, messages in raw_jsons_data.items():
            if channel_id not in config.ALLOWED_CHANNELS:
                print("skipping channel", channel_id)
                continue
            print(f"scraping in {channel_id}")
            messageList = [DiscordMessage.fromJSONstring(row["json_contents"]) for row in reversed(messages)]

            training_data = GetTrainingData(messageList, waifuTarget, db)
            training_data.execute(ctx)
        db.close()
        on_log("uploading to hugging face")
        upload_huggingface_repo()
        # upload to cloud machine
        self._save_id_reference()

        on_log("parsing completed")

    async def _set_up_data(self, ctx, limit : int | None, resetPrimaryDatabase : bool = False, resetOutputDatabase : bool = False):
        status = await self.raw_data.scrape(ctx, limit=limit, reset=resetPrimaryDatabase)
        self.sent = await ctx.channel.send(status)
        # raw_jsons_data is a dict of key = channel_id and value = lines
        raw_jsons_data = self.raw_data.readDB()
        await self.sent.edit(content="raw json data constructed")

        #parse and upload
        loop = asyncio.get_running_loop()
        def on_log(msg : str):
            sent = self.sent
            if sent is None:
                return
            asyncio.run_coroutine_threadsafe(sent.edit(content=msg), loop)
        await asyncio.to_thread(self._parse_and_upload, ctx, raw_jsons_data, resetOutputDatabase, on_log)

        await self.sent.edit(content="training data constructed")

    def _train_model_after_persona(self, on_log):
        #boot up a vast client
        on_log("launching cloud machine")
        machine = CloudMachine("RTX_3090", 20, 80, 0.4, self.waifuTarget.id)
        try:
            machine.rent_GPU_Instance()
            machine.wait_for_deployment()
            #machine.resume_instance(65272120)
            machine.run_training(on_log=on_log)
        except Exception as e:
            on_log(f"training failed: {e}")
            raise e
        finally:
            if machine.instance_id is not None:
                machine.close_Instance()
        #download the trained model
        download_huggingface_waifu_LORA(self.waifuTarget)
        on_log("LORAs created")
        merged = MergeLoras(self.waifuTarget)
        on_log("LORAs merged")
        #convert to gguf for llama on ROCm
        merged.convert_gguf()
        on_log("model.gguf created")

        #REMEMBER TO REBIND SELF.SENT

    def _save_id_reference(self):
        db_path = WAIFUS_DIR / f"IDReference/{self.waifuTarget.id}_{self.waifuTarget.name}_referenceTable.db"
        db = history.Database(db_path=db_path)
        table = history.Table(db=db, name="id_name", columns="""
                id              INTEGER NOT NULL,
                name            TEXT NOT NULL   
            """, reset=True)
        for key, value in GetTrainingData.usernameDict.items():
            table.save_to_db((key,value))
        db.commit()
        db.close()
    
    # @commands.command(name="waifufy")
    # @commands.max_concurrency(1)
    # async def TrainModel(self, ctx, waifuTarget: discord.Member):
    #     self.waifuTarget = waifuTarget
    #     historyLimit = None
    #     resetPrimaryDatabase = False
    #     resetOutputDatabase = True
    #     print (f"setting up pre train qLora data, limit={historyLimit}, reset output={resetOutputDatabase}")
    #     await self._set_up_data(ctx, historyLimit, resetPrimaryDatabase, resetOutputDatabase)
    #     await self.sent.edit(content="pretrained data ready, awaiting trainer")
    #
    #     loop = asyncio.get_running_loop()
    #     await self.sent.edit(content="training started")
    #     def on_log(msg : str):
    #         asyncio.run_coroutine_threadsafe(
    #             self.sent.edit(content=f"{msg.split("\n")[-1]}"),
    #             loop,
    #         )
    #     await asyncio.to_thread(self._train_model_after_persona, on_log)

    # inside your cog
    @commands.hybrid_command(name="waifufy", description="Train a model on a member")
    @app_commands.rename(waifuTarget="target")
    @commands.guild_only()
    @commands.max_concurrency(1)
    async def TrainModel(self, ctx, waifuTarget: discord.Member):
        await ctx.defer()

        view = ConsentView(waifuTarget.id)
        prompt = await ctx.send(
            f"{waifuTarget.mention}, do you agree to an AI persona being trained on your messages?",
            view=view,
        )
        await view.wait()
        await prompt.edit(view=None)
        if not view.agreed:
            await ctx.channel.send("No consent given, training cancelled.")
            return

        self.waifuTarget = waifuTarget
        historyLimit = None
        resetPrimaryDatabase = False
        resetOutputDatabase = True
        print(f"setting up pre train qLora data, limit={historyLimit}, reset output={resetOutputDatabase}")
        try:
            await self._set_up_data(ctx, historyLimit, resetPrimaryDatabase, resetOutputDatabase)

            # a normal channel message can still be edited after 15 minutes
            await self.sent.edit(content="pretrained data ready, training started")

            loop = asyncio.get_running_loop()

            def on_log(msg: str):
                last_line = msg.split("\n")[-1]
                if last_line:
                    asyncio.run_coroutine_threadsafe(self.sent.edit(content=last_line), loop)

            # await asyncio.to_thread(self._train_model_after_persona, on_log)
            # self.sent = None
            #
            await asyncio.to_thread(self._train_model_after_persona, on_log)
        except Exception:
            await ctx.channel.send(f"❌ {ctx.author.mention} training failed for {waifuTarget.display_name}.")
            raise
        else:
            await ctx.channel.send(f"✅ {ctx.author.mention} training for {waifuTarget.display_name} is complete!\nLaunch by using: summon + your waifu name.\nThis may take a minute or two")
        finally:
            self.sent = None

    @TrainModel.error
    async def _TrainModel_error(self, ctx, error):
        if isinstance(error, commands.MaxConcurrencyReached):
            await ctx.send("⏳ `waifufy` is already running. Try again later.... Current Status:")
            await self.TrainStatus(ctx)
            return
        raise error

    # @commands.command(name="status")
    # async def TrainStatus(self, ctx):
    #     if self.sent:
    #         new = await self.sent.channel.fetch_message(self.sent.id)
    #         old = self.sent
    #         self.sent = await ctx.send(new.content)
    #         await old.delete()
    #     else:
    #         await ctx.send("nothing is running currently..")
    @commands.hybrid_command(name="status", description="Show training status")
    async def TrainStatus(self, ctx):
        if not self.sent:
            await ctx.send("Nothing is running currently.", ephemeral=True)
            return

        old = self.sent
        current = await old.channel.fetch_message(old.id)
        self.sent = await ctx.channel.send(current.content)  # normal message, stays editable
        await old.delete()

        if ctx.interaction:  # slash commands need a reply
            await ctx.send("Status moved below.", ephemeral=True)


async def setup(bot):
    await bot.add_cog(Train(bot))
    