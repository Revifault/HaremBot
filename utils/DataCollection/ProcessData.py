import discord
import json
import datetime
import re

import config
from utils.DataCollection import DiscordObjects
from repository import History as history, History
from transformers import AutoTokenizer
from config import Base_Model

tokenizer = AutoTokenizer.from_pretrained(Base_Model)

def countTokenSize(messages : list):
    try:
        input_ids = tokenizer.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=False,
            return_dict=False,
        )
    except Exception:
        import traceback
        traceback.print_exc()
        print("Failed on:", messages)
        raise
    tokenCount = len(input_ids)
    return tokenCount


class MessageGroup:
    def __init__(self, originIndex : int, originID : int, author : discord.abc.User):
        if originIndex is None:
            raise ValueError ("No message origin id in class initializer MessageGroup")
        self.originIndex = originIndex
        self.originMessageID = originID
        self.author = author
        self.messages : list[tuple[int, DiscordObjects.DiscordMessage]] = []

    def addMessage(self, index : int, message : DiscordObjects.DiscordMessage):
        self.messages.append((index, message))

    def combineAll(self, newestFirst : bool = False):
        ordered = self.messages
        if newestFirst == (ordered[0][1].id < ordered[-1][1].id):
            ordered = ordered[::-1]
        return "\n".join(text for _,msg in ordered if (text:=clean_up_message(msg)))

    def __eq__(self, other : object)->bool:
        if not isinstance(other, MessageGroup):
            return NotImplemented
        return self.originIndex == other.originIndex

def find_message_index(messageList : list, messageID : int):
    #binary search (list is sorted newest -> oldest, i.e. largest id first)
    l = 0
    r = len(messageList)
    while l < r:
        center = (l + r) // 2
        if messageID < messageList[center].id:
            l = center + 1
        else:
            r = center

    if l < len(messageList) and messageList[l].id == messageID:
        return l
    return None

def group_message_branch_edge(messageList : list, index : int):
    author = messageList[index].author
    child = MessageGroup(index,messageList[index].id, author)
    while 0 <= index and messageList[index].author == author:
        child.addMessage(index, messageList[index])
        index -= 1
        if index != -1 and messageList[index].reference:
            break
    return child

def group_message_branch_parent(messageList : list, index : int):
    author = messageList[index].author
    originalIndex = index
    while index < len(messageList) and messageList[index].author == author:
        message = messageList[index]
        index += 1

        if message.reference:
            break
    index -= 1
    child = MessageGroup(index,messageList[index].id, author)
    for i in range(index, originalIndex-1, -1):
        child.addMessage(i, messageList[i])
    parentIndex = find_message_index(messageList, messageList[index].reference.message_id) if messageList[index].reference else None
    if parentIndex is None:
        return child
    targetParent = messageList[parentIndex].author
    index = originalIndex-1
    while index >= 0:
        if messageList[index].author != author:
            if messageList[index].author != targetParent:
                return child
            break
        elif messageList[index].reference is not None:
            break
        index -= 1        
    for i in range(originalIndex-1, index, -1):
        child.addMessage(i, messageList[i])
    return child

def clean_up_message(message : DiscordObjects.DiscordMessage):
    #if not in sub def then replace with "" empty string
    substitutionDefinitions ={
        "[emote]" : lambda raw_emoji : raw_emoji.group(0).split(":")[1],
        "[a_emote]" : lambda raw_emoji : raw_emoji.group(0).split(":")[1],
    }

    bot_prefixes = ["!", "?", "$", ">>", "rpg ", "k!", "s!"]
    substitutes = [
        (re.compile(r"https?://\S+|www\.\S+"),                                              "[url]"),
        (re.compile(r"<:([^:\s]+):[0-9]+>"),                                                "[emote]"),
        (re.compile(r"<a:([^:\s]+):[0-9]+>"),                                               "[a_emote]"),
        #re.compile for channel mentions
        #(re.compile(r"(?<!\S)@[\w.]{1,31}\w"),                                             "[mention]"),
        (re.compile(r"<t:-?\d+(?::[tTdDfFR])?>"),                                           "[unix_timestamp]"),
        (re.compile(r"</[\w-]+(?: [\w-]+){0,2}:\d+>"),                                      "[slash_command]"),
        (re.compile(r"^(?:" + "|".join(map(re.escape, bot_prefixes)) + r")[a-zA-Z_-]+"),    "[bot_command]" ),
    ]

    text = message.clean_content or ""
    for pattern, replacement in substitutes:
        text = pattern.sub(substitutionDefinitions.get(replacement,""), text)
    return " ".join(text.split())

class GetTrainingData():
    overlapIDStack = [1]
    usernameDict = {}

    def __init__(self, message_list : list[DiscordObjects.DiscordMessage], waifuTarget : discord.Member, db : History.Database):
        self.db = db
        self.replyChainTable = history.Table(db=db, name="reply_chain", columns=config.reply_chain_cols, reset=False)
        self.slidingWindowTable = history.Table(db=db, name="sliding_window", columns=config.sliding_window_cols, reset=False)
        self.waifuTarget = waifuTarget
        self.message_list = message_list
        self.timeWindowMax = datetime.timedelta(minutes=10)
        self.tokenLimit = 800
        self.overlap = 2                                   # number of turns to overlap

    def cog_unload(self):
        self.db.commit()
        self.db.connect.close()

    #REMINDER TO HANDLE CONSECUTIVE MESSAGES AFTER A REPLY -> resolved
    @staticmethod
    def _trim_turn(turns : list):
        if turns and turns[0]["role"] == "assistant":
            turns = turns[1:]
        if turns and turns[-1]["role"] == "user":
            turns = turns[:-1]
        return turns

    @classmethod
    def _make_json_turn_base_conversation(cls, messageList : list[DiscordObjects.DiscordMessage], waifuTarget : discord.Member):
        #handle assistant first turns and empty messages
        #start = 0
        #while (start < len(messageList) and (messageList[start].author == waifuTarget or not messageList[start].content)):
        #    start += 1
        #disabled due to reverse list
        out = []
        prevAuthor = None
        for message in reversed(messageList):
            #empty messages and bot messages
            message.clean_content = clean_up_message(message)
            clean_content = message.clean_content
            author = message.author
            if not clean_content or author.bot:
                continue
            cls.usernameDict[author.id] = cls.usernameDict.get(author.id, author.name)
            if author == waifuTarget:
                role = "assistant"
            else:
                role = "user"
                if author != prevAuthor:
                    clean_content = f"{cls.usernameDict[author.id]}: {clean_content}"
            prevAuthor = author
            if not out or out[-1]["role"] != role:
                out.append({"role": role, "content": [clean_content]})
            else:
                out[-1]["content"].append(clean_content)
        for turn in out:
            turn["content"] = "\n".join(turn["content"])
        if out:
            return GetTrainingData._trim_turn(out)
        return None

    @classmethod
    def _make_json_turn_reply_chain(cls, replyChain : list[MessageGroup], waifuTarget : discord.Member):
        out = []
        prevAuthor = None
        for messages in reversed(replyChain):
            #combine messages in message objects
            clean_content = messages.combineAll()
            author = messages.author
            #empty messages and bot messages
            if not clean_content or author.bot:
                continue
            cls.usernameDict[author.id] = cls.usernameDict.get(author.id, author.name)
            if author == waifuTarget:
                role = "assistant"
            else:
                role = "user"
                if author != prevAuthor:
                    clean_content = f"{cls.usernameDict[author.id]}: {clean_content}"
            prevAuthor = author
            tempDict = {
                "role" : role,
                "content" : clean_content
            }
            if out and out[-1]["role"] == role:
                out[-1]["content"] += f"\n{tempDict["content"]}"
            else:
                out.append(tempDict)
        if out:
            return GetTrainingData._trim_turn(out)
        return None   

    def _overlapHandling(self, l: int, left: int, right: int, messageList: list, waifuTarget: discord.Member):
        overlappingTiers = {}
        idx = l - 2
        prevTurn = 0
        turnCount = 0
        while idx >= right:
            currentTurn = 1 if messageList[idx].author == waifuTarget else 0
            if currentTurn != prevTurn:
                if currentTurn == 0:
                    if turnCount == self.overlap:
                        break
                    overlappingTiers[turnCount] = idx + 1
                turnCount += currentTurn
                prevTurn = currentTurn
            idx -= 1
        right = idx + 1

        def too_far():
            return (messageList[right].created_at - messageList[left].created_at) > self.timeWindowMax

        while too_far():
            overlap_idx = None
            for i in range(self.overlap, 0, -1):
                if (overlap_idx := overlappingTiers.pop(i, None)) is not None:
                    break
            if overlap_idx is not None:
                right = overlap_idx
            else:
                right = l
                break
        return right

    #get training data logic in user:xxx assistant:xxx format
    
    def _sliding_window_overlap_turns(self):
        messageList = self.message_list
        timeMax = self.timeWindowMax
        waifuTarget = self.waifuTarget
        #message scrape logic
        right = 0
        left = 0
        prevL = 0
        isOverlap = False
        while left < len(messageList):
            #                               ptr Left       ptr Right
            #                                  |               | 
            #                                  |               |
            #array.size()-1 array.size()-2 ... 9 8 7 6 5 4 3 2 1 0
            #   oldest message                      newest message
            while (messageList[right].author != waifuTarget and right < left):
                right += 1

            if (messageList[right].created_at - messageList[left].created_at) > timeMax:
                r = right
                l = left
                while r < l:
                    center = (r+l)//2
                    conversation = self._make_json_turn_base_conversation(messageList[right : center+1], waifuTarget)
                    if conversation:
                        tokenCount = countTokenSize(conversation)
                    else:
                        tokenCount = 0
                    if tokenCount > self.tokenLimit:
                        l = center
                    else:
                        r = center+1
                #l will be one past the message index we want
                while l > right and messageList[l-1].author == waifuTarget:
                    l-=1
                if l == right:
                    right+=1
                    continue
                r = self._overlapHandling(l, left, right, messageList, waifuTarget)
                overlapID = self.overlapIDStack[-1]
                if r != l:
                    isOverlap = True
                elif isOverlap:
                    self.overlapIDStack.append(overlapID+1)
                    isOverlap = False
                else:
                    overlapID = 0
                if l != prevL:
                    prevL = l
                    data = json.dumps(self._make_json_turn_base_conversation(messageList[right:l], waifuTarget))
                    if data:
                        self.slidingWindowTable.save_to_db((None, messageList[0].channel.id, messageList[0].channel.name, overlapID, data))
                right = r
            else:
                left += 1


    def _reply_chain_handling(self):          #<----------------- DONE
        messageList = self.message_list
        waifuTarget = self.waifuTarget
        #MESSAGE LIST IS NEWEST FIRST
        #logic go from oldest first
        replyDict = {}
        for message in reversed(messageList):
            if message.reference:
                parentID = message.reference.message_id
                parentIndex = find_message_index(messageList, parentID)
                if parentIndex is None:
                    continue
                parentAuthor = messageList[parentIndex].author
                while parentIndex < len(messageList) and messageList[parentIndex].author == parentAuthor and messageList[parentIndex].reference is None:
                    parentIndex+=1

                #time
                #t0     other ppl msg...
                #t1     msg 1 <------- origin msg
                #t2     msg 2
                #t3     msg 3
                #t4     other ppl msg...
                #if author is not the same as parent author, move index back to get to parent message origin position
                if parentIndex >= len(messageList) or messageList[parentIndex].author != parentAuthor:
                    parentIndex-=1
                #if author is still the same at index, it means message at index has reference or end of list
                else:
                    parentID = messageList[parentIndex].id

                if parentID in replyDict:
                    hasWaifuMessage, onlyWaifuNodes = replyDict.pop(parentID)
                    replyDict[message.id] = (
                        hasWaifuMessage or message.author == waifuTarget,   # once True, always True
                        onlyWaifuNodes and parentAuthor == waifuTarget      # once False, always False
                    )
                else:
                    replyDict[message.id] = (message.author == waifuTarget, parentAuthor == waifuTarget)

        #replyDict now contains all possible reply chain branches
        #construct converstions from branch endings
        out = []
        for messageID, value in replyDict.items():
            # if branch contains both waifu and user messages to train on
            if value[0] and not value[1]:
                replyChain = []
                #construct end-of-branch message object first
                foundIndex = find_message_index(messageList, messageID)
                replyChain.append(group_message_branch_edge(messageList, foundIndex))
                messageID = messageList[foundIndex].reference.message_id

                #construct reply chain
                while messageID:
                    foundIndex = find_message_index(messageList, messageID)
                    if foundIndex is None:
                        break
                    replyChain.append(group_message_branch_parent(messageList, foundIndex))
                    messageID = getattr(messageList[replyChain[-1].originIndex].reference, "message_id", None)

                out.append(replyChain)
                data = json.dumps(self._make_json_turn_reply_chain(replyChain,waifuTarget))
                if data:
                    self.replyChainTable.save_to_db((None, messageList[0].channel.id, messageList[0].channel.name, data))

        self._remove_processed_indices(out)


    def _remove_processed_indices(self, processedMessages : list):
        waifuTarget = self.waifuTarget
        messageList = self.message_list
        processedIndices = set()
        for item in processedMessages:
            if item[-1].author != waifuTarget:
                for index, _ in enumerate(item[-1].messages):
                    processedIndices.add(index)
            elif len(item) <= 2:
                continue
            for i in range(len(item)-1):
                for index, _ in item[i].messages:
                    processedIndices.add(index)
        self.message_list[:] = [msg for i,msg in enumerate(messageList) if i not in processedIndices]

    def reset(self):
        self.replyChainTable.reset()
        self.slidingWindowTable.reset()

    def execute(self, ctx):
        print ("processing reply chain")
        self._reply_chain_handling()
        print ("finished")
        print ("processing base conversation")
        self._sliding_window_overlap_turns()
        print ("finished")
        self.db.commit()