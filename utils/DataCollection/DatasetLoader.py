import config
from collections import defaultdict
import json
from paths import *
import pickle
from repository import History

class LoadProcessedData:
    def __init__(self):
        self.db = History.Database(db_path=TRAINING_DATA_PATH)
        self.replyChainTable = History.Table(db=self.db, name="reply_chain", columns=config.reply_chain_cols, reset=False)
        self.slidingWindowTable = History.Table(db=self.db, name="sliding_window", columns=config.sliding_window_cols, reset=False)
        self.replyChainData = self.replyChainTable
        self.groupChatData = self.slidingWindowTable

    @staticmethod
    def add_mode(example: list[dict], mode: str):
        sys = {
            "reply": "You are replying directly to a message.",
            "group": "You are chatting in a group channel. Respond to the overall conversation."
        }
        sysMode = sys[mode]
        return {
            "messages":
                [{"role": "system", "content": sysMode}] + example
        }

    def _load_reply_dataset(self) -> list[dict]:
        raw_data = self.replyChainData.read_from_db()
        out = []
        for value in raw_data.values():
            for row in value:
                parsedData = json.loads(row["json_contents"])
                if parsedData:
                    out.append(self.add_mode(parsedData, "reply")) #list[ dict {messages: list[dict]} ]
                else:
                    print("empty row skipped")
        return out

    def _load_group_dataset(self) -> dict[int, list[dict]]:
        raw_data = self.groupChatData.read_from_db()
        out_overlap = defaultdict(list)
        for value in raw_data.values():
            for row in value:
                parsedData = json.loads(row["json_contents"])
                if parsedData:
                    out_overlap[row["overlap_id"]].append(self.add_mode(parsedData, "group"))
                else:
                    print("empty row skipped")
        return out_overlap

    from bisect import bisect_left
    def _calculate_ratio (self, data : list | tuple[list, int]) ->int:
        if isinstance(data, list):
            size = len(data)
            n = len(data)
        elif isinstance(data, tuple):
            size = data[1]
            n = len(data[0])
        n_thresholds = [500, 5000]
        ratios = [(80,20), (90,10), (95,5)]
        return int(n/100 * ratios[self.bisect_left(n_thresholds, size)][0])

    import random
    def get_randomized_training_validation_set(self) -> dict:
        reply_dataset = self._load_reply_dataset()
        group_dataset = self._load_group_dataset()

        #generate randomized reply set
        self.random.shuffle(reply_dataset)
        cut_off = self._calculate_ratio(reply_dataset)
        reply_split = (reply_dataset[:cut_off], reply_dataset[cut_off:])

        #generate randomized group set
        #randomize non_overlaps
        self.random.shuffle(group_dataset[0])
        cut_off = self._calculate_ratio(group_dataset[0])
        zero_split = (group_dataset[0][:cut_off], group_dataset[0][cut_off:])

        #randomize over_laps
        randomized_keys = list(range(1,len(group_dataset)))
        self.random.shuffle(randomized_keys)
        dataSize = sum(map(lambda overlap_id: len(group_dataset[overlap_id]), randomized_keys))
        cut_off = self._calculate_ratio((randomized_keys, dataSize))
        numbered_split_training = []
        for key in randomized_keys[:cut_off]:
            numbered_split_training += group_dataset[key]
        numbered_split_validation = []
        for key in randomized_keys[cut_off:]:
            numbered_split_validation += group_dataset[key]

        numbered_split = (numbered_split_training, numbered_split_validation)

        return {"train" : reply_split[0] + zero_split[0] + numbered_split[0], "validate" : reply_split[1] + zero_split[1] + numbered_split[1]}

    def cloud_upload_wrap(self):
        raw_data = self.get_randomized_training_validation_set()
        local_file = CLOUD_DATA_DIR / "upload/prepared_dataset.pkl"
        with open(local_file, "wb") as uploadFile:
            pickle.dump(raw_data, uploadFile)
        return local_file
