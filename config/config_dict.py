import json
import os


class Config(object):
    def __init__(self, config, train=True):
        self.mode = "train" if train else "test"
        config_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), f"{config}.json")
        with open(config_path, "r", encoding="utf-8") as f:
            content = json.load(f)

        if self.mode == "train":
            self.train_config = content["train"]
        else:
            self.test_config = content["test"]

    def get_mode(self):
        return self.mode

    def get_config(self):
        return self.train_config if self.mode == "train" else self.test_config

    def show_config(self):
        print("=" * 50)
        for key, value in self.get_config().items():
            print(f"{key}: {value}")
        print("=" * 50)
