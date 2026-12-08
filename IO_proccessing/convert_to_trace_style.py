import json
from pathlib import Path

path = Path("path/to/starting_kit/causal/reference.json")
ann_path = Path("path/to/annotations/folder/of/UDIVA/containing/annotations/of/each/vid")

VID = ['001080', '009106', '011034', '030082', '042084', '043079', '051076', '056109', '085190', '086087', '092096', '101139', '112132', '114166', '119145', '141183', '151165', '167168', '169171', '172185', '181182']
MAX_SIZE = 10000

with open(path, "r") as f:
    data = json.load(f)

causal = data["causal"]


train = ['009106', '011034', '042084', '043079', '051076', '056109', '085190', '086087', '101139', '112132', '114166', '119145', '141183', '167168', '169171', '172185', '181182']
evl = ['001080', '030082', '092096', '151165',] # fold 3

dataset = []

Out_path = "/path/to/output/path/output.json"

for vid in train:
    for event in causal[vid].keys():
        if len(dataset) > MAX_SIZE:
            break

        datapt = causal[vid][event]
        
        dic = {}
        dic["video"] = vid + ".mp4"
        dic["times"] = [[datapt["causes"][0]["t_b"], datapt["causes"][0]["t_e"]]]
        dic["scores"] = [[]]
        dic["before_t"] = datapt["effect"]["t_b"]
        
        description = datapt["effect"]["description"]
        option_str = ""
        for key in datapt["options"].keys():
            option_str += " \n" + key + " \n" + datapt["options"][key]


        ####TODO-add subtitles for relevant time frame in the system prompt
        ####TODO-add time in prompt, figure out time output

        USER_PROMPT = f'''<video>\nFrom the video, identify the correct reason of the given event \n {description}, \n from the following 5 options {option_str}. 
The participant to the left is participant_a and to the right is participant_b in the given video'''
        convs = [
            {"from": "human", "value" : USER_PROMPT},
            {"from": "gpt", "value" : "<sync>" + "<time>"*14 + "<score>" + datapt["causes"][0]["option"] + "\n" + datapt["options"][datapt["causes"][0]["option"]] + "\n"}       ####TODO- Only creates a pair for the first cause
        ]

        dic["conversations"] = convs
        dataset.append(dic)

with open(Out_path, "w") as f:
    json.dump(dataset, f, indent = 4)





