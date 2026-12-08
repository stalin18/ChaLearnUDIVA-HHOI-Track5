import json
from pathlib import Path

path = Path("/path/to/causal_MCQS.json")

Out_path = "path/to/output_eval.json"


with open(path, "r") as f:
    data = json.load(f)

causal = data["SEGMENT"]

eval_vid = list(causal.keys())
dataset = []

for vid in eval_vid:
    for event in causal[vid].keys():

        datapt = causal[vid][event]
        
        dic = {}
        dic["video"] = vid
        dic["scores"] = [[]]
        dic["before_t"] = datapt["effect"]["t_b"]

        dic["times"] = [[10.1, 10.3]]

        dic["id"] = datapt["effect"]["id"]
        
        description = datapt["effect"]["description"]
        option_str = ""
        for key in datapt["options"].keys():
            option_str += " \n" + key + " \n" + datapt["options"][key]



        USER_PROMPT = f'''<video>\nFrom the video, identify the correct reason of the given event \n {description}, \n from the following 5 options {option_str}. 
The participant to the left is participant_a and to the right is participant_b in the given video'''

        DUMMY_GPT_PROMPT = "<sync>" + "<time>"*14 + "<score>" + "A"
        convs = [
            {"from": "human", "value" : USER_PROMPT},
            {"from": "gpt", "value" : DUMMY_GPT_PROMPT}       ####TODO- Only creates a pair for the first cause
        ]

        dic["conversations"] = convs
        dataset.append(dic)

with open(Out_path, "w") as f:
    json.dump(dataset, f, indent = 4)





