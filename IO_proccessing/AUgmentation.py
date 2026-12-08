import json
import random


thresholds = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1, 1.5, 2, 2.5, 3, 3.5, 4, 5]

TRAIN_PATH = "/path/to/json/generated/by/convert_to_trace_style.py"

EVAL_PATH = "path/to/causal_MCQS.json"

OUT_PATH = "path/to/output.json"

with open(TRAIN_PATH, "r") as f:
    train  = json.load(f)


with open(EVAL_PATH, "r") as f:
    evl  = json.load(f)
    evl = evl["SEGMENT"]


def get_window(num):
    curr = 0
    while  curr < len(thresholds) and num >= thresholds[curr]:
        curr += 1

    return curr

count_train_cause = [0 for i in range(len(thresholds))]
count_train_effect = [0 for i in range(len(thresholds))]


count_eval = [0 for i in range(len(thresholds))]


for event in train:
    idx = get_window(event["times"][0][1] - event["times"][0][0])
    count_train_cause[idx] += 1

z = sum(count_train_cause)
for i in range(len(thresholds)):
    count_train_cause[i] /= z



greater = 0

for vid in evl:
    for event in evl[vid]:
        datapt = evl[vid][event]["effect"]

        if datapt["t_e"] - datapt["t_b"] < 5:
            idx = get_window(datapt["t_e"] - datapt["t_b"])
            count_eval[idx] += 1
        else:
            greater += 1

z = sum(count_eval)
for i in range(len(thresholds)):
    count_eval[i] /= z



prob_delta = [0 for i in range(len(thresholds))]

for i in range(len(thresholds)):
    for j in range(i, len(thresholds)):
        prob_delta[i] += count_eval[j]*count_train_cause[j - i]


def get_extend_delta():
    idx = random.choices(range(len(prob_delta)), weights = prob_delta, k = 1)[0]
    if idx == 0:
        prev = 0
    else:
        prev = thresholds[idx - 1]

    nxt = thresholds[idx]

    x = random.uniform(prev, nxt)

    return x


out = []
for _ in range(2000):
    i = random.randint(0, len(train) - 1)

    dur = train[i]

    dl = get_extend_delta()
    while dl > 5:
        dl = get_extend_delta()

    start = max(0, dur["times"][0][0] - dl/2)

    if start == 0:
        print(dl)

    end = dur["times"][0][1] + dl/2

    dur["times"] = [[start, end]]

    train[i] = dur


with open(OUT_PATH, "w") as f:
    json.dump(train, f, indent = 4)
