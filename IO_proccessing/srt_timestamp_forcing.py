import json
import os
from matplotlib import pyplot as plt
import srt


PATH = "/path/to/output_path_of_UDIVA_inference2/per_item.json"

THRESHOLD_IOU = 0.5


ID_PATH = "/path/to/output_path_of_convert_to_trace_style_eval_dummy_var/output_eval.json"

output_path = "path/to/output_path/final_submission_json_written_here/sub.json"

SRT_PATH = "/path/to/transcripts/folder/for/eval/"


regression = False
evl = True

out = {}
output = {}

with open(PATH, "r") as f:
    data = json.load(f)

with open(ID_PATH, "r") as f:
    inv_data = json.load(f)


if evl:
    inv_id = {}
    for inv_id_pt in inv_data:
        inv_id[inv_id_pt["before_t"]] = inv_id_pt["id"]

acc = 0
temp_acc = 0

acc_half = 0
acc_one = 0
temp_acc_half = 0
temp_acc_one = 0
total_half = 0
total_one = 0

def get_srt(vid):
    srt_path = SRT_PATH + vid[:6] + ".srt"
    return srt_path

def get_IOU(pred, label):
    return max(0, min(pred[1], label[1]) - max(pred[0], label[0])) / (max(pred[1], label[1]) -  min(pred[0], label[0]))

def get_time_in_sec(s):
    #print(s)
    minutes = int(s[2:4])
    sec = int(s[5:7])
    mil_sec = int(s[8:11]) if len(s) > 9 else 0

    return 60*minutes + sec + mil_sec/1000


for datapt in data:
    with open(get_srt(datapt["vid"]), "r") as f:
        subtitles = list(srt.parse(f.read()))

    if datapt["gt_te"] - datapt["gt_tb"] > 1:
        total_one += 1

    if datapt["gt_te"] - datapt["gt_tb"] > 0.5:
        total_half += 1

    vid = datapt["vid"]

    pred = [datapt["pred_tb"], datapt["pred_te"]]

    if vid not in output:
        output[vid] = {}

    mx = THRESHOLD_IOU
    poss_shift = pred
    if regression:
        curr_mid = datapt["regressed_ts"]

    for sub in subtitles:
        interval = [get_time_in_sec(str(sub.start)), get_time_in_sec(str(sub.end))]
        
        
        if get_IOU(interval, pred) > mx:
            poss_shift = interval
            mx = get_IOU(interval, pred)

        if regression:
            if curr_mid in interval:
                curr_mid = sum(interval) / 2


    if evl:
        pred = {}
        pred["predicted_cause_timestamp"] = sum(poss_shift)/2
        pred["predicted_option"] = datapt["pred_option"]

        event_id = inv_id[datapt["before_t"]]
        output[vid][event_id] = pred.copy()

    if not regression:
        if datapt["gt_tb"] < sum(poss_shift)/2 < datapt["gt_te"]:
            temp_acc += 1

            if datapt["gt_te"] - datapt["gt_tb"] > 1:
                temp_acc_one += 1

            if datapt["gt_te"] - datapt["gt_tb"] > 0.5:
                temp_acc_half += 1

    if regression:
        if datapt["gt_tb"] < curr_mid < datapt["gt_te"]:
            temp_acc += 1

            if datapt["gt_te"] - datapt["gt_tb"] > 1:
                temp_acc_one += 1

            if datapt["gt_te"] - datapt["gt_tb"] > 0.5:
                temp_acc_half += 1
        

# print(temp_acc/len(data))
# print(temp_acc_half / total_half)
# print(temp_acc_one / total_one)

out["causal"] = output


with open(output_path, "w") as f:
    json.dump(out, f, indent = 4) 
