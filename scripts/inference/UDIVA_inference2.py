import argparse
import os
import sys
import json
import torch
import numpy as np
import transformers
from pathlib import Path

sys.path.append('path_to_repo_parent')
sys.path.append('path_to_repo_parent/TRACE')
sys.path.append('path_to_repo_parent/TRACE/trace')
from TRACE.trace.conversation import conv_templates, SeparatorStyle
from TRACE.trace.constants import DEFAULT_MMODAL_TOKEN, MMODAL_TOKEN_INDEX
from TRACE.trace.mm_utils import get_model_name_from_path, tokenizer_MMODAL_token_all, process_video, process_image, KeywordsStoppingCriteria
from TRACE.trace.model.builder import load_pretrained_model


SCORE_ANCHOR_ID = 32014   # <score> marker in TRACE's combined output vocab (vocab+time_vocab+2);
                          # single token here because scores are empty in this task.
_F_VERIFIED = False       # one-time verification print guard

def regress_offset_from_generation(model, gen_out, before_t):
    """Read the MLP head at the <score> anchor of the generated sequence.
    Returns regressed_ts = before_t - offset, or None if head/anchor unavailable."""
    global _F_VERIFIED
    if not hasattr(model, "time_regress_head"):
        return None
    seq = gen_out.sequences[0]
    pos = (seq == SCORE_ANCHOR_ID).nonzero(as_tuple=True)[0]
    if pos.numel() == 0:
        return None
    k = int(pos[0].item())
    hs = gen_out.hidden_states          # tuple over gen steps; step t = forward that produced seq[t]
    step = k + 1                        # <score>'s own contextual rep is at the step it is fed as input
    if step >= len(hs):
        return None                     # <score> was the last token (shouldn't happen: option follows)
    h = hs[step][-1][0, -1].clone()     # clone: escape the inference-tensor restriction
    with torch.no_grad():
        off = model.time_regress_head(h.unsqueeze(0)).squeeze().float().item()
    reg_ts = before_t - off
    if not _F_VERIFIED:
        _F_VERIFIED = True
        print(f"[F-verify] anchor_idx={k} token_id={int(seq[k])} (expect {SCORE_ANCHOR_ID})  "
              f"offset={off:.3f}s  before_t={before_t:.3f}  regressed_ts={reg_ts:.3f}", flush=True)
        if not (-2.0 <= off <= 90.0):
            print("[F-verify] WARNING: offset outside plausible cause-lag range "
                  "[-2, 90]s -> anchor id / off-by-one likely wrong. Do NOT trust regressed numbers.",
                  flush=True)
    return reg_ts


# --- timestamp parse tracking (per-run) ---
TS_PARSE_FAIL = 0   # count of malformed timestamp strings across the whole eval

def _safe_ts_float(chars):
    """Parse accumulated time-digit tokens into a float. Returns None on malformed
    input (e.g. fused '0048.88.96' when the model omits a <sep>). Never raises."""
    global TS_PARSE_FAIL
    s = ''.join(str(c) for c in chars)
    try:
        return float(s)
    except ValueError:
        TS_PARSE_FAIL += 1
        return None


def inference(vid_path, question, before_t, num_frames, sample_scheme='custom', regress_ts=False, do_sample=False):
    # Video Inference
    paths = [vid_path]
    questions = [question]
    modal_list = ['video']

    # 2. Visual preprocess (load & transform video).
    if modal_list[0] == 'video':
        tensor, video_timestamps = process_video(
            paths[0], processor, model.config.image_aspect_ratio,
            num_frames=num_frames, before_t=before_t, sample_scheme=sample_scheme)
        tensor = tensor.to(dtype=torch.float16, device='cuda', non_blocking=True)
        default_mm_token = DEFAULT_MMODAL_TOKEN["VIDEO"]
        modal_token_index = MMODAL_TOKEN_INDEX["VIDEO"]
    else:
        tensor = process_image(paths[0], processor, model.config.image_aspect_ratio)[0].to(
            dtype=torch.float16, device='cuda', non_blocking=True)
        default_mm_token = DEFAULT_MMODAL_TOKEN["IMAGE"]
        modal_token_index = MMODAL_TOKEN_INDEX["IMAGE"]
    tensor = [tensor]
    video_timestamps = [video_timestamps]
    heads = [1]

    # 3. text preprocess (tag process & generate prompt).
    question = default_mm_token + "\n" + questions[0]
    conv = conv_templates[conv_mode].copy()
    conv.append_message(conv.roles[0], question)
    conv.append_message(conv.roles[1], None)
    prompt = conv.get_prompt()
    prompt += '<sync>'
    input_ids = tokenizer_MMODAL_token_all(prompt, tokenizer, return_tensors='pt').unsqueeze(0).to('cuda')
    attention_masks = input_ids.ne(tokenizer.pad_token_id).long().cuda()
    stop_str = conv.sep if conv.sep_style in [SeparatorStyle.SINGLE] else conv.sep2
    keywords = [stop_str]
    stopping_criteria = KeywordsStoppingCriteria(keywords, tokenizer, input_ids)


    with torch.inference_mode():
        _gen_kwargs = dict(
            attention_mask=attention_masks, images_or_videos=tensor, modal_list=modal_list,
            do_sample=do_sample, temperature=0.2 if do_sample else 0.0, max_new_tokens=1024,
            use_cache=True, pad_token_id=tokenizer.eos_token_id,
            video_timestamps=video_timestamps, heads=heads)
        if regress_ts:
            gen_out = model.generate(input_ids, return_dict_in_generate=True,
                                     output_hidden_states=True, **_gen_kwargs)
            output_ids = gen_out.sequences
        else:
            output_ids = model.generate(input_ids, **_gen_kwargs)

    outputs = {'timestamps': [], 'scores': [], 'captions': []}
    cur_timestamps, cur_timestamp = [], []
    cur_scores, cur_score = [], []
    cur_caption = []
    for idx in output_ids[0]:
        if idx <= 32000:
            if idx == 32000:
                new_caption = tokenizer.decode(cur_caption, skip_special_tokens=True)
                outputs['captions'].append(new_caption)
                cur_caption = []
            else:
                cur_caption.append(idx)
        elif idx <= 32013:  # 32001 <sync>; 32002 <sep>
            if idx == 32001:
                if len(cur_timestamp) > 0:
                    _v = _safe_ts_float(cur_timestamp)
                    if _v is not None:
                        cur_timestamps.append(_v)
                outputs['timestamps'].append(cur_timestamps)
                cur_timestamps = []
                cur_timestamp = []
            elif idx == 32002:
                if len(cur_timestamp) > 0:
                    _v = _safe_ts_float(cur_timestamp)
                    if _v is not None:
                        cur_timestamps.append(_v)
                cur_timestamp = []
            else:
                cur_timestamp.append(model.get_model().time_tokenizer.decode(idx - 32001))
        else:  # 32014 <sync>; 32015 <sep>
            if idx == 32014:
                if len(cur_score) > 0:
                    cur_scores.append(float(''.join(cur_score)))
                outputs['scores'].append(cur_scores)
                cur_scores = []
                cur_score = []
            elif idx == 32015:
                if len(cur_score) > 0:
                    cur_scores.append(float(''.join(cur_score)))
                cur_score = []
            else:
                cur_score.append(model.get_model().score_tokenizer.decode(idx - 32014))
    if len(cur_caption):
        outputs['captions'].append(tokenizer.decode(cur_caption, skip_special_tokens=True))
    
    outputs['regressed_ts'] = (regress_offset_from_generation(model, gen_out, before_t)
                               if regress_ts else None)
    
    return outputs


def find_sampler_config(model_path):
    """sampler_config.json is written to the experiment output_dir, which may be
    the parent of the checkpoint dir. Search: model_path, then its parent."""
    candidates = [
        os.path.join(model_path, "sampler_config.json"),
        os.path.join(os.path.dirname(model_path.rstrip("/")), "sampler_config.json"),
    ]
    for c in candidates:
        if os.path.exists(c):
            return c
    return None


def iou_1d(pred_tb, pred_te, gt_tb, gt_te):
    inter = max(0.0, min(pred_te, gt_te) - max(pred_tb, gt_tb))
    union = max(pred_te, pred_tb) - min(pred_tb, gt_tb) if False else (max(pred_te, gt_te) - min(pred_tb, gt_tb))
    if union <= 0:
        return 0.0
    return inter / union


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", type=str, required=True,
                        help="Path to the trained checkpoint dir.")
    parser.add_argument("--eval_json_path", type=str, 
                        default= " ",
                        help="Path to the Trace_format eval json.")
    parser.add_argument("--output_path", type=str, default=None,
                        help="Where to write results. Default: <model_path>/inference_out")
    parser.add_argument("--video_dir", type=str,
                        default=" ",
                        help="Folder containing the GF .mp4 files.")
    parser.add_argument("--sampler_config", type=str, default=None,
                        help="Explicit path to sampler_config.json (overrides auto-search).")
    parser.add_argument("--num_frames", type=int, default=None,
                        help="Override num_frames from CLI. If not set, taken from sampler_config.json.")
    parser.add_argument("--regress_ts", action="store_true",
                        help="Also read the MLP timestamp-regression head (edit F). "
                             "Requires a checkpoint trained with --timestamp_regress 1.")
    parser.add_argument("--limit", type=int, default=None,
                        help="Max number of eval items to run (default: all).")
    parser.add_argument("--do_sample", action="store_true",
                        help="Enable sampling (default: greedy/deterministic for reproducible timestamps).")
    args = parser.parse_args()

    print("device_count", torch.cuda.device_count())
    print("device", torch.cuda.current_device())
    print(torch.cuda.get_device_name(0))

    model_path = args.model_path
    output_path = args.output_path if args.output_path else os.path.join(model_path, "inference_out")
    os.makedirs(output_path, exist_ok=True)

    # 1. Initialize the model.
    model_name = get_model_name_from_path(model_path)
    tokenizer, model, processor, context_len = load_pretrained_model(model_path, None, model_name)
    model = model.to('cuda')
    conv_mode = 'llama_2'

    # ---- Load sampler config so inference grid MATCHES the checkpoint's training ----
    # HARD REQUIREMENT: no config => hard error. Never silently default the grid.
    import TRACE.trace.mm_utils as U
    _cfg_path = args.sampler_config or find_sampler_config(model_path)
    if not (_cfg_path and os.path.exists(_cfg_path)):
        raise FileNotFoundError(
            "sampler_config.json not found. Searched: "
            f"--sampler_config={args.sampler_config!r}, "
            f"{os.path.join(model_path, 'sampler_config.json')!r}, "
            f"{os.path.join(os.path.dirname(model_path.rstrip('/')), 'sampler_config.json')!r}. "
            "Inference requires the exact sampler params the checkpoint was trained with "
            "(train/inference grid must match). Pass --sampler_config explicitly or ensure "
            "train_mt.py wrote it to the experiment output_dir."
        )
    _cfg = json.load(open(_cfg_path))
    _required = ["causal_l", "causal_end_offset", "causal_log_strength",
                 "causal_context_frames", "causal_context_lookahead",
                 "causal_min_fps_fallback"]  # num_frames may come from CLI instead
    _missing = [k for k in _required if k not in _cfg]
    if _missing:
        raise KeyError(f"sampler_config.json at {_cfg_path} is missing required keys: {_missing}")
    U.CAUSAL_L                 = _cfg["causal_l"]
    U.CAUSAL_END_OFFSET        = _cfg["causal_end_offset"]
    U.CAUSAL_LOG_STRENGTH      = _cfg["causal_log_strength"]
    U.CAUSAL_CONTEXT_FRAMES    = _cfg["causal_context_frames"]
    U.CAUSAL_CONTEXT_LOOKAHEAD = _cfg["causal_context_lookahead"]
    U.CAUSAL_MIN_FPS_FALLBACK  = _cfg["causal_min_fps_fallback"]
    print(f"[inference] loaded sampler_config from {_cfg_path}: {_cfg}")

    # Bridge time-token precision so any formatting logic matches the checkpoint.
    try:
        import TRACE.trace.model.multimodal_encoder.time_encoder as TE
        TE.TIME_FRAC_DIGITS = _cfg.get("time_frac_digits", 1)
        print(f"[inference] time_frac_digits = {TE.TIME_FRAC_DIGITS}")
    except Exception as _e:
        print(f"[inference] could not set TIME_FRAC_DIGITS: {_e}")

    _SAMPLE_SCHEME = _cfg.get("sample_scheme", "custom")
    print(f"[inference] sample_scheme = {_SAMPLE_SCHEME}")

    # num_frames precedence: CLI override > sampler_config. Error if neither set.
    if args.num_frames is not None:
        _NUM_FRAMES = args.num_frames
        print(f"[inference] num_frames from CLI override -> {_NUM_FRAMES} "
              f"(config had {_cfg.get('num_frames')})")
    elif _cfg.get("num_frames") is not None:
        _NUM_FRAMES = _cfg["num_frames"]
    else:
        raise ValueError(
            "num_frames not provided: absent from sampler_config.json AND no --num_frames given. "
            "Set one (train/inference grid must match unless you intentionally override)."
        )

    with open(args.eval_json_path, "r") as f:
        data = json.load(f)

    n_items = len(data) if args.limit is None else min(args.limit, len(data))

    correct = 0
    total = 0
    wrongs = []
    per_item = []   # per-effect records incl. IoU + lag for the diagnostic plot
    ious = []

    for i in range(n_items):
        print(i, "out of", n_items)
        event = data[i]
        vid_path = os.path.join(args.video_dir, event["video"])
        question = event["conversations"][0]["value"][8:]

        _gpt_val = event["conversations"][1]["value"]
        correct_option = _gpt_val.split("<score>")[-1].strip()[0]
        before_t = event["before_t"]

        out = inference(vid_path, question, before_t, num_frames=_NUM_FRAMES, sample_scheme=_SAMPLE_SCHEME, do_sample=args.do_sample, regress_ts=args.regress_ts)

        # ---- option accuracy ----
        pred_option = out["captions"][0][0] if (out["captions"] and len(out["captions"][0]) > 0) else ""
        is_correct = (pred_option == correct_option)
        total += 1
        if is_correct:
            correct += 1
        else:
            wrongs.append({
                "vid": event["video"],
                "question": question,
 
                "correct": _gpt_val.split("<score>")[-1].strip(),
                "predicted": out["captions"],
            })

        # ---- timestamp scoring (predicted tb/te vs gold window) ----
        rec = {"idx": i, "vid": event["video"], "before_t": before_t,
               "pred_option": pred_option, "correct_option": correct_option,
               "option_correct": bool(is_correct)}
        # gold cause window: event["times"] = [[t_b, t_e]] (present in dev eval json)
        gt = event.get("times", [[None, None]])[0] if "times" in event else [None, None]
        gt_tb, gt_te = (gt[0], gt[1]) if gt and len(gt) == 2 else (None, None)
        pred_ts = out["timestamps"][0] if out["timestamps"] else []
        rec["n_pred_timestamps"] = len(pred_ts)
        if len(pred_ts) >= 2:   pred_tb, pred_te = pred_ts[0], pred_ts[1]
        elif len(pred_ts) == 1: pred_tb = pred_te = pred_ts[0]
        else:                   pred_tb = pred_te = None
        rec["ts_parsed_ok"] = pred_tb is not None
        rec["pred_tb"], rec["pred_te"] = pred_tb, pred_te
        rec["gt_tb"], rec["gt_te"] = gt_tb, gt_te
        rec["regressed_ts"] = out.get("regressed_ts")
        # carry analysis metadata if the (rebuilt) eval json has it
        for _k in ("effect_id", "session_id", "effect_t_b", "effect_t_e"):
            if _k in event: rec[_k] = event[_k]
        rec["session_id"] = event.get("session_id", event["video"].split(".")[0])

        tok_in_window = reg_in_window = None
        if None not in (pred_tb, pred_te, gt_tb, gt_te):
            mid = 0.5 * (pred_tb + pred_te)
            tok_in_window = int(gt_tb <= mid <= gt_te)         # OFFICIAL metric: point-in-window
            rec.update({"time_mid": mid, "in_window": tok_in_window,
                        "iou": iou_1d(pred_tb, pred_te, gt_tb, gt_te),   # diagnostic only
                        "lag": before_t - gt_tb})
            ious.append(rec["iou"])
        if rec["regressed_ts"] is not None and None not in (gt_tb, gt_te):
            reg_in_window = int(gt_tb <= rec["regressed_ts"] <= gt_te)
            rec["in_window_regressed"] = reg_in_window
        # submission ladder: token mid -> regressed -> prior (TODO tune 3.30)
        if tok_in_window is not None:
            rec["submit_ts"], rec["submit_ts_source"] = rec["time_mid"], "token"
        elif rec["regressed_ts"] is not None:
            rec["submit_ts"], rec["submit_ts_source"] = rec["regressed_ts"], "regressed"
        else:
            rec["submit_ts"], rec["submit_ts_source"] = before_t - 3.30, "fallback_prior"
        per_item.append(rec)

    # ---- write outputs ----
    with open(os.path.join(output_path, "wrong.json"), "w") as f:
        json.dump(wrongs, f, indent=4)
    with open(os.path.join(output_path, "per_item.json"), "w") as f:
        json.dump(per_item, f, indent=4)

    opt_acc = correct / max(total, 1)
    scored = [r for r in per_item if "iou" in r]
    if scored:
        iou_arr = np.array([r["iou"] for r in scored])
        inwin = np.mean([r["in_window"] for r in scored])
        summary = {
            "option_accuracy": opt_acc,
            "n_scored_timestamps": len(scored),
            "n_timestamp_parse_fail": TS_PARSE_FAIL,
            "time_in_window_acc": float(inwin),
            "iou_mean": float(iou_arr.mean()),
            "iou_median": float(np.median(iou_arr)),
            "iou_gt_0.5_frac": float(np.mean(iou_arr > 0.5)),
            "iou_lt_0.1_frac": float(np.mean(iou_arr < 0.1)),
        }
    else:
        summary = {"option_accuracy": opt_acc, "n_scored_timestamps": 0,
                   "n_timestamp_parse_fail": TS_PARSE_FAIL,
                   "note": "no timestamps scored (check event['times'] present in eval json)"}
    reg_scored = [r for r in per_item if "in_window_regressed" in r]
    summary["n_regressed"] = len(reg_scored)
    summary["in_window_acc_regressed"] = (
        float(np.mean([r["in_window_regressed"] for r in reg_scored])) if reg_scored else None)
    summary["in_window_acc_token"] = summary.get("time_in_window_acc")
    with open(os.path.join(output_path, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    print("=" * 60)
    print("option accuracy", correct, "/", total, "=", round(opt_acc, 4))
    for k, v in summary.items():
        print(f"  {k}: {v}")
    print(f"  timestamp parse failures: {TS_PARSE_FAIL} / {total}")
    print("wrote:", output_path)