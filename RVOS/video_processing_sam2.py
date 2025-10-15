
import sys

import numpy as np


import os
import json

import matplotlib.pyplot as plt
from pycocotools import mask as cocomask
import cv2
from collections import defaultdict

from PIL import Image

def show_points(coords, labels, ax, marker_size=200):
    pos_points = coords[labels==1]
    neg_points = coords[labels==0]
    ax.scatter(pos_points[:, 0], pos_points[:, 1], color='green', marker='*', s=marker_size, edgecolor='white', linewidth=1.25)
    ax.scatter(neg_points[:, 0], neg_points[:, 1], color='red', marker='*', s=marker_size, edgecolor='white', linewidth=1.25)

def show_mask(mask, ax, obj_id=None, random_color=False):
    if random_color:
        color = np.concatenate([np.random.random(3), np.array([0.6])], axis=0)
    else:
        cmap = plt.get_cmap("tab10")
        cmap_idx = 0 if obj_id is None else obj_id
        color = np.array([*cmap(cmap_idx)[:3], 0.6])
    h, w = mask.shape[-2:]
    mask_image = mask.reshape(h, w, 1) * color.reshape(1, 1, -1)
    ax.imshow(mask_image)


def video_processing_sam2(video_path_local, save_path, video_data, argmax_points, predictor, args, palette):
    #----------------------------------------------------------------------------------------------------------------
    # 1. preprocess video

    if argmax_points is None:
        if not args.enis: return

    video_dir = video_path_local

    # scan all the JPEG frame names in this directory
    frame_names = [
        p for p in os.listdir(video_dir)
        if os.path.splitext(p)[-1] in [".jpg", ".jpeg", ".JPG", ".JPEG"]
    ]
    frame_names.sort(key=lambda p: int(os.path.splitext(p)[0]))

    # ----------------------------------------------------------------------------------------------------------------
    # 2 Initialize the inference state
    inference_state = predictor.init_state(video_path=video_dir)

    #----------------------------------------------------------------------------------------------------------------
    # 3. preprocess meta expressions
    metas = []

    expressions = video_data["expressions"]
    expression_list = list(expressions.keys())
    num_expressions = len(expression_list)
    video_len = len(video_data["frames"])

    # read all the anno meta
    for i in range(num_expressions):
        meta = {}
        meta["video"] = video_data["video_name"]
        meta["exp"] = expressions[expression_list[i]]["exp"]
        meta["exp_id"] = expression_list[i]  # start from 0
        meta["frames"] = video_data["frames"]
        metas.append(meta)
    meta = metas

    if args.dataset == 'davis':
        num_obj = num_expressions // 4
        anno_ids = 4
    else:
        num_obj = num_expressions
        anno_ids = 1

    #----------------------------------------------------------------------------------------------------------------
    # 4. start to process each video and each expression per annotator

    for anno_id in range(anno_ids):  # 4 annotators
        if args.dataset == 'davis':
            save_name_expression = {0: 'Davis17_annot1', 1: 'Davis17_annot1_full_video', 2: 'Davis17_annot2', 3: 'Davis17_annot2_full_video'}
        else:
            save_name_expression = {0: 'anno'}

        anno_masks = []  # [num_obj+1, video_len, h, w], +1 for background

        for obj_id in range(num_obj):
            if args.dataset == 'davis':
                i = obj_id * 4 + anno_id
            else:
                i = obj_id

            video_name = meta[i]["video"]
            exp = meta[i]["exp"]
            exp_id = meta[i]["exp_id"]
            frames = meta[i]["frames"]

            if args.dataset == 'davis':
                cur_save_path = args.output_dir_sam2_masks_for_eval
                anno_save_path = os.path.join(cur_save_path, f"{save_name_expression[anno_id]}", video_name)
                if os.path.exists(anno_save_path): return
            else:
                cur_save_path = args.output_dir_sam2_masks_for_eval
                anno_save_path = os.path.join(cur_save_path, video_name, f'{exp_id}')
                if os.path.exists(anno_save_path): return
            # print(exp)

            all_pred_masks = []

            #----------------------------------------------------------------------------------------------------------
            # set first point


            if args.enis:
                path = f'{args.enis_root}/{args.enis_subfolders}/{video_name}_{exp_id}.json'
                with open(path, 'r') as f:
                    output = json.load(f)
                keys = [jj for jj in list(output.keys()) if jj.endswith('jpg')]
                keys = list(sorted(keys))
                multX = output['meta']['multiplier']['x']
                multY = output['meta']['multiplier']['y']
                idx = 0
                width = output[keys[idx]][2]['x'] * multX
                height = output[keys[idx]][2]['y'] * multY
                point = [width, height]

            else:

                point = argmax_points[anno_id][obj_id][-2:]
            ann_frame_idx = 0  # the frame index we interact with
            ann_obj_id = 1  # give a unique id to each object we interact with (it can be any integers)

            # Let's add a positive click at (x, y) = (210, 350) to get started
            points = np.array([point], dtype=np.float32)
            # for labels, `1` means positive click and `0` means negative click
            labels = np.array([1], np.int32)
            _, out_obj_ids, out_mask_logits = predictor.add_new_points_or_box(
                inference_state=inference_state,
                frame_idx=ann_frame_idx,
                obj_id=ann_obj_id,
                points=points,
                labels=labels,
            )
            # print('pred 1 point')

            #----------------------------------------------------------------------------------------------------------
            # run propagation throughout the video and collect the results in a dict
            # video_segments = {} # video_segments contains the per-frame segmentation results
            video_segments = []  # video_segments contains the per-frame segmentation results
            for out_frame_idx, out_obj_ids, out_mask_logits in predictor.propagate_in_video(inference_state):
                # we know that only 1 object is segmented
                video_segments.append((out_mask_logits[0] > 0.0).cpu().numpy())

            vis_frame_stride = 5

            num_rows = len(video_segments) // 6 // vis_frame_stride + 1
            fig, axes = plt.subplots(num_rows, 6, figsize=(5 * 6, 4 * num_rows))

            if num_rows == 1:
                axes = [axes]

            out_frame_idx = 0
            plt.close("all")
            for i in range(len(axes)):
                for j in range(len(axes[0])):
                    ax = axes[i][j]
                    ax.clear()
                    if out_frame_idx >= len(frame_names):
                        continue
                    ax.set_title(f'Frame:{out_frame_idx}')
                    ax.imshow(Image.open(os.path.join(video_dir, frame_names[out_frame_idx])))
                    show_mask(video_segments[out_frame_idx], ax, obj_id=1)

                    out_frame_idx += vis_frame_stride

            cur_save_path = os.path.join(save_path, "sam2_output", video_name)
            os.makedirs(cur_save_path, exist_ok=True)
            exp_save = exp.replace('/', '_')
            fig.savefig(cur_save_path + f"/{save_name_expression[anno_id]}_{exp_id}_{exp_save}.png")
            plt.close(fig)

            if args.save_sam_per_frame:
                cur_save_path = os.path.join(save_path, "sam2_output_per_frame", video_name)
                os.makedirs(cur_save_path, exist_ok=True)

                for out_frame_idx in range(len(video_segments)):
                    plt.figure(figsize=(9, 6))
                    # plt.title(f"frame {ann_frame_idx}")
                    plt.imshow(Image.open(os.path.join(video_dir, frame_names[out_frame_idx])))
                    show_mask(video_segments[out_frame_idx], plt.gca(), obj_id=1)
                    plt.axis('off')
                    plt.savefig(f'{cur_save_path}/{exp_save}_frame_{out_frame_idx}.png', bbox_inches='tight', pad_inches=0)
                    plt.close('all')


            video_segments = np.concatenate(video_segments, axis=0)

            if args.dataset == 'davis':
                anno_masks.append(video_segments)
            else:
                # save results
                # anno_save_path = os.path.join(save_path_prefix, f"anno_{anno_id}", video)
                cur_save_path = args.output_dir_sam2_masks_for_eval
                anno_save_path = os.path.join(cur_save_path, video_name, f'{exp_id}')
                os.makedirs(anno_save_path, exist_ok=True)
                out_masks = video_segments.astype(np.uint8)
                assert out_masks.shape[0] == len(frames)
                for f in range(out_masks.shape[0]):
                    img_E = Image.fromarray(out_masks[f])
                    img_E.putpalette(palette)
                    img_E.save(os.path.join(anno_save_path, f'{frames[f]}.png'))
            # ----------------------------------------------------------------------------------------------------------
            # reset
            predictor.reset_state(inference_state)

        if args.dataset == 'davis':
            anno_masks = np.stack(anno_masks) # [num_obj, video_len, h, w]
            t, h, w = anno_masks.shape[-3:]
            background = 0.1 * np.ones((1, t, h, w))
            anno_masks = np.concatenate([background, anno_masks], axis=0) # [num_obj+1, video_len, h, w]
            out_masks = np.argmax(anno_masks, axis=0) # int, the value indicate which object, [video_len, h, w]
            out_masks = out_masks.astype(np.uint8)

            # save results
            cur_save_path = args.output_dir_sam2_masks_for_eval
            anno_save_path = os.path.join(cur_save_path, f"{save_name_expression[anno_id]}", video_name)
            os.makedirs(anno_save_path, exist_ok=True)
            assert out_masks.shape[0] == len(frames)
            for f in range(out_masks.shape[0]):
                img_E = Image.fromarray(out_masks[f])
                img_E.putpalette(palette)
                img_E.save(os.path.join(anno_save_path, f'{frames[f]}.png'))

def point_eval_first_frame_youtube(gt_path_local, video_data, argmax_points, args):

    video_dir = gt_path_local

    # scan all the JPEG frame names in this directory
    # ----------------------------------------------------------------------------------------------------------------
    # 3. preprocess meta expressions
    metas = []
    output = defaultdict(int)

    expressions = video_data["expressions"]
    expression_list = list(expressions.keys())
    num_expressions = len(expression_list)
    video_len = len(video_data["frames"])

    # read all the anno meta
    for i in range(num_expressions):
        meta = {}
        meta["video"] = video_data["video_name"]
        meta["exp"] = expressions[expression_list[i]]["exp"]
        meta["exp_id"] = expression_list[i]  # start from 0
        meta["frames"] = video_data["frames"]
        meta["obj_id"] = expressions[expression_list[i]]["obj_id"]
        metas.append(meta)
    meta = metas

    if args.dataset == 'davis':
        num_obj = num_expressions // 4
        anno_ids = 4
    else:
        num_obj = num_expressions
        anno_ids = 1

    # ----------------------------------------------------------------------------------------------------------------
    # 4. start to process each video and each expression per annotator

    total = 0
    correct = 0

    for anno_id in range(anno_ids):  # 4 annotators
        if args.dataset == 'davis':
            save_name_expression = {0: 'Davis17_annot1', 1: 'Davis17_annot1_full_video', 2: 'Davis17_annot2',
                                    3: 'Davis17_annot2_full_video'}
        else:
            save_name_expression = {0: 'anno'}

        anno_masks = []  # [num_obj+1, video_len, h, w], +1 for background

        for obj_id in range(num_obj):
            if args.dataset == 'davis':
                i = obj_id * 4 + anno_id
            else:
                i = obj_id

            video_name = meta[i]["video"]
            exp = meta[i]["exp"]
            exp_id = meta[i]["exp_id"]
            # obj_id = meta[i]["obj_id"]
            frames = meta[i]["frames"]

            video_dir_cur = os.path.join(video_dir, f'{i}')
            frame_names = [
                p for p in os.listdir(video_dir_cur)
                if os.path.splitext(p)[-1] in [".jpg", ".jpeg", ".JPG", ".JPEG", '.png', '.PNG']
            ]
            frame_names.sort(key=lambda p: int(os.path.splitext(p)[0]))
            mask = Image.open(os.path.join(video_dir_cur, frame_names[0]))
            orig = Image.open(os.path.join(args.youtube_root,  video_data["video_name"], f'{frames[0]}.jpg'))
            if orig.size != mask.size:
                # print('a', orig.size, mask.size)
                mask = mask.resize(orig.size)
            mask = np.array(mask)

            # print(exp)
            #
            width = argmax_points[anno_id][obj_id][2]
            height = argmax_points[anno_id][obj_id][3]

            output[f'{video_name}_{exp_id}'] = 0

            # if mask[height, width] > 0:
            try:
                if mask[height, width] > 0:
                    correct += 1
                    output[f'{video_name}_{exp_id}'] = 1
            except IndexError:
                print(orig.size, mask.shape, height, width)
            total += 1

    return correct, total, output

def point_eval_first_frame_mevis(gt_path_local, video_data, argmax_points, args):

    mask_dict = json.load(open(args.mevis_mask_path))
    video_dir = gt_path_local

    # scan all the JPEG frame names in this directory
    # print("video_dir", video_dir)

    # ----------------------------------------------------------------------------------------------------------------
    # 3. preprocess meta expressions
    metas = []
    output = defaultdict(int)

    expressions = video_data["expressions"]
    expression_list = list(expressions.keys())
    num_expressions = len(expression_list)
    video_len = len(video_data["frames"])

    # read all the anno meta
    for i in range(num_expressions):
        meta = {}
        meta["video"] = video_data["video_name"]
        meta["exp"] = expressions[expression_list[i]]["exp"]
        meta["exp_id"] = expression_list[i]  # start from 0
        meta["frames"] = video_data["frames"]
        meta["obj_id"] = expressions[expression_list[i]]["obj_id"]
        meta['anno_id'] = expressions[expression_list[i]]["anno_id"]
        metas.append(meta)
    meta = metas

    if args.dataset == 'davis':
        num_obj = num_expressions // 4
        anno_ids = 4
    else:
        num_obj = num_expressions
        anno_ids = 1

    # ----------------------------------------------------------------------------------------------------------------
    # 4. start to process each video and each expression per annotator

    total = 0
    correct = 0

    for exp_id in range(num_expressions):
        i = exp_id

        video_name = meta[i]["video"]
        exp = meta[i]["exp"]
        # exp_id = meta[i]["exp_id"]
        # obj_id = meta[i]["obj_id"]
        frames = meta[i]["frames"]


        orig = Image.open(os.path.join(args.mevis_root, video_data["video_name"], f'{frames[0]}.jpg'))
        orig = np.array(orig)

        # print(exp)
        #
        width = argmax_points[0][exp_id][2]
        height = argmax_points[0][exp_id][3]

        for anno_id in meta[exp_id]["anno_id"]:
            mask_rle = mask_dict[str(anno_id)][0]
            if mask_rle:
                mask_rle = cocomask.decode(mask_rle)
                if mask_rle.shape[0] != orig.shape[0] or mask_rle.shape[1] != orig.shape[1]:
                    w,h = orig.shape[:2]
                    mask_rle = cv2.resize(mask_rle, (w, h), interpolation=cv2.INTER_LINEAR)

                output[f'{video_name}_{exp_id}'] = 0
                if mask_rle[height, width] > 0:
                    correct += 1
                    output[f'{video_name}_{exp_id}'] = 1
                    break

        total += 1

    return correct, total, output


def point_eval_first_frame(gt_path_local, video_data, argmax_points, args):
    if argmax_points is None:
        if not args.enis: return 0, 0, {}

    output = defaultdict(int)
    if args.dataset == 'youtube':
        return point_eval_first_frame_youtube(gt_path_local, video_data, argmax_points, args)

    if args.dataset == 'mevis':
        return point_eval_first_frame_mevis(gt_path_local, video_data, argmax_points, args)

    video_dir = gt_path_local

    # scan all the JPEG frame names in this directory
    # print("video_dir", video_dir)
    frame_names = [
        p for p in os.listdir(video_dir)
        if os.path.splitext(p)[-1] in [".jpg", ".jpeg", ".JPG", ".JPEG", '.png', '.PNG']
    ]
    frame_names.sort(key=lambda p: int(os.path.splitext(p)[0]))

    # ----------------------------------------------------------------------------------------------------------------
    # 3. preprocess meta expressions
    metas = []

    expressions = video_data["expressions"]
    expression_list = list(expressions.keys())
    num_expressions = len(expression_list)
    video_len = len(video_data["frames"])

    # read all the anno meta
    for i in range(num_expressions):
        meta = {}
        meta["video"] = video_data["video_name"]
        meta["exp"] = expressions[expression_list[i]]["exp"]
        meta["exp_id"] = expression_list[i]  # start from 0
        meta["frames"] = video_data["frames"]
        meta["obj_id"] = expressions[expression_list[i]]["obj_id"]
        metas.append(meta)
    meta = metas

    if args.dataset == 'davis':
        num_obj = num_expressions // 4
        anno_ids = 4
    else:
        num_obj = num_expressions
        anno_ids = 1

    # ----------------------------------------------------------------------------------------------------------------
    # 4. start to process each video and each expression per annotator

    mask = np.array(Image.open(os.path.join(video_dir, frame_names[0])))

    total = 0
    correct = 0

    for anno_id in range(anno_ids):  # 4 annotators
        if args.dataset == 'davis':
            save_name_expression = {0: 'Davis17_annot1', 1: 'Davis17_annot1_full_video', 2: 'Davis17_annot2',
                                    3: 'Davis17_annot2_full_video'}
        else:
            save_name_expression = {0: 'anno'}

        anno_masks = []  # [num_obj+1, video_len, h, w], +1 for background

        for obj_id in range(num_obj):
            if args.dataset == 'davis':
                i = obj_id * 4 + anno_id
            else:
                i = obj_id

            video_name = meta[i]["video"]
            exp = meta[i]["exp"]
            exp_id = meta[i]["exp_id"]
            # obj_id = meta[i]["obj_id"]
            frames = meta[i]["frames"]


            output[f'{video_name}_{exp_id}'] = 0

            width = argmax_points[anno_id][obj_id][2]
            height = argmax_points[anno_id][obj_id][3]

            if mask[height, width] == (obj_id+1):
            # if mask[height, width] > 0:
                correct += 1
                output[f'{video_name}_{exp_id}'] = 1
            total += 1

    return correct, total, output



