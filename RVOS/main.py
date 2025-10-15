
import sys
import pathlib
cur_path = pathlib.Path(__file__).parent.resolve()
sys.path.append(cur_path)
from pipeline import ModifiedMochiPipeline
import gc
import modified_dit
from collections import defaultdict
import datetime


import time
import numpy as np
import pickle
import pandas as pd
import spacy

import os
os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"
import cv2

from pycocotools import mask as cocomask
from eval_tools.metrics import db_eval_iou, db_eval_boundary
from video_processing_sam2 import video_processing_sam2, point_eval_first_frame
from video_processing_mochi import video_processing_mochi
import multiprocessing as mp

import args_file

# Import spacy utilities when available
try:
    from hybridGL_utils import extract_noun_phrase, extract_dir_phrase, extract_rela_word, extract_nouns
    SPACY_UTILS_AVAILABLE = True
except ImportError:
    SPACY_UTILS_AVAILABLE = False
    print("Warning: hybridGL_utils not available, spacy functionality will be limited")


import torch
from PIL import Image
import json
import argparse


NUM_WOEKERS = 12

parser = argparse.ArgumentParser(description='Description of your program', parents=[args_file.get_args_parser()])

known_args, _ = parser.parse_known_args()

parser.add_argument('--general_caption_as_prompt', action='store_true', default=False, help='')
parser.add_argument('--filter_stop_words', action='store_true', default=False, help='')
parser.add_argument('--sinks', nargs='+', type=str, default=['the', 'of', 'and', 'to', 'a', 'in', 'that', 'is', 'are', 'as', 'at', 'be', 'by', 'on', 'was', 'for', 'pink', 'whence', 'whither', 'thereupon', 'hereupon', 'wherein', 'whereupon', 'heretofore', 'thence', 'henceforth', 'whereby'], help='')
parser.add_argument('--random_vectors_instead_sinks', action='store_true', default=False, help='')

parser.add_argument('--mochi', action='store_true', default=False, help='preprocess with mochi')
parser.add_argument('--layer_start',  type=int, default=0, help='')
parser.add_argument('--layer_end',  type=int, default=45, help='')

parser.add_argument('--sam2', action='store_true', default=False, help='postprocess with sam2')
parser.add_argument('--sam2_path', type=str, default="/BS/kukleva3/work/sources/sam2", help='')
parser.add_argument('--sam_model', type=str, default='big', help='small or big; postprocess with sam2')
parser.add_argument('--point_eval', action='store_true', default=False, help='postprocess with sam2')

parser.add_argument('--eval', action='store_true', default=False, help='full eval')
parser.add_argument('--eval_davis_path', type=str, default="/BS/kukleva3/work/sources/MUTR", help='path to MUTR repo for full davis evaluation')
parser.add_argument('--get_numbers', action='store_true', default=False, help='retrieve numbers for davis')


parser.add_argument('--num_inference_steps',  type=int, default=1000, help='save cross attention maps with concepts')
parser.add_argument('--guidance_scale',  type=float, default=1.0, help='')
parser.add_argument('--generator_seed',  type=int, default=424242, help='')
parser.add_argument('--output_dir_sam2_masks_for_eval',  type=str, default='', help='')
parser.add_argument('--name_exp',  type=str, default='test_debug_01', help='')


parser.add_argument('--compute_concepts', action='store_true', default=False, help='denoising without inversion')
parser.add_argument('--compute_cross_attention', action='store_true', default=False, help='denoising without inversion')
parser.add_argument('--compute_actual_ca', action='store_true', default=False, help='denoising without inversion')
parser.add_argument('--no_use_extra_sw', action='store_true', default=False, help='denoising without inversion')

# parser.add_argument('--fc1', action='store_true', default=False, help='denoising without inversion')
parser.add_argument('--time_min', type=int, default=990, help='')
parser.add_argument('--time_max', type=int, default=999, help='')
parser.add_argument('--time_iter', type=int, default=10, help='')

parser.add_argument('--dataset', default='davis', help='davis | youtube | mevis')
parser.add_argument("--output_path", type=str, default="output/")

parser.add_argument('--mevis_path', type=str, default='data/mevis/', help='')
parser.add_argument("--mevis_exp_path", type=str, default="valid_u/meta_expressions.json")
parser.add_argument("--mevis_mask_path", type=str, default="valid_u/mask_dict.json")
parser.add_argument("--mevis_pred_path", type=str, default="output/mevis")
parser.add_argument("--mevis_save_name", type=str, default="mevis_val.json")
parser.add_argument("--mevis_root", default="valid_u/JPEGImages" )
parser.add_argument("--mevis_gpt", default="valid_u/mevis_gpt_captions" )
parser.add_argument("--mevis_annotations", default="" )

parser.add_argument('--youtube_path', type=str, default='data/ref-youtube-vos/', help='')
parser.add_argument("--youtube_exp_path", type=str, default="valid/meta_expressions_challenge.json")
parser.add_argument("--youtube_pred_path", type=str, default="output/youtube")
parser.add_argument("--youtube_save_name", type=str, default="youtube_val.json")
parser.add_argument("--youtube_root", default="valid/JPEGImages" )
parser.add_argument("--youtube_annotations", default="valid/Annotations" )
parser.add_argument("--youtube_gpt", default="valid/youtube_gpt_captions.json" )

parser.add_argument('--davis_path', type=str, default='data/ref-davis/', help='')
parser.add_argument("--davis_exp_path", type=str, default="meta_expressions/valid/meta_expressions.json")
parser.add_argument("--davis_pred_path", type=str, default="output/davis")
parser.add_argument("--davis_save_name", type=str, default="davis_val.json")
parser.add_argument("--davis_root", default="valid/JPEGImages/" )
parser.add_argument("--davis_annotations", default="valid/Annotations/" )
parser.add_argument("--davis_gpt", default="davis_gpt_captions.json" )

parser.add_argument("--point_eval_per_video", action='store_true', default=False, help='')


parser.add_argument("--save_sam_per_frame", action='store_true', default=False, help='')

parser.add_argument("--use_spacy", action='store_true', default=False, help='')
parser.add_argument("--use_spacy_direction", action='store_true', default=False, help='')
parser.add_argument("--stop_word_file", type=str, default='stop_words', help='')


args = parser.parse_args()

# print(__name__)

# Initialize spacy if requested
nlp = None
if args.use_spacy:
    if not SPACY_UTILS_AVAILABLE:
        print("Warning: hybridGL_utils not available, disabling spacy functionality")
        args.use_spacy = False
    else:
        try:
            import spacy
            # spacy.cli.download("en_core_web_sm")
            # spacy.cli.download("en_core_web_lg")
            nlp = spacy.load('en_core_web_lg')
            print("Spacy model loaded successfully")
        except ImportError:
            print("Warning: spacy not available, falling back to non-spacy processing")
            args.use_spacy = False
        except OSError:
            print("Warning: en_core_web_lg model not found, falling back to non-spacy processing")
            args.use_spacy = False

def process_text_with_spacy(text, nlp_model):
    """Process text using spacy to extract linguistic features"""
    if not args.use_spacy or nlp_model is None:
        return {'original': text}
    
    # Clean up text similar to hybridGL.py
    doc = nlp_model(text.lower())
    sentence_for_spacy = []
    
    for token in doc:
        if token.text == ' ':
            continue
        sentence_for_spacy.append(token.text)
    
    processed_text = ' '.join(sentence_for_spacy)
    
    # Extract linguistic features with error handling
    try:
        noun_phrase = extract_noun_phrase(processed_text, nlp_model)
        direction_flag = extract_dir_phrase(processed_text, nlp_model)
        relation_flag = extract_rela_word(processed_text, nlp_model)
        
        # Safe extraction of other nouns
        extracted_nouns = extract_nouns(processed_text, nlp_model)
        other_nouns = extracted_nouns[0] if extracted_nouns and len(extracted_nouns) > 0 else []
        
        result = {
            'original': text,
            'processed': processed_text,
            'noun_phrase': noun_phrase if noun_phrase else text,
            'direction_flag': direction_flag if direction_flag else 'none',
            'relation_flag': relation_flag if relation_flag else 'none',
            'other_nouns': other_nouns if isinstance(other_nouns, list) else []
        }
    except Exception as e:
        print(f"Warning: Spacy processing failed for '{text}': {e}")
        result = {
            'original': text,
            'processed': processed_text,
            'noun_phrase': text,
            'direction_flag': 'none',
            'relation_flag': 'none',
            'other_nouns': []
        }
    
    return result

palette_img = "data/blackswan.png"
palette = Image.open(palette_img).getpalette()

total_count = 0
gt_count = 0

def eval_queue_youtube(q, rank, out_dict, pred_path, annotations):
    global args, total_count, gt_count

    while not q.empty():
        exp_dict = json.load(open(args.youtube_exp_path))['videos']
        # print(q.qsize())
        vid_name, exp = q.get()

        vid = exp_dict[vid_name]

        exp_name = f'{vid_name}_{exp}'
        anno_0 = cv2.imread(f'{annotations}/{vid_name}/{exp}/{vid["frames"][0]}.png', cv2.IMREAD_GRAYSCALE)
        h, w = anno_0.shape
        vid_len = len(vid['frames'])
        gt_masks = np.zeros((vid_len, h, w), dtype=np.uint8)
        pred_masks = np.zeros((vid_len, h, w), dtype=np.uint8)

        for frame_idx, frame_name in enumerate(vid['frames']):

            pred_mask_tmp = cv2.imread(f'{pred_path}/{vid_name}/{exp}/{frame_name}.png', cv2.IMREAD_GRAYSCALE)
            if pred_mask_tmp.shape[0] != h or  pred_mask_tmp.shape[1] != w:
                pred_mask_tmp = cv2.resize(pred_mask_tmp, (w,h), interpolation=cv2.INTER_LINEAR)
            pred_masks[frame_idx] = pred_mask_tmp
            gt_masks[frame_idx] = cv2.imread(f'{annotations}/{vid_name}/{exp}/{frame_name}.png', cv2.IMREAD_GRAYSCALE)
        j = db_eval_iou(gt_masks, pred_masks).mean()
        f = db_eval_boundary(gt_masks, pred_masks).mean()
        out_dict[exp_name] = [j, f]


def eval_queue_mevis(q, rank, out_dict, mevis_pred_path):
    while not q.empty():
        exp_dict = json.load(open(args.mevis_exp_path))['videos']
        mask_dict = json.load(open(args.mevis_mask_path))
        vid_name, exp = q.get()

        vid = exp_dict[vid_name]

        exp_name = f'{vid_name}_{exp}'

        if not os.path.exists(f'{mevis_pred_path}/{vid_name}'):
            print(f'{vid_name} not found')
            out_dict[exp_name] = [0, 0]
            continue

        pred_0_path = f'{mevis_pred_path}/{vid_name}/{exp}/00000.png'
        pred_0 = cv2.imread(pred_0_path, cv2.IMREAD_GRAYSCALE)
        h, w = pred_0.shape
        vid_len = len(vid['frames'])
        gt_masks = np.zeros((vid_len, h, w), dtype=np.uint8)
        pred_masks = np.zeros((vid_len, h, w), dtype=np.uint8)

        anno_ids = vid['expressions'][exp]['anno_id']

        for frame_idx, frame_name in enumerate(vid['frames']):
            for anno_id in anno_ids:
                mask_rle = mask_dict[str(anno_id)][frame_idx]
                if mask_rle:
                    gt_masks[frame_idx] += cocomask.decode(mask_rle)

            pred_masks[frame_idx] = cv2.imread(f'{mevis_pred_path}/{vid_name}/{exp}/{frame_name}.png', cv2.IMREAD_GRAYSCALE)

        j = db_eval_iou(gt_masks, pred_masks).mean()
        f = db_eval_boundary(gt_masks, pred_masks).mean()
        out_dict[exp_name] = [j, f]

def mochi_inference(video_list, video_path, data, save_path):

    model_id = "genmo/mochi-1-preview"
    # cache_dir = 'output/mochi/models'
    dtype = torch.bfloat16

    transformer = modified_dit.ModifiedMochiTransformer3DModel.from_pretrained(
        model_id,
        subfolder="transformer",
        torch_dtype=dtype,
        # cache_dir=cache_dir,
    )

    pipe = ModifiedMochiPipeline.from_pretrained(
        model_id,
        transformer=transformer,
        torch_dtype=dtype,
        # cache_dir=cache_dir,
    ).to("cuda")


    # mochi processing
    video_iterator = 0
    # video_list = ['goat']

    for video_name in video_list:
        video_path_local = os.path.join(video_path, video_name)
        if not os.path.exists(video_path_local): continue
        video_data = data[video_name]
        video_data['video_name'] = video_name
        print(f'Video #{video_iterator},  {datetime.datetime.now()}')
        video_iterator += 1
        # Add spacy processing to video_data if enabled
        if args.use_spacy and nlp is not None:
            # Process expressions with spacy
            for exp_key, exp_data in video_data.get("expressions", {}).items():
                if "exp" in exp_data:
                    spacy_result = process_text_with_spacy(exp_data["exp"], nlp)
                    exp_data["spacy_processed"] = spacy_result
                    if args.use_spacy:
                        print(f"Spacy processing for '{exp_data['exp']}':")
                        print(f"  Noun phrase: {spacy_result.get('noun_phrase', 'N/A')}")
                        print(f"  Direction: {spacy_result.get('direction_flag', 'N/A')}")
                        print(f"  Relation: {spacy_result.get('relation_flag', 'N/A')}")
                        print(f"  Other nouns: {spacy_result.get('other_nouns', [])}")
        

        video_processing_mochi(pipe, transformer, video_path_local, save_path, video_data, args)

    del transformer
    del pipe
    gc.collect()
    torch.cuda.empty_cache()


def sam2(video_list, video_path, data, save_path):
    if args.sam_model == 'big':
        sam2_checkpoint = "checkpoints/sam2.1_hiera_large.pt"
        model_cfg = "configs/sam2.1/sam2.1_hiera_l.yaml"


    elif args.sam_model == 'small':
        sam2_checkpoint = "checkpoints/sam2.1_hiera_small.pt"
        model_cfg = "configs/sam2.1/sam2.1_hiera_s.yaml"

    device = torch.device("cuda")

    sys.path.append(args.sam2_path)
    from sam2.build_sam import build_sam2_video_predictor

    predictor = build_sam2_video_predictor(model_cfg, sam2_checkpoint, device=device)


    for video_name in video_list:
        video_path_local = os.path.join(video_path, video_name)
        if not os.path.exists(video_path_local): continue
        video_data = data[video_name]
        video_data['video_name'] = video_name

        cur_save_path = os.path.join(save_path, "mochi_output", video_name)

        argmax_points_path = cur_save_path + f'/argmax_points.pkl'
        if os.path.exists(cur_save_path + f'/argmax_points.pkl'):
            with open(argmax_points_path, 'rb') as f:
                argmax_points = pickle.load(f)
        else:
            argmax_points = None
            print(argmax_points_path)

        video_processing_sam2(video_path_local, save_path, video_data, argmax_points, predictor, args, palette)

def point_eval(video_list, video_path, video_path_anno, data, save_path):
    total = 0
    correct = 0
    output_dict = {}
    for video_name in video_list:
        video_path_local = os.path.join(video_path, video_name)
        gt_path_local = os.path.join(video_path_anno, video_name)
        if not os.path.exists(video_path_local): continue
        video_data = data[video_name]
        video_data['video_name'] = video_name

        cur_save_path = os.path.join(save_path, "mochi_output", video_name)

        argmax_points_path = cur_save_path + f'/argmax_points.pkl'
        if os.path.exists(cur_save_path + f'/argmax_points.pkl'):
            with open(argmax_points_path, 'rb') as f:
                argmax_points = pickle.load(f)
        else:
            argmax_points = None
            print(argmax_points_path)

        correct_cur, total_cur, output_dict_video = point_eval_first_frame(gt_path_local, video_data, argmax_points, args)
        correct += correct_cur
        total += total_cur
        output_dict.update(output_dict_video)

    return total, correct, output_dict

def eval_eval(args, save_path):
    global total_count, gt_count
    if args.dataset == 'davis':
        sys.path.append(args.eval_davis_path)
        try:
            # from MUTR import .inference_davis import eval_davis
            from inference_davis import eval_davis
            eval_davis_available = True
        except ImportError:
            print('Eval Davis is not available')
            eval_davis_available = False

        if eval_davis_available:
            results = defaultdict(list)
            output = eval_davis(os.path.join(args.output_dir_sam2_masks_for_eval, 'Davis17_annot1'), args)
            for k, v in output.items(): results[k].append(v)
            output = eval_davis(os.path.join(args.output_dir_sam2_masks_for_eval, 'Davis17_annot1_full_video'), args)
            for k, v in output.items(): results[k].append(v)
            output = eval_davis(os.path.join(args.output_dir_sam2_masks_for_eval, 'Davis17_annot2'), args)
            for k, v in output.items(): results[k].append(v)
            output = eval_davis(os.path.join(args.output_dir_sam2_masks_for_eval, 'Davis17_annot2_full_video'), args)
            for k, v in output.items(): results[k].append(v)

            for k, v in results.items():
                results[k] = np.array(v).mean()

            print(results)

    elif args.dataset == 'youtube':
        queue = mp.Queue()

        exp_dict = json.load(open(args.youtube_exp_path))['videos']

        output_dict = mp.Manager().dict()

        for vid_name in exp_dict:
            vid = exp_dict[vid_name]
            for exp in vid['expressions']:
                queue.put([vid_name, exp])

        start_time = time.time()
        processes = []
        for rank in range(NUM_WOEKERS):
            p = mp.Process(target=eval_queue_youtube, args=(
            queue, rank, output_dict, args.output_dir_sam2_masks_for_eval, args.youtube_annotations))
            p.start()
            processes.append(p)

        for p in processes:
            p.join()

        save_name = f'{save_path}/{args.youtube_save_name}'

        with open(save_name, 'w') as f:
            json.dump(dict(output_dict), f)

        j = [output_dict[x][0] for x in output_dict]
        f = [output_dict[x][1] for x in output_dict]

        print(f'{total_count=}, {gt_count=}')

        print(f'J: {np.mean(j)}')
        print(f'F: {np.mean(f)}')
        print(f'J&F: {(np.mean(j) + np.mean(f)) / 2}')

        end_time = time.time()
        total_time = end_time - start_time
        print("time: %.4f s" % (total_time))

    elif args.dataset in ['mevis']:
        queue = mp.Queue()

        exp_dict = json.load(open(args.mevis_exp_path))['videos']
        mask_dict = json.load(open(args.mevis_mask_path))

        output_dict = mp.Manager().dict()

        for vid_name in exp_dict:
            vid = exp_dict[vid_name]
            for exp in vid['expressions']:
                queue.put([vid_name, exp])

        start_time = time.time()
        processes = []
        for rank in range(NUM_WOEKERS):
            p = mp.Process(target=eval_queue_mevis, args=(queue, rank, output_dict, args.output_dir_sam2_masks_for_eval))
            p.start()
            processes.append(p)

        for p in processes:
            p.join()

        save_name = f'{save_path}/{args.youtube_save_name}'
        with open(save_name, 'w') as f:
            json.dump(dict(output_dict), f)

        j = [output_dict[x][0] for x in output_dict]
        f = [output_dict[x][1] for x in output_dict]

        print(f'J: {np.mean(j)}')
        print(f'F: {np.mean(f)}')
        print(f'J&F: {(np.mean(j) + np.mean(f)) / 2}')

        end_time = time.time()
        total_time = end_time - start_time
        print("time: %.4f s" % (total_time))


def main(exp_name='test'):
    global args, total_count, gt_count

    args.dataset_file = "davis"


    if args.dataset == 'davis':
        video_path = args.davis_root
        video_path_anno = args.davis_annotations
        meta_file = args.davis_exp_path
    elif args.dataset == 'mevis':
        video_path = args.mevis_root
        video_path_anno = args.mevis_annotations
        meta_file = args.mevis_exp_path
    elif args.dataset == 'youtube':
        video_path = args.youtube_root
        video_path_anno = args.youtube_annotations
        meta_file = args.youtube_exp_path
    else:
        raise ValueError('Unknown dataset')

    with open(meta_file, "r") as f:
        data = json.load(f)["videos"]


    save_path = f'{args.output_path}/{args.dataset}/{exp_name}'
    os.makedirs(save_path, exist_ok=True)

    video_list = list(data.keys())
    video_list = np.random.permutation(video_list).tolist()

    start_time = time.time()


    ###################################################################################################
    ###################################################################################################
    # MOCHI preprocessing

    if args.mochi:

        stop_words = []
        with open(f'eval_tools/{args.stop_word_file}.txt', 'r') as f:
            for line in f:
                line = line.strip()
                stop_words.append(line)

        mochi_inference(video_list, video_path, data, save_path)

    total_time = time.time() - start_time
    total_time_str = str(datetime.timedelta(seconds=int(total_time)))
    print('Mochi time {}'.format(total_time_str))

    ###################################################################################################
    ###################################################################################################
    # SAM2 postprocessing

    args.output_dir_sam2_masks_for_eval = os.path.join(save_path, "sam2_masks_for_eval")
    start_time = time.time()

    if args.sam2:
        sam2(video_list, video_path, data, save_path)

    total_time = time.time() - start_time
    total_time_str = str(datetime.timedelta(seconds=int(total_time)))
    print('SAM2 time {}'.format(total_time_str))

    ###################################################################################################
    ###################################################################################################
    # point eval instead of SAM

    if args.point_eval:

        total, correct, output_dict = point_eval(video_list, video_path, video_path_anno, data, save_path)

        total_time = time.time() - start_time
        total_time_str = str(datetime.timedelta(seconds=int(total_time)))
        print('Point Eval time {}'.format(total_time_str))
        print(f'{total=}, {correct=}, {correct/total=}')
        if args.point_eval_per_video:
            for k, v in sorted(output_dict.items(), key=lambda item: item[0]):
                print(f'{k}, {v}')


    ###################################################################################################
    ###################################################################################################
    # eval per dataset

    start_time = time.time()


    if args.eval:
        eval_eval(args, save_path)
        # print(f'{total_count=}, {gt_count=}, {gt_count/total_count=}')

    total_time = time.time() - start_time
    total_time_str = str(datetime.timedelta(seconds=int(total_time)))
    print('Eval time {}'.format(total_time_str))

    ###################################################################################################
    ###################################################################################################
    # get calculated numbers for specified experiment

    if args.get_numbers:
        if args.dataset == 'davis':
            results = defaultdict(int)

            csv_name_global = f'global_results-{args.set}.csv'

            for suffix in ['Davis17_annot1', 'Davis17_annot1_full_video', 'Davis17_annot2' , 'Davis17_annot2_full_video']:
                results_path = os.path.join(args.output_dir_sam2_masks_for_eval, suffix)
                csv_name_global_path = os.path.join(results_path, csv_name_global)
                df = pd.read_csv(csv_name_global_path)
                results['J&F-Mean'] += df['J&F-Mean'][0]
                results['J-Mean'] += df['J-Mean'][0]
                results['F-Mean'] += df['F-Mean'][0]

            results['J&F-Mean'] = results['J&F-Mean'] / 4
            results['J-Mean'] = results['J-Mean'] / 4
            results['F-Mean'] = results['F-Mean'] / 4

            print(results)
            print(f"{results['J&F-Mean']}, {results['J-Mean']}, {results['F-Mean']}")



print(__name__)
if __name__ == '__main__':

    print(args)
    name_exp = args.name_exp

    if args.dataset == 'davis':
        args.davis_exp_path = args.davis_path + '/meta_expressions/valid/meta_expressions.json'
        args.davis_root = args.davis_path + '/valid/JPEGImages/'
        args.davis_annotations = args.davis_path + '/valid/Annotations/'
        args.davis_pred_path = args.output_path + '/davis'

    elif args.dataset == 'youtube':
        args.youtube_exp_path = args.youtube_path + '/valid/meta_expressions_challenge.json'
        args.youtube_root = args.youtube_path + '/valid/JPEGImages'
        args.youtube_annotations = args.youtube_path + '/valid/Annotations'
        args.youtube_pred_path = args.output_path + '/youtube'
    elif args.dataset == 'mevis':
        args.mevis_exp_path = args.mevis_path + '/valid_u/meta_expressions.json'
        args.mevis_mask_path = args.mevis_path + '/valid_u/mask_dict.json'
        args.mevis_root = args.mevis_path + '/valid/Annotations'
        args.youtube_annotations = args.mevis_path + '/valid/Annotations'
        args.youtube_pred_path = args.output_path + '/mevis'

    main(name_exp)
