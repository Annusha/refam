import os
import torch
import numpy as np
from PIL import Image
from tqdm import tqdm
import matplotlib.pyplot as plt
import torch.nn.functional as F
import argparse

# Import RefAM Pipeline
from flux_concept.pipeline import RefAMFluxPipeline

import sys

# Import utilities
from utils import (
    load_spacy_model,
    load_stop_words,
    get_bias_map,
    process_text_with_spacy,
    get_token_strings,
    get_token_attn_max_point,
    find_mask_at_point,
)
from hybridGL_utils import Compute_IoU
from refer.refer import REFER

from segment_anything import sam_model_registry, SamAutomaticMaskGenerator

def get_args():
    parser = argparse.ArgumentParser(description='RefAM Evaluation')
    parser.add_argument('--dataset', default='refcoco', help='refcoco, refcoco+, or refcocog')
    parser.add_argument('--splitBy', default='unc', help='split method')
    parser.add_argument('--split', default='val', help='split name')
    parser.add_argument('--refer_data_root', default='./refer/data/', help='REFER dataset root directory')
    parser.add_argument('--seed', default=53557, type=int, help='random seed')
    parser.add_argument('--noise_step', default="360,480", help='noise steps, comma separated for multiple')
    parser.add_argument('--inference_steps', default=1000, type=int, help='diffusion inference steps')
    parser.add_argument('--model_id', default='black-forest-labs/FLUX.1-dev', help='FLUX model ID')
    parser.add_argument('--sam_checkpoint', default='checkpoints/sam_vit_h_4b8939.pth', help='SAM checkpoint path')
    parser.add_argument('--height', default=1024, type=int, help='height of the image')
    parser.add_argument('--width', default=1024, type=int, help='width of the image')
    
    return parser.parse_args()

args = get_args()

# Model configuration
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DTYPE = torch.bfloat16 if DEVICE == "cuda" else torch.float32

SPLIT_BY = args.splitBy
SPLIT = args.split
REFER_DATA_DIR = args.refer_data_root

# Load SAM model
print("Loading SAM model...")
sam = sam_model_registry['default'](checkpoint=args.sam_checkpoint)
sam.to(DEVICE)

# Generate all masks
mask_generator = SamAutomaticMaskGenerator(
    sam,
    points_per_side=8,
    pred_iou_thresh=0.7,
    stability_score_thresh=0.7
)

SINKS_LIST = [".", "_", "with", "to", "<\s>", "and", "pink", "a", "the", "<\s>", "but", "blue", "green", "white", "<\s>", "sky", "field", "wall", "grass", "<\s>"] 
SINKS = " ".join(SINKS_LIST)

# RefAM parameters
SEED = args.seed
LAYERS = range(4, 19) 
noise_step_str = args.noise_step
if "," in noise_step_str:
    NOISE_STEP = [int(x) for x in noise_step_str.split(",")]
else:
    NOISE_STEP = int(noise_step_str)
GUIDANCE_SCALE = 3.5

# Load FLUX pipeline
print("Loading FLUX pipeline...")
pipe = RefAMFluxPipeline(
    args.model_id,
    args.inference_steps,
    DEVICE,
    DTYPE,
    LAYERS,
    SEED,
)

print("✓ FLUX pipeline loaded")

# Load spaCy model (for spatial reasoning)
nlp = load_spacy_model('en_core_web_lg')

# Load stop words
stop_words = load_stop_words('data/stop_words.txt')
print(f"✓ Loaded {len(stop_words)} stop words")

if args.dataset == 'refcocog':
    args.splitBy = 'umd'  # umd or google in refcocog
else:
    args.splitBy = 'unc'  # unc in refcoco, refcoco/refcoco+


refer = REFER(args.refer_data_root, dataset=args.dataset,  splitBy=args.splitBy)
ref_ids = refer.getRefIds(split=args.split)


def process_image(image_id, concept_prompts, source_prompt, ref_mask, ref):
    global cum_I, cum_U, m_IoU

    INPUT_FRAMES_DIR = os.path.join(refer.IMAGE_DIR, image_id)
    image = Image.open(INPUT_FRAMES_DIR).convert("RGB")

    image_pil = image
    H, W = (image.size[1], image.size[0])
    image = np.array(image)
    image = torch.from_numpy(image).permute(2, 0, 1).float() / 255.
    image = image.unsqueeze(0)
    image = F.interpolate(
        image, size=(args.height, args.width), mode='bilinear', 
        align_corners=False, antialias=True
    ).to(DTYPE).to(DEVICE)

    sam_img = np.array(image_pil)
    all_masks = mask_generator.generate(sam_img)

    with torch.no_grad():
        if SEED is not None:
            torch.manual_seed(SEED)
            torch.cuda.manual_seed_all(SEED)
        
        attns = pipe(
            image=image,
            source_prompt=source_prompt,
            concept_prompts=[sent + " " + SINKS for sent in concept_prompts],
            noise_steps=NOISE_STEP,
            guidance_scale=GUIDANCE_SCALE,
        )


    for c_idx, concept_prompt in enumerate(concept_prompts):
        spacy_result = process_text_with_spacy(concept_prompt, nlp)

        attn = attns[c_idx]

        # Get token strings and indices
        token_strs, indices, max_l = get_token_strings(
            concept_prompt + " " + SINKS,
            pipe.tokenizer_2,
            spacy_result=spacy_result,
            stop_words=stop_words
        )

        # Generate spatial bias map
        _, h, w = attn.shape
        bias_map = get_bias_map((h, w), spacy_result=spacy_result)

        H, W = sam_img.shape[:2]

        y, x = get_token_attn_max_point(
            attn,
            indices,
            size=(H, W),
            max_l=max_l,
            bias_map=bias_map,
        )
        # Find mask at attention peak
        query_points = [[x, y]]
        selected_mask = find_mask_at_point(all_masks, query_points)
        selected_mask = torch.tensor(selected_mask).bool()

        _, m_IoU, cum_I, cum_U = Compute_IoU(selected_mask, ref_mask, cum_I, cum_U, m_IoU)

cum_I, cum_U = 0, 0
m_IoU = []

print('Starting evaluation...')
pbar = tqdm(enumerate(ref_ids), total=len(ref_ids))
for ind, ref_id in pbar:
    # if ind > 10: 
    #     break
    ref = refer.loadRefs(ref_id)[0]
    ref_mask = torch.tensor(np.array(refer.getMask(ref)['mask'])).bool()

    concept_prompts = [
        s["sent"]
        for s in ref["sentences"]
    ]
    image_id = refer.Imgs[ref['image_id']]['file_name']

    process_image(image_id, concept_prompts, ref["caption"], ref_mask, ref)

    current_overall = cum_I * 100.0 / cum_U if cum_U > 0 else 0.0
    current_mean = torch.mean(torch.tensor(m_IoU)).item() * 100.0 if len(m_IoU) > 0 else 0.0
    pbar.set_postfix({"oIoU": f"{current_overall:.2f}", "mIoU": f"{current_mean:.2f}"})

overall = cum_I * 100.0 / cum_U
mean_IoU = torch.mean(torch.tensor(m_IoU)) * 100.0

print(f"Overall IoU: {overall:.2f}")
print(f"Mean IoU: {mean_IoU:.2f}")
