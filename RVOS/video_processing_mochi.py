import PIL
from collections import defaultdict
from torch.nn import functional as F
from torchvision import transforms
import math
import einops
import numpy as np
import pickle
import random
import os
from PIL import Image
import diffusers.utils.torch_utils as util

from diffusers.pipelines.mochi.pipeline_mochi import retrieve_timesteps, linear_quadratic_schedule

import torch
import matplotlib.pyplot as plt
import json


stop_words = []
with open('eval_tools/stop_words.txt', 'r') as f:
    for line in f:
        line = line.strip()
        stop_words.append(line)


def show_points(coords, labels, ax, marker_size=200):
    pos_points = coords[labels==1]
    neg_points = coords[labels==0]
    ax.scatter(pos_points[:, 0], pos_points[:, 1], color='green', marker='*', s=marker_size, edgecolor='white', linewidth=1.25)
    ax.scatter(neg_points[:, 0], neg_points[:, 1], color='red', marker='*', s=marker_size, edgecolor='white', linewidth=1.25)


def video_processing_mochi(pipe, transformer, video_path, save_path, video_data, args):

    cur_save_path = os.path.join(save_path, "mochi_output", video_data["video_name"])
    if os.path.exists(cur_save_path + f'/argmax_points.pkl'): return

    #----------------------------------------------------------------------------------------------------------------
    # 1. preprocess video
    images_names = sorted([i for i in os.listdir(video_path) if i.endswith('jpg')])

    first_frame_path = os.path.join(video_path, images_names[0])
    first_frame_img = PIL.Image.open(first_frame_path)
    os.makedirs(cur_save_path, exist_ok=True)
    first_frame_img.save(os.path.join(cur_save_path, "first_frame.png"))

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Lambda(lambda x: 2.0 * x - 1.0),
    ])

    test_img = PIL.Image.open(os.path.join(video_path, images_names[0]))
    original_size = test_img.size # (848, 480)

    imgs = []
    for idx in images_names:
        frame_fname = os.path.join(video_path, idx)
        img = np.asarray(PIL.Image.open(frame_fname).resize((848, 480)))
        imgs.append(img)

    height = 480
    width = 848
    image = [transform(i).unsqueeze(0) for i in imgs]
    image = [torch.nn.functional.interpolate(i, (height, width)) for i in image]

    image = torch.cat(image).unsqueeze(0)
    len_image = 18 if len(imgs)-1 >= 18 else len(imgs)-1

    frame_idxs = [int(i) for i in np.linspace(0, len_image, 9)]
    buffer_subsampled = image[:, frame_idxs]
    buffer_subsampled = buffer_subsampled.permute(0, 2, 1, 3, 4) # torch.Size([1, 3, 9, 480, 848])


    #----------------------------------------------------------------------------------------------------------------
    # 2. vae encoding

    buffer_subsampled = buffer_subsampled.to('cuda')
    pipe.vae.to('cuda')
    with torch.no_grad():
        with torch.amp.autocast('cuda'):
            pipe.vae.gradient_checkpointing = False
            latents = pipe.vae.encode(buffer_subsampled.half(), return_dict=True)

    latent_model_input = latents[0].sample() # torch.Size([1, 12, 2, 60, 106])

    # ----------------------------------------------------------------------------------------------------------------
    # 2.1 collect tokenizer dict
    rev_vocab = {}
    for k, v in pipe.tokenizer.get_vocab().items():
        rev_vocab[v] = k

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

    #  for each annotator

    argmax_points = defaultdict(dict)

    if args.general_caption_as_prompt:
        if args.dataset == 'davis':
            output_path_gpt = os.path.join(args.davis_path, args.davis_gpt)
        elif args.dataset == 'youtube':
            output_path_gpt = os.path.join(args.youtube_path, args.youtube_gpt)
        elif args.dataset == 'mevis':
            output_path_gpt = os.path.join(args.mevis_path, args.mevis_gpt)
        with open(output_path_gpt, 'r') as f:
            general_prompts = json.load(f)


    for anno_id in range(anno_ids):  # 4 annotators
        # for davis
        if args.dataset == 'davis':
            save_name_expression = {0: 'Davis17_annot1', 1: 'Davis17_annot1_full_video', 2: 'Davis17_annot2', 3: 'Davis17_annot2_full_video'}
        else:
            save_name_expression = {0: 'anno'}


        for obj_id in range(num_obj):
            if args.dataset == 'davis':
                i = obj_id * 4 + anno_id
            else:
                i = obj_id
            video_name = meta[i]["video"]
            exp = meta[i]["exp"].lower()
            exp_id = meta[i]["exp_id"]
            frames = meta[i]["frames"]

            # Process spacy features if available
            spacy_data = None
            if hasattr(args, 'use_spacy') and args.use_spacy:
                # Look for spacy processed data in expressions
                exp_key = str(exp_id)
                if exp_key in expressions and "spacy_processed" in expressions[exp_key]:
                    spacy_data = expressions[exp_key]["spacy_processed"]
                    print(f"Using spacy features for expression '{exp}':")
                    print(f"  Noun phrase: {spacy_data.get('noun_phrase', 'N/A')}")
                    print(f"  Direction: {spacy_data.get('direction_flag', 'N/A')}")
                    print(f"  Relation: {spacy_data.get('relation_flag', 'N/A')}")

            #----------------------------------------------------------------------------------------------------------
            # 5. encode prompt and concepts

            if args.general_caption_as_prompt:
                prompt = general_prompts[video_name]
            else:
                prompt = ''

            sinks = args.sinks
            base_concepts = [exp]

            concepts = base_concepts + sinks

            if args.no_use_extra_sw:
                concepts = base_concepts

            num_videos_per_prompt=1
            max_sequence_length = 226
            guidance_scale = args.guidance_scale
            do_classifier_free_guidance = guidance_scale > 1.0

            negative_prompt = "" if do_classifier_free_guidance else None
            device = 'cuda'
            prompt_embeds = None
            negative_prompt_embeds = None

            prompt_embeds, prompt_attention_mask, negative_prompt_embeds, negative_prompt_attention_mask = pipe.encode_prompt(
                prompt,
                negative_prompt,
                do_classifier_free_guidance,
                num_videos_per_prompt=num_videos_per_prompt,
                prompt_embeds=prompt_embeds,
                negative_prompt_embeds=negative_prompt_embeds,
                max_sequence_length=max_sequence_length,
                device=device,
            )
            if do_classifier_free_guidance:
                prompt_embeds = torch.cat([negative_prompt_embeds, prompt_embeds], dim=0)
                prompt_attention_mask = torch.cat([negative_prompt_attention_mask, prompt_attention_mask], dim=0)

            concept_embeds, concept_attention_mask = pipe.encode_concepts(
                concepts,
                device=device,
                dtype=prompt_embeds.dtype,
                do_classifier_free_guidance=do_classifier_free_guidance,
                only_first_token=False,
                random_stop_words=args.random_vectors_instead_sinks
            )


            gather_dict = defaultdict(list)

            #----------------------------------------------------------------------------------------------------------
            # 6. denoise with current constant params

            assert args.time_max <= args.num_inference_steps
            # Ensure sampled indices fall within valid [0, len(timesteps)-1]
            # Note: np.linspace is inclusive on both ends, so avoid selecting len(timesteps)
            tmp_num_inference = args.num_inference_steps
            # Retrieve timesteps first, then compute safe bounds using its length
            num_inference_steps = args.num_inference_steps # 100
            threshold_noise = 0.025
            # from diffusers.pipelines.mochi.pipeline_mochi import linear_quadratic_schedule as lqs
            sigmas = linear_quadratic_schedule(num_inference_steps, threshold_noise)
            sigmas = np.array(sigmas)

            timesteps = None
            timesteps, num_inference_steps = retrieve_timesteps(
                pipe.scheduler,
                num_inference_steps,
                device,
                timesteps,
                sigmas,
            )

            # Safe bounds for fc1 indices
            max_idx = len(timesteps) - 1
            time_min_idx = max(0, min(args.time_min, max_idx))
            time_max_idx = max(0, min(args.time_max, max_idx))
            if time_max_idx < time_min_idx:
                time_max_idx = time_min_idx
            range_iter = [int(i) for i in np.linspace(time_min_idx, time_max_idx, args.time_iter)]

            rand_generator = torch.Generator()
            rand_generator.manual_seed(args.generator_seed)
            torch.manual_seed(args.generator_seed)
            random.seed(args.generator_seed)
            np.random.seed(args.generator_seed)

            base_latents = latent_model_input

            noise = util.randn_tensor(
                base_latents.shape,
                dtype=(base_latents.dtype if base_latents.is_floating_point() else torch.float32),
                device=torch.device('cuda'),
                generator=rand_generator,
            )
            noise = noise.to(base_latents.dtype)

            gather_dict = defaultdict(list)

            with pipe.progress_bar(total=args.time_iter) as progress_bar:
                for i, sampled_t_idx in enumerate(range_iter):

                    safe_idx = min(sampled_t_idx, len(timesteps) - 1)
                    t = timesteps[safe_idx]
                    sigma_idx = pipe.scheduler.index_for_timestep(t)
                    sigma = pipe.scheduler.sigmas[sigma_idx].flatten()
                    sigma = torch.as_tensor(sigma, device='cuda')
                    noisy_latent = sigma * base_latents + noise * (1.0 - sigma)

                    x_input = torch.cat([noisy_latent] * 2) if do_classifier_free_guidance else noisy_latent

                    with torch.no_grad():
                        timestep = torch.as_tensor(t, device='cuda').expand(noisy_latent.shape[0])
                        with torch.no_grad():
                            with torch.autocast(device_type="cuda", dtype=torch.float16):

                                transformer_output = transformer(
                                    hidden_states=x_input,
                                    encoder_hidden_states=prompt_embeds,
                                    encoder_attention_mask=prompt_attention_mask,
                                    concept_hidden_states=concept_embeds,
                                    concept_attention_mask=concept_attention_mask,
                                    timestep=timestep,
                                    return_dict=False,
                                    compute_concepts=args.compute_concepts,
                                    compute_cross_attention=args.compute_cross_attention,
                                    compute_actual_ca=args.compute_actual_ca
                                )


                                if args.compute_cross_attention:
                                    gather_dict['query'].append(transformer_output[1]['cross_query'])
                                    gather_dict['key'].append(transformer_output[1]['cross_key'])

                                if args.compute_concepts:
                                    gather_dict['query'].append(transformer_output[1]['cross_query_concept'])
                                    gather_dict['key'].append(transformer_output[1]['cross_key_concept'])


                                progress_bar.update()

            #----------------------------------------------------------------------------------------------------------
            # 7. collect tokenization of concepts and prompts

            text_inputs = pipe.tokenizer(
                [prompt],
                padding="max_length",
                max_length=226,
                truncation=True,
                add_special_tokens=True,
                return_tensors="pt",
            )

            tokenized_prompt = {}
            for ii, cidx in enumerate(text_inputs.input_ids[0]):
                tokenized_prompt[ii] = rev_vocab[cidx.item()]

            text_inputs_concepts = pipe.tokenizer(
                concepts,
                padding="max_length",
                max_length=226,
                truncation=True,
                add_special_tokens=True,
                return_tensors="pt",
            )

            out_concepts = ''
            tokenized_prompt_concetps = {}
            current_idx = 0

            for jj in range(len(text_inputs_concepts.input_ids)):
                for ii in range(sum(text_inputs_concepts.attention_mask[jj])):
                    cidx = text_inputs_concepts.input_ids[jj][ii]
                    out_concepts += f'{current_idx}: {rev_vocab[cidx.item()]} '
                    tokenized_prompt_concetps[current_idx] = rev_vocab[cidx.item()]
                    current_idx += 1

            #----------------------------------------------------------------------------------------------------------
            # 8. compute attention maps



            # Handle case where gather_dict might already contain tensors (from FC3)
            if isinstance(gather_dict['query'], list):
                gather_dict['query'] = torch.cat(gather_dict['query'])
                gather_dict['key'] = torch.cat(gather_dict['key'])
            # If already tensors, no need to concatenate
            torch.cuda.empty_cache()

            # todo: fix hard coding of how many dims I need
            # 3180 = 2 * 30 * 53 = (9 // 4) * (480 // 8 // 2 (vae & dit_patch)) * (848 // 8 // 2)


            if args.compute_actual_ca:
                query = gather_dict['query'].to('cuda') # torch.Size([10, 48, 3180, 3072])
                key = gather_dict['key'][:, :, :len(tokenized_prompt_concetps)].to('cuda') # torch.Size([10, 48, 226, 3072])
            else:
                query = gather_dict['query'][:, :, :, :3180].to('cuda')
                key = gather_dict['key'][:, :, :, 3180:].to('cuda')

            scale_factor = 1 / math.sqrt(query.size(-1))
            attn_weight = query @ key.transpose(-2, -1) * scale_factor

            del query
            del key
            torch.cuda.empty_cache()

            attn_weight = attn_weight.cpu()
            torch.cuda.empty_cache()

            import gc
            gc.collect()

            attn_weight2 = attn_weight

            if args.compute_actual_ca:
                attn_weight2 = attn_weight2.unsqueeze(2)

            attn_weight2 = torch.softmax(attn_weight2, dim=-1)
            attn_weight2 = einops.rearrange(
                attn_weight2,
                'batch ly attn_head (t h w) attn_dim -> batch ly attn_head t h w attn_dim ',
                h=30,
                w=53,
                t=2
            )

            attn_weight2 = attn_weight2.mean(2)  # over channels
            attn_weight2 = attn_weight2[:, :, 0]  # time step (second case - more usual - when img2txt)

            #----------------------------------------------------------------------------------------------------------
            # 9. compute avg. over layers concept_attention per concept

            concept_heatmaps_total = []

            attn_weight3 = attn_weight2[:, args.layer_start:args.layer_end].mean(1)  # average over layers


            attn_weight3 = attn_weight3.mean(0, keepdim=True)  # average over timesteps (batch)
            attn_weight3 = attn_weight3.permute(0, 3, 1, 2)  # comment if using the first, less standard way of computations
            # B x Concepts x H x W

            # if args.interpolate:
            #     inter_size = [original_size[1], original_size[0]]
            # else:
            inter_size = [60, 106]
            resized_attn_map = F.interpolate(attn_weight3, size=inter_size, mode='bilinear', align_corners=False)
            resized_attn_map = resized_attn_map.to(torch.float32).detach().cpu().numpy()[0]

            concept_heatmaps = resized_attn_map

            # concept_heatmaps = concept_heatmaps.to(torch.float32).detach().cpu().numpy()[batch]
            concept_heatmaps_min = concept_heatmaps.min()
            concept_heatmaps_max = concept_heatmaps.max()
            # Convert to a matplotlib color scheme
            cmap = "plasma"
            colored_heatmaps = []
            # frame = 0
            for concept_heatmap in concept_heatmaps:
                concept_heatmap = (concept_heatmap - concept_heatmaps_min) / (concept_heatmaps_max - concept_heatmaps_min)
                colored_heatmap = plt.get_cmap(cmap)(concept_heatmap)
                rgb_image = (colored_heatmap[:, :, :3] * 255).astype(np.uint8)
                colored_heatmaps.append(rgb_image)

            concept_heatmaps_curr = [PIL.Image.fromarray(concept_heatmap) for concept_heatmap in colored_heatmaps]
            concept_heatmaps_total.append(concept_heatmaps_curr)

            #----------------------------------------------------------------------------------------------------------
            # 10. visualize concept_attention per concept

            concept_heatmaps_local = concept_heatmaps_total[0]
            num_rows = len(concept_heatmaps_local) // 6 + 1
            fig, axes = plt.subplots(num_rows, 6, figsize=(5 * 6, 4 * num_rows))

            if num_rows == 1:
                axes = [axes]

            for i in range(len(axes)):
                for j in range(len(axes[0])):
                    ax = axes[i][j]
                    ax.clear()
                    idx = i * 6 + j
                    if idx >= len(concept_heatmaps_local) or idx >= len(tokenized_prompt_concetps):
                        continue
                    ax.set_title(f'C:{idx}, {tokenized_prompt_concetps[idx]}')
                    ax.imshow(concept_heatmaps[idx], cmap="viridis")

            cur_save_path = os.path.join(save_path, "mochi_output", video_name)
            os.makedirs(cur_save_path, exist_ok=True)
            os.makedirs(cur_save_path + '/attention_per_concept', exist_ok=True)
            fig.savefig(cur_save_path + '/attention_per_concept' + f"/{save_name_expression[anno_id]}_{exp_id}.png")
            plt.close(fig)

            #----------------------------------------------------------------------------------------------------------
            # 11. compute average  concept_attention for the concept
            concept_heatmaps = resized_attn_map
            # Convert to a matplotlib color scheme
            cmap = "plasma"
            concepts_heatmaps_mean = []

            concept_heatmaps_idx = 0
            noun_phrase = []
            if spacy_data and hasattr(args, 'use_spacy') and args.use_spacy:
                # Use noun phrase as primary concept if available and different from exp
                noun_phrase = spacy_data.get('noun_phrase', '')
                if noun_phrase and isinstance(noun_phrase, str) and noun_phrase.strip() and noun_phrase.lower() != exp.lower():
                    noun_phrase = noun_phrase.strip()
                else:
                    noun_phrase = ''
                    # base_concepts.extend([noun_phrase.strip()])  # Add as primary concept
            if noun_phrase:
                text_inputs_noun_phrase = pipe.tokenizer(
                    [noun_phrase],
                    padding="max_length",
                    max_length=226,
                    truncation=True,
                    add_special_tokens=True,
                    return_tensors="pt",
                )

                tokenized_noun_phrase = []
                for ii, cidx in enumerate(text_inputs_noun_phrase.input_ids[0]):
                    if text_inputs_noun_phrase.attention_mask[0][ii] == 0:  # means no more tokens
                        break
                    tokenized_noun_phrase.append(rev_vocab[cidx.item()])
            else:
                tokenized_noun_phrase = []

            print('tokenized_noun_phrase', tokenized_noun_phrase)


            for concept_idx in range(len(text_inputs_concepts.attention_mask)):
                concept_heatmap_curr = []
                for token_idx in range(len(text_inputs_concepts.attention_mask[concept_idx])):
                    if text_inputs_concepts.attention_mask[concept_idx][token_idx] == 0:  # means no more tokens
                        concept_heatmap_curr = np.array(concept_heatmap_curr).mean(0)

                        concepts_heatmaps_mean.append(concept_heatmap_curr)
                        break
                    try:
                        if args.filter_stop_words or args.use_spacy:
                            token = tokenized_prompt_concetps[token_idx]
                            token_tmp = token[1:] if token.startswith('▁') else token
                            if token == '</s>':
                                pass
                            elif args.filter_stop_words and (token in stop_words or token_tmp in stop_words or token == '▁'):
                                pass
                            elif args.use_spacy and tokenized_noun_phrase != []:
                                # spacy filtering
                                if token in tokenized_noun_phrase:
                                    concept_heatmap_curr.append(concept_heatmaps[concept_heatmaps_idx])
                            else:
                                concept_heatmap_curr.append(concept_heatmaps[concept_heatmaps_idx])
                        else:
                            concept_heatmap_curr.append(concept_heatmaps[concept_heatmaps_idx])
                        concept_heatmaps_idx += 1
                    except IndexError:
                        concept_heatmap_curr = np.array(concept_heatmap_curr).mean(0)
                        break
                break # preprocess only ref.expression for collection of the attention maps

            spatial_guided_heatmap = concepts_heatmaps_mean[0].copy()

            if spacy_data and hasattr(args, 'use_spacy') and args.use_spacy and args.use_spacy_direction:
                direction_flag = spacy_data.get('direction_flag', 'none')
                relation_flag = spacy_data.get('relation_flag', 'none')

                if direction_flag != 'none' or relation_flag != 'none':
                    print(f"Applying spatial guidance: direction={direction_flag}, relation={relation_flag}")

                    # Apply directional bias similar to hybridGL
                    h, w = spatial_guided_heatmap.shape

                    if direction_flag == 'left':
                        # Bias towards left side
                        bias = np.linspace(1.5, 0.5, w)
                        bias_map = np.tile(bias, (h, 1))
                        spatial_guided_heatmap *= bias_map

                    elif direction_flag == 'right':
                        # Bias towards right side
                        bias = np.linspace(0.5, 1.5, w)
                        bias_map = np.tile(bias, (h, 1))
                        spatial_guided_heatmap *= bias_map

                    elif direction_flag == 'up':
                        # Bias towards upper part
                        bias = np.linspace(1.5, 0.5, h)
                        bias_map = np.tile(bias.reshape(-1, 1), (1, w))
                        spatial_guided_heatmap *= bias_map

                    elif direction_flag == 'down':
                        # Bias towards lower part
                        bias = np.linspace(0.5, 1.5, h)
                        bias_map = np.tile(bias.reshape(-1, 1), (1, w))
                        spatial_guided_heatmap *= bias_map

                    elif direction_flag == 'middle':
                        # Bias towards center
                        bias_w = np.concatenate([np.linspace(0.5, 1.5, w//2), np.linspace(1.5, 0.5, w-w//2)])
                        bias_h = np.concatenate([np.linspace(0.5, 1.5, h//2), np.linspace(1.5, 0.5, h-h//2)])
                        bias_map = np.outer(bias_h, bias_w)
                        spatial_guided_heatmap *= bias_map


            argmax_idx = spatial_guided_heatmap.argmax()

            point_idx = np.unravel_index(argmax_idx, spatial_guided_heatmap.shape)

            cur_conc_hm = concepts_heatmaps_mean[0]

            concept_heatmaps_min = cur_conc_hm.min()
            concept_heatmaps_max = cur_conc_hm.max()

            cur_conc_hm = (cur_conc_hm - concept_heatmaps_min) / (concept_heatmaps_max - concept_heatmaps_min)
            colored_heatmap = plt.get_cmap(cmap)(cur_conc_hm)
            rgb_image = (colored_heatmap[:, :, :3] * 255).astype(np.uint8)

            plt.figure(figsize=(9, 6))
            plt.title(f"frame")
            plt.imshow(PIL.Image.fromarray(rgb_image))

            points = np.array([[point_idx[1], point_idx[0]]], dtype=np.float32)
            # for labels, `1` means positive click and `0` means negative click
            labels = np.array([1], np.int32)

            fig, ax = plt.subplots(nrows=1, ncols=1)  # create figure & 1 axis
            ax.set_title(f'C:, {concepts[0]}')
            ax.imshow(PIL.Image.fromarray(rgb_image))

            show_points(points, labels, ax)

            fig.savefig(cur_save_path + f"/{save_name_expression[anno_id]}_{exp_id}_avg_concept_attention.png")
            plt.close(fig)


            scale_factor_width = 8 * original_size[0] / width
            scale_factor_height = 8 * original_size[1] / height
            argmax_points[anno_id][obj_id] = [point_idx[1], point_idx[0],
                                            int(point_idx[1]*scale_factor_width), int(point_idx[0]*scale_factor_height)]

    with open(cur_save_path + f'/argmax_points.pkl', 'wb') as f:
        pickle.dump(argmax_points, f)
        # original_size = test_img.size  # (848, 480)


