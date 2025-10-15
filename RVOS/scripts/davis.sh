#!/bin/bash -x

python main.py \
--dataset davis \
--name_exp test \
--mochi \
--compute_concepts \
--filter_stop_words \
--general_caption_as_prompt \
--use_spacy \
--use_spacy_direction \
--sam2 \
--sam2_path YOUR_SAM_PATH \
--eval \
--eval_davis_path YOUR_MUTR_PATH