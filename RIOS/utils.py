import os
import math
import torch
import numpy as np
import matplotlib.pyplot as plt
import torchvision
from typing import Optional, List, Dict, Tuple

# Try to import spacy utilities
try:
    from hybridGL_utils import extract_noun_phrase, extract_dir_phrase, extract_rela_word, extract_nouns
    SPACY_UTILS_AVAILABLE = True
except ImportError:
    SPACY_UTILS_AVAILABLE = False


def load_spacy_model(model_name='en_core_web_lg'):
    if not SPACY_UTILS_AVAILABLE:
        print("Warning: hybridGL_utils not available, spacy functionality will be limited")
        return None

    try:
        import spacy
        nlp = spacy.load(model_name)
        print(f"Spacy model '{model_name}' loaded successfully")
        return nlp
    except ImportError:
        print("Warning: spacy not available")
        return None
    except OSError:
        print(f"Warning: {model_name} model not found. Install with: python -m spacy download {model_name}")
        return None


def load_stop_words(stop_words_path='data/stop_words.txt'):
    stop_words = []
    if os.path.exists(stop_words_path):
        with open(stop_words_path, 'r') as f:
            for line in f:
                stop_words.append(line.strip())
    else:
        print(f"Warning: Stop words file not found at {stop_words_path}")
    return stop_words


# ==============================================================================
# RefAM Parser Constants
# ==============================================================================

REPRESENTATION_NOUNS = {
    "reflection", "image", "picture", "photo", "mirror", "shadow", "portrayal"
}

# Block Subtree (Spatial)
SPATIAL_BLOCKLIST = {
    "near", "behind", "above", "below", "beside", 
    "across", "between", "among", "outside", "next",
    "by", "but", "under", "underneath", "beneath", "far",
    "without"
}

# Verbs that imply spatial location/posture OR Action
SPATIAL_VERBS = {
    "drink", "laugh", "eat", "run", "walk", "watch", "smile", "cry", "pipe", "pip", "hide", "face", "hold", "contain",
    "sit", "stand", "lie", "lay", "park", "look",
    "show", "follow", "catch", "stuff", "hang", "lean", "empty",  
    "face", "point", "cook", "write"
}

# Strip Word, Allow Subtree (Attributes)
STRIPPED_CONNECTORS = {
    "wear", "wearing", "dressed", "hold", "holding", "have", "has", "having", "contain", "containing",
    "cover", "covered", "and", "show", "showing", "display", "displaying",
    "in", "on", "at", "by", "with", "from", "to", "of", "inside", "outside", "into"
}

# Strip Word (Grammar)
IGNORED_POS = {"DET", "PUNCT", "CC", "PRON", "AUX"} 
IGNORED_LEMMAS = {
    "be", "do", "seem", "appear", "there", "here", 
    "tired", "sorry", "more", "strip", "hardly", "looking",
    "only", "background", "foreground", "image", "picture", "photo", "scene", "view", "lol", "reflection", "mirror", "shadow",
    "written", "though", "just", "lil", "mtf", "othe", "rt", "across"
}


class _RefExpParser:
    def __init__(self, doc, nlp=None):
        self.doc = doc
        self.nlp = nlp
        
        # Initialize Semantic Anchors if NLP available
        self.clothing_anchors = None
        self.partitive_anchors = None
        
        if self.nlp:
             self.clothing_anchors = self.nlp("clothing garment wear outfit shirt shoes hat red blue green pink yellow black white orange purple gray grey brown apron jacket coat suit uniform dress skirt shorts pants jeans glasses cap helmet tie tank necklace boots gloves scarf vest sweater blouse bag backpack suitcase luggage purse top")
             self.partitive_anchors = self.nlp("part edge top bottom front back corner middle center body face eye hair hand leg arm head bag box bowl cup glass bottle plate jar can container tray bucket")

    def _is_semantically_similar(self, token, anchors, threshold=0.55):
        """Check semantic similarity using Spacy vectors."""
        if not anchors or not token.has_vector:
             return False
        try:
            return max([token.similarity(anchor) for anchor in anchors]) > threshold
        except:
            return False

    def _is_clothing(self, token):
         if self.clothing_anchors:
             return self._is_semantically_similar(token, self.clothing_anchors, threshold=0.60)
         return False

    def _is_partitive(self, token):
         if self.partitive_anchors:
             return self._is_semantically_similar(token, self.partitive_anchors, threshold=0.60)
         return False

    def parse(self):
        head = self._find_head()
        head = self._apply_osv_correction(head)
        head = self._apply_transparent_head(head)
        
        selected_indices = self._traverse(head)
        
        final_tokens = [self.doc[i].text for i in sorted(list(selected_indices))]
        
        if not final_tokens:
             return head.text
             
        return " ".join(final_tokens)

    def _find_head(self):
        root = next((t for t in self.doc if t.dep_ == "ROOT"), None)
        if not root: return self.doc[0]
        
        return root

    def _apply_osv_correction(self, head):
        if len(self.doc) > 1:
            last = self.doc[-1]
            if last.pos_ == "PUNCT": last = self.doc[-2]
            if last.pos_ in ["ADP", "PART"] and last.dep_ in ["prep", "prt"]:
                first_noun = next((t for t in self.doc if t.pos_ in ["NOUN", "PROPN"] and t != head), None)
                if first_noun: return first_noun

        first = self.doc[0]
        for t in self.doc:
            if t.pos_ not in ["DET", "PUNCT"]:
                first = t
                break
        
        if first != head and first.pos_ in ["NOUN", "PROPN"]:
            if first.dep_ in ["npadvmod", "dobj", "dep", "nsubjpass"] and head.pos_ in ["VERB", "AUX"]:
                 return first
        return head

    def _apply_transparent_head(self, head):
        if head.lemma_.lower() in REPRESENTATION_NOUNS:
             for child in head.children:
                 if child.dep_ == "prep" and child.lemma_ == "of":
                     pobj = next((gc for gc in child.children if gc.dep_ == "pobj"), None)
                     if pobj: return pobj
        return head

    def _traverse(self, start_node):
        indices = set()
        stack = [start_node]
        visited = set()

        while stack:
            curr = stack.pop()
            if curr in visited: continue
            visited.add(curr)
            
            lemma = curr.lemma_.lower()
            text = curr.text.lower()
            blocked_child_deps = set()
            
            has_negation = False
            for child in curr.children:
                if child.lemma_ in ["no", "not"] and child.dep_ in ["det", "advmod", "neg"]:
                    has_negation = True
                    break
            
            if has_negation:
                continue
            
            if lemma in ["no", "not"]:
                continue

            is_parent_bridge_wear = False
            if curr.head.head.lemma_ in ["wear", "dress", "wearing"] and curr.head.dep_ in ["dobj", "attr"]:
                 if not (self._is_clothing(curr.head) or curr.head.pos_ == "ADJ" or self._is_partitive(curr.head)):
                      is_parent_bridge_wear = True
            
            if is_parent_bridge_wear:
                 is_safe = self._is_clothing(curr) or curr.pos_ == "ADJ"
                 if not is_safe:
                     continue

            if lemma in SPATIAL_BLOCKLIST:
                if curr.pos_ != "ADJ":
                    continue

            if lemma in ["closest", "close", "nearest", "farthest", "furthest", "next"]:
                 if curr.pos_ in ['ADJ', 'ADV']:
                     has_prep_child = any(c.dep_ == 'prep' for c in curr.children)
                     if has_prep_child:
                         continue
                     else:
                         pass
                 else:
                     pass
            
            if curr.dep_ in ["acl", "relcl", "advcl"]:
                allowed_verbs = ["wear", "dress", "have", "shown", "show", "situate", "locate", 
                                 "eat", "stand", "sit", "lie", "park", "run", "walk", "jump"]

                if curr.pos_ == "ADJ":
                     pass

                elif lemma == "have" and curr.head.lemma_ in SPATIAL_VERBS:
                     continue

                elif lemma in allowed_verbs:
                     if lemma in ["wear", "dress", "have"]:
                         has_clothing = False
                         for child in curr.children:
                             if child.dep_ in ["dobj", "attr", "oprd"]:
                                 if self._is_clothing(child) or child.pos_ == "ADJ" or self._is_partitive(child):
                                     has_clothing = True
                         
                         if not has_clothing:
                             has_inner_attr = False
                             for child in curr.children:
                                 if child.dep_ in ["dobj", "attr", "oprd"]:
                                      for grandchild in child.children:
                                          if self._is_clothing(grandchild) or grandchild.pos_ == "ADJ" or self._is_partitive(grandchild):
                                              has_inner_attr = True
                                              break
                             
                             if not has_inner_attr:
                                 continue
                             pass
                     pass
                else:
                     continue

            if lemma == "of":
                if not (self._is_partitive(start_node) or self._is_partitive(curr)):
                    continue
            
            if lemma in ["in", "on", "at"]:
                is_valid_relation = False
                for child in curr.children:
                    if child.dep_ in ["pobj", "amod", "attr"]:                         
                        if self._is_clothing(child): is_valid_relation = True
                        elif self._is_partitive(child): is_valid_relation = True
                        elif child.pos_ == "ADJ": is_valid_relation = True
                        
                        elif child.lemma_.lower() in ["left", "right", "top", "bottom", "front", "back", "middle", "center"]:
                            is_valid_relation = True
                        
                        if not is_valid_relation:
                            if child.lemma_ in ["sit", "stand", "wear", "sitting", "standing", "wearing"]:
                                for grandchild in child.children:
                                    if self._is_clothing(grandchild) or grandchild.pos_ == "ADJ" or self._is_partitive(grandchild):
                                        is_valid_relation = True
                                        break
                            pass
                
                if not is_valid_relation:
                    continue
            
            if curr.dep_ == 'conj' and curr.pos_ in ['NOUN', 'PROPN']:
                if curr.head.pos_ in ['NOUN', 'PROPN']:
                    if curr.head == start_node:
                         pass
            
            if curr.head.lemma_.lower() in IGNORED_LEMMAS and curr != curr.head:
                valid_deps = ["nsubj", "nsubjpass", "attr", "dobj", "prt", "acomp"] 
                if curr.dep_ not in valid_deps and curr.dep_ != "prep": 
                    continue

            is_stripped = False
            if lemma in ["in", "on", "at", "with"]: is_stripped = True 
            if not is_stripped:
                if curr.head.lemma_ in ["wear", "dress", "wearing"] and curr.dep_ in ["dobj", "attr"]:
                     if not (self._is_clothing(curr) or curr.pos_ == "ADJ" or self._is_partitive(curr)):
                          is_stripped = True
                
                if curr.lemma_ in ["sit", "stand", "wear", "sitting", "standing", "wearing"]:
                    if curr.pos_ in ["NOUN", "VERB"] and curr.dep_ == "pobj":
                        is_stripped = True

            if not is_stripped:
                if curr.head.lemma_ in ["wear", "dress", "wearing"] and curr.dep_ in ["dobj", "attr"]:
                     if not (self._is_clothing(curr) or curr.pos_ == "ADJ" or self._is_partitive(curr)):
                          is_stripped = True
            
            if not is_stripped:
                if curr.lemma_ in ["sit", "stand", "wear", "sitting", "standing", "wearing"]:
                    if curr.pos_ in ["NOUN", "VERB"] and curr.dep_ == "pobj":
                        is_stripped = True

            if curr.pos_ in IGNORED_POS: is_stripped = True
            elif lemma in IGNORED_LEMMAS: is_stripped = True
            elif lemma in STRIPPED_CONNECTORS: is_stripped = True          
            
            if lemma in SPATIAL_VERBS and curr.pos_ == "VERB":
                if curr.dep_ == 'amod':
                    indices.add(curr.i)
                    for child in curr.children:
                        stack.append(child)
                    continue
                    
                is_stripped = True
                blocked_child_deps = {"dobj", "attr", "nsubj", "nsubjpass", "dative", "oprd"}
                
                if curr == start_node:
                    blocked_child_deps.discard("nsubj")
                    blocked_child_deps.discard("nsubjpass")
            
            if lemma in SPATIAL_VERBS:
                 if curr.pos_ in ["ADJ", "VERB"]:
                     is_stripped = True
                 
                 has_particle = any(c.dep_ == "prt" for c in curr.children)
                 if lemma in ["stand", "sit"] and has_particle:
                     is_stripped = False

            if not is_stripped:
                if curr.head.lemma_ in ["wear", "dress", "wearing"] and curr.dep_ in ["dobj", "attr"]:
                     if not (self._is_clothing(curr) or curr.pos_ == "ADJ" or self._is_partitive(curr)):
                          is_stripped = True

            if not is_stripped:
                indices.add(curr.i)
                
            for child in curr.children:
                if child.dep_ in blocked_child_deps: continue
                stack.append(child)

        return indices


def _preprocess_phrase(phrase: str) -> str:
    """Pre-process the input phrase for better parsing.
    """
    # Convert to lowercase
    phrase = phrase.lower()
    
    # Normalize quotes and special characters
    phrase = phrase.replace('"', '').replace("'", "'")
    
    # Handle common contractions
    phrase = phrase.replace("can't", "cannot")
    phrase = phrase.replace("don't", "do not")
    phrase = phrase.replace("won't", "will not")
    phrase = phrase.replace("it's", "it is")
    phrase = phrase.replace("that's", "that is")
    phrase = phrase.replace("there's", "there is")
    
    # Remove parenthetical comments but keep content in parentheses if short
    import re
    phrase = re.sub(r'\([^)]{20,}\)', '', phrase)
    
    # Normalize whitespace
    phrase = ' '.join(phrase.split())
    
    return phrase

def _postprocess_result(result: str) -> str:
    """Post-process the parser result for cleaner output.
    """
    import re
    
    if not result:
        return ""
    
    # Clean up spacing around punctuation
    result = re.sub(r'\s+([-&?:])\s+', r' \1 ', result)
    result = re.sub(r'\s+([,.])', r'\1', result)
    
    # Remove leading/trailing punctuation and whitespace
    result = result.strip(' ,.')
    
    # Normalize multiple spaces
    result = ' '.join(result.split())
    
    # Handle edge cases with hyphens
    result = result.replace(' - ', '-')
    result = result.replace('- ', '-')
    result = result.replace(' -', '-')
    
    return result


def process_text_with_spacy(text, nlp_model):
    if nlp_model is None:
        return {'original': text}

    text = _preprocess_phrase(text)
    
    try:
        doc = nlp_model(text)
        parser = _RefExpParser(doc, nlp_model)
        noun_phrase = parser.parse()
        
        noun_phrase = _postprocess_result(noun_phrase)
        
        try:
            direction_flag = extract_dir_phrase(text, nlp_model)
        except:
            direction_flag = 'none'
        try:
            relation_flag = extract_rela_word(text, nlp_model)
        except:
            relation_flag = 'none'

        return {
            'original': text,
            'processed': text,
            'noun_phrase': noun_phrase,
            'direction_flag': direction_flag,
            'relation_flag': relation_flag,
            'other_nouns': []
        }
        
    except Exception as e:
        print(f"Warning: Spacy processing failed for '{text}': {e}")
        return {
            'original': text,
            'processed': text,
            'noun_phrase': text,  # Fallback to original
            'direction_flag': 'none',
            'relation_flag': 'none',
            'other_nouns': []
        }


def get_token_strings(prompt, tokenizer, spacy_result=None, stop_words=[], max_sequence_length=77):
    """
    Extract token strings and filter stop words.

    Args:
        prompt: Input prompt
        tokenizer: Tokenizer to use
        spacy_result: Optional spaCy processing result
        stop_words: List of stop words to filter

    Returns:
        Tuple of (token_strings, filtered_indices, total_length)
    """
    tokens = tokenizer(
        prompt,
        padding="max_length",
        max_length=max_sequence_length,
        truncation=True,
        return_length=False,
        return_overflowing_tokens=False,
        return_tensors="pt"
    )
    token_ids = tokens["input_ids"][0]
    attn_mask = tokens["attention_mask"][0]
    token_strs = tokenizer.convert_ids_to_tokens(token_ids)

    spacy_tokens = None
    if spacy_result is not None:
        spacy_tokens = tokenizer.convert_ids_to_tokens(
            tokenizer(
                spacy_result["noun_phrase"],
                padding="max_length",
                max_length=max_sequence_length,
                truncation=True,
                return_length=False,
                return_overflowing_tokens=False,
                return_tensors="pt"
            )["input_ids"][0]
        )
    
    def filter_token(t):
        token_clean = t.lower().replace("▁", "")
        if token_clean not in stop_words and t != "</s>" and t != "<pad>" and token_clean:
            if spacy_tokens is not None:
                if t in spacy_tokens:
                    return True
                return False
            return True
        return False

    # Remove </s> and stopwords
    indices = [
        ind
        for ind, t in enumerate(token_strs)
        if filter_token(t) and ind < max_sequence_length 
    ]

    return token_strs, indices, max_sequence_length


def get_bias_map(size, spacy_result=None, bias_strength=1.0):
    """
    Generate spatial bias map based on directional information.

    Args:
        heatmap: Input attention heatmap
        spacy_result: SpaCy processing result with direction information
        bias_strength: Strength of bias application

    Returns:
        Spatial bias map as torch tensor (ones if bias disabled)
    """
    h, w = size
    bias_numpy = np.ones(size)

    if spacy_result is None:
        return None

    direction_flag = spacy_result.get('direction_flag', 'none')
    relation_flag = spacy_result.get('relation_flag', 'none')

    if direction_flag != 'none' or relation_flag != 'none':
        max_bias = 1.0 + bias_strength  
        min_bias = 1.0 - bias_strength  

        spatial_flag = direction_flag if direction_flag != 'none' else relation_flag
        if spatial_flag == 'left':
            bias = np.linspace(max_bias, min_bias, w)
            bias_numpy = np.tile(bias, (h, 1))

        elif spatial_flag == 'right':
            bias = np.linspace(min_bias, max_bias, w)
            bias_numpy = np.tile(bias, (h, 1))

        elif spatial_flag == 'up':
            bias = np.linspace(max_bias, min_bias, h)
            bias_numpy = np.tile(bias.reshape(-1, 1), (1, w))

        elif spatial_flag == 'down':
            bias = np.linspace(min_bias, max_bias, h)
            bias_numpy = np.tile(bias.reshape(-1, 1), (1, w))

        elif spatial_flag == 'middle':
            bias_w = np.concatenate([np.linspace(min_bias, max_bias, w//2), np.linspace(max_bias, min_bias, w-w//2)])
            bias_h = np.concatenate([np.linspace(min_bias, max_bias, h//2), np.linspace(max_bias, min_bias, h-h//2)])
            bias_numpy = np.outer(bias_h, bias_w)

    return torch.from_numpy(bias_numpy)


def plot_token_attn_maps(attn_tensor, token_strs, indices, image, max_tokens=9, num_cols=6,
                         size=None, bias_map=None, max_l=None, save_path=None):
    """
    Visualize token attention maps.

    Args:
        attn_tensor: Attention tensor of shape [num_tokens, H, W]
        token_strs: List of token strings
        indices: Indices of tokens to highlight
        image: Original image
        max_tokens: Maximum number of tokens to plot
        num_cols: Number of columns in grid
        size: Target size for resizing (H, W)
        bias_map: Optional spatial bias map
        max_l: Maximum sequence length
        save_path: Optional path to save the figure

    Returns:
        Tuple of (y, x) coordinates of attention peak
    """    
    if bias_map is not None:
        bias_map = bias_map.to(attn_tensor.device)
        if len(bias_map.shape) == 2:
            bias_map = bias_map.unsqueeze(0)
        attn_tensor = attn_tensor.float() * bias_map

    attn_tensor = attn_tensor[:max_l, :, :].softmax(dim=0)

    if size is not None:
        attn_tensor = torchvision.transforms.functional.resize(
            attn_tensor, size=size
        )
        if bias_map is not None:
            bias_map = torchvision.transforms.functional.resize(
                bias_map, size=size
            )

    avg = attn_tensor[indices, :, :].mean(dim=0)

    n_tokens, H, W = attn_tensor.shape
    num_tokens = min(max_tokens, n_tokens) + 3
    num_rows = math.ceil(num_tokens / num_cols)

    def scatter_top_k(ax, attn_map, k=1, return_indices=False):
        flat = attn_map.flatten()
        topk_vals, topk_inds = torch.topk(flat, k)
        ys, xs = (topk_inds // attn_map.shape[1]).cpu().numpy(), (topk_inds % attn_map.shape[1]).cpu().numpy()
        if return_indices:
            return (ys[0], xs[0])
        ax.scatter(xs, ys, color='yellowgreen', marker='*', s=500, edgecolor='black', linewidth=2.5)

    fig = plt.figure(figsize=(num_cols * 4, num_rows * 4))

    # Plot average attention map
    ax = plt.subplot(num_rows, num_cols, 1)
    ax.imshow(avg.cpu().float(), cmap="plasma")
    scatter_top_k(ax, avg)
    ax.set_title("Average Attention", fontsize=14, fontweight='bold')
    ax.axis("off")

    # Plot spatial bias
    ax = plt.subplot(num_rows, num_cols, 2)
    if bias_map is not None:
        ax.imshow(bias_map[0].cpu().float(), cmap="plasma")
        ax.set_title("Spatial Bias", fontsize=14, fontweight='bold')
    else:
        ax.text(0.5, 0.5, 'No Bias', ha='center', va='center', fontsize=20)
        ax.set_title("Spatial Bias", fontsize=14, fontweight='bold')
    ax.axis("off")

    # Plot image with attention peak
    ax = plt.subplot(num_rows, num_cols, 3)
    ax.imshow(image)
    scatter_top_k(ax, avg)
    ax.set_title("Image + Peak", fontsize=14, fontweight='bold')
    ax.axis("off")

    # Plot individual token maps
    for i in range(3, num_tokens):
        ax = plt.subplot(num_rows, num_cols, i + 1)
        token_map = attn_tensor[i - 3, :, :].cpu().float()
        ax.imshow(token_map, cmap="plasma")
        scatter_top_k(ax, token_map)
        
        token_idx = i - 3
        title = f"{token_strs[token_idx]}"
        is_selected = token_idx in indices
        if is_selected:
            title += " (*)"
            
        ax.set_title(title, fontsize=12, color='blue' if is_selected else 'black')
        ax.axis("off")

    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=100, bbox_inches='tight', pad_inches=0)

    plt.show()

    return scatter_top_k(ax, avg, return_indices=True)


def get_token_attn_max_point(attn_tensor, indices, size=None, bias_map=None, max_l=None):
    """
    Get coordinates of the maximum attention point without plotting.

    Args:
        attn_tensor: Attention tensor of shape [H, W, num_tokens]
        indices: Indices of tokens to Aggregate
        size: Target size for resizing (H, W)
        bias_map: Optional spatial bias map
        max_l: Maximum sequence length

    Returns:
        Tuple of (y, x) coordinates of attention peak
    """     
    if bias_map is not None:
        bias_map = bias_map.to(attn_tensor.device)
        # Also slice bias_map when skipping SOT to match attn_tensor dimensions
        if len(bias_map.shape) == 2:
            bias_map = bias_map.unsqueeze(0)
        attn_tensor = attn_tensor.float() * bias_map

    attn_tensor = attn_tensor[:max_l, :, :].softmax(dim=0)

    if size is not None:
        attn_tensor = torchvision.transforms.functional.resize(
            attn_tensor, size=size
        )

    avg = attn_tensor[indices, :, :].mean(dim=0)

    # Calculate max point
    flat = avg.flatten()
    _, topk_inds = torch.topk(flat, k=1)
    ys, xs = (topk_inds // avg.shape[1]).cpu().numpy(), (topk_inds % avg.shape[1]).cpu().numpy()
    
    return (ys[0], xs[0])


def find_mask_at_point(all_masks, query_points):
    """
    Find SAM masks that contain the given query points.

    Args:
        all_masks: List of mask dictionaries from SAM
        query_points: List of (x, y) coordinates

    Returns:
        Combined binary mask containing all matching regions
    """
    H, W = all_masks[0]['segmentation'].shape
    selected_mask = np.zeros((H, W), dtype=bool)

    for mask_dict in all_masks:
        segmentation = mask_dict['segmentation']
        for query_point in query_points:
            if segmentation[query_point[1], query_point[0]]:  # numpy: [y, x]
                selected_mask = (selected_mask + segmentation).astype(bool)

    return selected_mask


def visualize_segmentation(image, mask, save_path=None, alpha=0.6, color_idx=1):
    """
    Visualize segmentation mask overlaid on image.

    Args:
        image: Original image as numpy array
        mask: Binary segmentation mask
        save_path: Optional path to save figure
        alpha: Transparency of mask overlay
        color_idx: Color index from tab10 colormap

    Returns:
        Matplotlib figure
    """
    fig = plt.figure(figsize=(6, 6), frameon=False)
    ax = fig.add_axes([0, 0, 1, 1])

    # Show base image
    ax.imshow(image)

    # Create colored mask overlay
    cmap = plt.get_cmap("tab10")
    color = np.array([*cmap(color_idx)[:3], alpha])  # RGB + alpha
    h, w = mask.shape[-2:]
    mask_image = mask.reshape(h, w, 1) * color.reshape(1, 1, -1)

    # Overlay mask
    ax.imshow(mask_image)
    ax.axis('off')

    if save_path:
        fig.savefig(save_path, dpi=100, bbox_inches='tight', pad_inches=0, transparent=True)

    plt.show()

    return fig
