import hashlib
import os

import cv2
import numpy as np
import requests
import torch

from models.nanovsr import NanoVSR, NanoVSROneway

RELEASES = 'https://github.com/filippawlicki/nanovsr/releases/download'
CHECKPOINT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'checkpoints')

# name -> (release tag, file name, SHA-256)
PRETRAINED = {
    '226k': ('v1.0', 'nanovsr_226k.pth', 'be3df12f2a0d99d9699656aa4a85a51c119663aa84c7040ac6580a0215d0b00e'),
    '644k': ('v1.0', 'nanovsr_644k.pth', '515eec20ff589986fc0e0da18b363962b931008ebd848d0c8fb7e256ce200cf7'),
    '1.7m': ('v1.0', 'nanovsr_1.7m.pth', '7ad025843f13d2835f612200d1604d8141035bb7279f96a8b604eece3205c0a2'),
    '5.4m': ('v1.0', 'nanovsr_5.4m.pth', '42a53e1dc9b928947ea9cea85d7dd6f7bd82b325e92374dc1946d2cbcadf31bc'),
    '226k-oneway': ('v1.1', 'nanovsr_226k_oneway.pth', '44ec99b081b981b02ec743c3c8db120259e71ffd648e01aa86243b405568f1d1'),
}


def get_pretrained(name):
    """Return the local path of a released checkpoint, downloading it on first use."""
    tag, filename, sha256 = PRETRAINED[name]
    path = os.path.join(CHECKPOINT_DIR, filename)
    if os.path.exists(path):
        return path

    url = f'{RELEASES}/{tag}/{filename}'
    print(f"Downloading {url}")
    os.makedirs(CHECKPOINT_DIR, exist_ok=True)
    response = requests.get(url, timeout=60)
    response.raise_for_status()
    data = response.content
    if hashlib.sha256(data).hexdigest() != sha256:
        raise RuntimeError(f"Checksum mismatch for {url}")
    tmp_path = path + '.part'
    with open(tmp_path, 'wb') as f:
        f.write(data)
    os.replace(tmp_path, path)
    return path


def img2tensor_batch(imgs_np):
    batch = np.stack(imgs_np, axis=0)
    batch = batch[..., ::-1]
    batch = batch.transpose(0, 3, 1, 2)
    batch = np.ascontiguousarray(batch)
    tensor = torch.from_numpy(batch).float()
    return tensor / 255.


def tensor2img_fast(tensor):
    img_np = tensor.cpu().numpy().transpose(1, 2, 0)
    img_np = np.clip(img_np, 0, 1)
    img_np = (img_np * 255.0).round().astype(np.uint8)
    return cv2.cvtColor(img_np, cv2.COLOR_RGB2BGR)


def load_checkpoint_state_dict(model_path):
    checkpoint = torch.load(model_path, map_location='cpu', weights_only=True)
    if isinstance(checkpoint, dict):
        for key in ['params_ema', 'params', 'model_state_dict']:
            if key in checkpoint:
                return checkpoint[key]
    return checkpoint


def detect_model_config(state_dict):
    num_feat = None
    num_blocks = None
    candidates = ['feat_extract.rbr_dense.0.weight', 'conv_first.rbr_dense.0.weight']
    for key in candidates:
        if key in state_dict:
            num_feat = state_dict[key].shape[0]
            break
    if num_feat is None:
        for key in state_dict.keys():
            if any(x in key for x in ['feat_extract', 'conv_first', 'feature_extract']) and 'weight' in key:
                weight = state_dict[key]
                if weight.ndim >= 2:
                    num_feat = weight.shape[0]
                    break
    block_indices = set()
    for prefix in ['forward_net.', 'backward_net.', 'forward_trunk.', 'backward_trunk.', 'backbone.']:
        for key in state_dict.keys():
            if key.startswith(prefix):
                parts = key.split('.')
                if len(parts) > 1 and parts[1].isdigit():
                    block_indices.add(int(parts[1]))
    if block_indices:
        num_blocks = max(block_indices) + 1
    return num_feat, num_blocks


def build_model(state_dict):
    """Create the matching model (size, unidirectional or bidirectional, fused or not) and load the weights."""
    num_feat, num_blocks = detect_model_config(state_dict)
    model_cls = NanoVSR if any(k.startswith('backward_net.') for k in state_dict) else NanoVSROneway
    fused = any('.rbr_reparam.' in k for k in state_dict)
    model = model_cls(num_feat=num_feat or 32, num_blocks=num_blocks or 8, deploy=fused)
    model.load_state_dict(state_dict, strict=True)
    return model


def load_model(checkpoint_path, device='cuda', use_switch_to_deploy=True, model_name='NanoVSR'):
    print(f"\nLoading {model_name} from {checkpoint_path}...")

    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    model = build_model(load_checkpoint_state_dict(checkpoint_path))
    if use_switch_to_deploy:
        model.switch_to_deploy()
        print(f"Switched {model_name} to deploy mode.")

    model.eval()
    return model.to(device)
