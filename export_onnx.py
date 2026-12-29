import os
import argparse

import torch

from models.nanovsr import NanoVSROneway
from utils import build_model, load_checkpoint_state_dict


class StreamingStep(torch.nn.Module):
    """Exposes NanoVSROneway.step as forward: (lr, state) -> (sr, new_state)."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, lr, state):
        return self.model.step(lr, state)


def main():
    parser = argparse.ArgumentParser(description='NanoVSR ONNX export')
    parser.add_argument('--checkpoint', type=str, required=True, help='Path to a NanoVSR checkpoint (.pth)')
    parser.add_argument('--output', type=str, default=None,
                        help='Output .onnx path (default: checkpoint name with .onnx suffix)')
    parser.add_argument('--num_frames', type=int, default=15,
                        help='Temporal window T baked into the graph (paper: 15). '
                             'Ignored by the unidirectional model, which exports a single-frame step')
    parser.add_argument('--height', type=int, default=180, help='LR input height')
    parser.add_argument('--width', type=int, default=320, help='LR input width')
    parser.add_argument('--opset', type=int, default=18)
    parser.add_argument('--dynamic_spatial', action='store_true',
                        help='Mark height/width as dynamic axes (static shapes give the best TensorRT engines)')
    parser.add_argument('--no_deploy', action='store_true',
                        help='Export the multi-branch training topology instead of the fused model')
    args = parser.parse_args()

    if not os.path.exists(args.checkpoint):
        raise FileNotFoundError(f"Checkpoint not found: {args.checkpoint}")
    output_path = args.output or os.path.splitext(args.checkpoint)[0] + '.onnx'

    model = build_model(load_checkpoint_state_dict(args.checkpoint))
    streaming = isinstance(model, NanoVSROneway)
    print(f"Detected architecture: {type(model).__name__}, num_feat={model.num_feat}, "
          f"num_blocks={len(model.forward_net)}")

    if not args.no_deploy:
        model.switch_to_deploy()
        print("Reparameterized to deploy mode (fused multi-branch blocks).")
    model.eval()

    h, w = args.height, args.width
    if streaming:
        # One frame in, one frame out; the caller feeds new_state back as state.
        state_shape = [1, model.num_feat, h, w]
        model = StreamingStep(model)
        dummy_input = (torch.randn(1, 3, h, w), torch.zeros(state_shape))
        input_names, output_names = ['lr', 'state'], ['sr', 'new_state']
        spatial_dims = (2, 3)
    else:
        dummy_input = (torch.randn(1, args.num_frames, 3, h, w),)
        input_names, output_names = ['lr'], ['sr']
        spatial_dims = (3, 4)

    dynamic_axes = None
    if args.dynamic_spatial:
        lr_axes = {0: 'batch', **dict(zip(spatial_dims, ('height', 'width')))}
        dynamic_axes = {name: lr_axes for name in ('lr', 'state', 'new_state') if name in input_names + output_names}
        dynamic_axes['sr'] = {0: 'batch', **dict(zip(spatial_dims, ('height_x4', 'width_x4')))}

    # The TorchScript-based exporter handles dynamic_axes and writes a single file.
    torch.onnx.export(
        model,
        dummy_input,
        output_path,
        opset_version=args.opset,
        input_names=input_names,
        output_names=output_names,
        dynamic_axes=dynamic_axes,
        dynamo=False,
    )

    try:
        import onnx
        onnx.checker.check_model(onnx.load(output_path))
        print("ONNX model check passed.")
    except ImportError:
        print("Package 'onnx' not installed - skipping model check.")

    print(f"\nExported to {output_path}")
    if streaming:
        print(f"Input:  lr [1, 3, {h}, {w}], state {state_shape} (zeros for the first frame)")
        print(f"Output: sr [1, 3, {h * 4}, {w * 4}], new_state {state_shape} (feed back as state)")
    else:
        print(f"Input:  lr [1, {args.num_frames}, 3, {h}, {w}]")
        print(f"Output: sr [1, {args.num_frames}, 3, {h * 4}, {w * 4}]")
    print("\nBuild a TensorRT engine (paper setup: FP16, TensorRT 10.3):")
    print(f"  trtexec --onnx={output_path} --saveEngine={os.path.splitext(output_path)[0]}.engine --fp16")


if __name__ == '__main__':
    main()
