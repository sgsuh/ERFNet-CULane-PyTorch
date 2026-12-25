"""
Create: 2021.10.12
Author: SG.SUH
Python: 3.7
PyTorch: 1.8
"""

import os
import torch
import onnx
import argparse 

from models.erfnet import LaneNet
from utils.checkpoint import load_encoder, load_state_dict

def make_parser():
    parser = argparse.ArgumentParser()

    parser.add_argument("--encoder_path",
                        default="")
    parser.add_argument("--est_decoder_path",
                        default="")
    parser.add_argument("--seg_decoder_path",
                        default="")
    parser.add_argument("--onnx_path",
                        default="")
    parser.add_argument("--batch_size",
                        default=2,
                        type=int,
                        help="fixed batch size of the exported model (cpp/ needs 1)")
    
    return parser.parse_args()

if __name__ == "__main__":
    args = make_parser()

    num_class = [5, 4]
    encoder_path = args.encoder_path
    est_decoder_path = args.est_decoder_path
    seg_decoder_path = args.seg_decoder_path

    model = LaneNet(num_class)

    load_encoder(model.encoder, encoder_path)
    model.est_decoder.load_state_dict(load_state_dict(est_decoder_path))
    model.seg_decoder.load_state_dict(load_state_dict(seg_decoder_path))

    model.cuda()

    model.requires_grad_(False)
    model.eval()

    dummy_input = torch.randn(args.batch_size, 272, 960, 3).cuda()

    onnx_path = args.onnx_path

    torch.onnx.export(model, dummy_input, onnx_path, export_params = True, opset_version = 9, input_names = ['erfnet_input'], output_names = ['estimation', 'segmentation'], verbose = True)

    onnx_model = onnx.load(onnx_path)
    onnx.checker.check_model(onnx_model)

    # Recent PyTorch Versions Store Weights in a Separate File, so Merge them into a Single File
    external_path = onnx_path + '.data'

    if os.path.isfile(external_path):
        onnx.save(onnx_model, onnx_path)
        os.remove(external_path)
