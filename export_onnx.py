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

class LaneOnly(torch.nn.Module):
    # Lane Estimation Only, for Fast Inference in cpp/
    # The Input is uint8 and the Best Lane of Each Pixel is Selected in the Model to Reduce Data Transfer
    def __init__(self, model, marking = False):
        super().__init__()

        self.model = model
        self.marking = marking

    def forward(self, frame):
        input = (frame.float() - self.model.input_mean) / self.model.input_std
        feature = self.model.encoder(input.permute(0, 3, 1, 2))
        output = self.model.est_decoder(feature)
        lane_prob, lane_index = torch.softmax(output, dim = 1)[:, 1:, :-2, :].max(dim = 1)

        if self.marking:
            prob = torch.softmax(self.model.seg_decoder(feature), dim = 1)[:, :, :-2, :]
            marking = prob.argmax(dim = 1)

            # Stop lines are thin and often not the maximum, so cpp/ also needs their probability
            stop_line_prob = prob[:, 2] * (prob[:, 2] >= prob[:, 3])

            return lane_prob, lane_index.to(torch.uint8), marking.to(torch.uint8), stop_line_prob

        return lane_prob, lane_index.to(torch.uint8)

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
    parser.add_argument("--lane_only",
                        action="store_true",
                        help="export a faster model for cpp/ without the segmentation decoder")
    parser.add_argument("--marking",
                        action="store_true",
                        help="same as --lane_only, but with stop lines and crosswalks")
    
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
    input_names = ['erfnet_input']
    output_names = ['estimation', 'segmentation']

    if args.lane_only or args.marking:
        model = LaneOnly(model, args.marking).eval()
        dummy_input = torch.zeros(args.batch_size, 272, 960, 3, dtype = torch.uint8).cuda()
        input_names = ['frame']
        output_names = ['lane_prob', 'lane_index'] + (['marking', 'stop_line_prob'] if args.marking else [])

    onnx_path = args.onnx_path

    torch.onnx.export(model, dummy_input, onnx_path, export_params = True, opset_version = 9, input_names = input_names, output_names = output_names, verbose = True)

    onnx_model = onnx.load(onnx_path)
    onnx.checker.check_model(onnx_model)

    # Recent PyTorch Versions Store Weights in a Separate File, so Merge them into a Single File
    external_path = onnx_path + '.data'

    if os.path.isfile(external_path):
        onnx.save(onnx_model, onnx_path)
        os.remove(external_path)
