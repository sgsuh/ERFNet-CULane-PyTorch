import torch

def load_state_dict(file_path, map_location = None):
    # Supports Both a Raw state_dict and a Checkpoint Wrapped in {'state_dict': ...}
    checkpoint = torch.load(file_path, map_location = map_location)

    return checkpoint.get('state_dict', checkpoint)

def load_encoder(encoder, file_path, map_location = None, strict = True):
    # output_conv is Only Used in Encoder Mode (predict = True) and its Shape Depends on the Number of Classes
    own_state = encoder.state_dict()
    state_dict = {k: v for k, v in load_state_dict(file_path, map_location).items() if not k.startswith('output_conv.')}
    state_dict.update({k: v for k, v in own_state.items() if k.startswith('output_conv.')})

    return encoder.load_state_dict(state_dict, strict = strict)
