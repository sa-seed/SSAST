import torch
import torch.nn as nn
import torchaudio
import random
import nlpaug.augmenter.audio as naa
from torchaudio import transforms as T
from args import args

class SpecAugment(torch.nn.Module):
    def __init__(self, freq_mask=20, time_mask=50, freq_stripes=2, time_stripes=2, p=1.0):
        super().__init__()
        self.p = p
        self.freq_mask = freq_mask
        self.time_mask = time_mask
        self.freq_stripes = freq_stripes
        self.time_stripes = time_stripes   
        self.specaugment = nn.Sequential(
            *[T.FrequencyMasking(freq_mask_param=self.freq_mask, iid_masks=True) for _ in range(self.freq_stripes)], 
            *[T.TimeMasking(time_mask_param=self.time_mask, iid_masks=True) for _ in range(self.time_stripes)],
            )
            
    def forward(self, audio):
        if self.p > torch.randn(1):
            return self.specaugment(audio)
        else:
            return audio
        

def gen_augmented(original, sample_rate):
        # list of augmentors available from the nlpaug library
        augment_list = [
        #naa.CropAug(sampling_rate=sample_rate)
        #naa.NoiseAug(),
        #naa.SpeedAug(),
        #naa.LoudnessAug(factor=(0.5, 2)),
        #naa.VtlpAug(sampling_rate=16000, zone=(0.0, 1.0)),
        #naa.PitchAug(sampling_rate=16000, factor=(-1,3))
        ]
        # sample augmentation randomly
        aug_idx = random.randint(0, len(augment_list)-1)
        augmented_data = augment_list[aug_idx].augment(original)
        augmented_data=augmented_data.tensor().to(args.device)
        return augmented_data

def augment_list(audio_with_labels, sample_rate, n_repeats):
    augmented_samples = []
    for i in range(n_repeats):
        addition = [(gen_augmented(t[0], sample_rate), t[1], t[2], t[3], t[4]+i+1 ) for t in audio_with_labels]
        augmented_samples.extend(addition)
    return augmented_samples