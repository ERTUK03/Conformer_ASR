import torch
import torchaudio.transforms as T

class SpecAug(torch.nn.Module):
    def __init__(self, freq_mask_param, p_s, num_time_masks):
        super().__init__()
        self.FrequencyMasking = T.FrequencyMasking(freq_mask_param = freq_mask_param)
        self.p_s = p_s
        self.num_time_masks = num_time_masks

    def forward(self, log_mel_spectrogram):
        augmented = self.FrequencyMasking(log_mel_spectrogram)
        time_mask_param = int(self.p_s*augmented.size(-1))
        for _ in range(self.num_time_masks):
            TimeMasking = T.TimeMasking(time_mask_param=time_mask_param)
            augmented = TimeMasking(augmented)
        return augmented
