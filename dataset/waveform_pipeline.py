import torch
from torchaudio.transforms import MelSpectrogram, AmplitudeToDB

class waveform_pipeline(torch.nn.Module):
    def __init__(self, sample_rate, win_length_ms, hop_length_ms, n_mels, n_fft, SpecAug):
        super().__init__()
        win_length = int(sample_rate*win_length_ms/1000)
        hop_length = int(sample_rate*hop_length_ms/1000)
        self.mel_transform = MelSpectrogram(
            sample_rate=sample_rate,
            win_length=win_length,
            hop_length=hop_length,
            n_mels=n_mels,
            n_fft=n_fft
        )
        self.db_transform = AmplitudeToDB(stype="power")
        self.SpecAug = SpecAug

    def forward(self, waveform):
        processed = self.mel_transform(waveform)
        processed = self.db_transform(processed)
        if self.SpecAug:
            processed = self.SpecAug(processed)
        return processed
