import torch

class CustomCollate(object):
    def __init__(self, pad_token, pad_id):
        self.pad_token=pad_token
        self.pad_id=pad_id

    def __call__(self, batch):
        spectrograms, sequences = zip(*batch)
        spectrogram_lengths = []

        spectrograms = list(spectrograms)
        sequences = list(sequences)

        max_spectrogram_len = max(len(spectrogram[-1]) for spectrogram in spectrograms)

        for i, spectrogram in enumerate(list(spectrograms)):
            spec_mean = spectrogram.mean()
            spec_std = spectrogram.std()
            spectrogram = (spectrogram - spec_mean) / (spec_std + 1e-9)
            spectrogram_lengths.append(spectrogram.shape[-1])
            if(spectrogram.shape[-1]<max_spectrogram_len):
                pad = max_spectrogram_len - spectrogram.shape[-1]
                padding = torch.zeros(spectrogram.shape[0], pad, dtype=spectrogram.dtype)
                spectrogram = torch.cat([spectrogram,padding],dim=-1)
            spectrograms[i]=spectrogram

        return spectrograms, sequences, spectrogram_lengths
