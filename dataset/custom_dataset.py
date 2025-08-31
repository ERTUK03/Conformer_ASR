import torch, soundfile as sf, re
from torch.utils.data import Dataset

class CustomDataset(Dataset):
    def __init__(self, files, waveform_pipeline=None, tokenizer=None):
        self.files = files
        self.waveform_pipeline = waveform_pipeline
        self.tokenizer = tokenizer

    def __len__(self):
        return len(self.files)

    def get_text(self, path):
        filename = ''.join(re.findall(r'(.*)-.*\.flac', path)) + ".trans.txt"
        line_num = int(''.join(re.findall(r'.*-(.*)\.flac', path)))
        with open(filename, 'r') as f:
            while line_num:
                f.readline()
                line_num-=1

            return ''.join(re.findall('[0-9]+ (.+)',f.readline()))

    def __getitem__(self, idx):
        file = self.files[idx]
        audio_data, _ = sf.read(file, always_2d=True)

        audio = torch.from_numpy(audio_data.T).float() 

        if self.waveform_pipeline:
            audio = self.waveform_pipeline(audio).squeeze()

        text = self.get_text(file)
        if self.tokenizer:
            text = self.tokenizer.encode(text)

        return audio, text
