from model.modules.conformer import Conformer
from model.scheduler import TransformerLRScheduler
from dataset.custom_dataset import CustomDataset
from dataset.waveform_pipeline import waveform_pipeline
from dataset.spec_aug import SpecAug
from dataset.custom_collate import CustomCollate
from engine import train
from dataset.utils import get_files, get_tokenizer
from dataset.waveform_pipeline import waveform_pipeline
from dataset.spec_aug import SpecAug
from torch.utils.data import DataLoader
from torch.amp import GradScaler
from utils import load_config
import torch

config = load_config()

# --- Training ---
batch_size = config["training"]["batch_size"]
load_checkpoint_path = config["training"]["load_checkpoint_path"]
checkpoint_path = config["training"]["checkpoint_path"]
monitor_steps = config["training"]["monitor_steps"]
warmup_steps = config["training"]["warmup_steps"]
betas = tuple(float(x) for x in config["training"]["betas"])
eps = float(config["training"]["eps"])
weight_decay = float(config["training"]["weight_decay"])
blank_token = config["training"]["blank_token"]
num_workers = config["training"]["num_workers"]
prefetch_factor = config["training"]["prefetch_factor"]
epochs = config["training"]["epochs"]
inter_loss_ratio = config["training"]["inter_loss_ratio"]
return_intermediate = config["training"]["return_intermediate"]
inter_block = config["training"]["inter_block"]
half_precision = config["training"]["half_precision"]
accumulation_steps = config["training"]["accumulation_steps"]
retraining = config["training"]["retraining"]

# --- Model ---
input_dim = config["model"]["input_dim"]
encoder_dim = config["model"]["encoder_dim"]
dropout_p = config["model"]["dropout_p"]
head_num = config["model"]["head_num"]
max_seq_len = config["model"]["max_seq_len"]
factor = config["model"]["factor"]
block_num = config["model"]["block_num"]
channels = config["model"]["channels"]
vocab_size = config["model"]["vocab_size"]
std = config["model"]["std"]
pad_token_id = config["model"]["pad_token_id"]

# --- Tokenizer ---
pretrained_tokenizer = config["tokenizer"]["pretrained_tokenizer"]
save_tokenizer = config["tokenizer"]["save_tokenizer"]
pad_token = config["tokenizer"]["pad_token"]
special_tokens = config["tokenizer"]["special_tokens"]
tokenizer_path = config["tokenizer"]["tokenizer_path"]

# --- Dataset ---
sample_rate = config["dataset"]["sample_rate"]
win_length_ms = config["dataset"]["win_length_ms"]
hop_length_ms = config["dataset"]["hop_length_ms"]
n_mels = config["dataset"]["n_mels"]
n_fft = config["dataset"]["n_fft"]
freq_mask_param = config["dataset"]["freq_mask_param"]
p_s = config["dataset"]["p_s"]
num_time_masks = config["dataset"]["num_time_masks"]
train_path = config["dataset"]["train_path"]
test_path = config["dataset"]["test_path"]

if torch.cuda.is_available():
    device = torch.device("cuda")
else:
    device = torch.device("cpu")

train_audio_files, train_text_files = get_files(train_path)
test_audio_files, test_text_files = get_files(test_path)

tokenizer = get_tokenizer(train_text_files, tokenizer_path, save_tokenizer, pretrained_tokenizer, vocab_size, special_tokens)

spec_aug = SpecAug(freq_mask_param, p_s, num_time_masks)

pipeline = waveform_pipeline(sample_rate, win_length_ms, hop_length_ms, n_mels, n_fft, spec_aug)

train_dataset = CustomDataset(train_audio_files, pipeline, tokenizer)
test_dataset = CustomDataset(test_audio_files, pipeline, tokenizer)

custom_collate = CustomCollate(pad_token, pad_token_id)

train_dataloader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, pin_memory=True,
                              num_workers=num_workers, prefetch_factor=prefetch_factor, collate_fn=custom_collate)
test_dataloader = DataLoader(test_dataset, batch_size=batch_size, shuffle=True, pin_memory=True,
                             num_workers=num_workers, prefetch_factor=prefetch_factor, collate_fn=custom_collate)

model = Conformer(input_dim, encoder_dim, dropout_p, head_num, max_seq_len,
                  factor, block_num, channels, vocab_size+1, std, pad_token_id).to(device)

model.initialize_weights()

criterion = torch.nn.CTCLoss(blank=blank_token, zero_infinity=True)

optimizer = torch.optim.Adam(model.parameters(), betas=betas, eps=eps, weight_decay=weight_decay)

scheduler = TransformerLRScheduler(optimizer, warmup_steps, encoder_dim)

scaler = GradScaler()

if retraining:
    checkpoint = torch.load(load_checkpoint_path, weights_only=True)
    model.load_state_dict(checkpoint['model_state_dict'])
    optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
    scaler.load_state_dict(checkpoint['scaler_state_dict'])
    best_loss = checkpoint['best_loss']
    start_epoch = checkpoint['epoch']
else:
    best_loss = 100000
    start_epoch = 0

train(model, epochs, start_epoch, train_dataloader, test_dataloader, optimizer, criterion,
      scheduler, scaler, device, best_loss, checkpoint_path, monitor_steps, tokenizer,
      inter_loss_ratio, blank_token, return_intermediate, inter_block, half_precision,
      accumulation_steps)
