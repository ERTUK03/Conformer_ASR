import re, torch, torch.nn.functional as F, yaml

def save_checkpoint(model, optimizer, scheduler, scaler, epoch, loss, checkpoint_path):
    torch.save({'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'scheduler_state_dict': scheduler.state_dict(),
        'scaler_state_dict': scaler.state_dict(),
        'epoch': epoch,
        'best_loss' : loss},
        checkpoint_path)

def compute_entropy(logits):
    log_probs = F.log_softmax(logits, dim=-1) 
    probs = torch.exp(log_probs)               

    entropy_per_token = -(probs * log_probs).sum(dim=-1)

    avg_entropy = entropy_per_token.mean()

    return avg_entropy.item()

def compute_blank_prob(logits, blank_token_id, input_lengths):
    device = logits.device
    B, T, C = logits.size()

    probs = F.softmax(logits, dim=-1)               
    blank_probs = probs[..., blank_token_id]   

    input_lengths = input_lengths.to(device)

    mask = torch.arange(T, device=device).unsqueeze(0) < input_lengths.unsqueeze(1)  # [B, T]
    masked_blank = blank_probs * mask.float()

    avg_blank_prob = masked_blank.sum() / mask.sum().clamp_min(1)
    return avg_blank_prob.item()

def clean_wp(text):
    text = text.replace(" ##", "")
    text = text.replace("## ", "")
    text = re.sub(r"\s+", " ", text).strip()
    return text

def ctc_decode(decoded_seq, tokenizer):
    decoded_seq = decoded_seq.split()

    i=1
    while i<len(decoded_seq):
        if decoded_seq[i]==decoded_seq[i-1]:
            decoded_seq.pop(i)
        else: 
            i+=1

    return ' '.join(decoded_seq)

def load_config():
    with open('config.yaml', 'r') as file:
        loaded_data = yaml.safe_load(file)

    return loaded_data
