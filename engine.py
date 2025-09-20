from utils import *
import torch
from jiwer import wer, cer
from torch.amp import autocast

def train_step(model, train_dataloader, optimizer, criterion, scheduler,
               scaler, device, monitor_steps, tokenizer, inter_loss_ratio,
               blank_token, return_intermediate, inter_block, half_precision,
               accumulation_steps):
    torch.cuda.empty_cache()

    avg_loss = 0.

    running_loss = 0.
    running_wer = 0
    running_cer = 0

    optimizer.zero_grad()

    model.train()

    for i, (spectrograms, encodings, spectrogram_lengths) in enumerate(train_dataloader):
        spectrograms = torch.stack(spectrograms, dim=0).to(device)

        input_lengths = (torch.tensor(spectrogram_lengths)//4)-1
        target_lengths = torch.tensor([len(encoding) for encoding in encodings])

        targets = torch.cat([torch.tensor(encoding.ids) for encoding in encodings]).to(device)

        with autocast(device.type, enabled=half_precision):
            main_logits, inter_logits = model(spectrograms, input_lengths, return_intermediate, inter_block)

            outputs = torch.log_softmax(main_logits, dim=-1).permute(1,0,2)

            loss  = criterion(outputs, targets, input_lengths, target_lengths)
            if inter_logits is not None:
                inter_log_probs = F.log_softmax(inter_logits, dim=-1)
                loss_inter = criterion(inter_log_probs.transpose(0,1), targets, input_lengths, target_lengths)
                loss += inter_loss_ratio * loss_inter

        scaler.scale(loss/accumulation_steps).backward()
        running_loss+=loss.item()
        avg_loss+=loss.item()

        pred_tokens = torch.argmax(outputs.transpose(0,1),dim=-1)

        tgts = [clean_wp(tokenizer.decode(encoding.ids, skip_special_tokens=True)) for encoding in encodings]
        outs = [clean_wp(ctc_decode(tokenizer.decode(pred.tolist()[:input_length], skip_special_tokens=True), tokenizer)) for pred, input_length in zip(pred_tokens,input_lengths)]

        running_wer += wer(tgts, outs)
        running_cer += cer(tgts, outs)

        if (i + 1) % accumulation_steps == 0:

            scaler.unscale_(optimizer)

            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)

            if (i+1) % monitor_steps == 0:
                clipped_total_norm = 0.0
                for p in model.parameters():
                    if p.grad is not None:
                        clipped_param_norm = p.grad.data.norm(2)
                        clipped_total_norm += clipped_param_norm.item() ** 2
                clipped_total_norm = clipped_total_norm ** 0.5

            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            optimizer.zero_grad()

            if (i+1) % monitor_steps == 0:
                blank_prob_main = compute_blank_prob(main_logits, blank_token, input_lengths)

                print(f"Batch: {i+1} Grad norm: {clipped_total_norm:.5f} "
                      f"Entropy: {compute_entropy(main_logits):.5f} "
                      f"Loss: {(running_loss/monitor_steps):.5f} "
                      f"LR: {scheduler.get_last_lr()[0]:.5f} "
                      f"WER: {(running_wer/monitor_steps):.5f} CER: {(running_cer/monitor_steps):.5f}")

                running_loss = 0.
                running_wer = 0.
                running_cer = 0.
        del spectrograms, encodings, outputs, loss
        torch.cuda.empty_cache()
    return avg_loss/(i+1)

def test_step(model, test_dataloader, criterion, device, tokenizer, inter_loss_ratio, return_intermediate, inter_block):
    running_loss = 0
    running_wer = 0
    running_cer = 0

    model.eval()

    with torch.no_grad():
        for i, (spectrograms, encodings, spectrogram_lengths) in enumerate(test_dataloader):
            spectrograms = torch.stack(spectrograms, dim=0).to(device)
          
            input_lengths = (torch.tensor(spectrogram_lengths)//4)-1
            target_lengths = torch.tensor([len(encoding) for encoding in encodings])

            main_logits, inter_logits = model(spectrograms, input_lengths, return_intermediate, inter_block)

            outputs = torch.log_softmax(main_logits, dim=-1).permute(1,0,2)
            targets = torch.cat([torch.tensor(encoding.ids) for encoding in encodings]).to(device)
          
            loss = criterion(outputs, targets, input_lengths, target_lengths)

            if inter_logits is not None:
                inter_log_probs = F.log_softmax(inter_logits, dim=-1)
                loss_inter = criterion(inter_log_probs.transpose(0,1), targets, input_lengths, target_lengths)
                loss += inter_loss_ratio * loss_inter

            running_loss+=loss.item()

            pred_tokens = torch.argmax(outputs.transpose(0,1),dim=-1)

            tgts = [clean_wp(tokenizer.decode(encoding.ids, skip_special_tokens=True)) for encoding in encodings]
            outs = [clean_wp(ctc_decode(tokenizer.decode(pred.tolist()[:input_length], skip_special_tokens=True), tokenizer)) for pred, input_length in zip(pred_tokens,input_lengths)]

            running_wer += wer(tgts, outs)
            running_cer += cer(tgts, outs)

    avg_loss = running_loss/(i+1)
    avg_wer = running_wer/(i+1)
    avg_cer = running_cer/(i+1)

    return avg_loss, avg_wer, avg_cer

def train(model, epochs, start_epoch, train_dataloader, test_dataloader,
          optimizer, criterion, scheduler, scaler, device, best_loss,
          checkpoint_path, monitor_steps, tokenizer, inter_loss_ratio,
          blank_token, return_intermediate, inter_block, half_precision,
          accumulation_steps):

    for epoch in range(start_epoch, epochs):
        print(f"EPOCH: {epoch+1}")
        avg_loss = train_step(model, train_dataloader, optimizer, criterion,
                              scheduler, scaler, device, monitor_steps, tokenizer,
                              inter_loss_ratio, blank_token, return_intermediate,
                              inter_block, half_precision, accumulation_steps)

        avg_test_loss, avg_wer, avg_cer = test_step(model, test_dataloader,
                                                    criterion, device, tokenizer,
                                                    inter_loss_ratio, return_intermediate,
                                                    inter_block)

        print(f"LOSS: train: {avg_loss:.5f} test: {avg_test_loss:.5f} wer: {avg_wer:.5f} cer: {avg_cer:.5f}")
        if avg_test_loss<best_loss:
            best_loss = avg_test_loss
            save_checkpoint(model, optimizer, scheduler, scaler, epoch+1, best_loss, f"{checkpoint_path}_{epoch+1}.pt")

