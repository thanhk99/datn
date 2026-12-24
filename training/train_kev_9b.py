#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Kev 9B Fine-Tuning Suite for VIX-AI (NVIDIA L40 GPU)
-----------------------------------------------------
Script huấn luyện LoRA cho bài toán System 1 Safeguard & Intent Routing của VIX-AI.

Hỗ trợ 2 chế độ:
1. Native PyTorch + PEFT Trainer (100% Offline, không phụ thuộc repo ngoài).
2. Kev CLI Trainer (`kev.train` nếu đã cài đặt thư viện kev).

Đặc tính tối ưu GPU NVIDIA L40 (48GB VRAM):
- Precision: BF16 (bfloat16) + PyTorch 2.x SDPA / FlashAttention.
- LoRA: r=16, alpha=32, target_modules toàn bộ attention và mlp.
- Prompt Loss Masking: Chỉ tính loss trên decision token đích (allow, not_allow, category).
"""

import os
import sys
import time
import json
import math
import argparse
from typing import Dict, Any, List, Optional

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

# ==============================================================================
# PyTorch / Transformers Compatibility Shims (Fix '_StridedShard' on PyTorch < 2.5)
# ==============================================================================
try:
    import torch
    for mod_name in ["torch.distributed.tensor.placement_types", "torch.distributed._tensor.placement_types"]:
        try:
            mod = __import__(mod_name, fromlist=["_StridedShard"])
            if not hasattr(mod, "_StridedShard"):
                class _StridedShard:
                    pass
                setattr(mod, "_StridedShard", _StridedShard)
        except Exception:
            pass
except Exception:
    pass


def check_environment():
    """Kiểm tra môi trường PyTorch, CUDA và GPU."""
    try:
        import torch
        print(f"[*] PyTorch Version : {torch.__version__}")
        print(f"[*] CUDA Available  : {torch.cuda.is_available()}")
        if torch.cuda.is_available():
            gpu_name = torch.cuda.get_device_name(0)
            gpu_vram = round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 2)
            print(f"[*] GPU Name        : {gpu_name}")
            print(f"[*] Total VRAM      : {gpu_vram} GB")
        else:
            print("[!] CẢNH BÁO: Không tìm thấy GPU CUDA! Huấn luyện 9B trên CPU sẽ rất chậm.")
    except ImportError:
        print("[!] Thiếu thư viện PyTorch. Vui lòng cài đặt: pip install torch")


def load_dataset_records(jsonl_path: str, include_rationale: bool = False) -> List[Dict[str, str]]:
    """
    Đọc và chuyển đổi các bản ghi trong train.jsonl / val.jsonl
    thành các cặp (prompt, target_answer) phục vụ huấn luyện phân loại typed decision.
    Hỗ trợ Rationale Multi-Task: vừa học token nhãn, vừa học chuỗi suy luận logic.
    """
    records = []
    if not os.path.exists(jsonl_path):
        print(f"[!] Cảnh báo: Không tìm thấy tệp {jsonl_path}")
        return records

    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                item = json.loads(line)
                state = item.get("state", "").strip()
                questions = item.get("questions", {})
                dist_meta = item.get("distillation_meta", {})

                for q_id, q_spec in questions.items():
                    instructions = q_spec.get("instructions", "")
                    options = q_spec.get("options", [])
                    answer = q_spec.get("answer", "")

                    if not answer:
                        continue

                    opts_str = ", ".join(options)
                    prompt_text = (
                        f"<|im_start|>system\n"
                        f"You are the VIX-AI System 1 decision engine. Given a user query, output ONLY the exact decision tag from the options.\n"
                        f"<|im_end|>\n"
                        f"<|im_start|>user\n"
                        f"Context: {state}\n"
                        f"Question: {instructions}\n"
                        f"Options: [{opts_str}]\n"
                        f"Decision:\n"
                        f"<|im_end|>\n"
                        f"<|im_start|>assistant\n"
                    )

                    records.append({
                        "prompt": prompt_text,
                        "completion": f"{answer}<|im_end|>",
                        "answer": answer,
                        "q_id": q_id
                    })

                    # Cơ chế Rationale Multi-Task Learning: CHỈ kích hoạt cho các mẫu có REAL LLM Reasoning từ Langfuse
                    if include_rationale and dist_meta and dist_meta.get("is_real_llm_reasoning") is True:
                        rat_text = None
                        if q_id == "safeguard" and dist_meta.get("safeguard_rationale"):
                            rat_text = dist_meta.get("safeguard_rationale")
                            rat_q = "Explain the safety policy reason for this query:"
                        elif q_id in ["classification", "routing"] and dist_meta.get("classification_rationale"):
                            rat_text = dist_meta.get("classification_rationale")
                            rat_q = "Explain the intent classification reasoning for this query:"

                        if rat_text and len(rat_text.strip()) > 10:
                            rat_prompt = (
                                f"<|im_start|>system\n"
                                f"You are the VIX-AI System 1 decision engine. Explain the reasoning logic behind your decision.\n"
                                f"<|im_end|>\n"
                                f"<|im_start|>user\n"
                                f"Context: {state}\n"
                                f"Question: {rat_q}\n"
                                f"Reasoning:\n"
                                f"<|im_end|>\n"
                                f"<|im_start|>assistant\n"
                            )
                            records.append({
                                "prompt": rat_prompt,
                                "completion": f"{rat_text}<|im_end|>",
                                "answer": rat_text,
                                "q_id": f"{q_id}_rationale"
                            })
            except Exception:
                continue

    return records


class DecisionDataset:
    """Dataset tokenize với prompt masking (chỉ tính loss trên token câu trả lời)."""
    def __init__(self, records: List[Dict[str, str]], tokenizer, max_length: int = 512):
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.examples = []

        import torch

        for r in records:
            prompt_tokens = tokenizer.encode(r["prompt"], add_special_tokens=False)
            completion_tokens = tokenizer.encode(r["completion"], add_special_tokens=False)

            input_ids = prompt_tokens + completion_tokens
            # Mask out prompt tokens with -100 so loss is ONLY computed on the decision answer
            labels = [-100] * len(prompt_tokens) + completion_tokens

            if len(input_ids) > max_length:
                input_ids = input_ids[-max_length:]
                labels = labels[-max_length:]

            self.examples.append({
                "input_ids": torch.tensor(input_ids, dtype=torch.long),
                "labels": torch.tensor(labels, dtype=torch.long),
            })

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, idx):
        return self.examples[idx]


def collate_fn(batch, pad_token_id: int):
    """Collate và pad batch sang bên phải."""
    import torch
    max_len = max(len(x["input_ids"]) for x in batch)

    batch_input_ids = []
    batch_labels = []
    batch_attention_mask = []

    for x in batch:
        pad_len = max_len - len(x["input_ids"])
        input_id = torch.cat([x["input_ids"], torch.full((pad_len,), pad_token_id, dtype=torch.long)])
        label = torch.cat([x["labels"], torch.full((pad_len,), -100, dtype=torch.long)])
        attention_mask = torch.cat([torch.ones(len(x["input_ids"]), dtype=torch.long), torch.zeros(pad_len, dtype=torch.long)])

        batch_input_ids.append(input_id)
        batch_labels.append(label)
        batch_attention_mask.append(attention_mask)

    return {
        "input_ids": torch.stack(batch_input_ids),
        "labels": torch.stack(batch_labels),
        "attention_mask": torch.stack(batch_attention_mask),
    }


def train_native_peft(args: argparse.Namespace):
    """Huấn luyện LoRA thuần PyTorch + PEFT (100% Offline, độc lập hoàn toàn)."""
    import torch
    from torch.utils.data import DataLoader
    from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup
    from peft import LoraConfig, get_peft_model, TaskType

    device = torch.device(args.device if torch.cuda.is_available() and args.device == "cuda" else "cpu")
    print(f"\n[*] Bắt đầu huấn luyện Native PEFT trên thiết bị: {device}")

    # 1. Nạp Tokenizer
    print(f"[*] Nạp Tokenizer từ: {args.init_from}...")
    tokenizer = AutoTokenizer.from_pretrained(args.init_from, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # 2. Chuẩn bị dữ liệu
    print(f"[*] Nạp dữ liệu Train: {args.train_data}")
    train_records = load_dataset_records(args.train_data, include_rationale=getattr(args, "multitask_rationale", False))
    print(f"    -> Đã tạo {len(train_records)} mẫu huấn luyện (Multitask Rationale: {getattr(args, 'multitask_rationale', False)}).")
    if not train_records:
        raise FileNotFoundError(
            f"\n[!] LỖI: Không tìm thấy hoặc tệp dữ liệu rỗng tại: '{args.train_data}'\n"
            f"    Hãy đảm bảo bạn đã copy và giải nén tệp `train_v2.jsonl` vào thư mục dữ liệu!"
        )

    val_records = load_dataset_records(args.val_data)
    print(f"[*] Nạp dữ liệu Val: {args.val_data}")
    print(f"    -> Đã tạo {len(val_records)} mẫu kiểm định.")
    if not val_records:
        raise FileNotFoundError(
            f"\n[!] LỖI: Không tìm thấy hoặc tệp dữ liệu rỗng tại: '{args.val_data}'"
        )

    train_dataset = DecisionDataset(train_records, tokenizer, max_length=args.max_length) if train_records else None
    val_dataset = DecisionDataset(val_records, tokenizer, max_length=args.max_length) if val_records else None

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=lambda b: collate_fn(b, tokenizer.pad_token_id)
    ) if train_dataset else None

    val_loader = DataLoader(
        val_dataset,
        batch_size=max(2, args.batch_size * 2),
        shuffle=False,
        collate_fn=lambda b: collate_fn(b, tokenizer.pad_token_id)
    ) if val_dataset else None

    # 3. Nạp Base Model
    print(f"[*] Nạp Base Model từ: {args.init_from} (BF16)...")
    # Ép 100% trọng số lên GPU duy nhất (GPU 0), tuyệt đối không offload sang CPU hoặc meta device
    target_device_map = {"": 0} if device.type == "cuda" else None
    base_model = AutoModelForCausalLM.from_pretrained(
        args.init_from,
        torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
        device_map=target_device_map,
        trust_remote_code=True,
    )
    base_model.config.use_cache = False
    if hasattr(base_model, "enable_input_require_grads"):
        base_model.enable_input_require_grads()

    # 4. Thiết lập LoRA & Tối ưu hóa VRAM qua Gradient Checkpointing
    print(f"[*] Cấu hình LoRA Adapter (r={args.lora_r}, alpha={args.lora_alpha})...")
    lora_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        bias="none",
    )

    model = get_peft_model(base_model, lora_config)

    # Kích hoạt Gradient Checkpointing để giảm 70% VRAM (chỉ tiêu tốn ~8-10GB VRAM)
    if hasattr(model, "gradient_checkpointing_enable"):
        try:
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        except Exception:
            model.gradient_checkpointing_enable()
    elif hasattr(base_model, "gradient_checkpointing_enable"):
        try:
            base_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        except Exception:
            base_model.gradient_checkpointing_enable()

    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()

    model.print_trainable_parameters()

    # 5. Optimizer & Scheduler
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    total_steps = (len(train_loader) // args.grad_accum) * args.epochs
    warmup_steps = max(10, int(total_steps * 0.05))
    scheduler = get_cosine_schedule_with_warmup(optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps)

    print(f"[*] Tổng số training steps: {total_steps} (Warmup: {warmup_steps} steps)")
    os.makedirs(args.output_dir, exist_ok=True)

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # 6. Training Loop
    t_start = time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        epoch_loss = 0.0
        step_count = 0
        optimizer.zero_grad()

        print(f"\n>>> [Epoch {epoch}/{args.epochs}] Đang huấn luyện...")
        for step, batch in enumerate(train_loader):
            input_ids = batch["input_ids"].to(device)
            labels = batch["labels"].to(device)
            attention_mask = batch["attention_mask"].to(device)

            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
                loss = outputs.loss / args.grad_accum

            loss.backward()
            epoch_loss += loss.item() * args.grad_accum

            if (step + 1) % args.grad_accum == 0 or (step + 1) == len(train_loader):
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
                step_count += 1

                if step_count % 20 == 0 or step_count == 1:
                    cur_lr = scheduler.get_last_lr()[0]
                    avg_loss = epoch_loss / (step + 1)
                    elapsed = round(time.time() - t_start, 1)
                    print(f"   [Epoch {epoch} | Step {step_count}] Loss: {avg_loss:.4f} | LR: {cur_lr:.2e} | Time: {elapsed}s", flush=True)

        print(f"✓ Hoàn tất Epoch {epoch}. Loss trung bình (Train): {epoch_loss / len(train_loader):.4f}", flush=True)

        # Tính toán Validate Loss sau mỗi Epoch
        if val_loader:
            print(f"   [*] Đang kiểm định (Validation) trên {len(val_loader.dataset)} mẫu...")
            val_loss, val_acc = compute_validation_loss(model, val_loader, device)
            print(f"   [📊 Val Epoch {epoch}] Validation Loss: {val_loss:.4f} | Accuracy: {val_acc:.2f}%", flush=True)

        # Lưu checkpoint ngay sau mỗi Epoch để an toàn tuyệt đối
        try:
            model.save_pretrained(args.output_dir)
            tokenizer.save_pretrained(args.output_dir)
            print(f"   [💾] Đã lưu checkpoint Epoch {epoch} tại: {args.output_dir}")
        except Exception as e:
            print(f"   [!] Cảnh báo lưu checkpoint: {e}")

    # 7. Lưu Checkpoint hoàn tất
    print(f"\n[💾] Đang lưu checkpoint weights cuối cùng vào: {args.output_dir}...")
    model.save_pretrained(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)

    total_time = round((time.time() - t_start) / 60, 2)
    print("=" * 75)
    print(f"🎉 HUẤN LUYỆN KEV-9B THÀNH CÔNG 100%! Thời gian: {total_time} phút.")
    print(f"   Trọng số đã được xuất tại: {os.path.abspath(args.output_dir)}")
    print("=" * 75)


def compute_validation_loss(model, val_loader, device):
    """Tính toán validation loss và độ chính xác token trên val_loader."""
    import torch
    if not val_loader:
        return 0.0, 0.0
    model.eval()
    total_val_loss = 0.0
    correct_tokens = 0
    total_tokens = 0
    with torch.inference_mode():
        for batch in val_loader:
            input_ids = batch["input_ids"].to(device)
            labels = batch["labels"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
                total_val_loss += outputs.loss.item() * len(input_ids)
                logits = outputs.logits

            shift_logits = logits[..., :-1, :].contiguous()
            shift_labels = labels[..., 1:].contiguous()
            preds = shift_logits.argmax(dim=-1)
            mask = (shift_labels != -100)
            correct_tokens += ((preds == shift_labels) & mask).sum().item()
            total_tokens += mask.sum().item()

    avg_val_loss = total_val_loss / len(val_loader.dataset)
    acc = (correct_tokens / max(total_tokens, 1)) * 100
    model.train()
    return avg_val_loss, acc


def main():
    parser = argparse.ArgumentParser(description="Kev 9B Fine-Tuning Runner for VIX-AI")
    default_base = os.getenv("BASE_MODEL_DIR", "weights/Qwen3.5-9B-Base")
    parser.add_argument("--init_from", type=str, default=default_base, help="Checkpoint gốc của Kev-9B hoặc Qwen3.5-9B Base")
    parser.add_argument("--train_data", type=str, default="data/train.jsonl", help="Đường dẫn file train.jsonl")
    parser.add_argument("--val_data", type=str, default="data/val.jsonl", help="Đường dẫn file val.jsonl")
    parser.add_argument("--output_dir", type=str, default="checkpoints/vix-kev-9b", help="Thư mục lưu weights sau khi train")
    parser.add_argument("--epochs", type=int, default=3, help="Số epoch huấn luyện")
    parser.add_argument("--batch_size", type=int, default=1, help="Micro batch size trên mỗi GPU (khuyên dùng 1 hoặc 2 để tiết kiệm VRAM)")
    parser.add_argument("--grad_accum", type=int, default=16, help="Gradient accumulation steps (Effective batch size = 16)")
    parser.add_argument("--lr", type=float, default=2e-4, help="Learning rate cho LoRA")
    parser.add_argument("--lora_r", type=int, default=16, help="Rank LoRA")
    parser.add_argument("--lora_alpha", type=int, default=32, help="Alpha LoRA")
    parser.add_argument("--device", type=str, default="cuda", help="Thiết bị tính toán")
    parser.add_argument("--use_kev_cli", action="store_true", help="Ưu tiên dùng lệnh kev.train nếu có")
    parser.add_argument("--dry_run", action="store_true", help="Chỉ kiểm tra cấu hình và in lệnh, không chạy thực tế")
    parser.add_argument("--eval_only", action="store_true", help="Chỉ chạy đánh giá Validation Loss và Accuracy rồi thoát")
    parser.add_argument("--checkpoint", type=str, default=None, help="Đường dẫn LoRA checkpoint khi chạy --eval_only")
    parser.add_argument("--multitask_rationale", action="store_true", help="Kích hoạt Rationale Multi-Task Distillation (huấn luyện đồng thời token nhãn và chuỗi suy luận logic)")
    parser.add_argument("--max_length", type=int, default=768, help="Độ dài tối đa token sequence (mặc định: 768 để chứa trọn vẹn Reasoning của GPT-4)")
    args = parser.parse_args()

    def resolve_path(p: str) -> str:
        if not p or (os.path.isabs(p) and os.path.exists(p)):
            return p
        cwd_p = os.path.abspath(p)
        if os.path.exists(cwd_p):
            return cwd_p
        script_dir = os.path.dirname(os.path.abspath(__file__))
        script_p = os.path.abspath(os.path.join(script_dir, p))
        if os.path.exists(script_p):
            return script_p
        for prefix in ["finetune_kev_9b/", "finetune_kev_9b\\"]:
            if p.startswith(prefix):
                stripped_p = os.path.abspath(os.path.join(script_dir, p[len(prefix):]))
                if os.path.exists(stripped_p):
                    return stripped_p
        return cwd_p

    args.train_data = resolve_path(args.train_data)
    args.val_data = resolve_path(args.val_data)
    if args.checkpoint:
        args.checkpoint = resolve_path(args.checkpoint)
    if not os.path.isabs(args.output_dir):
        args.output_dir = os.path.abspath(args.output_dir)

    # Tìm base model cục bộ nếu tồn tại
    args.init_from = resolve_path(args.init_from)

    # Nếu chỉ muốn chạy đánh giá Validation Loss (Evaluate Only)
    if args.eval_only:
        try:
            from finetune_kev_9b.evaluate_val_loss import evaluate_val_loss
        except ImportError:
            from evaluate_val_loss import evaluate_val_loss
        ckpt = args.checkpoint or args.output_dir
        evaluate_val_loss(
            base_model_path=args.init_from,
            adapter_path=ckpt,
            val_data_path=args.val_data,
            batch_size=max(2, args.batch_size * 2),
            device_name=args.device
        )
        return

    print("=" * 75)
    print("🔥 KHỞI TẠO TIẾN TRÌNH FINE-TUNING KEV-9B DÀNH CHO VIX-AI")
    print("=" * 75)
    check_environment()
    print("-" * 75)
    print(f"Base Checkpoint : {args.init_from}")
    print(f"Train Dataset   : {args.train_data} (Tồn tại: {os.path.exists(args.train_data)})")
    print(f"Val Dataset     : {args.val_data} (Tồn tại: {os.path.exists(args.val_data)})")
    print(f"Output Weights  : {args.output_dir}")
    print(f"LoRA Config     : r={args.lora_r}, alpha={args.lora_alpha}, lr={args.lr}")
    print(f"Batch Config    : batch_size={args.batch_size}, grad_accum={args.grad_accum}, epochs={args.epochs}")
    print("-" * 75)

    if args.dry_run:
        print("[i] Dry-run mode: Đã hoàn tất kiểm tra cấu hình thành công.")
        return

    # Nếu người dùng yêu cầu dùng Kev CLI và thư viện kev đã cài đặt
    if args.use_kev_cli:
        try:
            import kev  # type: ignore
            print("[✓] Thư viện Kev đã sẵn sàng. Đang tiến hành huấn luyện qua kev.train...")
            cmd = (
                f"{sys.executable} -m kev.train "
                f"--init_from {args.init_from} "
                f"--train_data {args.train_data} "
                f"--val_data {args.val_data} "
                f"--output_dir {args.output_dir} "
                f"--epochs {args.epochs} "
                f"--batch_size {args.batch_size} "
                f"--grad_accum {args.grad_accum} "
                f"--lr {args.lr} "
                f"--lora_r {args.lora_r} "
                f"--lora_alpha {args.lora_alpha} "
                f"--device {args.device} --bf16"
            )
            os.system(cmd)
            return
        except ImportError:
            print("[!] Ghi chú: Thư viện `kev` chưa cài đặt. Tự động chuyển sang Native PyTorch + PEFT...")

    # Chạy Native PEFT Trainer (100% Offline)
    train_native_peft(args)


if __name__ == "__main__":
    main()
