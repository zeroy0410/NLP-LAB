"""
Transformer推理和评估脚本
"""

import argparse
import torch
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent))

from transformer import Transformer
from data import SimpleTokenizer


def load_model_and_tokenizers(checkpoint_path: str, device: torch.device):
    """
    加载模型和tokenizer
    """
    checkpoint = torch.load(checkpoint_path, map_location=device)
    config = checkpoint['config']
    
    # 加载tokenizers
    checkpoint_dir = Path(checkpoint_path).parent
    src_tokenizer = SimpleTokenizer.load(str(checkpoint_dir / 'src_tokenizer.json'))
    tgt_tokenizer = SimpleTokenizer.load(str(checkpoint_dir / 'tgt_tokenizer.json'))
    
    # 创建模型
    model = Transformer(
        src_vocab_size=src_tokenizer.vocab_size,
        tgt_vocab_size=tgt_tokenizer.vocab_size,
        d_model=config['d_model'],
        num_heads=config['num_heads'],
        num_encoder_layers=config['num_layers'],
        num_decoder_layers=config['num_layers'],
        d_ff=config['d_ff'],
        max_seq_len=max(config['max_src_len'], config['max_tgt_len']),
        dropout=0.0,  # 推理时不需要dropout
        use_triton=config.get('use_triton', True) and torch.cuda.is_available(),
        pad_idx=src_tokenizer.pad_id
    )
    
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(device)
    model.eval()
    
    return model, src_tokenizer, tgt_tokenizer


def translate(
    model: Transformer,
    src_tokenizer: SimpleTokenizer,
    tgt_tokenizer: SimpleTokenizer,
    text: str,
    device: torch.device,
    max_length: int = 100,
    num_beams: int = 4,
    temperature: float = 1.0
) -> str:
    """
    翻译单个句子
    """
    # Tokenize source
    src_ids = src_tokenizer.encode(text)
    src_tensor = torch.tensor([src_ids], dtype=torch.long, device=device)
    
    # Generate
    with torch.no_grad():
        output_ids = model.generate(
            src_tensor,
            max_length=max_length,
            bos_idx=tgt_tokenizer.bos_id,
            eos_idx=tgt_tokenizer.eos_id,
            num_beams=num_beams,
            temperature=temperature
        )
    
    # Decode
    output_text = tgt_tokenizer.decode(output_ids[0].tolist())
    
    return output_text


def calculate_bleu(
    model: Transformer,
    src_tokenizer: SimpleTokenizer,
    tgt_tokenizer: SimpleTokenizer,
    src_texts: list,
    ref_texts: list,
    device: torch.device,
    max_length: int = 100,
    num_beams: int = 4
) -> float:
    """
    计算BLEU分数
    """
    try:
        import sacrebleu
    except ImportError:
        print("Please install sacrebleu: pip install sacrebleu")
        return 0.0
    
    hypotheses = []
    
    print("Generating translations...")
    for src_text in src_texts:
        translation = translate(
            model, src_tokenizer, tgt_tokenizer, src_text, device,
            max_length, num_beams
        )
        hypotheses.append(translation)
    
    # 计算BLEU
    bleu = sacrebleu.corpus_bleu(hypotheses, [ref_texts])
    
    return bleu.score


def interactive_translate(
    model: Transformer,
    src_tokenizer: SimpleTokenizer,
    tgt_tokenizer: SimpleTokenizer,
    device: torch.device
):
    """
    交互式翻译
    """
    print("\n" + "="*50)
    print("Interactive Translation Mode")
    print("Enter text to translate (or 'quit' to exit)")
    print("="*50 + "\n")
    
    while True:
        try:
            text = input("Source: ").strip()
            
            if text.lower() in ['quit', 'exit', 'q']:
                break
            
            if not text:
                continue
            
            translation = translate(
                model, src_tokenizer, tgt_tokenizer, text, device,
                max_length=100, num_beams=4
            )
            
            print(f"Target: {translation}\n")
            
        except KeyboardInterrupt:
            print("\nExiting...")
            break


def main():
    parser = argparse.ArgumentParser(description='Transformer Inference')
    
    parser.add_argument('--checkpoint', type=str, required=True,
                        help='Path to model checkpoint')
    parser.add_argument('--mode', type=str, default='interactive',
                        choices=['interactive', 'translate', 'evaluate'],
                        help='Inference mode')
    parser.add_argument('--input', type=str, default=None,
                        help='Input text or file path')
    parser.add_argument('--reference', type=str, default=None,
                        help='Reference file for BLEU evaluation')
    parser.add_argument('--output', type=str, default=None,
                        help='Output file path')
    parser.add_argument('--max_length', type=int, default=100,
                        help='Maximum generation length')
    parser.add_argument('--num_beams', type=int, default=4,
                        help='Beam size for beam search')
    parser.add_argument('--temperature', type=float, default=1.0,
                        help='Sampling temperature')
    
    args = parser.parse_args()
    
    # 设备
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # 加载模型
    print(f"Loading model from {args.checkpoint}...")
    model, src_tokenizer, tgt_tokenizer = load_model_and_tokenizers(
        args.checkpoint, device
    )
    print("Model loaded successfully!")
    
    if args.mode == 'interactive':
        interactive_translate(model, src_tokenizer, tgt_tokenizer, device)
    
    elif args.mode == 'translate':
        if args.input is None:
            print("Error: --input is required for translate mode")
            return
        
        # 检查是文件还是文本
        if Path(args.input).exists():
            # 从文件读取
            with open(args.input, 'r', encoding='utf-8') as f:
                texts = [line.strip() for line in f if line.strip()]
        else:
            # 直接翻译输入文本
            texts = [args.input]
        
        translations = []
        for text in texts:
            translation = translate(
                model, src_tokenizer, tgt_tokenizer, text, device,
                args.max_length, args.num_beams, args.temperature
            )
            translations.append(translation)
            print(f"Source: {text}")
            print(f"Target: {translation}\n")
        
        # 保存结果
        if args.output:
            with open(args.output, 'w', encoding='utf-8') as f:
                for t in translations:
                    f.write(t + '\n')
            print(f"Translations saved to {args.output}")
    
    elif args.mode == 'evaluate':
        if args.input is None or args.reference is None:
            print("Error: --input and --reference are required for evaluate mode")
            return
        
        # 读取源文件和参考文件
        with open(args.input, 'r', encoding='utf-8') as f:
            src_texts = [line.strip() for line in f if line.strip()]
        
        with open(args.reference, 'r', encoding='utf-8') as f:
            ref_texts = [line.strip() for line in f if line.strip()]
        
        assert len(src_texts) == len(ref_texts), "Source and reference must have same length"
        
        bleu = calculate_bleu(
            model, src_tokenizer, tgt_tokenizer,
            src_texts, ref_texts, device,
            args.max_length, args.num_beams
        )
        
        print(f"\nBLEU Score: {bleu:.2f}")


if __name__ == '__main__':
    main()

