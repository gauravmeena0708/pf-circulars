"""Structure-aware passages from saved Docling JSON (HybridChunker). Runs in Docling's own environment.

<docling venv>/python eval/extraction/chunk_docling.py --json-dir <dir>/json-tesseract_auto --out <dir>/chunks.jsonl
"""

import argparse
import json
from pathlib import Path


def main():
    from docling_core.transforms.chunker.hybrid_chunker import HybridChunker
    from docling_core.transforms.chunker.tokenizer.huggingface import HuggingFaceTokenizer
    from docling_core.types.doc import DoclingDocument
    from transformers import AutoTokenizer

    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--json-dir', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--max-tokens', type=int, default=256)
    args = parser.parse_args()
    tokenizer = AutoTokenizer.from_pretrained('intfloat/multilingual-e5-small')
    chunker = HybridChunker(tokenizer=HuggingFaceTokenizer(tokenizer=tokenizer, max_tokens=args.max_tokens))
    with args.out.open('w', encoding='utf8') as out:
        for file in sorted(args.json_dir.glob('*.json')):
            document = DoclingDocument.model_validate_json(file.read_text(encoding='utf8'))
            doc_id, page = file.stem.split('-p')
            for chunk in chunker.chunk(document):
                row = {'doc_id': int(doc_id), 'page': int(page), 'text': chunker.contextualize(chunk)}
                out.write(json.dumps(row, ensure_ascii=False) + '\n')


if __name__ == '__main__':
    main()
