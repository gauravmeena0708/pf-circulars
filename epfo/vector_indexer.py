# vector_indexer.py

import json
import logging
import os
import sqlite3
from contextlib import closing

import faiss
import numpy as np

from epfo import config, retriever

# Configure logging
logger = logging.getLogger(__name__)
logging.basicConfig(level=config.LOG_LEVEL, format=config.LOG_FORMAT)


def group_extracted_content_to_blocks(extracted_pages_data):
    # Groups plain text and nearby tables from extracted PDF pages into contextual blocks.
    grouped_blocks = []
    for page_data in extracted_pages_data:
        page_number = page_data['page_number']
        source_pdf = page_data['source_pdf']
        page_content = page_data['content']

        if not page_content:
            continue

        current_group = []
        for i, content_item in enumerate(page_content):
            current_group.append(content_item)
            is_last_item_on_page = i == len(page_content) - 1
            finalize_group = False
            if is_last_item_on_page:
                finalize_group = True
            else:
                current_is_table = content_item["type"] == "table"
                next_is_table = page_content[i + 1]["type"] == "table"
                if not current_is_table and not next_is_table:
                    pass  # Continue accumulating text
                else:
                    finalize_group = True

            if finalize_group and current_group:
                grouped_blocks.append(
                    {
                        "source_pdf": source_pdf,
                        "page_number": page_number,
                        "group_content": list(current_group),
                    }
                )
                current_group = []

        # Catch any trailing group for the page
        if current_group:
            grouped_blocks.append(
                {
                    "source_pdf": source_pdf,
                    "page_number": page_number,
                    "group_content": list(current_group),
                }
            )

    return grouped_blocks


def get_start_page_num_from_block(block):
    # Helper to get the integer start page number from a block's page_number metadata.
    page_meta = block.get('page_number')
    if isinstance(page_meta, str) and '-' in page_meta:
        try:
            return int(page_meta.split('-')[0])
        except ValueError:
            logger.warning(f"Could not parse start page from string: '{page_meta}'")
            return float('inf')
    elif isinstance(page_meta, (int, float)):
        return int(page_meta)
    logger.warning(f"Unexpected page_meta type or value: {page_meta}. Assigning high page number for sort stability.")
    return float('inf')


def merge_spanning_table_blocks(grouped_blocks_input):
    # Merges blocks that represent parts of the same table spanning across pages.
    if not grouped_blocks_input:
        return []

    try:
        processing_list = sorted(
            list(grouped_blocks_input), key=lambda b: (b.get('source_pdf', ''), get_start_page_num_from_block(b))
        )
    except Exception as e:
        logger.error(f"Error during initial sort in merge_spanning_table_blocks: {e}")
        return list(grouped_blocks_input)

    final_merged_blocks = []
    i = 0
    while i < len(processing_list):
        current_block = processing_list[i]

        if current_block.get('group_content') and current_block['group_content'][-1].get('type') == 'table':
            last_item_in_current = current_block['group_content'][-1]
            if last_item_in_current.get('is_at_page_bottom', False):
                merge_target_table_item = last_item_in_current
                current_doc_pdf = current_block.get('source_pdf')
                current_start_page = get_start_page_num_from_block(current_block)

                j = i + 1
                indices_of_blocks_to_consume = []
                while j < len(processing_list):
                    next_block = processing_list[j]
                    if next_block.get('source_pdf') != current_doc_pdf:
                        break

                    next_start_page = get_start_page_num_from_block(next_block)
                    if next_start_page <= current_start_page:
                        j += 1
                        continue

                    if next_start_page == current_start_page + 1:
                        if next_block.get('group_content') and next_block['group_content'][0].get('type') == 'table':
                            first_item_in_next = next_block['group_content'][0]
                            if first_item_in_next.get('is_at_page_top', False):
                                # Merge table data
                                merge_target_table_item['extracted_text_list'].extend(
                                    first_item_in_next.get('extracted_text_list', [])
                                )
                                merge_target_table_item['raw_cells'].extend(first_item_in_next.get('raw_cells', []))
                                merge_target_table_item['is_at_page_bottom'] = first_item_in_next.get(
                                    'is_at_page_bottom', False
                                )

                                # Update page range
                                curr_page_meta = str(current_block.get('page_number'))
                                next_page_meta = str(next_block.get('page_number'))
                                start_p = curr_page_meta.split('-')[0]
                                end_p = next_page_meta.split('-')[-1]
                                current_block['page_number'] = f"{start_p}-{end_p}"
                                current_block['metadata_is_merged'] = True

                                remaining_items_in_next = next_block['group_content'][1:]
                                if remaining_items_in_next:
                                    current_block['group_content'].extend(remaining_items_in_next)

                                indices_of_blocks_to_consume.append(j)
                                current_start_page = next_start_page
                                j += 1
                                continue
                    break

                if indices_of_blocks_to_consume:
                    for idx_to_pop in sorted(indices_of_blocks_to_consume, reverse=True):
                        processing_list.pop(idx_to_pop)
                    continue

        final_merged_blocks.append(current_block)
        i += 1

    return final_merged_blocks


def get_recursive_text_splitter_class():
    try:
        from langchain_text_splitters import RecursiveCharacterTextSplitter
    except ImportError:
        from langchain.text_splitter import RecursiveCharacterTextSplitter
    return RecursiveCharacterTextSplitter


def convert_grouped_blocks_to_texts_and_metadata(grouped_blocks):
    """
    Converts grouped blocks into document-aware semantic chunks with rich metadata.
    Uses configurable chunk sizes and retains parent context for small-to-big retrieval.
    """
    RecursiveCharacterTextSplitter = get_recursive_text_splitter_class()
    texts_for_embedding = []
    corresponding_metadata = []

    chunk_size = getattr(config, "CHUNK_SIZE", 800)
    chunk_overlap = getattr(config, "CHUNK_OVERLAP", 150)

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len,
        separators=["\n\n", "\n", ". ", "; ", ", ", " "],
        is_separator_regex=False,
    )

    for block in grouped_blocks:
        block_text_parts = []
        source_doc = block.get("source_pdf", "Unknown")
        page_info_str = f"Page(s): {block.get('page_number', 'N/A')}"

        for content_item in block["group_content"]:
            if content_item["type"] == "plain_text":
                block_text_parts.append(content_item["text"])
            elif content_item["type"] == "table":
                table_str = f"Table Content ({page_info_str}): " + "; ".join(
                    [f"[{cell_text}]" for cell_text in content_item.get("extracted_text_list", [])]
                )
                block_text_parts.append(table_str)

        full_block_text = "\n".join(block_text_parts).strip()
        if full_block_text:
            chunks = text_splitter.split_text(full_block_text)

            for chunk_idx, chunk in enumerate(chunks):
                texts_for_embedding.append(chunk)
                metadata_item = {
                    "source_pdf": source_doc,
                    "page_number": str(block["page_number"]),
                    "chunk_id": f"{source_doc}_p{block['page_number']}_c{chunk_idx}",
                    "parent_context": full_block_text[:1200],  # Surrounding parent section for LLM synthesis
                    "original_group_content_snippet": chunk[:200],
                }
                if block.get('metadata_is_merged'):
                    metadata_item['is_merged_table'] = True
                corresponding_metadata.append(metadata_item)

    return texts_for_embedding, corresponding_metadata


def create_faiss_index(texts_for_embedding, list_of_metadata, embedding_model):
    """
    Creates an L2-normalized FAISS IndexFlatIP index for mathematically sound cosine similarity.
    """
    if not texts_for_embedding:
        logger.warning("No texts provided for embedding. Cannot create FAISS index.")
        return None
    try:
        logger.info(f"Generating normalized embeddings for {len(texts_for_embedding)} text blocks...")
        # Explicit normalization ensures inner product equals cosine similarity
        embeddings = encode_normalized(embedding_model, texts_for_embedding, show_progress_bar=True)
        embeddings_np = np.array(embeddings).astype('float32')

        if embeddings_np.ndim == 1:
            embeddings_np = embeddings_np.reshape(1, -1)

        if embeddings_np.shape[0] != len(list_of_metadata):
            logger.error(
                f"Mismatch between number of embeddings ({embeddings_np.shape[0]}) and metadata entries ({len(list_of_metadata)}). Aborting index creation."
            )
            return None

        dimension = embeddings_np.shape[1]

        # Using IndexFlatIP for Cosine Similarity on unit-normalized vectors
        index = faiss.IndexFlatIP(dimension)
        index_id_map = faiss.IndexIDMap(index)
        ids = np.arange(len(texts_for_embedding))
        index_id_map.add_with_ids(embeddings_np, ids)
        logger.info(f"FAISS IndexFlatIP created with {index_id_map.ntotal} normalized vectors (dim={dimension}).")
        return index_id_map

    except Exception as e:
        logger.error(f"Error creating FAISS index: {e}", exc_info=True)
        return None


def create_empty_faiss_index(dimension):
    """Creates an empty, ID-mapped FAISS index using the canonical inner-product
    metric for cosine similarity on L2-normalized vectors.

    Shared by every ingestion script's "no existing index found" fallback so
    they can't independently drift onto a different (wrong) metric type.
    """
    return faiss.IndexIDMap(faiss.IndexFlatIP(dimension))


# Indexes saved before the model was recorded were all made with this one.
UNRECORDED_MODEL = 'sentence-transformers/all-MiniLM-L6-v2'


def recorded_model(db_path):
    """The embedding model that made the vectors saved beside this passages database."""
    with closing(sqlite3.connect(db_path)) as conn:
        if not conn.execute("SELECT 1 FROM sqlite_master WHERE name = 'index_info'").fetchone():
            return UNRECORDED_MODEL
        return conn.execute("SELECT value FROM index_info WHERE key = 'embedding_model'").fetchone()[0]


def require_current_model(db_path):
    """Raise when the vectors came from another model. The dimensions can match, so nothing else would notice."""
    made_with = recorded_model(db_path)
    if made_with != config.EMBEDDING_MODEL_NAME:
        raise ValueError(
            f"The index was built with {made_with}, not {config.EMBEDDING_MODEL_NAME}. Run scripts/rebuild_vectors.py."
        )


def encode_normalized(embedding_model, texts, **kwargs):
    """Encodes passages with normalize_embeddings always forced True and the model's passage marker.

    Shared by every ingestion script's embedding step so a caller can never
    accidentally add un-normalized vectors into an inner-product index.
    """
    kwargs.setdefault("convert_to_tensor", False)
    kwargs["normalize_embeddings"] = True
    return embedding_model.encode([config.EMBEDDING_PASSAGE_PREFIX + text for text in texts], **kwargs)


def save_faiss_index(
    index, texts_for_retrieval, metadata_for_retrieval, index_dir, index_name=config.DEFAULT_INDEX_NAME
):
    # Saves the FAISS index, corresponding texts, and metadata to disk.
    #
    # Both artifacts are written to temp paths first and only swapped into
    # their final location -- via os.replace, each individually atomic --
    # once BOTH writes have fully succeeded. This keeps the (index, db) pair
    # atomic as a whole: a failure at either step (disk full, an interrupted
    # process, a Windows file-lock denial) leaves the previously-saved,
    # mutually-consistent pair untouched instead of publishing a passages.db
    # that no longer matches the .index file's row count (or vice versa).
    if not os.path.exists(index_dir):
        os.makedirs(index_dir)
    index_path = os.path.join(index_dir, f"{index_name}.index")
    db_path = os.path.join(index_dir, f"{index_name}.passages.db")
    temp_db_path = db_path + ".tmp"
    temp_index_path = index_path + ".tmp"
    try:
        if len(texts_for_retrieval) != len(metadata_for_retrieval):
            raise ValueError(
                f"texts_for_retrieval ({len(texts_for_retrieval)}) and metadata_for_retrieval "
                f"({len(metadata_for_retrieval)}) must be the same length."
            )

        if os.path.exists(temp_db_path):
            os.remove(temp_db_path)
        conn = sqlite3.connect(temp_db_path)
        try:
            conn.execute("CREATE TABLE passages (id INTEGER PRIMARY KEY, text TEXT NOT NULL, metadata TEXT NOT NULL)")
            conn.executemany(
                "INSERT INTO passages (id, text, metadata) VALUES (?, ?, ?)",
                (
                    (doc_id, text, json.dumps(meta, ensure_ascii=False))
                    for doc_id, (text, meta) in enumerate(zip(texts_for_retrieval, metadata_for_retrieval))
                ),
            )
            conn.execute("CREATE TABLE index_info (key TEXT PRIMARY KEY, value TEXT NOT NULL)")
            conn.execute("INSERT INTO index_info VALUES ('embedding_model', ?)", (config.EMBEDDING_MODEL_NAME,))
            conn.commit()
        finally:
            conn.close()

        if os.path.exists(temp_index_path):
            os.remove(temp_index_path)
        faiss.write_index(index, temp_index_path)

        # Both temp artifacts are complete -- publish them together. Each
        # os.replace is individually atomic; doing the db swap first (as
        # before) means a failure on the index swap still leaves a passages.db
        # that is at worst *ahead* of a stale-but-internally-consistent index,
        # never a torn write of either file.
        os.replace(temp_db_path, db_path)
        logger.info(f"Texts and metadata saved to {db_path}")
        os.replace(temp_index_path, index_path)
        logger.info(f"Saved FAISS index to {index_path}")

        bm25_cache_path = os.path.join(index_dir, f"{index_name}.bm25.json.gz")
        retriever.warm_bm25_cache(texts_for_retrieval, bm25_cache_path)
        if texts_for_retrieval:
            logger.info(f"BM25 sparse index cache refreshed at {bm25_cache_path}")
    except Exception as e:
        logger.error(f"Error saving FAISS index or associated data: {e}", exc_info=True)
    finally:
        for tmp_path in (temp_db_path, temp_index_path):
            if os.path.exists(tmp_path):
                try:
                    os.remove(tmp_path)
                except OSError:
                    pass


def load_faiss_binary_index(index_dir, embedding_model_for_dim_check=None, index_name=config.DEFAULT_INDEX_NAME):
    # Loads just the FAISS binary index from disk, without touching passage text/metadata.
    index_path = os.path.join(index_dir, f"{index_name}.index")
    if not os.path.exists(index_path):
        logger.warning(f"Index file '{index_path}' not found.")
        return None
    try:
        logger.info(f"Loading FAISS index from {index_path}")
        index = faiss.read_index(index_path)
        if embedding_model_for_dim_check:
            expected_dim = embedding_model_for_dim_check.get_sentence_embedding_dimension()
            if index.d != expected_dim:
                logger.error(
                    f"Loaded index dimension ({index.d}) does not match embedding model dimension ({expected_dim})."
                )
                return None
        return index
    except Exception as e:
        logger.error(f"Error loading FAISS index: {e}", exc_info=True)
        return None


def load_faiss_index(index_dir, embedding_model_for_dim_check=None, index_name=config.DEFAULT_INDEX_NAME):
    # Loads the FAISS index, corresponding texts, and metadata from disk.
    index = load_faiss_binary_index(index_dir, embedding_model_for_dim_check, index_name)
    if index is None:
        return None, None, None

    db_path = os.path.join(index_dir, f"{index_name}.passages.db")
    if not os.path.exists(db_path):
        logger.warning(f"Passages database '{db_path}' not found.")
        return None, None, None
    require_current_model(db_path)
    try:
        conn = sqlite3.connect(db_path)
        try:
            rows = conn.execute("SELECT text, metadata FROM passages ORDER BY id").fetchall()
        finally:
            conn.close()
        texts_for_retrieval = [row[0] for row in rows]
        metadata_for_retrieval = [json.loads(row[1]) for row in rows]
        logger.info(f"FAISS index and {len(texts_for_retrieval)} text blocks with metadata loaded successfully.")
        return index, texts_for_retrieval, metadata_for_retrieval
    except Exception as e:
        logger.error(f"Error loading passages database: {e}", exc_info=True)
        return None, None, None
