"""Read a PyTerrier `sparse_index.flash` artifact (flash-retr) as benchmark embeddings.

The artifact stores an impact index (token -> documents). The benchmark embeddings are document-major, so the
postings are transposed tile by tile. Token ids of the artifact's vocabulary are used as embedding tokens, for
documents and queries alike.
"""

import re
from collections import Counter
from pathlib import Path
from typing import Callable, Collection, Iterator, Mapping, Optional

import numpy as np

from ._artifact_embeddings import write_csr_embeddings


def iter_doc_vectors(
    artifact_path: Path, docnos: Optional[Collection[str]] = None, query_tokens: Optional[Collection[int]] = None
) -> Iterator[tuple[list[str], np.ndarray, np.ndarray, np.ndarray]]:
    """Yield (docnos, indptr, token ids, impacts) per tile of the index, documents in their original order.

    Documents without postings are included with an empty vector. With `docnos`, only these documents are yielded;
    with `query_tokens`, only documents that contain at least one of these token ids.
    """
    from flash_retr import tiled
    from npids import Lookup

    artifact_path = Path(artifact_path)
    meta, arrays = tiled.load_tiled(artifact_path)
    if tiled.read_deleted(artifact_path, meta) is not None:
        raise ValueError("Artifacts with soft-deleted documents are not supported.")

    tile_size, num_docs = meta["tile_size"], meta["num_docs"]
    docno_lookup = Lookup(str(artifact_path / "docnos.npids"))
    perm = np.asarray(arrays["tile_perm"])
    wanted = None if docnos is None else set(docnos)
    query_tokens_array = None if query_tokens is None else np.asarray(sorted(query_tokens), dtype=np.int64)

    for tile in range(meta["num_tiles"]):
        first = tile * tile_size
        tile_docs = min(tile_size, num_docs - first)
        start, end, pair_start, pair_end, run_offsets, run_words, dense = tiled.tile_runs(meta, arrays, tile)
        run, internal, impact = tiled.decode_runs(arrays["post"][start:end], run_offsets, run_words, tile_size, dense)
        tokens = np.asarray(arrays["pair_tok"][pair_start:pair_end])[run]
        original = perm[first + internal].astype(np.int64)

        order = np.argsort(original, kind="stable")
        original, tokens, impact = original[order], tokens[order], impact[order].view(np.float16).astype(np.float32)
        indptr = np.concatenate([[0], np.cumsum(np.bincount(original, minlength=tile_docs))])
        names = docno_lookup.fwd.lookup(np.arange(first, first + tile_docs)).tolist()

        keep = None
        if wanted is not None:
            keep = np.fromiter((name in wanted for name in names), bool, tile_docs)
        if query_tokens is not None:
            matching = np.zeros(tile_docs, dtype=bool)
            matching[original[np.isin(tokens, query_tokens_array)]] = True
            keep = matching if keep is None else keep & matching
        if keep is not None:
            keep_postings = np.repeat(keep, np.diff(indptr))
            names = [name for name, k in zip(names, keep) if k]
            tokens, impact = tokens[keep_postings], impact[keep_postings]
            indptr = np.concatenate([[0], np.cumsum(np.diff(indptr)[keep])])
        yield names, indptr, tokens.astype(np.int32), impact


def export_doc_embeddings(
    artifact_path: Path,
    output_dir: Path,
    dataset_id: str,
    model_name: str,
    docnos: Optional[Collection[str]] = None,
    query_tokens: Optional[Collection[int]] = None,
) -> Path:
    """Write the (optionally restricted, see `iter_doc_vectors`) documents of the artifact as `<output_dir>/doc/`."""
    ids, indptrs, tokens, impacts, offset = [], [np.zeros(1, dtype=np.int64)], [], [], 0
    for names, indptr, tile_tokens, tile_impacts in iter_doc_vectors(artifact_path, docnos, query_tokens):
        ids.extend(names)
        indptrs.append(indptr[1:] + offset)
        offset += len(tile_tokens)
        tokens.append(tile_tokens)
        impacts.append(tile_impacts)
    empty = np.zeros(0)
    return write_csr_embeddings(
        output_dir,
        "doc",
        ids,
        np.concatenate(impacts) if impacts else empty,
        np.concatenate(tokens) if tokens else empty.astype(np.int32),
        np.concatenate(indptrs),
        dataset_id,
        model_name,
    )


def bm25_query_tokenizer(artifact_path: Path) -> Callable[[str], Mapping[str, float]]:
    """Tokenizer for the queries of a BM25 artifact: {token id: query term frequency}.

    The artifact does not store its analyzer. For `macavaney/msmarco-passage.bm25.flash` it was determined empirically
    to be lowercasing, alphanumeric tokens, Snowball (english) stemming and no stopword removal
    (nDCG@10 0.507 on TREC DL 2019). Terms that are not in the vocabulary are dropped.
    """
    from flash_retr.vocab import open_vocab
    from nltk.stem import SnowballStemmer

    vocab = open_vocab(Path(artifact_path))
    stem = SnowballStemmer("english").stem

    def tokenize(text: str) -> Mapping[str, float]:
        terms = [stem(term) for term in re.findall(r"[a-z0-9]+", text.lower())]
        ids = vocab.ids(terms) if terms else []
        return {str(token): float(count) for token, count in Counter(int(i) for i in ids if i >= 0).items()}

    return tokenize
