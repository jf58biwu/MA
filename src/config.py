from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Base
BASE_DATA_DIR = PROJECT_ROOT / "data"
#CACHE_DIR = Path('cache/')
OUT_DIR = PROJECT_ROOT / "out"
D3_VIS_DIR = PROJECT_ROOT / "d3-vis"

# Data directories
RAW_PATH = BASE_DATA_DIR / "raw/"
PROCESSED_PATH = BASE_DATA_DIR / "processed/"
FINAL_PATH = BASE_DATA_DIR / "final/"

# Input data
DATA_DIR = RAW_PATH / "data/LMEMT-CD-CONTENTS/Digital_edition"
KEYWORD_PATH = RAW_PATH / "keywords.txt"
KEYWORD_PATH_NEW = RAW_PATH / "keywords_extended.txt"

# Output directories
COLLOCATION_DIR = FINAL_PATH / "collocation/"
EMBEDDINGS_DIR = FINAL_PATH / "embeddings/"

# Output files
METADATA_PATH = PROCESSED_PATH / "metadata_LMEMT_extracted.csv"
TEXTS_PATH = PROCESSED_PATH / "cleaned_texts.csv"
FILTERED_CORPUS_PATH = PROCESSED_PATH / "filtered_corpus.pkl"
BOW_CORPUS_PATH = PROCESSED_PATH / "bow_corpus.pkl"
VOCABULARY_PATH = PROCESSED_PATH / "vocabulary.pkl"
GLOBAL_COUNTS_PATH = PROCESSED_PATH / "word_freq.csv"
PARAGRAPHS_PATH = PROCESSED_PATH / "paragraphs.json"

EMBEDDINGS_PATH = EMBEDDINGS_DIR / "embeddings.pkl"
OCCURRENCES_PATH = EMBEDDINGS_DIR / "occurrences.pkl"