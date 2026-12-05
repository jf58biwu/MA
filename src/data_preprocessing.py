"""
Corpus preprocessing, in two parts:
1. Bag-of-words cleaning: lowercase, strip non-letters, lemmatise with spaCy,
   remove stopwords, short and rare tokens; exports the global vocabulary and
   word counts. (Used for collocation analysis, which was later discarded. Term frequencies are derived from this step.)
2. Segmentation: clean the document texts and split them into passages of a
   maximum length, saved as JSON.

Run as a script to execute both parts on the corpus defined in config.
"""
from collections import Counter
from typing import List, Optional, Set, Tuple
import re, json
import pandas as pd
import pickle
import spacy
##!python -m spacy download en_core_web_sm
from config import METADATA_PATH, TEXTS_PATH, FILTERED_CORPUS_PATH, BOW_CORPUS_PATH, VOCABULARY_PATH, GLOBAL_COUNTS_PATH, PARAGRAPHS_PATH
from utils import log


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

# Custom stopword list for 18th century medical prose.
# Extend this list as you inspect your corpus vocabulary.
CUSTOM_STOPWORDS: Set[str] = {
    # Discourse markers common in historical prose
    "viz", "ibid", "idem", "ib", "op", "cit",
    "thereof", "therein", "thereto", "hereby", "herein",
    "aforesaid", "hitherto", "heretofore", "whereof",
    # Attribution and hedging verbs 
    "observe", "note", "find", "remark", "say", "state",
    "mention", "describe", "report", "appear", "seem",
}

# Minimum number of times a token must appear across the FULL corpus
GLOBAL_MIN_FREQ: int = 2

# Minimum token length — single characters are rarely meaningful
MIN_TOKEN_LENGTH: int = 3


# ---------------------------------------------------------------------------
# Loading the spaCy model
# ---------------------------------------------------------------------------

def load_model(model_name: str = "en_core_web_sm") -> spacy.Language:
    """
    Load a spaCy model without the parser and NER components (only the tagger
    and lemmatizer are used) and mark the words in CUSTOM_STOPWORDS as
    stopwords.
    """
    nlp = spacy.load(model_name, disable=["parser", "ner"])

    # Add custom stopwords to spaCy's built-in set
    for word in CUSTOM_STOPWORDS:
        nlp.vocab[word].is_stop = True

    return nlp

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def load_corpus_with_meta() -> pd.DataFrame:
    """
    Read the texts CSV (TEXTS_PATH) and the metadata CSV (METADATA_PATH) and
    merge them on 'filename', keeping only the metadata column 'imprint_date'.
    """
    text_df = pd.read_csv(TEXTS_PATH)
    metadata_df = pd.read_csv(METADATA_PATH)
    merged = pd.merge(text_df, metadata_df[["filename","imprint_date"]], on="filename")
    
    return merged


# ---------------------------------------------------------------------------
# Single-document cleaning
# ---------------------------------------------------------------------------

def clean_document(
    text: str,
    nlp: spacy.Language,
) -> List[str]:
    """
    Clean a single text string and return a list of lemmatized tokens.

    Steps applied:
        1. Lowercase
        2. Remove non-alphabetic characters (digits, punctuation, symbols)
        3. Tokenize and lemmatize via spaCy
        4. Remove stopwords (standard + custom)
        5. Remove short tokens

    Low-frequency removal is not applied here, since it requires corpus-wide
    frequency counts; clean_corpus() applies it after all documents have been
    processed.

    Args:
        text:   Raw input string.
        nlp:    Loaded spaCy language model.

    Returns:
        List of cleaned, lemmatized tokens for this document.
    """
    # Step 1: Lowercase
    text = text.lower()

    # Step 2: Remove non-alphabetic characters.
    # Replaces anything that is not a letter or whitespace with a space.
    # This handles punctuation, digits, symbols, and mixed tokens like "18th".
    text = re.sub(r"[^a-z\s]", " ", text)

    # Collapse multiple whitespace characters into one
    text = re.sub(r"\s+", " ", text).strip()

    # Step 3: Tokenize and lemmatize via spaCy.
    # spaCy uses POS tags to guide lemmatization, which is more accurate
    # than lemmatizing without POS context (e.g. NLTK's WordNetLemmatizer).
    doc = nlp(text)

    tokens = []
    for token in doc:
        # Step 4a: Skip stopwords (spaCy built-in + custom list)
        if token.is_stop:
            continue

        lemma = token.lemma_

        # Step 4b: Skip tokens that are still non-alphabetic after lemmatization
        # (spaCy occasionally produces punctuation-like lemmas)
        if not lemma.isalpha():
            continue

        # Step 5: Skip short tokens
        if len(lemma) < MIN_TOKEN_LENGTH:
            continue

        tokens.append(lemma)

    return tokens

# ---------------------------------------------------------------------------
# Corpus-level cleaning
# ---------------------------------------------------------------------------

def build_global_vocabulary(
    tokenized_corpus: List[List[str]],
    min_freq: int = GLOBAL_MIN_FREQ,
) -> Tuple[List[str], Counter]:
    """
    Count all tokens across the corpus, print vocabulary statistics (size
    before and after filtering, number of hapaxes and of tokens below
    min_freq) and keep the tokens that occur at least min_freq times.

    Args:
        tokenized_corpus:   List of token lists, one per document.
        min_freq:           Minimum corpus-wide frequency for inclusion.

    Returns:
        (vocabulary, global_counts): the list of tokens meeting the frequency
        threshold, and a Counter with the frequency of every token.
    """
    # Count every token across the full corpus
    global_counts: Counter = Counter(
        token
        for doc_tokens in tokenized_corpus
        for token in doc_tokens
    )

    # Inspect the most and least frequent terms to calibrate your thresholds
    print(f"Vocabulary size before frequency filtering: {len(global_counts)}")
    print(f"Tokens appearing only once (hapaxes): "
          f"{sum(1 for c in global_counts.values() if c == 1)}")
    print(f"Tokens appearing < {min_freq} times: "
          f"{sum(1 for c in global_counts.values() if c < min_freq)}")

    vocabulary = {token for token, count in global_counts.items()
                  if count >= min_freq}

    print(f"Vocabulary size after frequency filtering: {len(vocabulary)}")
    return list(vocabulary), global_counts


def clean_corpus(
    df: pd.DataFrame,
    nlp: spacy.Language,
    min_freq: int = GLOBAL_MIN_FREQ,
) -> Tuple[List[List[str]], List[str], Counter]:
    """
    Clean the documents in df['cleaned_text'] with clean_document, build the
    global vocabulary (build_global_vocabulary) and remove all tokens outside
    it from each document.

    Writes three files: the filtered corpus (pickle, FILTERED_CORPUS_PATH),
    the vocabulary (pickle, VOCABULARY_PATH) and the global word counts
    (CSV, GLOBAL_COUNTS_PATH). Errors while pickling are printed, not raised.

    Args:
        df:         DataFrame with a 'cleaned_text' column, one row per document.
        nlp:        Loaded spaCy language model.
        min_freq:   Global minimum frequency threshold for the vocabulary.

    Returns:
        (filtered_docs, vocabulary, global_counts): one token list per
        document, the vocabulary list and the Counter of all token frequencies.
    """
    documents = list(df["cleaned_text"])
    print(f"Cleaning {len(documents)} documents...")

    # Step 1: Clean each document individually
    # We keep track of time bins alongside token lists
    #time_bins = []
    tokenized_docs = []

    # for i, (text, time_bin) in enumerate(documents):
    #     tokens = clean_document(text, nlp)
    #     tokenized_docs.append(tokens)
    #     time_bins.append(time_bin)

    #     if (i + 1) % 100 == 0:
    #         print(f"  Processed {i + 1}/{len(documents)} documents")

    for i, text in enumerate(documents):
        tokens = clean_document(text, nlp)
        tokenized_docs.append(tokens)
        #time_bins.append(time_bin)

        if (i + 1) % 100 == 0:
            print(f"  Processed {i + 1}/{len(documents)} documents")

    # Step 2: Build global vocabulary with frequency threshold
    # This requires all documents to be tokenized first
    
    vocabulary, global_counts = build_global_vocabulary(tokenized_docs, min_freq)

    # Step 3: Filter each document's tokens to the global vocabulary
    filtered_docs = [
        [token for token in doc_tokens if token in vocabulary]
        for doc_tokens in tokenized_docs
    ]
    try:
        with open(FILTERED_CORPUS_PATH, "wb") as f:
            pickle.dump(filtered_docs, f)
    except Exception as e:
        print(e)

    try:
        # Save vocabulary
        with open(VOCABULARY_PATH, "wb") as f:
            pickle.dump(vocabulary, f)
        log.info(f"Saved vocabulary to {VOCABULARY_PATH}")
    except Exception as e:
        print(e)
    

    pd.DataFrame(global_counts.most_common(), columns=['item', 'count']).to_csv(GLOBAL_COUNTS_PATH, index=False) 
    log.info(f"Exported global word counts to {GLOBAL_COUNTS_PATH}")

    return filtered_docs, vocabulary, global_counts



# Corpus statification
def map_to_bin(year_str: str) -> int:
    """
    Map an imprint date string to the start year of its 20-year bin.
    A 9-character string (a year range such as '1780-1790') uses the midpoint
    of the two years, any other string its first four characters as the year.
    The year 1800 maps to 1780; otherwise year - year % 20.
    """
    if len(year_str) == 9:
        year = (int(year_str[:4])+int(year_str[5:]))/2
    else:
        year = int(year_str[:4])
    if year == 1800:
        return 1780
    else:
        return int(year-year%20)
    
# Bin corpus
# def bin_corpus(filtered_docs, df):
    
#     df["time_bin"] = df["imprint_date"].apply(lambda x: map_to_bin(x))
#     # Step 4: Organise by time bin
#     binned_corpus: Dict[str, List[List[str]]] = {}
#     for tokens, time_bin in zip(filtered_docs, list(df["time_bin"])):
#         if time_bin not in binned_corpus:
#             binned_corpus[time_bin] = []
#         binned_corpus[time_bin].append(tokens)

#     # Report bin sizes for inspection
#     print("\nDocuments per time bin:")
#     for bin_label, bin_docs in sorted(binned_corpus.items()):
#         total_tokens = sum(len(doc) for doc in bin_docs)
#         print(f"  {bin_label}: {len(bin_docs)} documents, "
#                 f"{total_tokens} tokens")
#     sorted_corpus = dict(sorted(binned_corpus.items()))

#     with open(BOW_CORPUS_PATH, "wb") as f:
#         pickle.dump(sorted_corpus, f)

#     return sorted_corpus
        

def clean_text(text: str) -> str:
    """
    Basic text cleaning: remove paratext (the patterns [/.../], |P_..., [^...^]
    and [}...}]), strip trailing whitespace from each line, join hyphenated
    line breaks, replace single line breaks in running text with a space (not
    after a period and not at blank lines) and collapse repeated spaces.
    """
    # 1. Remove paratext
    text = re.sub(r'\[\/.*?\/\]', '', text)
    text = re.sub(r'\|P_[ivxlcdmIVXLCDM\d]*\n?', '', text)
    text = re.sub(r'\[\^.*?\^\]', '', text)
    # text = re.sub(r'\[}(.*?)}]', r'\1', text)
    # text = re.sub(r'\[}', '', text)               # lone opening
    # text = re.sub(r'}]', '', text)  

    # remove paratext in brackets
    text = re.sub(r'\[}[\s\S]*?}]', '', text)

    # 2. Strip trailing whitespace from each line
    text = '\n'.join(line.rstrip() for line in text.split('\n'))

    # 3. Fix hyphenated line breaks
    text = re.sub(r'-\s*\n', '', text)

    # 4. Remove line breaks in running text, but not after a period
    text = re.sub(r'(?<!\.)(?<!\n)\n(?!\n)', ' ', text)

    # 5. Clean up extra spaces
    text = re.sub(r' +', ' ', text)
    text = re.sub(r'\n ', '\n', text)
    text = text.strip()

    return text

def remove_leading_enumeration(text: str) -> str:
    """
    Remove enumeration markers at the beginning of the text and of each line:
    lettered items (a., B., CC.), roman numerals, numbers followed by a
    period, comma, colon or space, and leading punctuation followed by
    whitespace. Texts that start with 'P.S.' or 'N.B.' are returned unchanged.
    """

    # Preserve meaningful abbreviations at start
    if re.match(r'^P\.?\s?S\.', text):
        return text
    if re.match(r'^N\.?\s?B\.', text):
        return text

    patterns = [
        r'^(?:[a-z]\.)+',                              # lowercase with periods: b.b.b., a.
        r'^(?:[A-Z]\.){2,}',                           # 2+ uppercase with periods: N.B., C.C.
        r'^(?:[A-Z]\.)+',                              # single uppercase with period: E., F.
        #r'^[A-Z]{3,}\.?(?=\s|$)',                      # 3+ uppercase: EEE, CCCCC
        r'^([A-Z])\1+[,.](?=\s|$)',   # same uppercase letter repeated: CC, EEE. etc.
        #r'^[A-Z]{2,},',                                # 2+ uppercase with comma: CC,
        #r'^[A-Z]{2,}\.',                                 # 2+ uppercase with period: CC.,
        r'^[A-Z],',                                    # single uppercase with comma: A, B,
        r'^M{0,4}(?:CM|CD|D?C{0,3})(?:XC|XL|L?X{0,3})(?:IX|IV|V?I{2,3})\.?(?=\s|$)',
        r'^(?:II|IV|VI|IX|XI|XL|XC)\.?(?=\s|$)',
        r'^I\.',
        r'^\d+[.,:\s]',   # number followed by period, comma, or space
        r'^[.,:\"\']\s+',   # leading period, comma, or quote followed by whitespace
    ]

    for pattern in patterns:
        text = re.sub(pattern, '', text, flags=re.MULTILINE)
        text = text.lstrip()

    return text


def count_tokens(text: str) -> int:
    """Number of tokens in the text, counted as the parts left after splitting at single spaces."""
    return len(text.split(" "))

def split_to_max_length(p: str, max_tokens: int) -> Optional[List[str]]:
    """
    Recursively split the paragraph p with split_paragraph until every part
    has at most max_tokens - 2 tokens (count_tokens) or cannot be split any
    further. Returns the list of parts; if an exception occurs, the error is
    printed and None is returned.
    """
    try:
        # If below max length: leave as it is
        if count_tokens(p) <= max_tokens - 2:
            return [p]

        # If above max length:
        #print(f"Splitting paragraph of num_tokens {count_tokens(p)}")
        parts = split_paragraph(p)
        if len(parts) == 1:  # couldn't split, just truncate
            return [p]
        
        # Recursively split each part if still too long
        result = []
        for part in parts:
            result.extend(split_to_max_length(part, max_tokens))
        return result
    except Exception as e:
        print("Something went wrong during splitting:", e)

def split_into_paragraphs(
    doc: str,
    split_at: str = '\n',
    min_length: int = 50,
    max_tokens: int = 250,
) -> Tuple[List[str], List[str]]:
    """
    Split a document at `split_at`, strip the parts and discard those shorter
    than min_length characters, then split each remaining paragraph down to
    max_tokens with split_to_max_length.

    Returns (paragraphs, results): the paragraphs after the length filter and
    the paragraphs after the additional splitting.
    """
    paragraphs = doc.split(split_at)
    shortp_count = 0
    for i, p in enumerate(paragraphs):
        if len(p.strip()) < min_length:
            shortp_count +=1
    # Strip whitespace and filter out very short paragraphs
    paragraphs = [p.strip() for p in paragraphs if len(p.strip()) >= min_length]
    #print(f"Split into {len(paragraphs)} paragraphs")

    results = []
    for p in paragraphs:
        results.extend(split_to_max_length(p, max_tokens))
    #print(f"Further split into {len(results)} paragraphs")
    #print("Number of short paragraphs:", shortp_count)
    return paragraphs, results


def split_paragraph(paragraph: str) -> List[str]:
    """
    Split a paragraph into two parts at the first newline at or after its
    midpoint (newline dropped); if there is none, at the first period at or
    after the midpoint (period kept in the first part). Parts are stripped and
    empty parts dropped. If neither a newline nor a period is found, the
    paragraph is returned as a one-element list.
    """
    mid = len(paragraph) // 2

    # First try to split at newline closest to midpoint
    split_point = paragraph.find('\n', mid)
    delimiter_len = 1  # newline is 1 character

    # Fall back to period if no newline found
    if split_point == -1:
        split_point = paragraph.find('.', mid)

        if split_point == -1:  # no period either
            return [paragraph]

        first  = paragraph[:split_point + 1].strip()  # include period
        second = paragraph[split_point + 1:].strip()
    else:
        first  = paragraph[:split_point].strip()  # exclude newline
        second = paragraph[split_point + 1:].strip()

    return [p for p in [first, second] if p]

def segment_corpus(texts_df: pd.DataFrame, max_tokens: int = 250) -> List[dict]:
    """
    Segment every document in texts_df into passages: clean the text
    (clean_text), split it into paragraphs of at most max_tokens
    (split_into_paragraphs) and remove leading enumeration
    (remove_leading_enumeration).

    Reads the columns 'cleaned_text' and 'imprint_date'; the DataFrame index
    is used as doc_id. Returns one dict per passage with the keys p_id,
    text, doc_id, date, num_tokens and length (num_tokens and length refer to
    the passage before leading enumeration is removed), and writes the list
    to PARAGRAPHS_PATH as JSON.
    """
    
    data = []
    paragraph_count = 0

    for doc_id, text, date in zip(texts_df.index, texts_df["cleaned_text"], texts_df["imprint_date"]):
        # split into paragraphs
        cleaned_text = clean_text(text)
        _, results = split_into_paragraphs(cleaned_text, max_tokens=max_tokens)
        for p in results:
            paragraph = {
                    "p_id" : paragraph_count,
                    "text": remove_leading_enumeration(p),
                    "doc_id": doc_id,
                    "date": date,
                    "num_tokens": count_tokens(p),
                    "length": len(p),
            }
            paragraph_count += 1
            data.append(paragraph)
    print(f"Segmented corpus into {paragraph_count} paragraphs")
    with open(PARAGRAPHS_PATH, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    return data



def main() -> None:
    """
    Run the preprocessing: load the corpus with its metadata, clean it
    (saving the filtered corpus, vocabulary and global counts) and segment it
    into passages of at most 200 tokens (saving them as JSON). The binning
    step is commented out.
    """
    log.info("=" * 70)
    log.info("  DATA PREPROCESSING")
    log.info("=" * 70)
    nlp = load_model("en_core_web_sm")
    df = load_corpus_with_meta()
    filtered_docs, vocabulary, global_counts = clean_corpus(df, nlp=nlp)
    #binned_corpus = bin_corpus(filtered_docs, df)
    passages = segment_corpus(df, max_tokens=200)

if __name__ == "__main__":
    main()