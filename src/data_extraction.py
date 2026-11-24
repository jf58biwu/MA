# ─────────────────────────────────────────────────────────────────────────────
# IMPORTS
# ─────────────────────────────────────────────────────────────────────────────

import xml.etree.ElementTree as ET
import csv
import os
import glob
import re
import pandas as pd
import logging
import warnings
import sys

METADATA_PATH = "data/processed/metadata_LMEMT_extracted.csv"
TEXTS_PATH = "data/processed/cleaned_texts.csv"
DATA_DIR = '/Users/julia/ma/code/data/raw/data/LMEMT-CD-CONTENTS/Digital_edition'

warnings.filterwarnings("ignore")
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
log = logging.getLogger(__name__)

log.info("Setup OK")

def extract_date_from_filename(filename):
    pattern = r'^\d{4}(?:-\d{4})?'
    return re.match(pattern, filename).group()   

def extract_metadata(xml_filepath, data_dir):
    tree = ET.parse(xml_filepath)
    root = tree.getroot()

    # Define namespace
    ns = {
        'tei': 'http://www.tei-c.org/ns/1.0'
    }

    filename = os.path.basename(xml_filepath)
    rel_path = os.path.relpath(xml_filepath, data_dir)
    # Get all folder parts, excluding the filename
    folders = os.path.dirname(rel_path).split(os.sep)
    category = '_'.join(folders)

    # --- Title Statement ---
    title_statement = root.findtext('.//tei:titleStmt/tei:title', namespaces=ns, default='')

    # --- Publication Statement ---
    pub_stmt = root.find('.//tei:publicationStmt', namespaces=ns)

    # --- Source Description ---
    monogr = root.find('.//tei:sourceDesc/tei:biblStruct/tei:monogr', namespaces=ns)
    if monogr is not None:
        title = monogr.findtext('.//tei:title', namespaces=ns, default='')
    else:
        title = ''
    #author = monogr.findtext('.//tei:author', namespaces=ns, default='')
    title_text = root.findtext('.//tei:sourceDesc//tei:analytic//tei:title', namespaces=ns, default='')

    author_elems = root.findall('.//tei:sourceDesc//tei:author//tei:persName', namespaces=ns)
    author = '; '.join([a.text for a in author_elems if a.text])

    edition_elem = monogr.find('tei:edition', namespaces=ns)
    edition = edition_elem.get('n', '') if edition_elem is not None else ''
    
    imprint = monogr.find('tei:imprint', namespaces=ns)
    if imprint is not None:
        imprint_place = imprint.findtext('.//tei:placeName', namespaces=ns, default='')
        imprint_publisher = imprint.findtext('.//tei:persName', namespaces=ns, default='')
        imprint_date = imprint.findtext('tei:date', namespaces=ns, default='')
        if imprint_date == '':
            imprint_date = extract_date_from_filename(filename)
    
    note = root.find('.//tei:sourceDesc/tei:biblStruct/tei:note', namespaces=ns)
    if note is not None:
        library = note.findtext('tei:orgName', namespaces=ns, default='')
    else: library = ''

    # Fix: get 'n' attribute from catRef element
    cat_elem = root.find('.//tei:profileDesc/tei:textClass/tei:catRef', namespaces=ns)
    cat = cat_elem.get('n', '') if cat_elem is not None else ''

    

    # --- Write to CSV ---
    row = {
        'filename': filename,
        'file_path': xml_filepath,
        'title_statement': title_statement,
        'title_monogr': title,
        'title_text': title_text,
        'author': author,
        'edition': edition,
        'imprint_place': imprint_place,
        'imprint_publisher': imprint_publisher,
        'imprint_date': imprint_date,
        'library': library,
        'category': cat,
        'genre': category,
    }

    return row


def write_to_file():

    fieldnames = ['filename', 'file_path', 'title_statement', 'title_monogr', 'title_text','author', 'edition', 'imprint_place', 'imprint_publisher',
                'imprint_date', 'library', 'category', 'genre']


   
    
    #xml_files = glob.glob(os.path.join(data_dir, '*.xml'))

    xml_files = glob.glob(DATA_DIR + '/**/*.xml', recursive=True)

    #print(xml_files)
    error_count = 0

    with open(METADATA_PATH, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for xml_filepath in xml_files:
            try:
                row = extract_metadata(xml_filepath, DATA_DIR)
                writer.writerow(row)
            except Exception as e:
                print(f"Error processing {xml_filepath}: {e}")
                error_count += 1
    print(f"{error_count} errors")
    log.info(f"Metadata written to {METADATA_PATH}")



def clean(text):
    if type(text) != str:
        return text
    text = re.sub(r'\n+', ' ', text)
    text = re.sub(r' +', ' ', text)
    return text.strip()

def get_title(title_str):
    title = title_str[title_str.find('LMEMT Corpus -') + len('LMEMT Corpus -') :]
    return clean(title)

def get_short_title(title):
    short_title = title[title.find(': ') + len(': ') :]
    return clean(short_title)

def get_decade(year_str: str):
    try:
        if len(year_str) == 9:
            year = (int(year_str[:4])+int(year_str[5:]))/2
        else:
            year = int(year_str[:4])
        if year == 1800:
            decade = year - 10
        else:
            decade = year - year%10
        return int(decade)
    except Exception as e:
        print(e, year_str)

def clean_category(text):
    if text == "Recipe Collections":
        text = "Recipe collections"
    elif text == "Public welfare and institutionals":
        text = "Public welfare and institutional"
    return text.strip()

def clean_metadata():
    df_meta = pd.read_csv(METADATA_PATH)
    df_meta["title_text"] = df_meta["title_text"].apply(lambda x: clean(x))
    df_meta["title_monogr"] = df_meta["title_monogr"].apply(lambda x: clean(x))
    df_meta["title_statement"] = df_meta["title_statement"].apply(lambda x: clean(x))
    df_meta["monography"] = df_meta.apply(
        lambda row: row["title_monogr"] 
        if pd.notna(row["title_monogr"]) and pd.notna(row["title_text"]) 
        else "",
        axis=1
    )
    df_meta["title"] = df_meta["title_statement"].apply(lambda x: get_title(x))
    df_meta["short_title"] = df_meta["title"].apply(lambda x: get_short_title(x))
    df_meta["author"] = df_meta["author"].apply(lambda x: clean(x))
    df_meta["category"] = df_meta["category"].apply(lambda x: clean(x)).apply(lambda x: clean_category(x))
    #df_meta["time_bin"] = df_meta["imprint_date"].apply(lambda x: get_decade(x))
    df_meta.to_csv(METADATA_PATH, index=False)
    log.info(f"Metadata cleaned and written to {METADATA_PATH}")
    return df_meta


def write_text(filepath, text, encoding='utf-8'):
    with open(filepath, 'w', encoding=encoding) as f:
        f.write(text)

def read_text(filepath, encoding='utf-8'):
    with open(filepath, 'r', encoding=encoding) as f:
        return f.read()


def clean_text_basic(text):
    # 1. Remove paratext
    text = re.sub(r'\[\/.*?\/\]', '', text)
    text = re.sub(r'\|P_[ivxlcdmIVXLCDM\d]*\n?', '', text)
    text = re.sub(r'\[\^.*?\^\]', '', text)
    text = re.sub(r'\[}[\s\S]*?}]', '', text)
    text = re.sub(r'\[.*?\]', '', text) # square brackets

    # 2. Strip trailing whitespace from each line
    text = '\n'.join(line.rstrip() for line in text.split('\n'))

    # 3. Fix hyphenated line breaks
    text = re.sub(r'-\s*\n', '', text)

    # 4. Remove line breaks in running text, but not after a period
    text = re.sub(r'(?<!\.)(?<!\n)\n(?!\n)', ' ', text)

    # 5. Some spelling normalization
    text = re.sub(r'æ', 'ae', text)
    text = re.sub(r'œ', 'oe', text)

    # 6. Remove numerals
    text = re.sub(r'[0-9]{5,}', '', text, flags=re.MULTILINE)
    text = re.sub(r'^§\.?\s*\d*\.?\s*', '', text, flags=re.MULTILINE)
    #text = re.sub(r'^\d+\.?\s*', '', text, flags=re.MULTILINE)

    # Remove special chars
    text = re.sub(r'[^a-zA-Z0-9\s.,;:!?\'"-]', ' ', text)

    # 7. Clean up extra spaces and new lines
    text = re.sub(r' +', ' ', text)
    text = re.sub(r'\n ', '\n', text)
    text = re.sub(r'\n{3,}', '\n\n', text)
    text = re.sub(r' ,', ',', text)
    text = text.strip()
    
    return text


def check_files():
    """Check if all xml files have a corresponding txt file"""

    metadata_df = pd.read_csv(METADATA_PATH)
    print(len(metadata_df))
    error_count = 0
    for filename, xml_file_path in list(zip(metadata_df["filename"], metadata_df["file_path"])):
        try:
            txt_file_path =  xml_file_path.replace(".xml", ".txt")
            txt_file_path =  txt_file_path.replace("Digital_edition", "Unannotated_version")
            text = read_text(txt_file_path)
            #print(txt_file_path)
        except Exception as e:
            print(f"Error processing {filename}: {e}")  
            error_count += 1
    print("Error count:", error_count)

def basic_corpus_cleaning():
    metadata_df = pd.read_csv(METADATA_PATH)
    with open(TEXTS_PATH, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=["filename", "cleaned_text"])
        writer.writeheader()
        for filename, xml_file_path in zip(metadata_df["filename"], metadata_df["file_path"]):
            try:
                txt_file_path =  xml_file_path.replace(".xml", ".txt")
                txt_file_path =  txt_file_path.replace("Digital_edition", "Unannotated_version")
                text = read_text(txt_file_path)
                cleaned = clean_text_basic(text)
                output = {
                    "filename": filename,
                    "cleaned_text": cleaned,
                }

                writer.writerow(output)
            except Exception as e:
                print(f"Error processing {filename}: {e}")
        log.info(f"Texts written to {TEXTS_PATH}")

def main():
    log.info("=" * 70)
    log.info("  DATA EXTRACTION")
    log.info("=" * 70)
    write_to_file()
    check_files()
    clean_metadata()
    basic_corpus_cleaning()

if __name__ == "__main__":
    main()