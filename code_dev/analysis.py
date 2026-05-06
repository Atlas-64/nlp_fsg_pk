#!/usr/bin/env python3
"""
Greenwashing Detection — Enhanced Analysis Script

CHANGES MADE:
- [A] Tag-to-prose: implemented — converts tag-style text to declarative sentences
      before re-running ClimateBERT; tests Spearman + Mann-Whitney on C_clf_prose;
      results cached to df_with_clf_prose.pkl; Figure 7 compares claim rates vs original.
- [B] LLM classifier: implemented — claude-haiku-4-5-20251001 at temperature=0
      classifies text_for_clf into no_claim/vague_claim/certified_claim; results cached
      to llm_labels.pkl; reproducibility check on 100-product sample; Spearman +
      Mann-Whitney on C_llm_vague; Figure 8 shows vague claim rates by grade.
- [C] TF-IDF error analysis: implemented — LogisticRegression on C_clf pseudo-labels
      (balanced 94+94 sample), max_features=500, 5-fold CV; top-20 positive and
      negative feature weights printed. Labelled ERROR ANALYSIS ONLY.

REMOVED:
- quadrant_clf, quadrant_kw (Section 7): computed but never used downstream (dead code).
- df_analysis.pkl/csv intermediate save (Section 5): strict subset of df_final.pkl/csv
  which is saved at the end of Section 7 with all columns including quadrant columns.

Prerequisites in SAVE_DIR:
    df_with_clf.pkl    — 3 582 filtered products (C_clf done)
    off_processed.pkl  — 7 500 total products

Set HF token before running:
    export HF_TOKEN=hf_xxxxx
    python analysis.py
"""

import os, re, json, warnings, itertools, time
import numpy  as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns
from collections import Counter
import torch
import anthropic
from transformers import pipeline as hf_pipeline
from scipy.stats import spearmanr, mannwhitneyu, kruskal
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score

warnings.filterwarnings('ignore')

# ─────────────────────────────────────────────────────────────────────────────
# CONSTANTS
# ─────────────────────────────────────────────────────────────────────────────
SAVE_DIR     = '/tmp/s4240529/greenwashing'
HF_URL       = 'hf://datasets/openfoodfacts/product-database/food.parquet'
VALID_GRADES = ['a', 'b', 'c', 'd', 'e']   # must stay a list — set breaks column indexing
GRADE_LABELS = ['A', 'B', 'C', 'D', 'E']
GRADE_COLORS = ['#1D9E75', '#5DCAA5', '#FAC775', '#D85A30', '#A32D2D']
GOOD_GRADES  = {'a', 'b'}
POOR_GRADES  = {'d', 'e'}
ALPHA        = 0.05
RANDOM_SEED  = 42
BATCH_SIZE   = 32
CLAIM_LABEL  = 'yes'

os.makedirs(SAVE_DIR, exist_ok=True)
DEVICE = 0 if torch.cuda.is_available() else -1
print(f'Device  : {"GPU" if DEVICE == 0 else "CPU"}')
print(f'Save dir: {SAVE_DIR}')
print()

# ─────────────────────────────────────────────────────────────────────────────
# LOAD EXISTING CHECKPOINT
# ─────────────────────────────────────────────────────────────────────────────
print('Loading checkpointed data...')
try:
    df_all = pd.read_pickle(f'{SAVE_DIR}/off_processed.pkl')
    print(f'df_all : {len(df_all):,} total products')
except FileNotFoundError:
    print('WARNING: off_processed.pkl not found.')
    df_all = None

df = pd.read_pickle(f'{SAVE_DIR}/df_with_clf.pkl')
print(f'df     : {len(df):,} products (text-filtered, C_clf done)')
print(f'C_clf  : {df["C_clf"].sum()} positives ({100*df["C_clf"].mean():.2f}%)\n')

for col in ['text_for_kw', 'text_for_clf', 'C_clf', 'clf_score', 'grade', 'code']:
    if col not in df.columns:
        raise ValueError(f'Missing column in df_with_clf.pkl: {col}')

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 1 — RE-FETCH ECO-SCORE NUMERIC + SUB-COMPONENTS VIA DUCKDB
# We do an INNER JOIN on our 3 582 product codes — only those rows are read.
# Result cached to eco_scores.pkl; delete that file to force a re-fetch.
# ─────────────────────────────────────────────────────────────────────────────
ECO_CACHE = f'{SAVE_DIR}/eco_scores.pkl'

if os.path.exists(ECO_CACHE):
    print('Eco-score data found in cache — loading.')
    eco_df = pd.read_pickle(ECO_CACHE)
else:
    print('=' * 60)
    print('1.  Fetching eco_score_score + eco_score_data via DuckDB')
    print('=' * 60)

    HF_TOKEN = os.environ.get('HF_TOKEN', '')
    if not HF_TOKEN:
        raise EnvironmentError(
            'HF_TOKEN not set.\n'
            'Run:  export HF_TOKEN=hf_xxxxx  then re-run.'
        )

    # DuckDB INNER JOIN triggers full-file scans that HuggingFace rate-limits
    # (HTTP 429) even with a secret.  Streaming is slower but reliable:
    # all 3 582 products came from the first ~200k rows of the dataset,
    # so we stop as soon as every code is found.
    from datasets import load_dataset
    from huggingface_hub import login

    if HF_TOKEN:
        login(token=HF_TOKEN, add_to_git_credential=False)
        print('HuggingFace authenticated via datasets library.')
    else:
        print('WARNING: no HF_TOKEN — anonymous requests may be rate-limited.')

    target_codes = set(df['code'].astype(str).tolist())
    print(f'Streaming to collect eco-score data for {len(target_codes):,} codes...')
    print('(Stops as soon as all codes are found — typically within ~200k rows.)\n')

    ds_stream = load_dataset(
        'openfoodfacts/product-database',
        split='food',
        streaming=True,
    )

    found   = {}
    scanned = 0

    for row in ds_stream:
        scanned += 1
        code = str(row.get('code', '') or '')

        if code in target_codes and code not in found:
            found[code] = {
                'code'              : code,
                'eco_score_numeric' : row.get('environmental_score_score'),
                'eco_score_data_raw': row.get('environmental_score_data'),
            }

        if scanned % 50_000 == 0:
            print(f'  {scanned:,} scanned | {len(found):,} / {len(target_codes):,} found')

        if len(found) >= len(target_codes):
            print(f'\nAll {len(found):,} codes found at {scanned:,} rows.')
            break

        if scanned >= 500_000:            # safety limit
            print(f'\nScan limit reached. Found {len(found):,} / {len(target_codes):,}.')
            break

    eco_df = pd.DataFrame(list(found.values()))
    eco_df['code'] = eco_df['code'].astype(str)
    eco_df.to_pickle(ECO_CACHE)
    print(f'Saved {len(eco_df):,} records → eco_scores.pkl\n')

df = df.merge(
    eco_df[['code', 'eco_score_numeric', 'eco_score_data_raw']].astype({'code': str}),
    on='code', how='left'
)
n_with_score = df['eco_score_numeric'].notna().sum()
print(f'Products with eco_score_numeric : {n_with_score:,} / {len(df):,}')

if n_with_score > 0:
    print(f'Score range : {df["eco_score_numeric"].min():.1f} – {df["eco_score_numeric"].max():.1f}')
    print(f'Score mean  : {df["eco_score_numeric"].mean():.2f}  (higher = better)')
    print('\nMean by grade (sanity check — A should be highest):')
    print(df.groupby('grade')['eco_score_numeric'].mean().sort_index().round(1).to_string())
print()

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 2 — PARSE ECO-SCORE SUB-COMPONENTS
# environmental_score_data contains adjustment bonuses/penalties for four
# dimensions. Positive values = better environmental performance.
#   adj_production_system  → organic / certified farming bonus (+15 for organic)
#   adj_packaging          → recyclable packaging bonus
#   adj_origins            → local sourcing bonus
#   adj_threatened_species → penalty for palm oil (0 if palm-oil-free)
# ─────────────────────────────────────────────────────────────────────────────
def parse_eco_data(val):
    """Return dict from whatever format eco_score_data arrives in."""
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return {}
    if isinstance(val, dict):
        return val
    if isinstance(val, str):
        try:
            return json.loads(val)
        except Exception:
            return {}
    try:
        return dict(val)
    except Exception:
        return {}


def extract_sub_scores(raw_val):
    d = parse_eco_data(raw_val)
    result = {
        'agribalyse_score'       : None,
        'adj_production_system'  : None,
        'adj_packaging'          : None,
        'adj_origins'            : None,
        'adj_threatened_species' : None,
    }
    if not d:
        return result

    agri = d.get('agribalyse', {})
    if isinstance(agri, dict):
        result['agribalyse_score'] = agri.get('score')

    adj = d.get('adjustments', {})
    if not isinstance(adj, dict):
        return result

    mapping = {
        'production_system'     : 'adj_production_system',
        'packaging'             : 'adj_packaging',
        'origins_of_ingredients': 'adj_origins',
        'threatened_species'    : 'adj_threatened_species',
    }
    for off_key, col in mapping.items():
        comp = adj.get(off_key, {})
        if isinstance(comp, dict):
            val = comp.get('value')
            if val is None:
                val = comp.get('score')
            result[col] = val

    return result


SUB_COLS = [
    'agribalyse_score', 'adj_production_system',
    'adj_packaging', 'adj_origins', 'adj_threatened_species',
]

sub_scores = df['eco_score_data_raw'].apply(extract_sub_scores)
sub_df     = pd.DataFrame(list(sub_scores))
df         = pd.concat([df.reset_index(drop=True), sub_df], axis=1)

print('Sub-component availability (non-null):')
for col in SUB_COLS:
    n = df[col].notna().sum()
    print(f'  {col:<30} {n:,} ({100*n/len(df):.1f}%)')
print()

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 3 — KEYWORD SIGNALS (certified / vague split)
# ─────────────────────────────────────────────────────────────────────────────
print('=' * 60)
print('3.  Keyword signals')
print('=' * 60)

CERTIFIED_KEYWORDS = [
    'organic', 'certified organic', 'bio',
    'fair trade', 'fairtrade', 'fair-trade',
    'rainforest alliance', 'rainforest-alliance',
    'utz', 'utz certified',
    'msc', 'asc', 'rspo',
    'roundtable on sustainable',
    'non gmo', 'non-gmo', 'no gmo', 'gmo free', 'gmo-free',
    'non gmo project',
    'sustainable palm oil',
    'biodynamic', 'permaculture',
    'pesticide-free', 'pesticide free', 'no pesticides',
    'regenerative',
]

VAGUE_KEYWORDS = [
    'sustainable', 'sustainability', 'eco-friendly', 'eco friendly',
    'environmentally friendly', 'green',
    'carbon', 'climate', 'emission', 'footprint', 'co2',
    'net zero', 'net-zero', 'carbon neutral', 'carbon-neutral',
    'low carbon', 'low-carbon',
    'recycled', 'recyclable', 'recycling',
    'biodegradable', 'compostable',
    'plastic-free', 'plastic free',
    'reduced packaging', 'less packaging',
    'palm oil free', 'palm-oil free', 'no palm oil',
    'renewable energy', 'solar', 'wind power',
    'water saving', 'water efficient',
]

ENVIRONMENTAL_KEYWORDS = CERTIFIED_KEYWORDS + VAGUE_KEYWORDS

# Individual certifications tested separately in Section 6
INDIVIDUAL_CERTS = {
    'organic'            : ['organic', 'certified organic'],
    'non_gmo'            : ['non gmo', 'non-gmo', 'no gmo', 'non gmo project'],
    'fair_trade'         : ['fair trade', 'fairtrade', 'fair-trade'],
    'msc_asc'            : ['msc', 'asc'],
    'rainforest_alliance': ['rainforest alliance', 'rainforest-alliance'],
    'palm_oil_free'      : ['palm oil free', 'palm-oil free', 'no palm oil'],
}


def has_kw(text, kw_list):
    if not isinstance(text, str) or not text:
        return 0
    return int(any(kw in text for kw in kw_list))


def get_matched(text, kw_list):
    if not isinstance(text, str):
        return []
    return [kw for kw in kw_list if kw in text]


df['C_kw']        = df['text_for_kw'].apply(lambda t: has_kw(t, ENVIRONMENTAL_KEYWORDS))
df['C_certified'] = df['text_for_kw'].apply(lambda t: has_kw(t, CERTIFIED_KEYWORDS))
df['C_vague']     = df['text_for_kw'].apply(lambda t: has_kw(t, VAGUE_KEYWORDS))

df['kw_matched']        = df['text_for_kw'].apply(lambda t: get_matched(t, ENVIRONMENTAL_KEYWORDS))
df['certified_matched'] = df['text_for_kw'].apply(lambda t: get_matched(t, CERTIFIED_KEYWORDS))
df['vague_matched']     = df['text_for_kw'].apply(lambda t: get_matched(t, VAGUE_KEYWORDS))
df['kw_n_matched']      = df['kw_matched'].apply(len)
df['n_certifications']  = df['certified_matched'].apply(len)

for cert_name, kw_list in INDIVIDUAL_CERTS.items():
    df[f'cert_{cert_name}'] = df['text_for_kw'].apply(lambda t: has_kw(t, kw_list))

print(f'C_kw=1 (any)    : {df["C_kw"].sum():,} ({100*df["C_kw"].mean():.1f}%)')
print(f'C_certified=1   : {df["C_certified"].sum():,} ({100*df["C_certified"].mean():.1f}%)')
print(f'C_vague=1       : {df["C_vague"].sum():,} ({100*df["C_vague"].mean():.1f}%)')

print('\nIndividual certification counts:')
for cert_name in INDIVIDUAL_CERTS:
    n = df[f'cert_{cert_name}'].sum()
    print(f'  {cert_name:<25} {n:,} ({100*n/len(df):.1f}%)')

print('\nTop 10 certified matches:')
all_cert = [kw for kws in df['certified_matched'] for kw in kws]
for kw, n in Counter(all_cert).most_common(10):
    print(f'  {n:>5}  {kw}')
print()

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 4 — NLI SIGNAL (cached — skips inference if df_with_nli.pkl exists)
# ─────────────────────────────────────────────────────────────────────────────
NLI_CACHE = f'{SAVE_DIR}/df_with_nli.pkl'

if os.path.exists(NLI_CACHE):
    print('NLI results found in cache — loading.')
    nli_cached = pd.read_pickle(NLI_CACHE)
    for col in ['nli_label', 'C_nli_vague', 'C_nli_cert', 'C_nli_any']:
        if col in nli_cached.columns:
            df[col] = nli_cached[col].values
    print(f'C_nli_vague=1 : {df["C_nli_vague"].sum():,} ({100*df["C_nli_vague"].mean():.1f}%)\n')
else:
    print('=' * 60)
    print('4.  NLI zero-shot classification (bart-large-mnli)')
    print('=' * 60)

    nli = hf_pipeline(
        'zero-shot-classification',
        model='facebook/bart-large-mnli',
        device=DEVICE,
    )
    CANDIDATE_LABELS    = [
        'certified environmental claim',
        'vague green marketing language',
        'no environmental claim',
    ]
    HYPOTHESIS_TEMPLATE = 'This food product label contains {}.'

    texts = df['text_for_clf'].tolist()
    total = len(texts)
    print(f'Running NLI on {total:,} products...')

    nli_labels = []
    CHUNK = 128
    for start in range(0, total, CHUNK):
        chunk = texts[start: start + CHUNK]
        results = nli(chunk, candidate_labels=CANDIDATE_LABELS,
                      hypothesis_template=HYPOTHESIS_TEMPLATE,
                      multi_label=False, batch_size=32)
        nli_labels.extend(r['labels'][0] for r in results)
        if (start // CHUNK) % 4 == 0:
            print(f'  {min(start + CHUNK, total):,} / {total:,}')

    df['nli_label']   = nli_labels
    df['C_nli_vague'] = (df['nli_label'] == 'vague green marketing language').astype(int)
    df['C_nli_cert']  = (df['nli_label'] == 'certified environmental claim').astype(int)
    df['C_nli_any']   = (df['nli_label'] != 'no environmental claim').astype(int)

    # Save NLI-only columns to a slim cache
    df[['C_nli_vague', 'C_nli_cert', 'C_nli_any', 'nli_label']].to_pickle(NLI_CACHE)
    print(f'Cached → df_with_nli.pkl\n')

# ─────────────────────────────────────────────────────────────────────────────
# SECTION A — TAG-TO-PROSE PREPROCESSING + CLIMATEBERT RE-RUN
# Hypothesis: ClimateBERT fails because tag-style input (e.g. "organic, non gmo
# project") doesn't match its training distribution (corporate prose sentences).
# We convert matched tags to declarative sentences and re-run the model.
# ─────────────────────────────────────────────────────────────────────────────
print('=' * 60)
print('A.  Tag-to-prose + ClimateBERT re-run')
print('=' * 60)

CLF_PROSE_CACHE = f'{SAVE_DIR}/df_with_clf_prose.pkl'

# REVIEW: instruction says "converting combined_text through these templates", but
# combined_text is not a column in df at this stage (already processed into
# text_for_kw / text_for_clf). Using text_for_kw for template matching since it
# is the lowercased cleaned text used for all keyword operations.
PROSE_TEMPLATES = {
    'organic'            : 'This product is certified organic.',
    'non gmo project'    : 'This product is Non-GMO Project verified.',
    'fair trade'         : 'This product is fair trade certified.',
    'msc'                : 'This product is MSC certified sustainable seafood.',
    'rainforest alliance': 'This product carries Rainforest Alliance certification.',
    'recycled'           : 'This product uses recycled packaging materials.',
    'sustainable'        : 'This product claims to be sustainable.',
    'eco-friendly'       : 'This product claims to be eco-friendly.',
    'green'              : 'This product is marketed as environmentally friendly.',
}


def tags_to_prose(text_kw, text_clf):
    """Return matched template sentences joined as a paragraph; fall back to text_clf."""
    if not isinstance(text_kw, str) or not text_kw:
        return text_clf if isinstance(text_clf, str) else ''
    # REVIEW: simple substring match — same approach as existing keyword signals.
    # Could yield false positives for e.g. "evergreen" matching "green".
    sentences = [sent for kw, sent in PROSE_TEMPLATES.items() if kw in text_kw]
    if sentences:
        return ' '.join(sentences)
    return text_clf if isinstance(text_clf, str) else ''


df['text_for_clf_prose'] = df.apply(
    lambda r: tags_to_prose(r['text_for_kw'], r['text_for_clf']), axis=1
)
n_converted = (df['text_for_clf_prose'] != df['text_for_clf']).sum()
print(f'Converted to prose : {n_converted:,} products')
print(f'Fallback (original): {len(df) - n_converted:,} products\n')

if os.path.exists(CLF_PROSE_CACHE):
    print('ClimateBERT prose results found in cache — loading.')
    _prose_cached = pd.read_pickle(CLF_PROSE_CACHE)
    df['C_clf_prose']     = _prose_cached['C_clf_prose'].values
    df['clf_prose_score'] = _prose_cached['clf_prose_score'].values
else:
    # REVIEW: instruction says "ClimateBERT model is already loaded — reuse it".
    # The current script has no global clf_pipe (df_with_clf.pkl was pre-computed
    # offline). Loading here, consistent with the NLI section pattern.
    CLF_MODEL = 'climatebert/distilroberta-base-climate-detector'
    print(f'Loading ClimateBERT ({CLF_MODEL})...')
    clf_pipe = hf_pipeline('text-classification', model=CLF_MODEL, device=DEVICE)

    texts_prose  = df['text_for_clf_prose'].tolist()
    total_p      = len(texts_prose)
    prose_labels = []
    prose_scores = []

    print(f'Running ClimateBERT on prose-converted text ({total_p:,} products)...')
    for start in range(0, total_p, BATCH_SIZE):
        batch   = texts_prose[start : start + BATCH_SIZE]
        results = clf_pipe(batch, truncation=True, max_length=512)
        prose_labels.extend(r['label'] for r in results)
        prose_scores.extend(r['score']  for r in results)
        if (start // BATCH_SIZE) % 10 == 0:
            print(f'  {min(start + BATCH_SIZE, total_p):,} / {total_p:,}')

    df['C_clf_prose']     = (pd.Series(prose_labels) == CLAIM_LABEL).astype(int).values
    df['clf_prose_score'] = prose_scores

    df[['C_clf_prose', 'clf_prose_score']].to_pickle(CLF_PROSE_CACHE)
    print(f'Saved → df_with_clf_prose.pkl\n')

print(f'C_clf_prose=1 : {df["C_clf_prose"].sum():,} ({100*df["C_clf_prose"].mean():.2f}%)')
print(f'C_clf=1 (orig): {df["C_clf"].sum():,} ({100*df["C_clf"].mean():.2f}%)')
print()

# ─────────────────────────────────────────────────────────────────────────────
# SECTION B — LLM CLASSIFICATION (claude-haiku-4-5-20251001)
# Three-way classification: no_claim / vague_claim / certified_claim.
# Temperature=0 for reproducibility. 5-second sleep every 100 requests.
# Results cached to llm_labels.pkl. Reproducibility check on first run only.
# ─────────────────────────────────────────────────────────────────────────────
print('=' * 60)
print('B.  LLM classification (claude-haiku-4-5-20251001)')
print('=' * 60)

LLM_CACHE = f'{SAVE_DIR}/llm_labels.pkl'

_LLM_SYSTEM = (
    'You classify food product label text for environmental claims.\n'
    'Output ONLY valid JSON with no other text:\n'
    '{"label": "no_claim" | "vague_claim" | "certified_claim", "reason": "one sentence"}\n\n'
    'no_claim        : no environmental language present\n'
    'vague_claim     : vague sustainability language without third-party certification\n'
    'certified_claim : verifiable third-party certification present'
)


_llm_error_log = []  # accumulate first 10 errors for post-run diagnosis


def _llm_classify(client, text):
    """Call Claude Haiku; return label string. Falls back to 'no_claim' on error."""
    raw = ''
    try:
        resp = client.messages.create(
            model='claude-haiku-4-5-20251001',
            max_tokens=150,
            temperature=0,
            system=_LLM_SYSTEM,
            messages=[{'role': 'user', 'content': f'Text: {text}'}],
        )
        raw = resp.content[0].text.strip()
        parsed = json.loads(raw)
        label = parsed.get('label', 'no_claim')
        if label not in ('no_claim', 'vague_claim', 'certified_claim'):
            label = 'no_claim'
        return label
    except json.JSONDecodeError as exc:
        if len(_llm_error_log) < 10:
            _llm_error_log.append(f'JSONDecodeError on text={text[:60]!r}: raw={raw!r}')
        return 'no_claim'
    except Exception as exc:
        if len(_llm_error_log) < 10:
            _llm_error_log.append(f'{type(exc).__name__}: {exc}')
        return 'no_claim'


if os.path.exists(LLM_CACHE):
    print('LLM labels found in cache — loading.')
    _llm_cached = pd.read_pickle(LLM_CACHE)
    df['llm_label'] = _llm_cached['llm_label'].values
else:
    _client   = anthropic.Anthropic()

    # Pre-flight: test 3 known-positive texts to verify API + parsing before full run
    _test_texts = [
        'This product is certified organic and fair trade.',
        'eco-friendly sustainable packaging made from recycled materials',
        'This product has no environmental claims.',
    ]
    print('LLM pre-flight check (3 samples):')
    for _tt in _test_texts:
        _tl = _llm_classify(_client, _tt)
        print(f'  input={_tt[:55]!r:57s} → {_tl}')
    if _llm_error_log:
        print('PRE-FLIGHT ERRORS:')
        for _e in _llm_error_log:
            print(f'  {_e}')
        raise RuntimeError('LLM pre-flight failed — fix errors above before running on full dataset.')
    print()

    texts_llm = df['text_for_clf'].fillna('').tolist()
    all_labels = []

    print(f'Running LLM on {len(texts_llm):,} products (sleep 5 s every 100 requests)...')
    for i, text in enumerate(texts_llm):
        if i > 0 and i % 100 == 0:
            print(f'  {i:,} / {len(texts_llm):,} — sleeping 5 s')
            time.sleep(5)
        all_labels.append(_llm_classify(_client, text))

    if _llm_error_log:
        print(f'WARNING: {len(_llm_error_log)} LLM errors (first ones):')
        for _e in _llm_error_log:
            print(f'  {_e}')

    df['llm_label'] = all_labels
    df[['llm_label']].to_pickle(LLM_CACHE)
    print(f'Saved → llm_labels.pkl\n')

    # Reproducibility check — first run only (100-product random sample)
    _sample = df.sample(n=100, random_state=RANDOM_SEED)
    _repro  = [_llm_classify(_client, t) for t in _sample['text_for_clf'].fillna('')]
    _agree  = sum(a == b for a, b in zip(_sample['llm_label'].tolist(), _repro)) / 100
    print(f'Reproducibility (n=100, random_state={RANDOM_SEED}): {_agree:.1%}\n')

df['C_llm_vague'] = (df['llm_label'] == 'vague_claim').astype(int)
df['C_llm_cert']  = (df['llm_label'] == 'certified_claim').astype(int)
print(f'C_llm_vague=1 : {df["C_llm_vague"].sum():,} ({100*df["C_llm_vague"].mean():.2f}%)')
print(f'C_llm_cert=1  : {df["C_llm_cert"].sum():,} ({100*df["C_llm_cert"].mean():.2f}%)')
print()

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 5 — SIGNAL AGREEMENT
# ─────────────────────────────────────────────────────────────────────────────
print('=' * 60)
print('5.  Signal agreement')
print('=' * 60)

df['kw_only']  = ((df['C_clf'] == 0) & (df['C_kw'] == 1)).astype(int)
df['clf_only'] = ((df['C_clf'] == 1) & (df['C_kw'] == 0)).astype(int)
df['neither']  = ((df['C_clf'] == 0) & (df['C_kw'] == 0)).astype(int)

print(f'Both detect (clf+kw) : {((df["C_clf"]==1)&(df["C_kw"]==1)).sum():>5}')
print(f'clf only             : {df["clf_only"].sum():>5}')
print(f'kw only              : {df["kw_only"].sum():>5}  ← domain shift evidence')
print(f'Neither              : {df["neither"].sum():>5}')
print()
# df_analysis.pkl/csv removed — strict subset of df_final.pkl/csv (saved in Section 7)

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 6 — CONTINUOUS STATISTICAL ANALYSIS  ← primary results
# ─────────────────────────────────────────────────────────────────────────────
print('=' * 60)
print('6.  Continuous statistical analysis')
print('=' * 60)

# All tests restricted to products that have a numeric eco score
df_scored = df.dropna(subset=['eco_score_numeric']).copy()
print(f'Products available for continuous analysis : {len(df_scored):,}\n')

# ── 6.1  Spearman: n_certifications vs eco_score_numeric ─────────────────────
print('── 6.1  Spearman: certification count vs eco score ──')

rho, p_rho = spearmanr(
    df_scored['n_certifications'],
    df_scored['eco_score_numeric'],
    nan_policy='omit'
)
print(f'  Spearman ρ : {rho:.4f}')
print(f'  p-value    : {p_rho:.6f}')
print(f'  Significant: {p_rho < ALPHA}')

# Kruskal-Wallis across cert-count groups (0 / 1 / 2 / 3+)
df_scored['n_cert_group'] = pd.cut(
    df_scored['n_certifications'],
    bins=[-1, 0, 1, 2, 9999],
    labels=['0', '1', '2', '3+']
)
kw_groups = [g['eco_score_numeric'].values
             for _, g in df_scored.groupby('n_cert_group', observed=True)
             if len(g) > 0]

if len(kw_groups) >= 2:
    h_stat, p_kw = kruskal(*kw_groups)
    print(f'\n  Kruskal-Wallis across 0/1/2/3+ certifications:')
    print(f'  H = {h_stat:.4f},  p = {p_kw:.6f}')
    print('\n  Median eco score by certification count:')
    print(df_scored.groupby('n_cert_group', observed=True)['eco_score_numeric']
          .agg(['median', 'count'])
          .rename(columns={'median': 'median_score'}).to_string())
print()

# ── 6.2  Mann-Whitney per certification type ──────────────────────────────────
print('── 6.2  Mann-Whitney U per certification type ──')
alpha_mw = ALPHA / len(INDIVIDUAL_CERTS)
print(f'  Bonferroni α = {ALPHA}/{len(INDIVIDUAL_CERTS)} = {alpha_mw:.4f}')
print(f'  Effect size: rank-biserial r  (+1 = certified always higher)\n')

mw_rows = []
for cert_name in INDIVIDUAL_CERTS:
    col         = f'cert_{cert_name}'
    cert_scores = df_scored[df_scored[col] == 1]['eco_score_numeric'].dropna()
    no_scores   = df_scored[df_scored[col] == 0]['eco_score_numeric'].dropna()

    if len(cert_scores) < 5 or len(no_scores) < 5:
        print(f'  {cert_name:<25} SKIPPED (n={len(cert_scores)})')
        continue

    u_stat, p_mw = mannwhitneyu(cert_scores, no_scores, alternative='two-sided')
    n1, n2 = len(cert_scores), len(no_scores)
    r_rb   = (2 * u_stat) / (n1 * n2) - 1   # rank-biserial correlation
    sig    = p_mw < alpha_mw

    mw_rows.append({
        'certification'      : cert_name,
        'n_certified'        : n1,
        'n_uncertified'      : n2,
        'median_certified'   : cert_scores.median(),
        'median_uncertified' : no_scores.median(),
        'U'                  : u_stat,
        'p_value'            : p_mw,
        'effect_r'           : r_rb,
        'significant'        : sig,
    })
    flag = ' *' if sig else ''
    print(f'  {cert_name:<25}  '
          f'median cert={cert_scores.median():.1f}  '
          f'no-cert={no_scores.median():.1f}  '
          f'r={r_rb:+.3f}  p={p_mw:.4f}{flag}')

df_mw = pd.DataFrame(mw_rows)
df_mw.to_csv(f'{SAVE_DIR}/mannwhitney_per_cert.csv', index=False)
print(f'\n  Significant: {df_mw["significant"].sum()}/{len(df_mw)}\n')

# ── 6.3  Sub-component specificity ───────────────────────────────────────────
print('── 6.3  Sub-component specificity ──')
print('  Does each certification predict the sub-component it claims to address?\n')

# Hypothesised target sub-component per certification
SPECIFICITY_PAIRS = [
    ('cert_organic',             'adj_production_system',  'Organic → production system'),
    ('cert_non_gmo',             'adj_production_system',  'Non-GMO → production system'),
    ('cert_rainforest_alliance', 'adj_threatened_species', 'Rainforest Alliance → threatened species'),
    ('cert_palm_oil_free',       'adj_threatened_species', 'Palm-oil-free → threatened species'),
    ('cert_msc_asc',             'adj_production_system',  'MSC/ASC → production system'),
    ('cert_fair_trade',          'adj_production_system',  'Fair trade → production system'),
]

spec_rows = []
for cert_col, sub_col, label in SPECIFICITY_PAIRS:
    sub = df_scored.dropna(subset=[sub_col])
    cert_vals   = sub[sub[cert_col] == 1][sub_col].dropna()
    nocert_vals = sub[sub[cert_col] == 0][sub_col].dropna()

    if len(cert_vals) < 5 or len(nocert_vals) < 5:
        print(f'  {label:<52} SKIPPED (n={len(cert_vals)})')
        continue

    u_stat, p_val = mannwhitneyu(cert_vals, nocert_vals, alternative='two-sided')
    n1, n2 = len(cert_vals), len(nocert_vals)
    r_rb   = (2 * u_stat) / (n1 * n2) - 1

    spec_rows.append({
        'label'              : label,
        'certification_col'  : cert_col,
        'sub_component'      : sub_col,
        'n_certified'        : n1,
        'median_certified'   : cert_vals.median(),
        'median_uncertified' : nocert_vals.median(),
        'effect_r'           : r_rb,
        'p_value'            : p_val,
    })

    direction = 'higher ✓' if r_rb > 0 else 'lower ✗'
    print(f'  {label:<52}  r={r_rb:+.3f}  p={p_val:.4f}  ({direction})')

df_spec = pd.DataFrame(spec_rows)
df_spec.to_csv(f'{SAVE_DIR}/specificity_analysis.csv', index=False)
print()

# ── 6.4  Spearman ρ heatmap: each certification × each sub-component ─────────
print('── 6.4  Spearman ρ: certifications × sub-components ──')

cert_cols_all = [f'cert_{c}' for c in INDIVIDUAL_CERTS]
corr_matrix   = pd.DataFrame(
    index=list(INDIVIDUAL_CERTS.keys()),
    columns=SUB_COLS,
    dtype=float
)

for cert_col in cert_cols_all:
    cert_name = cert_col.replace('cert_', '')
    for sub_col in SUB_COLS:
        sub = df_scored.dropna(subset=[sub_col])
        if len(sub) < 10:
            continue
        rho_s, _ = spearmanr(sub[cert_col], sub[sub_col], nan_policy='omit')
        corr_matrix.loc[cert_name, sub_col] = round(rho_s, 3)

print(corr_matrix.to_string())
corr_matrix.to_csv(f'{SAVE_DIR}/cert_subcomponent_correlations.csv')
print()

# ── 6.5  ClimateBERT prose vs original: Spearman + Mann-Whitney ──────────────
print('── 6.5  ClimateBERT prose vs original: Spearman + Mann-Whitney ──')
print('  Tests whether prose-converted input improves eco-score correlation.\n')

_clf_signals = [
    ('C_clf (original tags)', 'C_clf'),
    ('C_clf_prose (prose input)', 'C_clf_prose'),
]

rho_clf_orig  = rho_clf_prose = None
p_clf_orig    = p_clf_prose   = None

for _label, _col in _clf_signals:
    _pos = df_scored[df_scored[_col] == 1]['eco_score_numeric'].dropna()
    _neg = df_scored[df_scored[_col] == 0]['eco_score_numeric'].dropna()
    _rho, _p = spearmanr(df_scored[_col], df_scored['eco_score_numeric'],
                         nan_policy='omit')
    print(f'  {_label}:')
    print(f'    n_positive={len(_pos)},  n_negative={len(_neg)}')
    print(f'    Spearman ρ={_rho:.4f},  p={_p:.6f}')
    if len(_pos) >= 5 and len(_neg) >= 5:
        _u, _pu = mannwhitneyu(_pos, _neg, alternative='two-sided')
        _r_rb   = (2 * _u) / (len(_pos) * len(_neg)) - 1
        print(f'    Mann-Whitney r={_r_rb:+.3f},  p={_pu:.4f}')
    else:
        print(f'    Mann-Whitney: skipped (too few positives)')
    if _col == 'C_clf':
        rho_clf_orig, p_clf_orig = _rho, _p
    else:
        rho_clf_prose, p_clf_prose = _rho, _p
    print()

# ── 6.6  LLM signal (C_llm_vague) vs eco score ───────────────────────────────
print('── 6.6  LLM signal (C_llm_vague) vs eco score ──')

_pos_llm = df_scored[df_scored['C_llm_vague'] == 1]['eco_score_numeric'].dropna()
_neg_llm = df_scored[df_scored['C_llm_vague'] == 0]['eco_score_numeric'].dropna()
rho_llm, p_rho_llm = spearmanr(
    df_scored['C_llm_vague'], df_scored['eco_score_numeric'], nan_policy='omit'
)
print(f'  n_positive={len(_pos_llm)},  n_negative={len(_neg_llm)}')
print(f'  Spearman ρ={rho_llm:.4f},  p={p_rho_llm:.6f}')
if len(_pos_llm) >= 5 and len(_neg_llm) >= 5:
    _u_llm, _pu_llm = mannwhitneyu(_pos_llm, _neg_llm, alternative='two-sided')
    _r_rb_llm = (2 * _u_llm) / (len(_pos_llm) * len(_neg_llm)) - 1
    print(f'  Mann-Whitney r={_r_rb_llm:+.3f},  p={_pu_llm:.4f}')
else:
    print(f'  Mann-Whitney: skipped (too few positives)')
print()

# ─────────────────────────────────────────────────────────────────────────────
# SECTION C — TF-IDF LOGISTIC REGRESSION ERROR ANALYSIS
# ERROR ANALYSIS ONLY: probes what surface features ClimateBERT (C_clf) relies
# on, using its predictions as pseudo-labels. Not a standalone statistical signal.
# Balanced sample: 94 C_clf=1 + 94 randomly sampled C_clf=0.
# ─────────────────────────────────────────────────────────────────────────────
print('=' * 60)
print('C.  TF-IDF LR error analysis  [ERROR ANALYSIS ONLY]')
print('    Labels = C_clf predictions (pseudo-labels, not ground truth)')
print('=' * 60)

_pos_err = df[df['C_clf'] == 1]
_neg_err = df[df['C_clf'] == 0].sample(n=len(_pos_err), random_state=RANDOM_SEED)
_err_df  = pd.concat([_pos_err, _neg_err]).reset_index(drop=True)

_tfidf   = TfidfVectorizer(max_features=500)
_X_err   = _tfidf.fit_transform(_err_df['text_for_clf'].fillna(''))
_y_err   = _err_df['C_clf'].values

_lr_err  = LogisticRegression(max_iter=1000, random_state=RANDOM_SEED)
_acc_cv  = cross_val_score(_lr_err, _X_err, _y_err, cv=5, scoring='accuracy')
_f1_cv   = cross_val_score(_lr_err, _X_err, _y_err, cv=5, scoring='f1')
print(f'  Dataset   : {len(_pos_err)} positives + {len(_neg_err)} negatives (balanced)')
print(f'  5-fold CV  mean accuracy : {_acc_cv.mean():.3f} ± {_acc_cv.std():.3f}')
print(f'  5-fold CV  mean F1       : {_f1_cv.mean():.3f} ± {_f1_cv.std():.3f}')

# Refit on full balanced set to extract weights
_lr_err.fit(_X_err, _y_err)
_feat_names = _tfidf.get_feature_names_out()
_coefs      = _lr_err.coef_[0]

_top20_pos = np.argsort(_coefs)[-20:][::-1]
_top20_neg = np.argsort(_coefs)[:20]

print(f'\n  Top 20 positive features  (C_clf=1 / "yes — climate claim"):')
for _i in _top20_pos:
    print(f'    {_feat_names[_i]:<30} {_coefs[_i]:+.4f}')

print(f'\n  Top 20 negative features  (C_clf=0 / "no claim"):')
for _i in _top20_neg:
    print(f'    {_feat_names[_i]:<30} {_coefs[_i]:+.4f}')
print()

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 7 — GREENWASHING MATRIX
# ─────────────────────────────────────────────────────────────────────────────
print('=' * 60)
print('7.  Greenwashing matrix')
print('=' * 60)


def assign_quadrant(grade, claim):
    if grade in GOOD_GRADES:
        return 'Substantiated' if claim == 1 else 'Under-communicated'
    elif grade in POOR_GRADES:
        return 'Over-claimed' if claim == 1 else 'Undifferentiated'
    return 'Middle (C)'


# quadrant_clf and quadrant_kw removed — computed but never used downstream
df['quadrant_vague'] = df.apply(lambda r: assign_quadrant(r['grade'], r['C_vague']),     axis=1)
df['quadrant_nli']   = df.apply(lambda r: assign_quadrant(r['grade'], r['C_nli_vague']), axis=1)
df['quadrant_llm']   = df.apply(lambda r: assign_quadrant(r['grade'], r['C_llm_vague']), axis=1)

for signal, col in [
    ('Vague keywords', 'quadrant_vague'),
    ('NLI vague',      'quadrant_nli'),
    ('LLM vague',      'quadrant_llm'),
]:
    print(f'\n── {signal} ──')
    print(df[col].value_counts())
    n_oc = (df[col] == 'Over-claimed').sum()
    n_de = df[df['grade'].isin(POOR_GRADES)].shape[0]
    print(f'  Over-claimed as % of D/E: {100 * n_oc / n_de:.1f}%')

df.to_pickle(f'{SAVE_DIR}/df_final.pkl')
df.to_csv(f'{SAVE_DIR}/df_final.csv', index=False)
print(f'\nSaved → df_final\n')

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 8 — FIGURES
# ─────────────────────────────────────────────────────────────────────────────
print('=' * 60)
print('8.  Figures')
print('=' * 60)


def savefig(fig, name):
    fig.savefig(f'{SAVE_DIR}/{name}.pdf', dpi=300, bbox_inches='tight')
    fig.savefig(f'{SAVE_DIR}/{name}.png', dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f'  {name} saved.')


# ── Figure 1: eco_score_numeric violin by grade ───────────────────────────────
fig, ax = plt.subplots(figsize=(10, 5))
df_plot = df_scored.copy()
df_plot['Grade'] = df_plot['grade'].str.upper()

sns.violinplot(
    data=df_plot, x='Grade', y='eco_score_numeric', order=GRADE_LABELS,
    palette=dict(zip(GRADE_LABELS, GRADE_COLORS)),
    inner='quartile', linewidth=0.8, ax=ax
)
ax.set_xlabel('Eco-Score grade', fontsize=12)
ax.set_ylabel('Eco-Score numeric (0–100, higher = better)', fontsize=12)
ax.set_title('Eco-Score numeric distribution by grade\n'
             '(confirms grade boundaries; shows within-grade variance)', fontsize=11)
sns.despine(ax=ax)
fig.tight_layout()
savefig(fig, 'fig1_score_distribution')

# ── Figure 2: Box plots — eco_score by certification type ─────────────────────
cert_display = {
    'cert_organic'            : 'Organic',
    'cert_non_gmo'            : 'Non-GMO\nProject',
    'cert_fair_trade'         : 'Fair trade',
    'cert_msc_asc'            : 'MSC / ASC',
    'cert_rainforest_alliance': 'Rainforest\nAlliance',
    'cert_palm_oil_free'      : 'Palm-oil-free',
}

fig, axes = plt.subplots(2, 3, figsize=(14, 8), sharey=True)
axes = axes.flatten()

for i, (cert_col, cert_label) in enumerate(cert_display.items()):
    ax = axes[i]
    plot_data = df_scored[[cert_col, 'eco_score_numeric']].copy()
    plot_data['group'] = plot_data[cert_col].map({1: 'Certified', 0: 'Not certified'})

    sns.boxplot(
        data=plot_data, x='group', y='eco_score_numeric',
        order=['Certified', 'Not certified'],
        palette={'Certified': '#1D9E75', 'Not certified': '#CCCCCC'},
        width=0.5, linewidth=0.8, ax=ax
    )

    row = df_mw[df_mw['certification'] == cert_col.replace('cert_', '')]
    if len(row) > 0:
        r   = row.iloc[0]['effect_r']
        sig = '*' if row.iloc[0]['significant'] else 'ns'
        ax.set_title(f'{cert_label}\nr={r:+.3f}  {sig}', fontsize=10)
    else:
        ax.set_title(cert_label, fontsize=10)

    n_cert = (df_scored[cert_col] == 1).sum()
    ax.set_xlabel(f'n={n_cert} certified', fontsize=9)
    ax.set_ylabel('Eco-Score numeric' if i % 3 == 0 else '', fontsize=9)
    sns.despine(ax=ax)

fig.suptitle('Eco-Score numeric by certification type\n'
             '(r = rank-biserial effect size,  * = Bonferroni-significant)',
             fontsize=12, y=1.01)
fig.tight_layout()
savefig(fig, 'fig2_score_by_certification')

# ── Figure 3: Specificity heatmap ─────────────────────────────────────────────
sub_labels_short = {
    'agribalyse_score'       : 'Base\nLCA score',
    'adj_production_system'  : 'Production\nsystem',
    'adj_packaging'          : 'Packaging',
    'adj_origins'            : 'Origins\n(transport)',
    'adj_threatened_species' : 'Threatened\nspecies',
}
cert_labels_short = {
    'organic'            : 'Organic',
    'non_gmo'            : 'Non-GMO',
    'fair_trade'         : 'Fair trade',
    'msc_asc'            : 'MSC / ASC',
    'rainforest_alliance': 'Rainforest\nAlliance',
    'palm_oil_free'      : 'Palm-oil-free',
}

heatmap_data = corr_matrix.rename(
    columns=sub_labels_short, index=cert_labels_short
).astype(float)

fig, ax = plt.subplots(figsize=(11, 5))
sns.heatmap(
    heatmap_data, ax=ax,
    annot=True, fmt='.3f', annot_kws={'size': 9},
    cmap='RdYlGn', center=0, vmin=-0.4, vmax=0.4,
    linewidths=0.5, linecolor='white',
    cbar_kws={'label': 'Spearman ρ  (+ve = certification → higher sub-score)'}
)
ax.set_title(
    'Certification × Eco-Score sub-component specificity  (Spearman ρ)\n'
    'Expected: each certification should most strongly predict its claimed dimension',
    fontsize=11
)
ax.set_xlabel('Eco-Score sub-component', fontsize=10)
ax.set_ylabel('Certification type', fontsize=10)
plt.xticks(rotation=15, ha='right')
plt.yticks(rotation=0)
fig.tight_layout()
savefig(fig, 'fig3_specificity_heatmap')

# ── Figure 4: Scatter — n_certifications vs eco_score ─────────────────────────
fig, ax = plt.subplots(figsize=(9, 5))

rng    = np.random.RandomState(RANDOM_SEED)
jitter = rng.uniform(-0.15, 0.15, len(df_scored))
ax.scatter(
    df_scored['n_certifications'] + jitter,
    df_scored['eco_score_numeric'],
    alpha=0.2, s=8, color='#1D9E75'
)
med = df_scored.groupby('n_certifications')['eco_score_numeric'].median()
ax.plot(med.index, med.values, 'o-', color='#A32D2D',
        lw=2, markersize=7, label='Median per count', zorder=5)

p_label = '<0.0001' if p_rho < 0.0001 else f'{p_rho:.4f}'
ax.set_xlabel('Number of certifications on product', fontsize=11)
ax.set_ylabel('Eco-Score numeric (0–100)', fontsize=11)
ax.set_title(f'Certification count vs Eco-Score\nSpearman ρ={rho:.3f},  p={p_label}',
             fontsize=11)
ax.legend(fontsize=10, frameon=False)
sns.despine(ax=ax)
fig.tight_layout()
savefig(fig, 'fig4_cert_count_vs_score')

# ── Figure 5: Grade E anomaly ─────────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(13, 5))

# Left: certified claim rate by grade
cert_rates = df.groupby('grade')['C_certified'].mean().sort_index()
bars = axes[0].bar(GRADE_LABELS, cert_rates, color=GRADE_COLORS,
                   width=0.6, edgecolor='white')
for bar, rate in zip(bars, cert_rates):
    axes[0].text(bar.get_x() + bar.get_width() / 2,
                 bar.get_height() + 0.01,
                 f'{rate:.1%}', ha='center', va='bottom', fontsize=9)
axes[0].set_xlabel('Eco-Score grade', fontsize=11)
axes[0].set_ylabel('Proportion with certified claim', fontsize=11)
axes[0].set_title('Certified claim rate by grade\n(Grade E ≈ Grade A: the anomaly)',
                  fontsize=10)
axes[0].yaxis.set_major_formatter(mticker.PercentFormatter(xmax=1, decimals=0))
sns.despine(ax=axes[0])

# Right: KDE of eco_score_numeric for grade E, split by certification
grade_e = df_scored[df_scored['grade'] == 'e']
for label, mask, colour in [
    ('Certified (n={})', grade_e['C_certified'] == 1, '#A32D2D'),
    ('Not certified (n={})', grade_e['C_certified'] == 0, '#FAC775'),
]:
    vals = grade_e[mask]['eco_score_numeric'].dropna()
    if len(vals) > 5:
        vals.plot.kde(ax=axes[1],
                      label=label.format(len(vals)),
                      color=colour, linewidth=2)

axes[1].set_xlabel('Eco-Score numeric', fontsize=11)
axes[1].set_ylabel('Density', fontsize=11)
axes[1].set_title('Grade E products: score distribution\ncertified vs not certified',
                  fontsize=10)
axes[1].legend(fontsize=9, frameon=False)
sns.despine(ax=axes[1])

fig.suptitle('The Grade E anomaly: high certified-claim rate despite worst Eco-Scores',
             fontsize=12, y=1.01)
fig.tight_layout()
savefig(fig, 'fig5_grade_e_anomaly')

# ── Figure 6: ClimateBERT confidence distribution (domain shift evidence) ─────
fig, ax = plt.subplots(figsize=(9, 4))
for i, grade in enumerate(VALID_GRADES):
    sc = df[df['grade'] == grade]['clf_score'].values
    ax.hist(sc, bins=30, alpha=0.5, label=grade.upper(),
            color=GRADE_COLORS[i], density=True)
ax.axvline(0.80, color='#444441', linestyle='--', linewidth=1.0, label='0.80')
ax.set_xlabel('ClimateBERT confidence score', fontsize=11)
ax.set_ylabel('Density', fontsize=11)
ax.set_title('Classifier confidence by grade\n'
             '(mass near 1.0 = model always predicts "no claim" — domain shift)',
             fontsize=11)
ax.legend(fontsize=9, frameon=False)
sns.despine(ax=ax)
fig.tight_layout()
savefig(fig, 'fig6_climatebert_confidence')

# ── Figure 7: C_clf vs C_clf_prose claim rates by grade (Change A) ────────────
fig, ax = plt.subplots(figsize=(10, 5))
_x  = np.arange(len(GRADE_LABELS))
_w  = 0.35
_clf_rates   = [df[df['grade'] == g]['C_clf'].mean()       for g in VALID_GRADES]
_prose_rates = [df[df['grade'] == g]['C_clf_prose'].mean() for g in VALID_GRADES]

bars_orig  = ax.bar(_x - _w / 2, _clf_rates,   width=_w,
                    label='C_clf  (original tags)',   color='#5DCAA5', alpha=0.85)
bars_prose = ax.bar(_x + _w / 2, _prose_rates, width=_w,
                    label='C_clf_prose  (prose input)', color='#1D9E75', alpha=0.85)

ax.set_xticks(_x)
ax.set_xticklabels(GRADE_LABELS)
ax.set_xlabel('Eco-Score grade', fontsize=11)
ax.set_ylabel('Proportion classified as climate claim', fontsize=11)

_rho_orig_label  = f'ρ={rho_clf_orig:.3f}'  if rho_clf_orig  is not None else ''
_rho_prose_label = f'ρ={rho_clf_prose:.3f}' if rho_clf_prose is not None else ''
ax.set_title(
    f'ClimateBERT claim rates: original tags vs prose-converted input\n'
    f'Spearman vs eco_score — original: {_rho_orig_label}   prose: {_rho_prose_label}',
    fontsize=11
)
ax.yaxis.set_major_formatter(mticker.PercentFormatter(xmax=1, decimals=1))
ax.legend(fontsize=10, frameon=False)
sns.despine(ax=ax)
fig.tight_layout()
savefig(fig, 'fig7_clf_vs_clf_prose')

# ── Figure 8: LLM vague claim rates by grade (Change B) ──────────────────────
fig, ax = plt.subplots(figsize=(9, 5))
_llm_rates = [df[df['grade'] == g]['C_llm_vague'].mean() for g in VALID_GRADES]
_bars = ax.bar(GRADE_LABELS, _llm_rates, color=GRADE_COLORS,
               width=0.6, edgecolor='white')
for _bar, _rate in zip(_bars, _llm_rates):
    ax.text(_bar.get_x() + _bar.get_width() / 2,
            _bar.get_height() + 0.005,
            f'{_rate:.1%}', ha='center', va='bottom', fontsize=9)
ax.set_xlabel('Eco-Score grade', fontsize=11)
ax.set_ylabel('Proportion with LLM-classified vague claim', fontsize=11)
_p_label_llm = '<0.0001' if p_rho_llm < 0.0001 else f'{p_rho_llm:.4f}'
ax.set_title(
    f'LLM (claude-haiku) vague claim rate by Eco-Score grade\n'
    f'Spearman ρ={rho_llm:.3f},  p={_p_label_llm}',
    fontsize=11
)
ax.yaxis.set_major_formatter(mticker.PercentFormatter(xmax=1, decimals=0))
sns.despine(ax=ax)
fig.tight_layout()
savefig(fig, 'fig8_llm_vague_by_grade')

print()

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 9 — QUALITATIVE REVIEW EXPORT
# ─────────────────────────────────────────────────────────────────────────────
print('=' * 60)
print('9.  Qualitative review export')
print('=' * 60)


def extract_name(val):
    if isinstance(val, list) and len(val) > 0 and isinstance(val[0], dict):
        return (next((e.get('text', '') for e in val if e.get('lang') == 'en'), '') or
                next((e.get('text', '') for e in val if e.get('lang') == 'main'), ''))
    return str(val) if val else ''


df['product_name_clean'] = df['product_name'].apply(extract_name)

overclaimed = (
    df[df['quadrant_vague'] == 'Over-claimed']
    .sort_values('kw_n_matched', ascending=False)
    .head(100).copy()
)
overclaimed['product_name']   = overclaimed['product_name_clean']
overclaimed['kw_matched_str'] = overclaimed['kw_matched'].apply(lambda x: ', '.join(x))
overclaimed['annotation']     = ''
overclaimed['notes']          = ''

overclaimed[['code', 'product_name', 'grade', 'text_for_clf',
             'kw_matched_str', 'kw_n_matched', 'C_clf', 'clf_score',
             'eco_score_numeric', 'annotation', 'notes']].to_csv(
    f'{SAVE_DIR}/qualitative_review.csv', index=False)

print(f'Over-claimed (vague, D/E) : {(df["quadrant_vague"]=="Over-claimed").sum():,}')
print(f'Exported top {len(overclaimed)} for manual review → qualitative_review.csv\n')

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 10 — RESULTS SUMMARY
# ─────────────────────────────────────────────────────────────────────────────
print('=' * 60)
print(' RESULTS — copy into paper')
print('=' * 60)

n_total = len(df_all) if df_all is not None else 'N/A'
n_excl  = (len(df_all) - len(df)) if df_all is not None else 'N/A'

print('\n── Sample ──')
print(f'  Total collected           : {n_total}')
print(f'  Excluded (no text)        : {n_excl}')
print(f'  Retained                  : {len(df):,}')
print(f'  With eco_score_numeric    : {n_with_score:,}')
for g, n in df['grade'].value_counts().sort_index().items():
    print(f'    Grade {g.upper()}: {n}')

print('\n── eco_score_numeric (0–100, higher = better) ──')
print(f'  Mean ± SD : {df_scored["eco_score_numeric"].mean():.2f} ± {df_scored["eco_score_numeric"].std():.2f}')
print('  Median by grade:')
print(df_scored.groupby('grade')['eco_score_numeric'].median().sort_index().round(1).to_string())

print('\n── 6.1 Spearman: n_certifications vs eco score ──')
print(f'  ρ = {rho:.4f},  p = {p_rho:.6f}')
print(f'  Significant: {p_rho < ALPHA}')

print('\n── 6.2 Mann-Whitney per certification ──')
for _, row in df_mw.iterrows():
    flag = ' *' if row['significant'] else ''
    print(f'  {row["certification"]:<25}  '
          f'r={row["effect_r"]:+.3f}  '
          f'p={row["p_value"]:.4f}{flag}')
print(f'  Significant: {df_mw["significant"].sum()}/{len(df_mw)}  '
      f'(Bonferroni α={alpha_mw:.4f})')

print('\n── 6.3 Sub-component specificity ──')
for _, row in df_spec.iterrows():
    direction = '✓' if row['effect_r'] > 0 else '✗'
    print(f'  {row["label"]:<52}  r={row["effect_r"]:+.3f}  p={row["p_value"]:.4f}  {direction}')

print('\n── 6.5 ClimateBERT prose vs original ──')
print(f'  C_clf (original tags)    Spearman ρ={rho_clf_orig:.4f},  p={p_clf_orig:.6f}')
print(f'  C_clf_prose (prose)      Spearman ρ={rho_clf_prose:.4f},  p={p_clf_prose:.6f}')
print(f'  C_clf=1       : {df["C_clf"].sum():,} ({100*df["C_clf"].mean():.2f}%)')
print(f'  C_clf_prose=1 : {df["C_clf_prose"].sum():,} ({100*df["C_clf_prose"].mean():.2f}%)')

print('\n── 6.6 LLM signal (C_llm_vague) ──')
print(f'  Spearman ρ={rho_llm:.4f},  p={p_rho_llm:.6f}')
print(f'  C_llm_vague=1 : {df["C_llm_vague"].sum():,} ({100*df["C_llm_vague"].mean():.2f}%)')
print(f'  C_llm_cert=1  : {df["C_llm_cert"].sum():,} ({100*df["C_llm_cert"].mean():.2f}%)')

print('\n── Greenwashing matrix (C_vague signal) ──')
for q, n in df['quadrant_vague'].value_counts().items():
    print(f'  {q:<22}: {n:>5} ({100*n/len(df):.1f}%)')

print('\n── Greenwashing matrix (LLM vague signal) ──')
for q, n in df['quadrant_llm'].value_counts().items():
    print(f'  {q:<22}: {n:>5} ({100*n/len(df):.1f}%)')

print('\n── ClimateBERT domain shift ──')
print(f'  Claim rate (C_clf)        : {df["C_clf"].mean():.3f}')
print(f'  Claim rate (C_clf_prose)  : {df["C_clf_prose"].mean():.3f}')
print(f'  Confidence mean/median    : {df["clf_score"].mean():.3f} / {df["clf_score"].median():.3f}')
print(f'  % predictions < 0.80     : {(df["clf_score"] < 0.80).mean() * 100:.1f}%')

print('\n── Output files ──')
for fname in sorted(os.listdir(SAVE_DIR)):
    kb = os.path.getsize(f'{SAVE_DIR}/{fname}') / 1024
    print(f'  {fname:<48} {kb:7.1f} KB')

print('\nDone.')
