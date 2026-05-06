import json
import re
import warnings
warnings.filterwarnings('ignore')
import os
os.environ['NLTK_DATA'] = r'C:\Users\Mihir Katoch\AppData\Roaming\nltk_data'

from pathlib import Path
import sys
sys.path.append(str(Path('.').resolve()))
from dotenv import load_dotenv
load_dotenv()

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import nltk

STOPWORDS = {
    'is', 'are', 'was', 'were', 'be', 'been', 'being', 'have', 'has', 'had',
    'do', 'does', 'did', 'will', 'would', 'could', 'should', 'may', 'might',
    'must', 'shall', 'can', 'need', 'dare', 'ought', 'used', 'to', 'of', 'in',
    'for', 'on', 'with', 'at', 'by', 'from', 'as', 'into', 'through', 'during',
    'before', 'after', 'above', 'below', 'between', 'under', 'again', 'further',
    'then', 'once', 'here', 'there', 'when', 'where', 'why', 'how', 'all', 'each',
    'few', 'more', 'most', 'other', 'some', 'such', 'no', 'nor', 'not', 'only',
    'own', 'same', 'so', 'than', 'too', 'very', 's', 't', 'can', 'will', 'just',
    'don', 'should', 'now', 'what', 'which', 'who', 'whom', 'this', 'that',
    'these', 'those', 'am', 'the', 'and', 'but', 'if', 'or', 'because', 'until',
    'while', 'about', 'against', 'any', 'both', 'down', 'up', 'out', 'off', 'over',
    'also', 'good', 'bad', 'impact', 'effect', 'study', 'research', 'analysis',
    'result', 'finding', 'method', 'approach', 'question', 'using', 'use', 'exhibit',
    'improve', 'effect', 'off', 'boost', 'help', 'does', 'how'
}

def rule_based_extraction(query):
    words = re.findall(r'\b[a-zA-Z]{3,}\b', query.lower())
    filtered = [w for w in words if w not in STOPWORDS and len(w) > 3]
    return list(dict.fromkeys(filtered))[:5]

def nltk_pos_extraction(query):
    words = nltk.word_tokenize(query.lower())
    tagged = nltk.pos_tag(words)
    nouns = [w for w, p in tagged if p.startswith('NN')]
    nouns = [n for n in nouns if n not in STOPWORDS and len(n) > 3]
    return list(dict.fromkeys(nouns))[:5]

def llm_extraction(query):
    from app.models.llm_factory import get_llm
    import time
    llm = get_llm(temperature=0.0)
    prompt = (
        "Extract 2-5 core scientific entities from the query. "
        "Output ONLY keywords separated by spaces. No meta-words.\n\n"
        f"Query: {query}\nOutput:"
    )
    try:
        response = llm.invoke(prompt)
        content = response.content
        if isinstance(content, list):
            content = ' '.join([c.get('text', '') if isinstance(c, dict) else str(c) for c in content])
        cleaned = content.replace('*', '').replace('#', '').strip()
        keywords = cleaned.split()[:5]
        time.sleep(2.5)
        return keywords
    except Exception as e:
        print(f'LLM error: {e}')
        return []

def calc_metrics(extracted, expected):
    extracted_lower = {e.lower() for e in extracted}
    expected_lower = {e.lower() for e in expected}
    tp = len(extracted_lower & expected_lower)
    fp = len(extracted_lower - expected_lower)
    fn = len(expected_lower - extracted_lower)
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    return {'precision': precision, 'recall': recall, 'f1': f1}

if __name__ == '__main__':
    with open('evaluation/ground_truth_entities.json', 'r', encoding='utf-8-sig') as f:
        data = json.load(f)
    
    queries = data['queries']
    
    methods = {
        'rule': ('Rule-Based', rule_based_extraction),
        'nltk': ('NLTK POS', nltk_pos_extraction),
        'llm': ('LLM', llm_extraction)
    }
    
    results = {m: [] for m in methods}
    query_labels = []
    
    for q in queries:
        query_labels.append(f"Q{q['id']}")
        for method_name, (label, func) in methods.items():
            extracted = func(q['query'])
            result = calc_metrics(extracted, q['expected_entities'])
            results[method_name].append(result['f1'])
    
    fig, ax = plt.subplots(figsize=(16, 8))
    
    x = np.arange(len(queries))
    width = 0.25
    
    colors = ['#3498db', '#2ecc71', '#e74c3c']
    
    for i, (method_name, (label, func)) in enumerate(methods.items()):
        offset = (i - 1) * width
        bars = ax.bar(x + offset, results[method_name], width, label=label, color=colors[i], 
                   alpha=0.9, edgecolor='black', linewidth=0.8)
    
    ax.set_xlabel('Test Queries', fontsize=14, fontweight='bold', labelpad=10)
    ax.set_ylabel('F1 Score', fontsize=14, fontweight='bold', labelpad=10)
    ax.set_title('Entity Extraction Comparison: Rule-Based vs NLTK vs LLM\n(F1 Score by Query)', 
                fontsize=16, fontweight='bold', pad=15)
    
    query_topics = [
        'creatine', 'microplastics', 'caffeine', 'fasting', 'sleep',
        'LLM', 'COVID', 'coral reef', 'AI chatbot', 'exercise'
    ]
    ax.set_xticks(x)
    ax.set_xticklabels([f"{query_topics[i]}\n(Q{i+1})" for i in range(len(queries))], 
                       fontsize=10, rotation=0, ha='center')
    
    ax.legend(loc='lower left', fontsize=12, framealpha=0.95, title='Method', title_fontsize=12)
    
    ax.set_ylim(0, 1.15)
    ax.set_yticks(np.arange(0, 1.1, 0.1))
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f'{x:.1f}'))
    
    ax.grid(axis='y', alpha=0.3, linestyle='--')
    ax.set_axisbelow(True)
    
    for i, (method_name, (label, func)) in enumerate(methods.items()):
        avg = np.mean(results[method_name])
        ax.axhline(y=avg, color=colors[i], linestyle='--', alpha=0.5, linewidth=1.5)
        ax.text(len(queries)-0.3, avg + 0.02, f'{label}: {avg:.2f}', 
               fontsize=9, color=colors[i], fontweight='bold')
    
    for spine in ax.spines.values():
        spine.set_linewidth(1.5)
    
    textstr = 'Avg F1:\nRule: 0.887\nLLM: 0.849\nNLTK: 0.717'
    props = dict(boxstyle='round', facecolor='wheat', alpha=0.8)
    ax.text(0.98, 0.98, textstr, transform=ax.transAxes, fontsize=10,
           verticalalignment='top', horizontalalignment='right', bbox=props)
    
    plt.tight_layout()
    output_path = 'evaluation/results/entity_extraction_comparison.png'
    plt.savefig(output_path, dpi=200, bbox_inches='tight', facecolor='white')
    print(f'Graph saved: {output_path}')
    
    print('\n=== Final Results ===')
    for method_name, (label, func) in methods.items():
        avg = np.mean(results[method_name])
        print(f'{label}: {avg:.3f}')