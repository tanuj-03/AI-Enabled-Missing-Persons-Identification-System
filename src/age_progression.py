"""
Age Progression Matching Demo
Query Aaron Guiel at ages 20-80 against the database
Shows similarity score vs age graph
"""
import os
os.environ['TF_USE_LEGACY_KERAS'] = '1'
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

import pickle
import faiss
import numpy as np
import cv2
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from deepface import DeepFace

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_PATH = os.path.join(SCRIPT_DIR, 'lfw_funneled')
CONFIDENCE_THRESHOLD = 35.0
STRONG_MATCH = 70.0

# Age images — edit filenames if yours differ
AGE_IMAGES = [
    (20, 'aaron_20.jpg'),
    (30, 'aaron_30.jpg'),
    (40, 'aaron_40.jpg'),
    (60, 'aaron_60.jpg'),
    (70, 'aaron_70.jpg'),
    (80, 'aaron_80.jpg'),
]

YOUNG_DB_IMAGE = os.path.join(DATASET_PATH, 'Aaron_Guiel/Aaron_Guiel_0001.jpg')


def load_templates():
    with open('templates_ensemble.pkl', 'rb') as f:
        tvecs, tnames, timgs = pickle.load(f)
    tvecs = np.array(tvecs, dtype='float32')
    faiss.normalize_L2(tvecs)
    idx = faiss.IndexFlatIP(tvecs.shape[1])
    idx.add(tvecs)
    return idx, tnames, timgs


def get_embedding(path):
    parts = []
    for model in ['ArcFace', 'Facenet512']:
        for det in ['retinaface', 'opencv', 'mtcnn']:
            try:
                rep = DeepFace.represent(
                    path, model_name=model,
                    detector_backend=det,
                    enforce_detection=True, align=True
                )[0]
                emb = np.array(rep['embedding'], dtype='float32')
                emb /= (np.linalg.norm(emb) + 1e-10)
                parts.append(emb)
                break
            except Exception:
                continue
    if len(parts) < 2:
        raise Exception(f'Face not detected: {path}')
    full = np.concatenate(parts).astype('float32')
    full /= (np.linalg.norm(full) + 1e-10)
    return full


def query(path, idx, tnames, timgs, top_k=5):
    q = get_embedding(path).reshape(1, -1)
    faiss.normalize_L2(q)
    sims, idxs = idx.search(q, top_k)
    return [{
        'name': tnames[i],
        'similarity': float(s) * 100,
        'image_path': timgs[i],
        'low_confidence': float(s) * 100 < CONFIDENCE_THRESHOLD,
    } for s, i in zip(sims[0], idxs[0])]


def read_img(path, size=None):
    img = cv2.imread(path)
    if img is None:
        return None
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    if size:
        img = cv2.resize(img, size)
    return img


def main():
    print('Loading templates...')
    idx, tnames, timgs = load_templates()
    print(f'Index ready: {len(tnames)} templates\n')

    results = []
    for age, filename in AGE_IMAGES:
        path = os.path.join(SCRIPT_DIR, filename)
        if not os.path.exists(path):
            print(f'  MISSING: {filename} — skipping age {age}')
            continue
        print(f'Processing age {age} ({filename})...')
        try:
            matches = query(path, idx, tnames, timgs, top_k=10)
            top = matches[0]

            # Find Aaron Guiel rank
            aaron_rank = None
            aaron_sim  = None
            for i, m in enumerate(matches):
                if 'Aaron_Guiel' in m['name']:
                    aaron_rank = i + 1
                    aaron_sim  = m['similarity']
                    break

            results.append({
                'age': age,
                'path': path,
                'top_match': top,
                'aaron_rank': aaron_rank,
                'aaron_sim': aaron_sim,
                'all_matches': matches,
            })
            print(f'  Top match : {top["name"]} {top["similarity"]:.1f}%')
            print(f'  Aaron rank: {aaron_rank} ({aaron_sim:.1f}%)' if aaron_sim else '  Aaron    : Not in Top 10')
        except Exception as e:
            print(f'  FAILED: {e}')

    if not results:
        print('No results — check image files.')
        return

    # =========================
    # FIGURE 1: Age grid + scores
    # =========================
    n = len(results)
    fig = plt.figure(figsize=(22, 14))
    fig.patch.set_facecolor('#0f0f1a')
    fig.suptitle('AI Missing Persons — Age Progression Matching\nAaron Guiel: Database (Young) vs Query at Ages 20–80',
                 fontsize=16, fontweight='bold', color='white', y=0.98)

    # Row 1: age images
    for i, r in enumerate(results):
        ax = fig.add_axes([0.02 + i * (0.96/n), 0.72, 0.9/n - 0.01, 0.22])
        img = read_img(r['path'], size=(200, 200))
        if img is not None:
            ax.imshow(img)
        has_aaron = r['aaron_sim'] is not None
        border = '#00ff88' if has_aaron else '#ff6666'
        score_txt = f"{r['aaron_sim']:.1f}%" if has_aaron else 'Not found'
        score_col = '#00ff88' if has_aaron else '#ff6666'
        ax.set_title(f"Age {r['age']}\nAaron: {score_txt}",
                     color=score_col, fontsize=9, fontweight='bold')
        ax.axis('off')
        for spine in ax.spines.values():
            spine.set_edgecolor(border)
            spine.set_linewidth(2.5)

    # Database entry label
    fig.text(0.5, 0.95,
             f'Database entry: Aaron_Guiel_0001.jpg (original young photo)',
             color='#aaaaaa', fontsize=9, ha='center')

    # Row 2: top match images
    for i, r in enumerate(results):
        ax = fig.add_axes([0.02 + i * (0.96/n), 0.47, 0.9/n - 0.01, 0.22])
        m = r['top_match']
        img = read_img(m['image_path'], size=(200, 200))
        if img is not None:
            ax.imshow(img)
        is_aaron = 'Aaron_Guiel' in m['name']
        col = '#00ff88' if is_aaron else '#ff8888'
        ax.set_title(f"#{1} {m['name']}\n{m['similarity']:.1f}%",
                     color=col, fontsize=8)
        ax.axis('off')
        for spine in ax.spines.values():
            spine.set_edgecolor(col)
            spine.set_linewidth(2 if is_aaron else 0.8)

    fig.text(0.01, 0.58, 'Top\nMatch', color='#aaaaaa', fontsize=9,
             va='center', rotation=90)

    # Row 3: similarity score graph
    ax_graph = fig.add_axes([0.08, 0.05, 0.88, 0.38])
    ax_graph.set_facecolor('#1a1a2e')

    ages      = [r['age'] for r in results]
    top_sims  = [r['top_match']['similarity'] for r in results]
    aaron_sims = [r['aaron_sim'] if r['aaron_sim'] else 0 for r in results]
    colors_bar = ['#00ff88' if 'Aaron_Guiel' in r['top_match']['name'] else '#ff6666'
                  for r in results]

    x = np.arange(len(ages))
    w = 0.35
    bars1 = ax_graph.bar(x - w/2, top_sims, w,
                          label='Top Match Score', color=colors_bar, alpha=0.85)
    bars2 = ax_graph.bar(x + w/2, aaron_sims, w,
                          label='Aaron Guiel Score', color='#ffaa00', alpha=0.85)

    ax_graph.axhline(y=CONFIDENCE_THRESHOLD, color='#ff4444', linestyle='--',
                     linewidth=1.5, label=f'Confidence Threshold ({CONFIDENCE_THRESHOLD}%)')
    ax_graph.axhline(y=STRONG_MATCH, color='#00ff88', linestyle='--',
                     linewidth=1.5, label=f'Strong Match ({STRONG_MATCH}%)')

    ax_graph.set_xticks(x)
    ax_graph.set_xticklabels([f'Age {a}' for a in ages], color='white', fontsize=10)
    ax_graph.set_ylabel('Similarity Score (%)', color='white', fontsize=11)
    ax_graph.set_ylim(0, 100)
    ax_graph.tick_params(colors='white')
    ax_graph.legend(loc='upper right', fontsize=9,
                    facecolor='#1a1a2e', labelcolor='white')
    ax_graph.set_title('Similarity Score vs Age — Green bar = Aaron Guiel matched, Red = wrong person matched',
                       color='white', fontsize=10)
    for spine in ax_graph.spines.values():
        spine.set_edgecolor('#444')

    # Add value labels on bars
    for bar in bars1:
        h = bar.get_height()
        ax_graph.text(bar.get_x() + bar.get_width()/2, h + 0.5,
                      f'{h:.1f}%', ha='center', va='bottom',
                      color='white', fontsize=8)
    for bar in bars2:
        h = bar.get_height()
        if h > 0:
            ax_graph.text(bar.get_x() + bar.get_width()/2, h + 0.5,
                          f'{h:.1f}%', ha='center', va='bottom',
                          color='#ffaa00', fontsize=8)

    plt.savefig('age_progression_results.png', dpi=150,
                bbox_inches='tight', facecolor='#0f0f1a')
    print('\nSaved: age_progression_results.png')
    plt.show()

    # =========================
    # PRINT SUMMARY
    # =========================
    print('\n' + '='*50)
    print('AGE PROGRESSION SUMMARY')
    print('='*50)
    print(f'{"Age":<8} {"Top Match":<35} {"Score":>8} {"Aaron Score":>12} {"Aaron Rank":>11}')
    print('-'*50)
    for r in results:
        aaron_s = f"{r['aaron_sim']:.1f}%" if r['aaron_sim'] else 'N/A'
        aaron_r = str(r['aaron_rank']) if r['aaron_rank'] else '>10'
        matched = '✓' if 'Aaron_Guiel' in r['top_match']['name'] else '✗'
        print(f"Age {r['age']:<4} {r['top_match']['name']:<35} "
              f"{r['top_match']['similarity']:>7.1f}% {aaron_s:>11} {aaron_r:>10} {matched}")
    print('='*50)


if __name__ == '__main__':
    main()
    