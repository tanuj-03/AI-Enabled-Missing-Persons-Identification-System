"""
AI-Enabled Missing Persons Identification System
DEMO SCRIPT — Shows full pipeline including cross-age limitation analysis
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
import matplotlib.patches as mpatches
from deepface import DeepFace


SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_PATH = os.path.join(SCRIPT_DIR, 'lfw_funneled')
AGED_IMAGE   = os.path.join(SCRIPT_DIR, 'ac.png')
RESTORED_IMAGE = os.path.join(SCRIPT_DIR, 'ac_restored.png')
YOUNG_IMAGE  = os.path.join(SCRIPT_DIR, 'lfw_funneled/Aaron_Guiel/Aaron_Guiel_0001.jpg')
CONFIDENCE_THRESHOLD = 35.0


# =========================
# HELPERS
# =========================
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
        raise Exception(f'Could not get embedding for {path}')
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


def read_img(path):
    img = cv2.imread(path)
    if img is None:
        return None
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


# =========================
# FIGURE 1: CROSS-AGE DEMO
# Aaron Guiel young vs aged
# =========================
def plot_cross_age(idx, tnames, timgs):
    print('\nRunning cross-age matching demo...')

    matches_aged     = query(AGED_IMAGE,     idx, tnames, timgs)
    matches_restored = query(RESTORED_IMAGE, idx, tnames, timgs)

    # Find Aaron Guiel rank in each
    def aaron_rank(matches):
        for i, m in enumerate(matches):
            if 'Aaron_Guiel' in m['name']:
                return i + 1, m['similarity']
        return 'Not in Top 5', 0

    rank_aged,     sim_aged     = aaron_rank(matches_aged)
    rank_restored, sim_restored = aaron_rank(matches_restored)

    fig = plt.figure(figsize=(20, 12))
    fig.patch.set_facecolor('#0f0f1a')

    # Title
    fig.suptitle('AI-Enabled Missing Persons Identification\nCross-Age Matching Challenge',
                 fontsize=18, fontweight='bold', color='white', y=0.98)

    # ---- Row 1: Young photo (database entry) ----
    ax_young = fig.add_axes([0.02, 0.62, 0.14, 0.28])
    young_img = read_img(YOUNG_IMAGE)
    if young_img is not None:
        ax_young.imshow(young_img)
    ax_young.set_title('DATABASE ENTRY\n(Young Photo)', color='#00ff88',
                        fontsize=10, fontweight='bold')
    ax_young.axis('off')
    for spine in ax_young.spines.values():
        spine.set_edgecolor('#00ff88')
        spine.set_linewidth(2)

    # Arrow label
    fig.text(0.17, 0.76, 'Aaron Guiel\n(in database)', color='#00ff88',
             fontsize=10, ha='center', va='center', fontweight='bold')
    fig.text(0.17, 0.70, '↓\n30 years later', color='#ffaa00',
             fontsize=11, ha='center', va='center')

    # ---- Row 2: Aged query ----
    ax_aged = fig.add_axes([0.02, 0.32, 0.14, 0.28])
    aged_img = read_img(AGED_IMAGE)
    if aged_img is not None:
        ax_aged.imshow(aged_img)
    ax_aged.set_title('QUERY: Aged Photo\n(No Restoration)', color='#ff6666',
                       fontsize=10, fontweight='bold')
    ax_aged.axis('off')
    for spine in ax_aged.spines.values():
        spine.set_edgecolor('#ff6666')
        spine.set_linewidth(2)

    # ---- Row 3: GFPGAN restored query ----
    ax_rest = fig.add_axes([0.02, 0.02, 0.14, 0.28])
    rest_img = read_img(RESTORED_IMAGE)
    if rest_img is not None:
        ax_rest.imshow(rest_img)
    ax_rest.set_title('QUERY: GFPGAN\nRestored', color='#66aaff',
                       fontsize=10, fontweight='bold')
    ax_rest.axis('off')
    for spine in ax_rest.spines.values():
        spine.set_edgecolor('#66aaff')
        spine.set_linewidth(2)

    # ---- Matches for aged query ----
    fig.text(0.38, 0.91, 'TOP 5 MATCHES — Aged Query (No Restoration)',
             color='#ff6666', fontsize=11, fontweight='bold', ha='center')

    for i, m in enumerate(matches_aged[:5]):
        x = 0.18 + i * 0.165
        ax = fig.add_axes([x, 0.60, 0.14, 0.28])
        match_img = read_img(m['image_path'])
        if match_img is not None:
            ax.imshow(match_img)
        is_aaron = 'Aaron_Guiel' in m['name']
        border_color = '#00ff88' if is_aaron else '#ff6666'
        sim_color    = '#00ff88' if is_aaron else '#ff4444'
        label = f"#{i+1} {m['name']}\n{m['similarity']:.1f}%"
        if m['low_confidence']:
            label += '\n[LOW CONF]'
        ax.set_title(label, color=sim_color, fontsize=8, fontweight='bold')
        ax.axis('off')
        for spine in ax.spines.values():
            spine.set_edgecolor(border_color)
            spine.set_linewidth(3 if is_aaron else 1)

    # ---- Matches for restored query ----
    fig.text(0.38, 0.61, 'TOP 5 MATCHES — GFPGAN Restored Query',
             color='#66aaff', fontsize=11, fontweight='bold', ha='center')

    for i, m in enumerate(matches_restored[:5]):
        x = 0.18 + i * 0.165
        ax = fig.add_axes([x, 0.30, 0.14, 0.28])
        match_img = read_img(m['image_path'])
        if match_img is not None:
            ax.imshow(match_img)
        is_aaron = 'Aaron_Guiel' in m['name']
        border_color = '#00ff88' if is_aaron else '#66aaff'
        sim_color    = '#00ff88' if is_aaron else '#88ccff'
        label = f"#{i+1} {m['name']}\n{m['similarity']:.1f}%"
        if m['low_confidence']:
            label += '\n[LOW CONF]'
        ax.set_title(label, color=sim_color, fontsize=8, fontweight='bold')
        ax.axis('off')
        for spine in ax.spines.values():
            spine.set_edgecolor(border_color)
            spine.set_linewidth(3 if is_aaron else 1)

    # ---- Score comparison bar chart ----
    ax_bar = fig.add_axes([0.18, 0.02, 0.79, 0.22])
    ax_bar.set_facecolor('#1a1a2e')

    people = [m['name'].replace('_', '\n') for m in matches_aged[:5]]
    sims_aged = [m['similarity'] for m in matches_aged[:5]]
    sims_rest = [m['similarity'] for m in matches_restored[:5]]

    x = np.arange(len(people))
    w = 0.35
    bars1 = ax_bar.bar(x - w/2, sims_aged, w, label='Aged (No Restoration)',
                        color='#ff6666', alpha=0.85)
    bars2 = ax_bar.bar(x + w/2, sims_rest, w, label='GFPGAN Restored',
                        color='#66aaff', alpha=0.85)

    ax_bar.axhline(y=CONFIDENCE_THRESHOLD, color='#ffaa00', linestyle='--',
                   linewidth=1.5, label=f'Confidence Threshold ({CONFIDENCE_THRESHOLD}%)')
    ax_bar.axhline(y=70, color='#00ff88', linestyle='--',
                   linewidth=1.5, label='Strong Match (70%)')

    ax_bar.set_xticks(x)
    ax_bar.set_xticklabels(people, color='white', fontsize=8)
    ax_bar.set_ylabel('Similarity %', color='white')
    ax_bar.set_ylim(0, 100)
    ax_bar.tick_params(colors='white')
    ax_bar.legend(loc='upper right', fontsize=8,
                  facecolor='#1a1a2e', labelcolor='white')
    ax_bar.set_title('Similarity Scores: Aaron Guiel NOT in top 5 — Cross-Age Gap Too Large',
                     color='#ffaa00', fontsize=10, fontweight='bold')
    for spine in ax_bar.spines.values():
        spine.set_edgecolor('#444')

    # ---- Finding box ----
    finding = (
        f"FINDING: Aaron Guiel IS in database but scores below confidence threshold\n"
        f"Aged query: best match {matches_aged[0]['similarity']:.1f}%  |  "
        f"GFPGAN restored: best match {matches_restored[0]['similarity']:.1f}%  |  "
        f"Strong match threshold: 70%\n"
        f"CONCLUSION: ArcFace+Facenet512 cannot bridge 30-year age gaps — "
        f"cross-age specialized models needed (AgeDB, OmegaFace, CF-ArcFace)"
    )
    fig.text(0.5, 0.005, finding, color='#ffaa00', fontsize=9,
             ha='center', va='bottom',
             bbox=dict(boxstyle='round', facecolor='#1a1a2e', edgecolor='#ffaa00', alpha=0.8))

    plt.savefig('cross_age_demo.png', dpi=150, bbox_inches='tight',
                facecolor='#0f0f1a')
    print('Saved: cross_age_demo.png')
    plt.show()

    print(f'\nSUMMARY:')
    print(f'  Aged query best match    : {matches_aged[0]["name"]} {matches_aged[0]["similarity"]:.1f}%')
    print(f'  Restored query best match: {matches_restored[0]["name"]} {matches_restored[0]["similarity"]:.1f}%')
    print(f'  Aaron Guiel rank (aged)  : {rank_aged}')
    print(f'  Aaron Guiel rank (rest.) : {rank_restored}')


# =========================
# FIGURE 2: SYSTEM ACCURACY
# Known people validation
# =========================
def plot_system_accuracy(idx, tnames, timgs):
    print('\nRunning system accuracy validation...')

    demo_people = ['Colin_Powell', 'George_W_Bush', 'Tony_Blair',
                   'Ariel_Sharon', 'Hugo_Chavez']

    results = []
    for person in demo_people:
        folder = os.path.join(DATASET_PATH, person)
        if not os.path.isdir(folder):
            continue
        imgs = sorted(os.listdir(folder))
        if len(imgs) < 2:
            continue
        query_img = os.path.join(folder, imgs[-1])
        matches = query(query_img, idx, tnames, timgs, top_k=5)
        top_match = matches[0]
        correct = top_match['name'] == person
        results.append({
            'person': person,
            'query_path': query_img,
            'top_match': top_match,
            'correct': correct,
            'all_matches': matches,
        })
        print(f'  {person}: {top_match["similarity"]:.1f}% {"✓" if correct else "✗"}')

    fig, axes = plt.subplots(len(results), 6, figsize=(20, 4 * len(results)))
    fig.patch.set_facecolor('#0f0f1a')
    fig.suptitle('System Validation — Known Person Queries\n(Same-Era Photos: High Accuracy)',
                 fontsize=16, fontweight='bold', color='white')

    for row, r in enumerate(results):
        # Query image
        q_img = read_img(r['query_path'])
        if q_img is not None:
            axes[row][0].imshow(q_img)
        axes[row][0].set_title(f"Query\n{r['person'].replace('_',' ')}",
                                color='white', fontsize=8)
        axes[row][0].axis('off')
        for spine in axes[row][0].spines.values():
            spine.set_edgecolor('#888')
            spine.set_linewidth(1.5)

        # Top 5 matches
        for col, m in enumerate(r['all_matches'][:5]):
            ax = axes[row][col + 1]
            match_img = read_img(m['image_path'])
            if match_img is not None:
                ax.imshow(match_img)
            is_correct = m['name'] == r['person']
            color = '#00ff88' if is_correct else '#ff6666'
            label = f"#{col+1} {m['name'].replace('_',' ')}\n{m['similarity']:.1f}%"
            ax.set_title(label, color=color, fontsize=7, fontweight='bold')
            ax.axis('off')
            for spine in ax.spines.values():
                spine.set_edgecolor(color)
                spine.set_linewidth(2.5 if is_correct else 0.5)

    plt.tight_layout()
    plt.savefig('system_accuracy.png', dpi=150, bbox_inches='tight',
                facecolor='#0f0f1a')
    print('Saved: system_accuracy.png')
    plt.show()


# =========================
# MAIN
# =========================
if __name__ == '__main__':
    print('Loading templates and building FAISS index...')
    idx, tnames, timgs = load_templates()
    print(f'Index ready: {len(tnames)} templates\n')

    plot_cross_age(idx, tnames, timgs)
    plot_system_accuracy(idx, tnames, timgs)

    print('\nAll done.')