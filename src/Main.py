"""
AI-Enabled Missing Persons Identification System

Vision:
  Database = young/original photos of persons
  Query    = current/aged/degraded photo of same person
  Output   = matched identity from database

Pipeline:
  1. Pre-restored query image (via separate GFPGAN script)
  2. ArcFace + Facenet512 ensemble embedding (with flip TTA)
  3. FAISS cosine search against per-person templates
  4. Results ranked by similarity with confidence threshold

Note: GFPGAN runs separately via test_gfpgan.py to avoid
      memory conflict with TensorFlow in the same process.

Usage:
  Step 1: python3 test_gfpgan.py   (restore ac.png → ac_restored.png)
  Step 2: python3 Main.py          (run full pipeline)
"""
import os
os.environ['TF_USE_LEGACY_KERAS'] = '1'
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

import sys
import pickle
import random
import traceback

import cv2
import numpy as np
import faiss
import matplotlib.pyplot as plt
from deepface import DeepFace
import tensorflow as tf


# =========================
# CONFIG
# =========================
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

DATASET_PATH    = os.path.join(SCRIPT_DIR, 'lfw_funneled')
EMBEDDINGS_FILE = os.path.join(SCRIPT_DIR, 'embeddings_ensemble.pkl')
TEMPLATES_FILE  = os.path.join(SCRIPT_DIR, 'templates_ensemble.pkl')
TEST_IMAGE      = os.path.join(SCRIPT_DIR, 'ac.png')
TEST_IMAGE_RESTORED = os.path.join(SCRIPT_DIR, 'ac_restored.png')

MODELS   = ['ArcFace', 'Facenet512']
DETECTOR = 'retinaface'

CONFIDENCE_THRESHOLD      = 35.0
TOP_K_PER_PERSON_FOR_MEAN = 3


# =========================
# GPU CHECK
# =========================
def check_env():
    print(f'Python      : {sys.version.split()[0]}')
    print(f'TensorFlow  : {tf.__version__}')
    gpus = tf.config.list_physical_devices('GPU')
    print(f'GPU         : {gpus if gpus else "CPU only (fine for queries)"}')
    print()


# =========================
# EMBEDDING
# =========================
def get_ensemble_embedding(img_path, models=MODELS, use_flip_tta=True):
    parts = []
    for model in models:
        print(f'  [{model}] computing embedding...')
        rep = None
        for detector in [DETECTOR, 'opencv', 'mtcnn']:
            try:
                rep = DeepFace.represent(
                    img_path=img_path,
                    model_name=model,
                    detector_backend=detector,
                    enforce_detection=True,
                    align=True,
                )[0]
                break
            except Exception:
                continue
        if rep is None:
            raise Exception(f'No face detected in {img_path}')

        emb = np.array(rep['embedding'], dtype='float32')

        if use_flip_tta:
            img = cv2.imread(img_path)
            if img is not None:
                try:
                    rep_flip = DeepFace.represent(
                        img_path=cv2.flip(img, 1),
                        model_name=model,
                        detector_backend=detector,
                        enforce_detection=False,
                        align=True,
                    )[0]
                    emb = (emb + np.array(rep_flip['embedding'], dtype='float32')) / 2.0
                    print(f'  [{model}] flip TTA applied.')
                except Exception:
                    pass

        emb /= (np.linalg.norm(emb) + 1e-10)
        parts.append(emb)

    full = np.concatenate(parts).astype('float32')
    full /= (np.linalg.norm(full) + 1e-10)
    return full


# =========================
# LOAD DATA
# =========================
def load_embeddings():
    print('Loading embeddings...')
    with open(EMBEDDINGS_FILE, 'rb') as f:
        embeddings, labels, image_paths = pickle.load(f)
    return np.array(embeddings, dtype='float32'), labels, image_paths


def load_templates():
    print('Loading templates...')
    with open(TEMPLATES_FILE, 'rb') as f:
        template_vectors, template_names, template_imgs = pickle.load(f)
    return np.array(template_vectors, dtype='float32'), template_names, template_imgs


# =========================
# QUERY
# =========================
def find_person(query_image, top_k=5, index_templates=None,
                template_names=None, template_imgs=None):
    try:
        print(f'\nComputing embedding for: {os.path.basename(query_image)}')
        q = get_ensemble_embedding(query_image, use_flip_tta=True)
    except Exception as e:
        print(f'Embedding failed: {e}')
        traceback.print_exc()
        return []

    q = q.reshape(1, -1).astype('float32')
    faiss.normalize_L2(q)
    sims, idxs = index_templates.search(q, top_k)
    return [{
        'name': template_names[idx],
        'similarity': float(sim) * 100,
        'image_path': template_imgs[idx],
        'low_confidence': float(sim) * 100 < CONFIDENCE_THRESHOLD,
    } for sim, idx in zip(sims[0], idxs[0])]


def print_results(matches):
    if not matches:
        print('No matches.')
        return
    print('\nTOP MATCHES:')
    for i, m in enumerate(matches, 1):
        flag = '  [LOW CONFIDENCE]' if m['low_confidence'] else ''
        print(f"  {i}. {m['name']:<35s}  {m['similarity']:6.2f}%{flag}")


# =========================
# VISUALISATION
# =========================
def show_before_after(query_path, restored_path, matches_before, matches_after):
    fig, axes = plt.subplots(2, 6, figsize=(20, 8))
    fig.suptitle('Missing Person Identification — Original vs GFPGAN Restored',
                 fontsize=14, fontweight='bold')

    # Row 1: original
    axes[0][0].set_ylabel('ORIGINAL\nQUERY', fontsize=11,
                           fontweight='bold', rotation=0, labelpad=70)
    axes[0][0].imshow(cv2.cvtColor(cv2.imread(query_path), cv2.COLOR_BGR2RGB))
    axes[0][0].set_title('Query (Original)', fontsize=9)
    axes[0][0].axis('off')

    for i in range(5):
        if i < len(matches_before):
            m = matches_before[i]
            if os.path.exists(m['image_path']):
                axes[0][i+1].imshow(cv2.cvtColor(cv2.imread(m['image_path']), cv2.COLOR_BGR2RGB))
            label = f"{m['name']}\n{m['similarity']:.1f}%"
            if m['low_confidence']: label += '\n[low conf]'
            axes[0][i+1].set_title(label, fontsize=8)
        axes[0][i+1].axis('off')

    # Row 2: restored
    axes[1][0].set_ylabel('GFPGAN\nRESTORED', fontsize=11,
                           fontweight='bold', rotation=0, labelpad=70)
    axes[1][0].imshow(cv2.cvtColor(cv2.imread(restored_path), cv2.COLOR_BGR2RGB))
    axes[1][0].set_title('Query (Restored)', fontsize=9)
    axes[1][0].axis('off')

    for i in range(5):
        if i < len(matches_after):
            m = matches_after[i]
            if os.path.exists(m['image_path']):
                axes[1][i+1].imshow(cv2.cvtColor(cv2.imread(m['image_path']), cv2.COLOR_BGR2RGB))
            label = f"{m['name']}\n{m['similarity']:.1f}%"
            if m['low_confidence']: label += '\n[low conf]'
            axes[1][i+1].set_title(label, fontsize=8)
        axes[1][i+1].axis('off')

    plt.tight_layout()


def show_matches(title, query_path, matches):
    if not os.path.exists(query_path):
        print(f'Query image not found: {query_path}')
        return
    q = cv2.cvtColor(cv2.imread(query_path), cv2.COLOR_BGR2RGB)
    n = len(matches)
    fig, axes = plt.subplots(1, n + 1, figsize=(3 * (n + 1), 4))
    fig.suptitle(title, fontsize=13, fontweight='bold')
    if n == 0:
        axes = [axes]
    axes[0].imshow(q)
    axes[0].set_title('Query')
    axes[0].axis('off')
    for i, m in enumerate(matches):
        if os.path.exists(m['image_path']):
            axes[i+1].imshow(cv2.cvtColor(cv2.imread(m['image_path']), cv2.COLOR_BGR2RGB))
        else:
            axes[i+1].text(0.5, 0.5, 'Not\nFound', ha='center', va='center')
        label = f"{m['name']}\n{m['similarity']:.1f}%"
        if m['low_confidence']: label += '\n[low conf]'
        axes[i+1].set_title(label, fontsize=9)
        axes[i+1].axis('off')
    plt.tight_layout()


# =========================
# EVALUATION
# =========================
def evaluate(labels, image_paths, index_templates, template_names, template_imgs, n=50):
    print(f'\nEvaluating on {n} held-out identities...')
    random.seed(42)
    people = list(set(p for p in labels if labels.count(p) >= 2))
    random.shuffle(people)

    top1, top5, total, skipped = 0, 0, 0, 0
    for person in people[:n]:
        imgs = [ip for ip, lb in zip(image_paths, labels) if lb == person]
        held = imgs[-1]
        if not os.path.exists(held):
            continue
        matches = find_person(held, top_k=5, index_templates=index_templates,
                              template_names=template_names, template_imgs=template_imgs)
        if not matches:
            skipped += 1
            continue
        names = [m['name'] for m in matches]
        if names[0] == person: top1 += 1
        if person in names:    top5 += 1
        total += 1
        if total % 10 == 0:
            print(f'  {total}/{n} done...')

    print(f'\n{"="*40}')
    print(f'EVALUATION RESULTS')
    print(f'{"="*40}')
    print(f'Identities tested : {total}')
    print(f'Skipped           : {skipped}')
    print(f'Top-1 accuracy    : {100*top1/total:.1f}%')
    print(f'Top-5 accuracy    : {100*top5/total:.1f}%')
    print(f'{"="*40}')


# =========================
# MAIN
# =========================
def main():
    check_env()

    embeddings, labels, image_paths = load_embeddings()
    template_vectors, template_names, template_imgs = load_templates()

    faiss.normalize_L2(embeddings)
    faiss.normalize_L2(template_vectors)

    print(f'{len(embeddings)} embeddings across {len(set(labels))} identities')
    print(f'{len(template_names)} person templates\n')

    dim = template_vectors.shape[1]
    index_templates = faiss.IndexFlatIP(dim)
    index_templates.add(template_vectors)
    print('FAISS index ready.\n')

    # =============================================
    # TEST 1: ORIGINAL vs GFPGAN RESTORED
    # =============================================
    if os.path.exists(TEST_IMAGE):
        print('=' * 60)
        print('TEST 1: ORIGINAL vs GFPGAN RESTORED QUERY')
        print('=' * 60)

        print('\n--- Query: Original (ac.png) ---')
        matches_before = find_person(
            TEST_IMAGE, top_k=5,
            index_templates=index_templates,
            template_names=template_names,
            template_imgs=template_imgs,
        )
        print_results(matches_before)

        if os.path.exists(TEST_IMAGE_RESTORED):
            print('\n--- Query: GFPGAN Restored (ac_restored.png) ---')
            matches_after = find_person(
                TEST_IMAGE_RESTORED, top_k=5,
                index_templates=index_templates,
                template_names=template_names,
                template_imgs=template_imgs,
            )
            print_results(matches_after)

            best_before = matches_before[0]['similarity'] if matches_before else 0
            best_after  = matches_after[0]['similarity']  if matches_after  else 0
            diff = best_after - best_before
            print(f'\nScore change: {best_before:.1f}% → {best_after:.1f}% '
                  f'({"+" if diff >= 0 else ""}{diff:.1f}%)')

            show_before_after(TEST_IMAGE, TEST_IMAGE_RESTORED, matches_before, matches_after)
        else:
            print(f'\nac_restored.png not found — run test_gfpgan.py first.')
            show_matches('TEST 1 (Original only)', TEST_IMAGE, matches_before)
    else:
        print(f'ac.png not found — skipping TEST 1.')

    # =============================================
    # TEST 2: KNOWN PEOPLE
    # =============================================
    print('\n' + '=' * 60)
    print('TEST 2: KNOWN PERSON QUERIES (system validation)')
    print('=' * 60)

    demo_people = ['Colin_Powell', 'George_W_Bush', 'Tony_Blair',
                   'Ariel_Sharon', 'Hugo_Chavez']

    for person in demo_people:
        person_folder = os.path.join(DATASET_PATH, person)
        if not os.path.isdir(person_folder):
            print(f'\n{person} — not found, skipping')
            continue
        imgs = sorted(os.listdir(person_folder))
        if len(imgs) < 2:
            print(f'\n{person} — only 1 image, skipping')
            continue
        query_img = os.path.join(person_folder, imgs[-1])
        print(f'\nQuery: {person}')
        matches = find_person(
            query_img, top_k=5,
            index_templates=index_templates,
            template_names=template_names,
            template_imgs=template_imgs,
        )
        print_results(matches)
        show_matches(f'{person} (Should Match)', query_img, matches)

    # =============================================
    # TEST 3: EVALUATION
    # =============================================
    print('\n' + '=' * 60)
    print('TEST 3: EVALUATION (50 identities)')
    print('=' * 60)
    evaluate(labels, image_paths, index_templates, template_names, template_imgs, n=50)

    plt.show()


if __name__ == '__main__':
    main()