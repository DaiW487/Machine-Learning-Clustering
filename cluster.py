import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os

path = '/home/wdai/dw/TrajectoryData_students003/students003.txt'
out_dir = './clustering_results/v1'
if not os.path.exists(out_dir):
    os.makedirs(out_dir, exist_ok=True)
img_dir = os.path.join(out_dir, 'combined_frames')
if not os.path.exists(img_dir):
    os.makedirs(img_dir, exist_ok=True)

raw = pd.read_csv(path, sep='\s+', names=['t', 'id', 'x', 'y'])
ts = sorted(raw['t'].unique())

def norm(data):
    mu = np.mean(data, axis=0)
    sd = np.std(data, axis=0)
    return (data - mu) / (sd + 1e-8)

def my_kmeans(X, k=5, max_iter=10):
    idx = np.random.choice(len(X), k, replace=False)
    cents = X[idx]
    for _ in range(max_iter):
        dists = np.sqrt(((X[:, np.newaxis] - cents)**2).sum(axis=2))
        labs = np.argmin(dists, axis=1)
        new_cents = np.array([X[labs == i].mean(axis=0) if len(X[labs == i]) > 0 else cents[i] for i in range(k)])
        if np.all(cents == new_cents):
            break
        cents = new_cents
    return labs

def my_dbscan(X, eps=0.5, min_pts=2):
    n = len(X)
    labs = np.full(n, -1)
    c_id = 0
    dists = np.sqrt(((X[:, np.newaxis] - X)**2).sum(axis=2))
    
    for i in range(n):
        if labs[i] != -1: continue
        nb = np.where(dists[i] <= eps)[0]
        if len(nb) < min_pts: continue
        
        labs[i] = c_id
        q = list(nb)
        while q:
            m = q.pop(0)
            if labs[m] == -1 or labs[m] == -1:
                labs[m] = c_id
                nb_m = np.where(dists[m] <= eps)[0]
                if len(nb_m) >= min_pts:
                    for n_i in nb_m:
                        if labs[n_i] == -1:
                            q.append(n_i)
        c_id += 1
    return labs

def my_agglo(X, dist_thr=1.5):
    n = len(X)
    labs = np.arange(n)
    dists = np.sqrt(((X[:, np.newaxis] - X)**2).sum(axis=2))
    np.fill_diagonal(dists, np.inf)
    
    while True:
        min_d = np.min(dists)
        if min_d > dist_thr: break
        
        idx = np.unravel_index(np.argmin(dists), dists.shape)
        i, j = idx
        root_i, root_j = labs[i], labs[j]
        if root_i != root_j:
            labs[labs == root_j] = root_i
            
        dists[i, j] = dists[j, i] = np.inf
        if len(np.unique(labs)) <= 1: break
            
    u_labs = np.unique(labs)
    map_dict = {old: new for new, old in enumerate(u_labs)}
    return np.array([map_dict[x] for x in labs])

def process(f_idx):
    sub = raw[raw['t'] == f_idx].copy()
    pts = sub[['x', 'y']].values
    if len(pts) < 2: return
    
    pts_n = norm(pts)
    l1 = my_kmeans(pts_n, k=min(len(pts), 5))
    l2 = my_dbscan(pts_n, eps=0.5, min_pts=2)
    l3 = my_agglo(pts_n, dist_thr=1.5)

    fig, axs = plt.subplots(1, 3, figsize=(18, 5))
    fig.suptitle(f'Frame: {int(f_idx)}')
    
    titles = ['K-Means', 'DBSCAN', 'Hierarchical']
    results = [l1, l2, l3]
    
    for i in range(3):
        axs[i].scatter(pts[:, 0], pts[:, 1], c=results[i], cmap='tab10', s=80, edgecolors='black')
        for k, row in enumerate(sub.values):
            axs[i].annotate(int(row[1]), (row[2], row[3]), size=7)
        axs[i].set_title(titles[i])
        axs[i].grid(True, alpha=0.3)

    s_path = os.path.join(img_dir, f'frame_{int(f_idx):04d}.png')
    plt.tight_layout()
    plt.savefig(s_path)
    plt.close()

for i, f in enumerate(ts):
    if i % 20 == 0:
        print(f"Step: {i}/{len(ts)}")
    process(f)
