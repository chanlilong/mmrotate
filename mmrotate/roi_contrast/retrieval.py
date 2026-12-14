# Copyright (c) OpenMMLab. All rights reserved.
"""Retrieval measures on box vectors: what GUIDE.md step 1 asks to judge an embedding by.

Every measure leaves the boxes of the query's own image out of the gallery: neighbours in
the same scene are easy and say little about a class.
"""

from __future__ import annotations

import torch
from torch import Tensor

from .losses import class_cosines, effective_rank


def macro_mean(values: Tensor, labels: Tensor, classes: Tensor) -> float:
    """Mean over ``classes`` of the mean of ``values`` over that class's rows (NaN skipped)."""
    per_class = []
    for c in classes.tolist():
        v = values[(labels == c) & ~torch.isnan(values)]
        if len(v):
            per_class.append(v.mean())
    return float(torch.stack(per_class).mean()) if per_class else float('nan')


def retrieval_rows(
    vectors: Tensor, labels: Tensor, images: Tensor, queries: Tensor | None = None, chunk: int = 512
) -> dict[str, Tensor]:
    """Per query: MAP@R, R-Precision, 1-NN hit and 5-NN vote hit.

    ``R`` is the number of gallery boxes of the query's class (Musgrave et al., ECCV 2020):
    MAP@R is the mean of the precision at every hit within the first ``R`` results, counted
    over ``R``. A query without such a box gets NaN.

    Args:
        vectors: ``[N, D]`` unit vectors: the gallery.
        labels: ``[N]`` classes.
        images: ``[N]`` image index of every box.
        queries: ``[N, D]`` vectors to query with instead of ``vectors`` (the same boxes,
            e.g. redrawn loosely); row ``i`` still leaves image ``images[i]`` out.
        chunk: Queries per step.
    """
    n = vectors.shape[0]
    queries = vectors if queries is None else queries
    out = {k: [] for k in ('map_r', 'r_precision', 'knn1', 'knn5')}
    num_classes = int(labels.max()) + 1
    ranks = torch.arange(1, n + 1, device=vectors.device, dtype=torch.float32)
    for start in range(0, n, chunk):
        idx = torch.arange(start, min(n, start + chunk), device=vectors.device)
        sim = queries[idx] @ vectors.T
        sim[images[idx][:, None] == images[None, :]] = float('-inf')
        order = torch.argsort(sim, dim=1, descending=True)
        usable = torch.isfinite(torch.gather(sim, 1, order))
        ranked = labels[order]
        hit = (ranked == labels[idx][:, None]) & usable
        r = hit.sum(dim=1)
        within = ranks[None, :] <= r[:, None]
        precision = hit.cumsum(dim=1) / ranks[None, :]
        nan = torch.full((len(idx),), float('nan'), device=vectors.device)
        has = r > 0
        out['map_r'].append(
            torch.where(has, (precision * (hit & within)).sum(dim=1) / r.clamp(min=1), nan)
        )
        out['r_precision'].append(torch.where(has, (hit & within).sum(dim=1) / r.clamp(min=1), nan))
        out['knn1'].append(torch.where(has, hit[:, 0].float(), nan))
        # Majority of the five nearest; a tie goes to the nearest of the tied classes.
        top = ranked[:, :5]
        votes = torch.zeros(len(idx), num_classes, device=vectors.device)
        weight = usable[:, :5].float() * (1 + 1e-3 * torch.arange(5, 0, -1, device=vectors.device))
        votes.scatter_add_(1, top, weight)
        out['knn5'].append(torch.where(has, (votes.argmax(dim=1) == labels[idx]).float(), nan))
    return {k: torch.cat(v) for k, v in out.items()}


def prototype_rows(
    vectors: Tensor,
    labels: Tensor,
    images: Tensor,
    queries: Tensor | None = None,
    folds: int = 5,
    min_examples: int = 3,
) -> dict[str, Tensor]:
    """Per box: is its class the nearest prototype (``proto1``), or among the three nearest.

    The qgis_annotations class picker ranks classes by the cosine to their prototype, the
    unit mean of the class's example vectors. Folds are by image: a box is scored against
    prototypes built from the other folds. A box whose class has no prototype gets NaN.
    """
    n = vectors.shape[0]
    queries = vectors if queries is None else queries
    num_classes = int(labels.max()) + 1
    fold = images % folds
    top1 = torch.full((n,), float('nan'), device=vectors.device)
    top3 = top1.clone()
    for f in range(folds):
        test, train = fold == f, fold != f
        if not test.any() or not train.any():
            continue
        onehot = torch.nn.functional.one_hot(labels[train], num_classes).float()
        counts = onehot.sum(dim=0)
        protos = torch.nn.functional.normalize(onehot.T @ vectors[train], dim=1)
        scores = queries[test] @ protos.T
        scores[:, counts < min_examples] = float('-inf')
        order = torch.argsort(scores, dim=1, descending=True)
        lab = labels[test]
        known = counts[lab] >= min_examples
        nan = torch.full((int(test.sum()),), float('nan'), device=vectors.device)
        top1[test] = torch.where(known, (order[:, 0] == lab).float(), nan)
        top3[test] = torch.where(known, (order[:, :3] == lab[:, None]).any(dim=1).float(), nan)
    return {'proto1': top1, 'proto3': top3}


def summarise(
    vectors: Tensor,
    labels: Tensor,
    images: Tensor,
    sizes: Tensor,
    loose: Tensor | None = None,
    novel: tuple[int, ...] = (),
    size_edges: tuple[float, ...] = (16.0, 32.0),
) -> dict[str, float]:
    """All the measures of one set of box vectors, macro-averaged over classes.

    Args:
        vectors: ``[N, D]`` unit box vectors.
        labels, images: Class and image index of every box.
        sizes: ``sqrt(w * h)`` of every box, in px.
        loose: Vectors of the same boxes redrawn loosely (box jitter): queried against the
            clean gallery, as an annotator's box is.
        novel: Classes the model was not given labels of. Their measures are reported
            apart (``novel_*``) from the others' (``seen_*``).
        size_edges: Edges of the box-size buckets of ``knn1``.
    """
    rows = {**retrieval_rows(vectors, labels, images), **prototype_rows(vectors, labels, images)}
    classes = labels.unique()
    out = {k: macro_mean(v, labels, classes) for k, v in rows.items()}
    if novel:
        is_novel = torch.isin(classes, torch.tensor(novel, device=classes.device))
        for name, group in (('novel', classes[is_novel]), ('seen', classes[~is_novel])):
            for k in ('map_r', 'knn1', 'proto1'):
                out[f'{name}_{k}'] = macro_mean(rows[k], labels, group)
    edges = torch.tensor(size_edges, device=sizes.device)
    bucket = torch.bucketize(sizes, edges)
    between = [f'{a:g}-{b:g}' for a, b in zip(size_edges[:-1], size_edges[1:], strict=True)]
    names = [f'<{size_edges[0]:g}', *between, f'>={size_edges[-1]:g}']
    for b, name in enumerate(names):
        sel = (bucket == b) & ~torch.isnan(rows['knn1'])
        out[f'knn1_size{name}'] = float(rows['knn1'][sel].mean()) if sel.any() else float('nan')
    if loose is not None:
        out['loose_cos'] = float((vectors * loose).sum(dim=1).mean())
        out['loose_knn1'] = macro_mean(
            retrieval_rows(vectors, labels, images, queries=loose)['knn1'], labels, classes
        )
        out['loose_proto1'] = macro_mean(
            prototype_rows(vectors, labels, images, queries=loose)['proto1'], labels, classes
        )
    same, other = class_cosines(vectors[:4000], labels[:4000])
    out['cos_same'], out['cos_other'] = float(same), float(other)
    out['eff_rank'] = float(effective_rank(vectors[:8000]))
    out['boxes'] = float(len(vectors))
    for c in classes.tolist():
        out[f'class{c}_knn1'] = macro_mean(rows['knn1'], labels, torch.tensor([c]))
        out[f'class{c}_n'] = float((labels == c).sum())
    return out
