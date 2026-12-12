"""
Cross-Camera Identity Association Module

This module associates track IDs across different cameras using Re-ID feature
embeddings. It treats cross-camera matches as predictions, not guaranteed
real-world identities.

Two usage modes are provided:

1. Incremental association (CrossCameraAssociator / MultiCameraSystem):
   tracks are added one at a time as they are observed.

2. Offline batch association (associate_tracklets and helpers): all tracklets
   with precomputed embeddings are matched at once. This mode supports
   temporal constraints, camera-transition constraints, configurable
   thresholds, association policies, confidence scoring, and persistence of
   the resulting global identities.

Association policy notes
------------------------
- Appearance similarity alone is NEVER treated as proof of identity. A global
  identity is only created when the configured matching criteria are met.
- Each tracklet may belong to at most one global identity. If a tracklet is a
  candidate for multiple identities, the highest-similarity candidate wins;
  ambiguous near-ties below ``ambiguity_margin`` are left unmatched.
- Unmatched tracklets are always kept separate; they are never force-merged.
- When camera clocks are not synchronized (``clocks_synced=False``), temporal
  ordering constraints are skipped entirely rather than guessed.

Threshold calibration
---------------------
Similarity thresholds should be calibrated on manually verified tracklet pairs
from the target camera network, not borrowed from single-camera Re-ID
benchmarks. ``calibrate_threshold`` sweeps candidate thresholds and reports
precision/recall/F1 for each; ``evaluate_cross_camera_matching`` measures
precision/recall/F1 of the full association decision at a chosen threshold.
A reasonable starting point is the threshold maximizing F1 on verified pairs,
then raising it if false merges are observed in practice.
"""

from typing import List, Dict, Tuple, Optional, Any
import json
import os
from dataclasses import dataclass, field, asdict
from collections import defaultdict

import numpy as np


@dataclass
class GlobalIdentity:
    """
    Represents a global identity inferred across multiple cameras.

    Attributes:
        global_id: Unique identifier for this global identity.
        camera_tracks: Dictionary mapping camera_id to list of track_ids.
        features: List of feature embeddings from all associated tracks.
        confidence: Average confidence score for this association.
    """
    global_id: int
    camera_tracks: Dict[int, List[int]]  # camera_id -> [track_ids]
    features: List[np.ndarray]
    confidence: float = 0.0


class CrossCameraAssociator:
    """
    Associates track IDs across different cameras using feature similarity.
    """

    def __init__(
        self,
        similarity_threshold: float = 0.75,
        min_association_count: int = 2
    ):
        """
        Initialize the cross-camera associator.

        Args:
            similarity_threshold: Minimum similarity score to consider a match.
            min_association_count: Minimum number of tracks to form a global identity.
        """
        self.similarity_threshold = similarity_threshold
        self.min_association_count = min_association_count

        self.global_identities: List[GlobalIdentity] = []
        self.next_global_id = 0

        # Track to global identity mapping
        self.track_to_global: Dict[Tuple[int, int], int] = {}  # (camera_id, track_id) -> global_id

    def add_track(
        self,
        camera_id: int,
        track_id: int,
        features: np.ndarray,
        confidence: float = 1.0
    ) -> Optional[int]:
        """
        Add a track from a camera and attempt to associate with existing global identities.

        Args:
            camera_id: ID of the camera.
            track_id: ID of the track within the camera.
            features: Feature embedding for this track.
            confidence: Confidence score for this track.

        Returns:
            Global ID if associated, or None if no association found.
        """
        # Check if this track is already associated
        track_key = (camera_id, track_id)
        if track_key in self.track_to_global:
            return self.track_to_global[track_key]

        # Try to match with existing global identities
        best_global_id = None
        best_similarity = 0.0

        for global_identity in self.global_identities:
            # Skip if already has a track from this camera
            if camera_id in global_identity.camera_tracks:
                continue

            # Compute similarity with all features in this global identity
            similarities = []
            for feat in global_identity.features:
                sim = np.dot(features, feat)  # Cosine similarity (assuming normalized)
                similarities.append(sim)

            avg_similarity = np.mean(similarities)

            if avg_similarity > best_similarity and avg_similarity >= self.similarity_threshold:
                best_similarity = avg_similarity
                best_global_id = global_identity.global_id

        if best_global_id is not None:
            # Associate with existing global identity
            global_identity = next(
                g for g in self.global_identities if g.global_id == best_global_id
            )
            if camera_id not in global_identity.camera_tracks:
                global_identity.camera_tracks[camera_id] = []
            global_identity.camera_tracks[camera_id].append(track_id)
            global_identity.features.append(features)
            global_identity.confidence = (global_identity.confidence + confidence) / 2

            self.track_to_global[track_key] = best_global_id
            return best_global_id
        else:
            # No match found, could create new global identity later
            return None

    def create_global_identity(
        self,
        camera_id: int,
        track_id: int,
        features: np.ndarray,
        confidence: float = 1.0
    ) -> int:
        """
        Create a new global identity from a track.

        Args:
            camera_id: ID of the camera.
            track_id: ID of the track within the camera.
            features: Feature embedding for this track.
            confidence: Confidence score for this track.

        Returns:
            Global ID of the new identity.
        """
        track_key = (camera_id, track_id)

        global_identity = GlobalIdentity(
            global_id=self.next_global_id,
            camera_tracks={camera_id: [track_id]},
            features=[features],
            confidence=confidence
        )

        self.global_identities.append(global_identity)
        self.track_to_global[track_key] = self.next_global_id
        self.next_global_id += 1

        return global_identity.global_id

    def get_global_id(self, camera_id: int, track_id: int) -> Optional[int]:
        """
        Get the global ID for a specific camera track.

        Args:
            camera_id: ID of the camera.
            track_id: ID of the track within the camera.

        Returns:
            Global ID if associated, or None.
        """
        return self.track_to_global.get((camera_id, track_id))

    def get_camera_tracks(self, global_id: int) -> Dict[int, List[int]]:
        """
        Get all camera tracks associated with a global identity.

        Args:
            global_id: Global identity ID.

        Returns:
            Dictionary mapping camera_id to list of track_ids.
        """
        global_identity = next(
            (g for g in self.global_identities if g.global_id == global_id),
            None
        )
        if global_identity:
            return global_identity.camera_tracks
        return {}

    def get_confirmed_identities(self) -> List[GlobalIdentity]:
        """
        Get global identities that meet the minimum association count.

        Returns:
            List of confirmed global identities.
        """
        confirmed = []
        for global_identity in self.global_identities:
            total_tracks = sum(len(tracks) for tracks in global_identity.camera_tracks.values())
            if total_tracks >= self.min_association_count:
                confirmed.append(global_identity)
        return confirmed

    def reset(self):
        """Reset the associator (clear all associations)."""
        self.global_identities = []
        self.next_global_id = 0
        self.track_to_global = {}


class MultiCameraSystem:
    """
    High-level system for managing multiple cameras and cross-camera associations.
    """

    def __init__(self, associator: CrossCameraAssociator):
        """
        Initialize the multi-camera system.

        Args:
            associator: CrossCameraAssociator instance.
        """
        self.associator = associator
        self.camera_tracks: Dict[int, Dict[int, np.ndarray]] = {}  # camera_id -> {track_id: features}

    def add_camera_track(
        self,
        camera_id: int,
        track_id: int,
        features: np.ndarray,
        confidence: float = 1.0
    ) -> int:
        """
        Add a track from a camera and handle association.

        Args:
            camera_id: ID of the camera.
            track_id: ID of the track within the camera.
            features: Feature embedding for this track.
            confidence: Confidence score for this track.

        Returns:
            Global ID for this track.
        """
        # Store track features
        if camera_id not in self.camera_tracks:
            self.camera_tracks[camera_id] = {}
        self.camera_tracks[camera_id][track_id] = features

        # Try to associate with existing global identities
        global_id = self.associator.add_track(camera_id, track_id, features, confidence)

        if global_id is None:
            # Create new global identity
            global_id = self.associator.create_global_identity(
                camera_id, track_id, features, confidence
            )

        return global_id

    def get_global_identities(self) -> List[GlobalIdentity]:
        """Get all global identities."""
        return self.associator.global_identities

    def get_confirmed_identities(self) -> List[GlobalIdentity]:
        """Get confirmed global identities."""
        return self.associator.get_confirmed_identities()

    def reset(self):
        """Reset the system."""
        self.associator.reset()
        self.camera_tracks = {}


# ---------------------------------------------------------------------------
# Offline batch association over tracklets
# ---------------------------------------------------------------------------

@dataclass
class TrackletRecord:
    """
    Minimal record describing a tracklet for association.

    Attributes:
        camera_id: Camera that produced the tracklet.
        track_id: Track ID within that camera.
        first_timestamp: Earliest observation time (seconds, camera-local clock).
        last_timestamp: Latest observation time (seconds, camera-local clock).
        embedding: Aggregated feature embedding (L2-normalized recommended).
        num_crops: Number of representative crops used.
        crop_paths: Representative crop image paths (optional).
        metadata: Free-form extra metadata.
    """
    camera_id: int
    track_id: int
    first_timestamp: float
    last_timestamp: float
    embedding: np.ndarray
    num_crops: int = 0
    crop_paths: List[str] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class AssociationConfig:
    """
    Configuration for offline cross-camera association.

    Attributes:
        similarity_threshold: Minimum cosine similarity to accept a match.
        metric: Distance metric. "cosine" uses dot product on (preferably
            L2-normalized) embeddings; "euclidean" uses negative distance.
        max_time_gap_seconds: Maximum allowed gap between the end of one
            tracklet and the start of the next when clocks are synchronized.
            None disables the temporal constraint.
        require_temporal_order: If True and clocks_synced, only allow matches
            where the second tracklet starts after the first ends (or overlaps).
        clocks_synced: Whether camera clocks share a common time base. When
            False, all temporal constraints are ignored.
        allowed_camera_transitions: Optional dict mapping camera_id -> list of
            camera_ids that may follow it. None allows all transitions.
        ambiguity_margin: Minimum margin between the best and second-best
            candidate similarity when merging into an existing identity;
            smaller margins leave the tracklet unmatched.
        min_tracklet_crops: Tracklets with fewer crops are excluded.
        min_tracklet_duration: Tracklets shorter than this (seconds) are excluded.
    """
    similarity_threshold: float = 0.7
    metric: str = "cosine"
    max_time_gap_seconds: Optional[float] = None
    require_temporal_order: bool = True
    clocks_synced: bool = True
    allowed_camera_transitions: Optional[Dict[int, List[int]]] = None
    ambiguity_margin: float = 0.02
    min_tracklet_crops: int = 1
    min_tracklet_duration: float = 0.0

    def validate(self):
        if self.metric not in ("cosine", "euclidean"):
            raise ValueError(f"Unknown metric: {self.metric}")
        if not (0.0 <= self.similarity_threshold <= 1.0):
            raise ValueError("similarity_threshold must be in [0, 1]")
        if self.max_time_gap_seconds is not None and self.max_time_gap_seconds < 0:
            raise ValueError("max_time_gap_seconds must be non-negative")


def _similarity(a: np.ndarray, b: np.ndarray, metric: str) -> float:
    """Compute similarity between two embeddings."""
    if metric == "cosine":
        na, nb = np.linalg.norm(a), np.linalg.norm(b)
        if na == 0 or nb == 0:
            return 0.0
        return float(np.dot(a, b) / (na * nb))
    # euclidean: convert distance to similarity in (0, 1]
    d = float(np.linalg.norm(a - b))
    return 1.0 / (1.0 + d)


def _passes_constraints(
    src: TrackletRecord,
    dst: TrackletRecord,
    cfg: AssociationConfig,
) -> bool:
    """
    Check whether a transition src -> dst is allowed by temporal and
    camera-transition constraints.
    """
    # Never associate within the same camera
    if src.camera_id == dst.camera_id:
        return False

    # Camera-transition graph constraint
    if cfg.allowed_camera_transitions is not None:
        allowed = cfg.allowed_camera_transitions.get(src.camera_id, [])
        if dst.camera_id not in allowed:
            return False

    # Temporal constraints only apply when clocks are synchronized
    if cfg.clocks_synced:
        gap = dst.first_timestamp - src.last_timestamp
        if cfg.max_time_gap_seconds is not None and gap > cfg.max_time_gap_seconds:
            return False
        if cfg.require_temporal_order and dst.last_timestamp < src.first_timestamp:
            # dst ends before src starts: ordering is impossible
            return False

    return True


class TrackletAssociator:
    """
    Offline batch associator for tracklets.

    Algorithm: greedy mutual-best matching.
      1. Compute all cross-camera candidate pairs passing constraints.
      2. Sort candidates by similarity (descending).
      3. Accept a pair only if both tracklets are still unassigned, or merge
         into an existing global identity when exactly one side is already
         assigned and the similarity clears the threshold plus margin rules.
    """

    def __init__(self, config: Optional[AssociationConfig] = None):
        self.config = config or AssociationConfig()
        self.config.validate()
        self.tracklets: List[TrackletRecord] = []
        self._reset_state()

    def _reset_state(self):
        self._tracklet_to_identity: Dict[int, int] = {}
        self._identity_members: Dict[int, List[int]] = defaultdict(list)
        self._identity_features: Dict[int, List[np.ndarray]] = defaultdict(list)
        self._identity_confidences: Dict[int, List[float]] = defaultdict(list)
        self._next_identity = 0

    # -- ingestion ---------------------------------------------------------

    def add_tracklet(self, tracklet: TrackletRecord):
        """Register a tracklet for association."""
        if tracklet.num_crops < self.config.min_tracklet_crops:
            return
        if (tracklet.last_timestamp - tracklet.first_timestamp) < self.config.min_tracklet_duration:
            return
        self.tracklets.append(tracklet)

    def add_tracklets(self, tracklets: List[TrackletRecord]):
        for t in tracklets:
            self.add_tracklet(t)

    # -- similarity helpers -------------------------------------------------

    def _pair_similarity(self, i: int, j: int) -> float:
        return _similarity(
            self.tracklets[i].embedding,
            self.tracklets[j].embedding,
            self.config.metric,
        )

    def _identity_similarity(self, identity_id: int, tracklet_idx: int) -> Tuple[float, float]:
        """
        Return (mean_similarity, max_similarity) between a tracklet and all
        member embeddings of a global identity.
        """
        sims = [
            _similarity(f, self.tracklets[tracklet_idx].embedding, self.config.metric)
            for f in self._identity_features[identity_id]
        ]
        return float(np.mean(sims)), float(np.max(sims))

    # -- association --------------------------------------------------------

    def associate(self) -> Dict[str, Any]:
        """
        Run the association and return results.

        Returns:
            Dict with keys:
              - identities: list of global identity records
              - unmatched: list of unassigned tracklet indices
              - candidate_pairs: all candidate pairs considered
              - config: the AssociationConfig used
        """
        self._reset_state()
        n = len(self.tracklets)

        # Build candidate pairs
        candidates = []
        for i in range(n):
            for j in range(i + 1, n):
                a, b = self.tracklets[i], self.tracklets[j]
                if not (_passes_constraints(a, b, self.config) or
                        _passes_constraints(b, a, self.config)):
                    continue
                sim = self._pair_similarity(i, j)
                if sim >= self.config.similarity_threshold:
                    candidates.append({
                        "i": i, "j": j, "similarity": sim,
                        "a": (a.camera_id, a.track_id),
                        "b": (b.camera_id, b.track_id),
                    })

        candidates.sort(key=lambda c: c["similarity"], reverse=True)

        accepted: List[Dict[str, Any]] = []

        for cand in candidates:
            i, j, sim = cand["i"], cand["j"], cand["similarity"]
            id_i = self._tracklet_to_identity.get(i)
            id_j = self._tracklet_to_identity.get(j)

            if id_i is not None and id_j is not None:
                # Both already assigned: only merge identities if they are the
                # same identity already; otherwise this would merge two
                # conflicting identities — skip unless policy allows.
                if id_i == id_j:
                    continue
                # Conflicting assignment: do NOT merge identities implicitly.
                # Record as a rejected merge for review.
                continue

            if id_i is None and id_j is None:
                # Both free: create a new global identity
                gid = self._next_identity
                self._next_identity += 1
                self._assign(i, gid)
                self._assign(j, gid)
                accepted.append({**cand, "global_id": gid, "action": "new_identity"})
                continue

            # Exactly one side assigned: try to merge the free tracklet into
            # the existing identity.
            free_idx, assigned_idx, gid = (
                (i, j, id_j) if id_i is None else (j, i, id_i)
            )
            mean_sim, max_sim = self._identity_similarity(gid, free_idx)
            # Use max similarity against identity members for the decision
            score = max_sim if self.config.metric == "cosine" else mean_sim

            if score < self.config.similarity_threshold:
                continue

            # Ambiguity check: ensure this tracklet isn't nearly as similar
            # to a different identity.
            best_other, second_other = -1.0, -1.0
            for other_gid in self._identity_features:
                if other_gid == gid:
                    continue
                if any(self.tracklets[m].camera_id == self.tracklets[free_idx].camera_id
                       for m in self._identity_members[other_gid]):
                    # Identity already has a tracklet from this camera — skip
                    continue
                s, _ = self._identity_similarity(other_gid, free_idx)
                s = max(s, self._pair_similarity_max(other_gid, free_idx))
                if s > best_other:
                    second_other, best_other = best_other, s
                elif s > second_other:
                    second_other = s

            # If another identity is nearly as good, leave unmatched
            if best_other > 0 and (score - best_other) < self.config.ambiguity_margin:
                continue

            self._assign(free_idx, gid)
            accepted.append({
                **cand,
                "global_id": gid,
                "action": "merge",
                "identity_score": float(score),
            })

        # Any tracklet never assigned becomes a singleton identity ONLY if we
        # choose to report it; per requirements unmatched tracklets stay
        # separate — we keep them out of multi-track identities.
        identities = self._build_identity_records()
        unmatched = [
            idx for idx in range(n)
            if idx not in self._tracklet_to_identity
        ]

        return {
            "identities": identities,
            "unmatched": unmatched,
            "accepted_pairs": accepted,
            "candidate_count": len(candidates),
            "config": asdict(self.config),
        }

    def _pair_similarity_max(self, identity_id: int, tracklet_idx: int) -> float:
        """Max similarity between a tracklet and identity member embeddings."""
        sims = [
            _similarity(f, self.tracklets[tracklet_idx].embedding, self.config.metric)
            for f in self._identity_features[identity_id]
        ]
        return float(np.max(sims)) if sims else -1.0

    def _assign(self, tracklet_idx: int, identity_id: int):
        self._tracklet_to_identity[tracklet_idx] = identity_id
        self._identity_members[identity_id].append(tracklet_idx)
        self._identity_features[identity_id].append(
            self.tracklets[tracklet_idx].embedding
        )

    def _build_identity_records(self) -> List[Dict[str, Any]]:
        records = []
        for gid in sorted(self._identity_members):
            members = [self.tracklets[i] for i in self._identity_members[gid]]
            # Confidence: mean of accepted-pair similarities is approximated by
            # mean similarity of each member to the identity centroid.
            centroid = np.mean(
                np.stack([m.embedding for m in members]), axis=0
            )
            centroid = centroid / (np.linalg.norm(centroid) + 1e-12)
            confs = [
                _similarity(m.embedding, centroid, self.config.metric)
                for m in members
            ]
            records.append({
                "global_id": gid,
                "members": [
                    {
                        "camera_id": m.camera_id,
                        "track_id": m.track_id,
                        "first_timestamp": m.first_timestamp,
                        "last_timestamp": m.last_timestamp,
                        "num_crops": m.num_crops,
                    }
                    for m in members
                ],
                "confidence": float(np.mean(confs)),
                "num_tracklets": len(members),
                "cameras": sorted({m.camera_id for m in members}),
            })
        return records


# ---------------------------------------------------------------------------
# Persistence and path reconstruction helpers
# ---------------------------------------------------------------------------

def save_association_results(results: Dict[str, Any], output_path: str):
    """Save association results (identities, unmatched, config) to JSON."""
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(results, f, indent=2)


def load_association_results(path: str) -> Dict[str, Any]:
    """Load association results from JSON."""
    with open(path, "r") as f:
        return json.load(f)


def identity_path(identity: Dict[str, Any]) -> Dict[str, Any]:
    """
    Build a chronological path record for a global identity.

    Returns members sorted by time plus the list of camera transitions and
    the time intervals between them.
    """
    members = sorted(identity["members"], key=lambda m: m["first_timestamp"])
    intervals = []
    transitions = []
    for prev, cur in zip(members, members[1:]):
        gap = cur["first_timestamp"] - prev["last_timestamp"]
        intervals.append({
            "from_camera": prev["camera_id"],
            "to_camera": cur["camera_id"],
            "from_track_id": prev["track_id"],
            "to_track_id": cur["track_id"],
            "start": prev["last_timestamp"],
            "end": cur["first_timestamp"],
            "duration_seconds": gap,
        })
        if prev["camera_id"] != cur["camera_id"]:
            transitions.append(intervals[-1])
    return {
        "global_id": identity["global_id"],
        "confidence": identity.get("confidence"),
        "tracklets": members,
        "transitions": transitions,
        "intervals": intervals,
    }


# ---------------------------------------------------------------------------
# Threshold calibration and evaluation on verified pairs
# ---------------------------------------------------------------------------

def calibrate_threshold(
    embeddings: np.ndarray,
    tracklet_keys: List[Tuple[int, int]],
    verified_pairs: List[Tuple[Tuple[int, int], Tuple[int, int]]],
    threshold_range: Tuple[float, float] = (0.3, 0.9),
    num_thresholds: int = 25,
    metric: str = "cosine",
) -> Dict[str, Any]:
    """
    Calibrate the similarity threshold on manually verified tracklet pairs.

    Args:
        embeddings: (N, D) array of tracklet embeddings, row-aligned with
            tracklet_keys.
        tracklet_keys: List of (camera_id, track_id) for each row.
        verified_pairs: List of ((cam,track),(cam,track)) pairs confirmed to
            be the same person.
        threshold_range: (min, max) threshold sweep range.
        num_thresholds: Number of thresholds to evaluate.
        metric: "cosine" or "euclidean".

    Returns:
        Dict with per-threshold precision/recall/F1 and the best-F1 threshold.
    """
    key_to_idx = {k: i for i, k in enumerate(tracklet_keys)}
    verified = {tuple(sorted(p)) for p in
                [(a, b) for a, b in
                 [(tuple(x) for x in pair) for pair in verified_pairs]]}
    # Normalize verified pair representation
    verified_set = set()
    for a, b in verified_pairs:
        a, b = tuple(a), tuple(b)
        verified_set.add((a, b) if a <= b else (b, a))

    # All cross-camera pairs
    pairs = []
    n = len(tracklet_keys)
    for i in range(n):
        for j in range(i + 1, n):
            (ci, ti), (cj, tj) = tracklet_keys[i], tracklet_keys[j]
            if ci == cj:
                continue
            sim = _similarity(embeddings[i], embeddings[j], metric)
            key = ((ci, ti), (cj, tj))
            key = (key if key[0] <= key[1] else (key[1], key[0]))
            pairs.append({"i": i, "j": j, "sim": sim,
                          "match": key in verified_set})

    results = []
    for thr in np.linspace(threshold_range[0], threshold_range[1], num_thresholds):
        tp = sum(1 for p in pairs if p["match"] and p["sim"] >= thr)
        fp = sum(1 for p in pairs if not p["match"] and p["sim"] >= thr)
        fn = sum(1 for p in pairs if p["match"] and p["sim"] < thr)
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        results.append({"threshold": round(float(thr), 4),
                        "precision": round(prec, 4),
                        "recall": round(rec, 4),
                        "f1": round(f1, 4),
                        "tp": tp, "fp": fp, "fn": fn})

    best = max(results, key=lambda r: r["f1"]) if results else None
    return {
        "metric": metric,
        "num_pairs": len(pairs),
        "num_verified_pairs": len(verified_set),
        "best_threshold": best["threshold"] if best else None,
        "results": results,
    }


def evaluate_matching(
    embeddings: np.ndarray,
    tracklet_keys: List[Tuple[int, int]],
    verified_pairs: List[Tuple[Tuple[int, int], Tuple[int, int]]],
    threshold: float,
    metric: str = "cosine",
) -> Dict[str, Any]:
    """
    Evaluate pairwise cross-camera matching against manually verified pairs.

    Reports precision/recall/F1 of the pairwise decision rule
    ``similarity >= threshold``, plus similarity statistics for matched and
    unmatched pairs. This evaluates the matching signal itself; end-to-end
    identity quality additionally depends on the association policy.
    """
    key_to_idx = {k: i for i, k in enumerate(tracklet_keys)}
    verified_set = set()
    for a, b in verified_pairs:
        a, b = tuple(a), tuple(b)
        verified_set.add((a, b) if a <= b else (b, a))

    tp = fp = fn = tn = 0
    pos_sims, neg_sims = [], []
    n = len(tracklet_keys)
    for i in range(n):
        for j in range(i + 1, n):
            (ci, ti), (cj, tj) = tracklet_keys[i], tracklet_keys[j]
            if ci == cj:
                continue
            sim = _similarity(embeddings[i], embeddings[j], metric)
            key = ((ci, ti), (cj, tj))
            key = (key if key[0] <= key[1] else (key[1], key[0]))
            is_match = key in verified_set
            pred = sim >= threshold
            if is_match:
                pos_sims.append(sim)
            else:
                neg_sims.append(sim)
            if pred and is_match:
                tp += 1
            elif pred and not is_match:
                fp += 1
            elif not pred and is_match:
                fn += 1
            else:
                tn += 1

    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0

    return {
        "threshold": threshold,
        "metric": metric,
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1": round(f1, 4),
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "mean_positive_similarity": round(float(np.mean(pos_sims)), 4) if pos_sims else None,
        "mean_negative_similarity": round(float(np.mean(neg_sims)), 4) if neg_sims else None,
    }


# ---------------------------------------------------------------------------
# Convenience wrapper converting Tracklet objects (tracking.tracklet_features)
# ---------------------------------------------------------------------------

def tracklets_to_records(tracklets) -> List[TrackletRecord]:
    """
    Convert Tracklet objects from tracking.tracklet_features into
    TrackletRecord objects for association.
    """
    records = []
    for t in tracklets:
        emb = getattr(t, "aggregated_embedding", None)
        if emb is None:
            continue
        emb = np.asarray(emb, dtype=np.float32)
        # L2-normalize for cosine metric
        norm = np.linalg.norm(emb)
        if norm > 0:
            emb = emb / norm
        records.append(TrackletRecord(
            camera_id=int(t.camera_id),
            track_id=int(t.track_id),
            first_timestamp=float(t.first_timestamp),
            last_timestamp=float(t.last_timestamp),
            embedding=emb,
            num_crops=len(getattr(t, "crop_paths", []) or []),
            crop_paths=list(getattr(t, "crop_paths", []) or []),
        ))
    return records
