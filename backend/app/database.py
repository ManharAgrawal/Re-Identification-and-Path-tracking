"""
Database module for Person Re-ID API

This module provides database models and session management using SQLAlchemy.
"""

from sqlalchemy import create_engine, Column, Integer, Float, String, LargeBinary, DateTime
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker
from datetime import datetime
import os
import sys

# Add parent directory to path for imports
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from config import Config

Base = declarative_base()

class GalleryImage(Base):
    """Model for gallery images."""
    __tablename__ = "gallery_images"
    
    id = Column(Integer, primary_key=True, index=True)
    filename = Column(String, nullable=False)
    bbox_x1 = Column(Integer)
    bbox_y1 = Column(Integer)
    bbox_x2 = Column(Integer)
    bbox_y2 = Column(Integer)
    confidence = Column(Float)
    features = Column(LargeBinary)  # Store as binary blob
    quality = Column(String, default="good")
    image_path = Column(String, nullable=True)  # Path to saved crop image
    person_id = Column(Integer, nullable=True)  # Dataset person label, if any
    camera_id = Column(Integer, nullable=True)  # Dataset camera label, if any
    created_at = Column(DateTime, default=datetime.utcnow)


class Tracklet(Base):
    """A person track within one camera (from the CCTV pipeline)."""
    __tablename__ = "tracklets"

    id = Column(Integer, primary_key=True, index=True)
    camera_id = Column(Integer, nullable=False)
    track_id = Column(Integer, nullable=False)
    first_timestamp = Column(Float)
    last_timestamp = Column(Float)
    num_crops = Column(Integer, default=0)
    crop_paths = Column(String)  # JSON list of crop file paths
    embedding = Column(LargeBinary, nullable=True)  # float32 bytes, optional
    created_at = Column(DateTime, default=datetime.utcnow)


class GlobalIdentity(Base):
    """A cross-camera identity produced by the associator."""
    __tablename__ = "global_identities"

    id = Column(Integer, primary_key=True)  # global_id from the associator
    confidence = Column(Float)
    num_tracklets = Column(Integer, default=0)
    cameras = Column(String)  # JSON list of camera ids
    created_at = Column(DateTime, default=datetime.utcnow)


class IdentityAssociation(Base):
    """Link between a global identity and one of its tracklets."""
    __tablename__ = "identity_associations"

    id = Column(Integer, primary_key=True, index=True)
    global_identity_id = Column(Integer, nullable=False, index=True)
    tracklet_id = Column(Integer, nullable=False)
    similarity = Column(Float, nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow)


class DatabaseManager:
    """Manager for database operations."""
    
    def __init__(self, db_url: str = None):
        """
        Initialize the database manager.
        
        Args:
            db_url: Database URL. If None, uses SQLite in data directory.
        """
        if db_url is None:
            # Prefer an explicit database URL (e.g. PostgreSQL) when configured
            try:
                from config import Config
                config = Config()
                if getattr(config.api, "database_url", None):
                    db_url = config.api.database_url
                else:
                    db_path = config.api.database_path
                    # Ensure directory exists
                    db_dir = os.path.dirname(db_path)
                    if db_dir:
                        os.makedirs(db_dir, exist_ok=True)
                    db_url = f"sqlite:///{db_path}"
            except Exception:
                # Fallback to default
                os.makedirs("data", exist_ok=True)
                db_url = "sqlite:///data/gallery.db"
        
        self.engine = create_engine(db_url)
        self.SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=self.engine)
        
        # Create tables
        Base.metadata.create_all(bind=self.engine)
        self._migrate_add_columns()

    def _migrate_add_columns(self):
        """Add columns introduced after the initial schema to existing DBs."""
        new_cols = {
            "image_path": "VARCHAR",
            "person_id": "INTEGER",
            "camera_id": "INTEGER",
        }
        try:
            with self.engine.begin() as conn:
                for col, sqltype in new_cols.items():
                    try:
                        conn.execute(
                            __import__("sqlalchemy").text(
                                f"ALTER TABLE gallery_images ADD COLUMN {col} {sqltype}"
                            )
                        )
                    except Exception:
                        pass  # column already exists
        except Exception:
            pass
    
    def get_session(self):
        """Get a database session."""
        return self.SessionLocal()
    
    def add_gallery_image(
        self,
        filename: str,
        features: bytes,
        bbox: tuple = None,
        confidence: float = None,
        quality: str = "good",
        image_path: str = None,
        person_id: int = None,
        camera_id: int = None
    ) -> int:
        """
        Add an image to the gallery.
        
        Args:
            filename: Original filename.
            features: Feature embedding as bytes.
            bbox: Bounding box (x1, y1, x2, y2).
            confidence: Detection confidence.
            quality: Quality rating.
            
        Returns:
            ID of the inserted image.
        """
        session = self.get_session()
        try:
            gallery_image = GalleryImage(
                filename=filename,
                features=features,
                bbox_x1=bbox[0] if bbox else None,
                bbox_y1=bbox[1] if bbox else None,
                bbox_x2=bbox[2] if bbox else None,
                bbox_y2=bbox[3] if bbox else None,
                confidence=confidence,
                quality=quality,
                image_path=image_path,
                person_id=person_id,
                camera_id=camera_id
            )
            session.add(gallery_image)
            session.commit()
            session.refresh(gallery_image)
            return gallery_image.id
        finally:
            session.close()
    
    def get_all_gallery_images(self) -> list:
        """
        Get all gallery images.
        
        Returns:
            List of GalleryImage objects.
        """
        session = self.get_session()
        try:
            return session.query(GalleryImage).all()
        finally:
            session.close()
    
    def get_gallery_features(self) -> tuple:
        """
        Get all gallery features and metadata.
        
        Returns:
            Tuple of (features_array, metadata_list).
        """
        session = self.get_session()
        try:
            images = session.query(GalleryImage).all()
            import numpy as np
            
            features = []
            metadata = []

            for img in images:
                # Deserialize features
                feat = np.frombuffer(img.features, dtype=np.float32)
                features.append(feat)
                
                metadata.append({
                    "id": img.id,
                    "filename": img.filename,
                    "bbox": [img.bbox_x1, img.bbox_y1, img.bbox_x2, img.bbox_y2],
                    "confidence": img.confidence,
                    "quality": img.quality,
                    "image_path": getattr(img, "image_path", None),
                    "person_id": getattr(img, "person_id", None),
                    "camera_id": getattr(img, "camera_id", None),
                    "created_at": img.created_at.isoformat() if img.created_at else None
                })
            
            if features:
                features_array = np.array(features)
            else:
                features_array = np.array([])
            
            return features_array, metadata
        finally:
            session.close()
    
    def clear_gallery(self):
        """Clear all gallery images."""
        session = self.get_session()
        try:
            session.query(GalleryImage).delete()
            session.commit()
        finally:
            session.close()
    
    def get_gallery_image(self, image_id: int):
        """Get a single gallery image by ID, or None."""
        session = self.get_session()
        try:
            return session.query(GalleryImage).filter(GalleryImage.id == image_id).first()
        finally:
            session.close()

    def get_gallery_images_by_person(self, person_id: int) -> list:
        """Get all gallery images belonging to a dataset person_id."""
        session = self.get_session()
        try:
            return (
                session.query(GalleryImage)
                .filter(GalleryImage.person_id == person_id)
                .all()
            )
        finally:
            session.close()

    # -- Tracklets / identities / associations (CCTV pipeline) ---------------

    def replace_tracking_results(self, tracklet_records, association_result: dict):
        """
        Replace persisted tracking data with a fresh association run.

        Args:
            tracklet_records: list of TrackletRecord (row order = index used
                by the associator output).
            association_result: dict returned by TrackletAssociator.associate()
                (keys: identities, unmatched, accepted_pairs, config).
        """
        import json
        import numpy as np

        session = self.get_session()
        try:
            # Snapshot semantics: clear previous run
            session.query(IdentityAssociation).delete()
            session.query(GlobalIdentity).delete()
            session.query(Tracklet).delete()
            session.flush()

            # Persist tracklets; map (camera_id, track_id) -> row id
            key_to_row = {}
            for rec in tracklet_records:
                t = Tracklet(
                    camera_id=int(rec.camera_id),
                    track_id=int(rec.track_id),
                    first_timestamp=float(rec.first_timestamp),
                    last_timestamp=float(rec.last_timestamp),
                    num_crops=int(rec.num_crops or 0),
                    crop_paths=json.dumps(list(rec.crop_paths or [])),
                    embedding=(np.asarray(rec.embedding, dtype=np.float32)
                               .tobytes() if rec.embedding is not None else None),
                )
                session.add(t)
                session.flush()
                key_to_row[(int(rec.camera_id), int(rec.track_id))] = t.id

            # Persist identities + links
            for ident in association_result.get("identities", []):
                gid = int(ident["global_id"])
                session.add(GlobalIdentity(
                    id=gid,
                    confidence=ident.get("confidence"),
                    num_tracklets=ident.get("num_tracklets", 0),
                    cameras=json.dumps(ident.get("cameras", [])),
                ))
                for m in ident.get("members", []):
                    row_id = key_to_row.get((int(m["camera_id"]), int(m["track_id"])))
                    if row_id is not None:
                        session.add(IdentityAssociation(
                            global_identity_id=gid,
                            tracklet_id=row_id,
                        ))
            session.commit()
        finally:
            session.close()

    def get_global_identities(self) -> list:
        """Return persisted global identities (summary dicts)."""
        import json
        session = self.get_session()
        try:
            rows = session.query(GlobalIdentity).all()
            return [{
                "global_id": r.id,
                "confidence": r.confidence,
                "num_tracklets": r.num_tracklets,
                "cameras": json.loads(r.cameras) if r.cameras else [],
            } for r in rows]
        finally:
            session.close()

    def get_identity_tracklets(self, global_id: int) -> list:
        """Return tracklet records for a global identity, time-ordered."""
        session = self.get_session()
        try:
            rows = (
                session.query(Tracklet)
                .join(IdentityAssociation,
                      IdentityAssociation.tracklet_id == Tracklet.id)
                .filter(IdentityAssociation.global_identity_id == global_id)
                .order_by(Tracklet.first_timestamp)
                .all()
            )
            return [{
                "camera_id": r.camera_id,
                "track_id": r.track_id,
                "first_timestamp": r.first_timestamp,
                "last_timestamp": r.last_timestamp,
                "num_crops": r.num_crops,
                "tracklet_row_id": r.id,
            } for r in rows]
        finally:
            session.close()

    def tracking_data_exists(self) -> bool:
        """True if any tracklets have been persisted."""
        session = self.get_session()
        try:
            return session.query(Tracklet).count() > 0
        finally:
            session.close()

    def get_gallery_count(self) -> int:
        """Get the number of images in the gallery."""
        session = self.get_session()
        try:
            return session.query(GalleryImage).count()
        finally:
            session.close()


# Global database manager instance
db_manager = None


def get_db():
    """Get the database manager instance."""
    global db_manager
    if db_manager is None:
        db_manager = DatabaseManager()
    return db_manager


def reset_db():
    """Reset the database manager instance."""
    global db_manager
    db_manager = None
